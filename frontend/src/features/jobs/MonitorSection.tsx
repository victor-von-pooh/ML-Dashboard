import { Info, TriangleAlert } from 'lucide-react'
import { useEffect, useId, useRef, useState } from 'react'

import type { ProblemTraining } from '../../api/client'
import { useProblemTrainings, useRuns } from '../../api/hooks'
import { describedBy } from '../../components/common-utils'
import { FieldError } from '../../components/ui'
import { problemIdOf, STAGE_NAMES, useStage } from '../../lib/stage'
import { useShortPath } from '../../lib/useShortPath'
import { setYamlValue } from '../../lib/yamlEdit'
import { type AutoFilledMonitor, samePath, writeMonitor } from './useMonitorAutoFill'

type Config = Record<string, unknown>
type Mode = 'min' | 'max'

// 向きの選択肢 (ML-Found の trainer.mode)
const MODES: { value: Mode; label: string }[] = [
  { value: 'min', label: 'min (小さいほど良い)' },
  { value: 'max', label: 'max (大きいほど良い)' },
]

/** 使えない理由と一緒に並べる問題の名前の数の上限 (ほかは件数だけを出す) */
const MAX_NAMES = 3

/** 値の無い問題の設定を理由ごとにまとめ, 「名前、名前 ほか 2 件: 理由」の文にする */
function unusableTexts(problems: ProblemTraining[]): string[] {
  const names = new Map<string, string[]>()
  for (const item of problems) {
    if (item.monitor && item.mode) continue
    const reason = item.reason ?? ''
    names.set(reason, [...(names.get(reason) ?? []), item.problem])
  }
  return [...names].map(([reason, list]) => {
    const more = list.length - MAX_NAMES
    return `${list.slice(0, MAX_NAMES).join('、')}${more > 0 ? ` ほか ${more} 件` : ''}: ${reason}`
  })
}

/** 問題の設定 1 件の値を, 選択肢の文にする */
function optionLabel(item: ProblemTraining): string {
  if (item.monitor && item.mode) return `${item.problem} (${item.monitor}, ${item.mode})`
  return `${item.problem} (使えません)`
}

/**
 * 学習で監視する指標 (trainer.monitor) と向き (trainer.mode) の欄. default の config
 * が監視する指標を書いていない (骨組みの外の) プロジェクトでは, ML-Pathfinder の問題の
 * 設定の値 (ML-Quest の受け渡しの training) を選んで入れられる. このプロジェクトを記録した
 * 問題の設定があり, まだ指標を書いていなければ, その値 (ML-Studio で選んだものを先に) を初めに入れる
 */
export function MonitorSection({
  projectId,
  config,
  monitorInDefault,
  modeWritten,
  projectPath,
  autoFill,
  filledFrom,
  onCleared,
  disabled,
  onEdit,
  onAutoFilled,
}: {
  /** プロジェクトの ID (前の実験の記録の指標の名前と照らすため) */
  projectId: string
  config: Config
  /** default の config が trainer.monitor を書いているか (確認の前は undefined) */
  monitorInDefault: boolean | undefined
  /** default か experiment の config が trainer.mode を書いているか (書いていれば初めに入れない) */
  modeWritten: boolean
  /** プロジェクトのディレクトリ (問題の設定の記録と比べる) */
  projectPath: string
  /** 問題の設定の値を初めに入れるか (実験の設定でもう一度起動する場合は入れない) */
  autoFill: boolean
  /** 欄の外 (useMonitorAutoFill) で値を入れた問題の設定 (problem.yaml の場所) */
  filledFrom?: string | null
  /** ユーザーが指標を空にしたとき (config を選び直しても入れ直さないため) */
  onCleared: () => void
  disabled: boolean
  onEdit: (change: (current: string) => string) => void
  /** 問題の設定の値を自動で入れたとき (入れた指標と問題の名前) */
  onAutoFilled?: (fill: AutoFilledMonitor) => void
}) {
  const short = useShortPath()
  const monitorId = useId()
  const modeId = useId()
  const problemId = useId()
  const sourceId = useId()
  const errorId = useId()
  const unknownId = useId()
  const trainer = (config.trainer ?? {}) as Config
  const monitor = typeof trainer.monitor === 'string' ? trainer.monitor : null
  const mode = trainer.mode === 'max' ? 'max' : 'min'
  // 問題の設定から選べるのは, default の config が指標を書いていない場合だけ
  const offer = monitorInDefault === false
  const trainings = useProblemTrainings(offer)
  const problems = trainings.data?.problems ?? []
  // 値を入れた問題の設定 (problem.yaml の場所)
  const [sourcePath, setSourcePath] = useState<string | null>(filledFrom ?? null)
  // 欄を開いた後に欄の外で値を入れたときも, 出どころを合わせる
  const [seenFilled, setSeenFilled] = useState(filledFrom ?? null)
  if ((filledFrom ?? null) !== seenFilled) {
    setSeenFilled(filledFrom ?? null)
    if (filledFrom) setSourcePath(filledFrom)
  }
  const source = problems.find((item) => item.problem_path === sourcePath) ?? null

  const fill = (item: ProblemTraining) => {
    if (!item.monitor || !item.mode) return
    setSourcePath(item.problem_path)
    onEdit((text) => writeMonitor(text, item.monitor ?? null, item.mode ?? null))
  }

  // このプロジェクトを記録した問題の設定の値を, 開いたときに 1 回だけ入れる
  // (ユーザーが元に戻した後や書き換えた後には入れ直さない)
  const filled = useRef(false)
  // 同じプロジェクトを記録した問題の設定が複数あれば, ML-Studio で選んだものを先にする
  const { project: chosenProblem } = useStage()
  const recordedBy = problems.filter(
    (item) => item.monitor && item.mode && samePath(item.project_path, projectPath),
  )
  const recorded =
    recordedBy.find(
      (item) => chosenProblem !== null && problemIdOf(item.problem_path) === chosenProblem,
    ) ?? recordedBy[0]
  useEffect(() => {
    if (filled.current || !autoFill || !offer || !recorded || monitor !== null) return
    filled.current = true
    setSourcePath(recorded.problem_path)
    if (recorded.monitor) onAutoFilled?.({ monitor: recorded.monitor, problem: recorded.problem })
    // 書いてある向きはユーザーか default が決めたものなので, 書き換えない
    onEdit((text) =>
      writeMonitor(text, recorded.monitor ?? null, modeWritten ? null : (recorded.mode ?? null)),
    )
  }, [autoFill, offer, recorded, monitor, modeWritten, onEdit, onAutoFilled])

  // 欄の文字 (確定したときに書き込む). 空白や改行を含む名前は書き込まない
  const [draft, setDraft] = useState(monitor ?? '')
  const [seen, setSeen] = useState(monitor)
  const [invalid, setInvalid] = useState(false)
  if (seen !== monitor) {
    setSeen(monitor)
    setDraft(monitor ?? '')
    setInvalid(false)
  }
  const commit = () => {
    const value = draft.trim()
    if (/\s/.test(value)) {
      setInvalid(true)
      return
    }
    setInvalid(false)
    if (value === (monitor ?? '')) return
    if (!value) onCleared()
    onEdit((text) => writeMonitor(text, value || null, null))
  }

  // 前の実験の記録の指標の名前 (最後のエポックの値とベストの指標). 実験の無い
  // プロジェクトは照らさない (学習のスクリプトが記録する名前は学習するまで分からないため)
  const runs = useRuns(projectId)
  const known = new Set(
    (runs.data ?? []).flatMap((run) => [
      ...Object.keys(run.final_metrics),
      ...(run.best ? [run.best.monitor] : []),
    ]),
  )
  const unknown = monitor !== null && !invalid && known.size > 0 && !known.has(monitor)

  // 値の出どころ: 入れた値のままか, ユーザーが変えたか
  const matches = source !== null && source.monitor === monitor && source.mode === mode
  const note =
    source === null || monitor === null
      ? null
      : matches
        ? `問題「${source.problem}」で選んだ指標から決めた、監視する指標と向きです。`
        : `問題「${source.problem}」の値 (${source.monitor}, ${source.mode}) から変えています。`

  return (
    <fieldset
      disabled={disabled}
      aria-label="学習で監視する指標と向き"
      className="space-y-3 disabled:opacity-60"
    >
      <div className="grid grid-cols-[minmax(0,10rem)_minmax(0,1fr)] items-center gap-2">
        <label htmlFor={monitorId} className="text-sm font-semibold">
          監視する指標
        </label>
        <input
          id={monitorId}
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
          onBlur={commit}
          onKeyDown={(event) => event.key === 'Enter' && commit()}
          placeholder="空にすると既定 (valid/loss など) に戻ります"
          aria-invalid={invalid}
          aria-describedby={describedBy(
            invalid && errorId,
            unknown && unknownId,
            note !== null && sourceId,
          )}
          className="h-8 w-full rounded-md border border-line bg-bg px-2 font-mono text-xs outline-none placeholder:text-ink-3 focus:border-accent aria-[invalid=true]:border-critical"
        />
        {invalid && (
          <div className="col-start-2">
            <FieldError id={errorId}>空白や改行を含む名前は使えません</FieldError>
          </div>
        )}
        {unknown && (
          <p
            id={unknownId}
            className="col-start-2 flex items-start gap-1.5 text-[11px] text-warning-text"
          >
            <TriangleAlert className="mt-0.5 size-3.5 shrink-0" aria-hidden />
            <span className="min-w-0 break-all">
              前の実験の記録に {monitor} がありません。
              学習のスクリプトが記録する名前か確認してください (記録にある名前:{' '}
              {[...known].sort().join('、')})
            </span>
          </p>
        )}
        <label htmlFor={modeId} className="text-sm font-semibold">
          向き
        </label>
        <select
          id={modeId}
          value={mode}
          onChange={(event) =>
            onEdit((text) => setYamlValue(text, 'trainer.mode', event.target.value))
          }
          aria-describedby={note ? sourceId : undefined}
          className="h-8 w-44 rounded-md border border-line bg-bg px-2 font-mono text-xs"
        >
          {MODES.map((item) => (
            <option key={item.value} value={item.value}>
              {item.label}
            </option>
          ))}
        </select>
      </div>
      {note && (
        <p id={sourceId} className="flex items-start gap-1.5 text-xs text-ink-3">
          <Info className="mt-0.5 size-3.5 shrink-0" aria-hidden />
          <span className="min-w-0 break-all">
            {note}
            <span className="ml-1 font-mono" title={source?.problem_path}>
              {source && short(source.problem_path)}
            </span>
          </span>
        </p>
      )}
      {offer && (
        <div className="space-y-1">
          {trainings.error ? (
            <p className="flex items-start gap-1.5 text-xs text-ink-3">
              <Info className="mt-0.5 size-3.5 shrink-0" aria-hidden />
              問題の値は使えません: {trainings.error.message}
            </p>
          ) : (
            trainings.data && (
              <ProblemPicker
                id={problemId}
                problems={problems}
                chosen={sourcePath}
                onChoose={(path) => {
                  const item = problems.find((entry) => entry.problem_path === path)
                  if (item) fill(item)
                }}
              />
            )
          )}
        </div>
      )}
    </fieldset>
  )
}

/** ML-Pathfinder の問題の設定を選び, その監視する指標と向きを入れる欄 */
function ProblemPicker({
  id,
  problems,
  chosen,
  onChoose,
}: {
  id: string
  problems: ProblemTraining[]
  chosen: string | null
  onChoose: (path: string) => void
}) {
  const hintId = useId()
  const unusable = unusableTexts(problems)
  if (problems.length === 0) {
    return (
      <p className="text-xs text-ink-3">
        既定の学習の設定は監視する指標を書いていません。{STAGE_NAMES.problem}
        の段階で作った問題があれば、 その値を選んで入れられます。
      </p>
    )
  }
  return (
    <div className="grid grid-cols-[minmax(0,10rem)_minmax(0,1fr)] items-start gap-2">
      <label htmlFor={id} className="pt-1.5 text-sm font-semibold">
        問題から
      </label>
      <div className="min-w-0 space-y-1">
        <select
          id={id}
          value={chosen ?? ''}
          onChange={(event) => event.target.value && onChoose(event.target.value)}
          aria-describedby={hintId}
          className="h-8 w-full rounded-md border border-line bg-bg px-2 text-xs"
        >
          <option value="">-</option>
          {problems.map((item) => (
            <option
              key={item.problem_path}
              value={item.problem_path}
              disabled={!item.monitor || !item.mode}
            >
              {optionLabel(item)}
            </option>
          ))}
        </select>
        <p id={hintId} className="text-[11px] text-ink-3">
          既定の学習の設定は監視する指標を書いていません。{STAGE_NAMES.problem}
          の段階で作った問題があれば、
          その学習で監視する指標と向きを選んで入れられます。入れた後も上の欄で変えられます。
        </p>
        {unusable.length > 0 && (
          <ul className="space-y-0.5 text-[11px] text-ink-3">
            {unusable.map((text) => (
              <li key={text} className="break-all">
                {text}
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  )
}
