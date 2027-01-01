import { useQuery } from '@tanstack/react-query'
import { ChevronDown, ChevronRight, Info, TriangleAlert } from 'lucide-react'
import { useCallback, useEffect, useId, useRef, useState } from 'react'

import {
  useApi,
  type ClassSpec,
  type JobPlace,
  type ParamSpec,
  type RunSummary,
} from '../../api/client'
import { useRuns } from '../../api/hooks'
import { describedBy } from '../../components/common-utils'
import { Card, ErrorBox, FieldError, Spinner } from '../../components/ui'
import {
  checkParamValue,
  describeRange,
  deleteYamlValue,
  formatInput,
  getYamlValue,
  parseInput,
  setYamlValue,
} from '../../lib/yamlEdit'
import { stateName } from '../../lib/names'
import { MonitorSection } from './MonitorSection'
import type { AutoFilledMonitor } from './useMonitorAutoFill'
import { useResolvedConfig } from './useResolvedConfig'

type Config = Record<string, unknown>

// 学習率を step ごとに変える前提の Scheduler (scheduler.interval を step にする)
const STEP_SCHEDULERS = new Set(['OneCycleLR', 'CyclicLR'])

/** 入れ子の辞書から点区切りの項目の値を取り出す */
function getIn(config: Config, key: string): unknown {
  return key.split('.').reduce<unknown>((value, part) => {
    if (value && typeof value === 'object') return (value as Config)[part]
    return undefined
  }, config)
}

/**
 * 学習の設定に書いてある, 欄の下に出す説明 (ML-Quest が書き出すときに, その値にした理由を, 値の書き場所と
 * 同じ名前で hints の下に書く). 無いか文でなければ undefined
 */
function writtenHint(config: Config, path: string): string | undefined {
  const hint = getIn(config, `hints.${path}`)
  return typeof hint === 'string' ? hint : undefined
}

/**
 * 検証の間隔の欄の下に出す説明. ベストモデルを選ばない学習 (trainer.select_best が false) では, 検証の値
 * に関わらず最後のエポックの重みが残り, Early Stopping も使えないので, 文を替える
 */
function validHint(config: Config): string {
  return getIn(config, 'trainer.select_best') === false
    ? 'この値で割り切れるエポックと予定の最後のエポックだけ検証します (1 なら毎エポック)。この学習ではベストモデルを選ばず、最後のエポックの重みを残します。ReduceLROnPlateau の patience は検証の回数で数えます。'
    : 'この値で割り切れるエポックと予定の最後のエポックだけ検証し、その中からベストモデルを選びます (1 なら毎エポック)。Early Stopping と ReduceLROnPlateau の patience は検証の回数で数えます。'
}

/** config の optimizers に名前付きで書いた Optimizer の名前 (無ければ空) */
function namedOptimizers(config: Config): string[] {
  const named = config.optimizers
  if (!named || typeof named !== 'object' || Array.isArray(named)) return []
  return Object.keys(named)
}

/**
 * 1 以上の整数を書く欄 (エポック数, 検証の間隔, 勾配の蓄積回数, バッチサイズ). 確定 (Enter か欄を離れる)
 * したときに YAML へ書き込み, 1 以上の整数でない値は書き込まずに理由を出す
 */
export function IntegerField({
  label,
  path,
  config,
  disabled,
  onEdit,
  hint,
}: {
  label: string
  /** 書き換える点区切りの項目 (trainer.epochs など) */
  path: string
  config: Config
  disabled: boolean
  onEdit: (change: (current: string) => string) => void
  /** 欄の下に添える説明 */
  hint?: string
}) {
  const id = useId()
  const value = getIn(config, path)
  const [invalid, setInvalid] = useState(false)
  // YAML の欄などで値が変わったら, 前のエラーの表示を消す
  const [seen, setSeen] = useState(value)
  if (seen !== value) {
    setSeen(value)
    setInvalid(false)
  }
  const commit = (raw: string) => {
    // 書いたままの値の参照を変えずに離れた場合は, エラーにせず書き換えない
    if (typeof value === 'string' && raw === value) {
      setInvalid(false)
      return
    }
    const parsed = Number(raw)
    if (raw.trim() === '' || !Number.isInteger(parsed) || parsed < 1) {
      setInvalid(true)
      return
    }
    setInvalid(false)
    if (parsed !== value) onEdit((now) => setYamlValue(now, path, parsed))
  }
  // 値の参照 (環境変数など. 画面には書いたままで届く) は数の欄に出せないので文字の欄
  const written = typeof value === 'string'

  return (
    <div className="grid grid-cols-[minmax(0,10rem)_minmax(0,1fr)] items-center gap-2">
      <label htmlFor={id} className="text-sm font-semibold">
        {label}
      </label>
      <input
        id={id}
        type={written ? 'text' : 'number'}
        min={written ? undefined : 1}
        step={written ? undefined : 1}
        defaultValue={String(value ?? '')}
        key={String(value)}
        onBlur={(event) => commit(event.target.value)}
        onKeyDown={(event) => event.key === 'Enter' && commit(event.currentTarget.value)}
        aria-invalid={invalid}
        aria-describedby={describedBy(invalid && `${id}-error`, hint && `${id}-hint`)}
        disabled={disabled}
        className={`h-8 ${written ? 'w-full' : 'w-32'} rounded-md border border-line bg-bg px-2 font-mono text-xs aria-[invalid=true]:border-critical`}
      />
      {invalid && (
        <div className="col-start-2">
          <FieldError id={`${id}-error`}>1 以上の整数にしてください</FieldError>
        </div>
      )}
      {hint && (
        <p id={`${id}-hint`} className="col-start-2 text-[11px] text-ink-3">
          {hint}
        </p>
      )}
    </div>
  )
}

/** 選ぶ欄の選択肢 (YAML に書く値と, 画面に出す文) */
interface Choice {
  value: string
  label: string
}

/**
 * 決まった値から選ぶ欄. 選び直したときに YAML へ書き込む. 選べる値の外 (環境変数の参照など) は,
 * 書いたままの値を選択肢に足して出す. 書いていない (null の) 場合は fallback を選んだものとして出す
 */
export function ChoiceField({
  label,
  path,
  choices,
  fallback,
  config,
  disabled,
  onEdit,
  hint,
}: {
  label: string
  /** 書き換える点区切りの項目 (trainer.precision など) */
  path: string
  choices: Choice[]
  /** 値を書いていないときに選んだものとして出す値 */
  fallback: string
  config: Config
  disabled: boolean
  onEdit: (change: (current: string) => string) => void
  /** 欄の下に添える説明 */
  hint?: string
}) {
  const id = useId()
  const value = getIn(config, path)
  const current = value === undefined || value === null ? fallback : String(value)
  const known = choices.some((item) => item.value === current)

  return (
    <div className="grid grid-cols-[minmax(0,10rem)_minmax(0,1fr)] items-center gap-2">
      <label htmlFor={id} className="text-sm font-semibold">
        {label}
      </label>
      <select
        id={id}
        value={current}
        onChange={(event) => onEdit((text) => setYamlValue(text, path, event.target.value))}
        aria-describedby={hint ? `${id}-hint` : undefined}
        disabled={disabled}
        className="h-8 w-56 rounded-md border border-line bg-bg px-2 font-mono text-xs"
      >
        {!known && <option value={current}>{current}</option>}
        {choices.map((item) => (
          <option key={item.value} value={item.value}>
            {item.label}
          </option>
        ))}
      </select>
      {hint && (
        <p id={`${id}-hint`} className="col-start-2 text-[11px] text-ink-3">
          {hint}
        </p>
      )}
    </div>
  )
}

// 計算の精度 (trainer.precision) の選べる値と説明
const PRECISIONS = [
  { value: 'fp32', label: 'fp32 (既定)' },
  { value: 'bf16', label: 'bf16 (自動の混合精度)' },
]

/** 計算の精度 (trainer.precision) を選ぶ欄 */
export function PrecisionField({
  config,
  disabled,
  onEdit,
  hint,
}: {
  config: Config
  disabled: boolean
  onEdit: (change: (current: string) => string) => void
  /** 欄の下に添える説明 */
  hint?: string
}) {
  return (
    <ChoiceField
      label="計算の精度"
      path="trainer.precision"
      choices={PRECISIONS}
      fallback="fp32"
      config={config}
      disabled={disabled}
      onEdit={onEdit}
      hint={hint}
    />
  )
}

// 学習のデバイス (experiment.device) の選べる値と説明. auto は ML-Found の既定
const DEVICES = [
  { value: 'auto', label: 'auto (既定)' },
  { value: 'cuda', label: 'cuda' },
  { value: 'mps', label: 'mps' },
  { value: 'cpu', label: 'cpu' },
]

/** 学習のデバイス (experiment.device) を選ぶ欄 */
export function DeviceField({
  config,
  disabled,
  onEdit,
}: {
  config: Config
  disabled: boolean
  onEdit: (change: (current: string) => string) => void
}) {
  return (
    <ChoiceField
      label="デバイス"
      path="experiment.device"
      choices={DEVICES}
      fallback="auto"
      config={config}
      disabled={disabled}
      onEdit={onEdit}
      hint="auto は cuda、mps、cpu の順に使えるものを選びます。使えないデバイスを選ぶと「学習の設定を確認する」でエラーになります。"
    />
  )
}

/** 実験を再開の欄の選択肢に出す文 (ID, 状態, 進んだエポック数) */
function resumeLabel(run: RunSummary): string {
  const epochs =
    run.planned_epochs != null ? `${run.epochs} / ${run.planned_epochs}` : String(run.epochs)
  return `${run.id} (${stateName(run.status)}、${epochs} エポック)`
}

/**
 * 続きから学習する実験を選ぶ欄 (trainer.resume_from). 実験を選ぶとその last.pt の場所を書き,
 * 「最初から学習」に戻すと項目を消す. 一覧に無い場所を書いていれば, 書いたままの値を選択肢に足す
 */
export function ResumeField({
  runs,
  loadError,
  script,
  config,
  disabled,
  onEdit,
}: {
  /** プロジェクトの実験の一覧 (読み込み中は undefined) */
  runs: RunSummary[] | undefined
  /** 実験の一覧を読めなかったとき */
  loadError: Error | null
  /** 選んでいる学習のスクリプト (別のスクリプトの実験は並べない) */
  script: string
  config: Config
  disabled: boolean
  onEdit: (change: (current: string) => string) => void
}) {
  const id = useId()
  const value = getIn(config, 'trainer.resume_from')
  const current = value === undefined || value === null ? '' : String(value)
  // 別のスクリプトの実験は, モデルや config の形が違い, 起動した後に失敗しやすいので並べない
  // (起動のしかたを記録していない実験は, スクリプトが分からないので並べる)
  const resumable = (runs ?? []).filter(
    (run): run is RunSummary & { resume_from: string } =>
      typeof run.resume_from === 'string' &&
      (run.source?.script == null || run.source.script === script),
  )
  const known = current === '' || resumable.some((run) => run.resume_from === current)
  const hint = loadError
    ? `実験の一覧を読めないので、続きから学習できる実験を出せません: ${loadError.message}`
    : runs !== undefined && resumable.length === 0
      ? '続きから学習できる実験はありません (このスクリプトの実験のうち、中断、失敗、不明で終わり、last.pt が残っている実験を出します)。'
      : '選んだ実験の last.pt から続きを学習し、新しい実験として記録します。モデルの形や監視する指標が元の実験と違うと、学習はエラーで止まります。元の実験と同じ設定にするには、実験の画面の「この設定で再実行」から学習を始める画面を開いてください。'

  return (
    <div className="grid grid-cols-[minmax(0,10rem)_minmax(0,1fr)] items-center gap-2">
      <label htmlFor={id} className="text-sm font-semibold">
        再開
      </label>
      <select
        id={id}
        value={current}
        onChange={(event) => {
          const next = event.target.value
          onEdit((text) =>
            next === ''
              ? deleteYamlValue(text, 'trainer.resume_from')
              : setYamlValue(text, 'trainer.resume_from', next),
          )
        }}
        aria-describedby={`${id}-hint`}
        disabled={disabled}
        className="h-8 w-full min-w-0 rounded-md border border-line bg-bg px-2 font-mono text-xs"
      >
        <option value="">最初から学習</option>
        {!known && <option value={current}>{current}</option>}
        {resumable.map((run) => (
          <option key={run.id} value={run.resume_from}>
            {resumeLabel(run)}
          </option>
        ))}
      </select>
      <p id={`${id}-hint`} className="col-start-2 text-[11px] text-ink-3">
        {hint}
      </p>
    </div>
  )
}

/** 1 つの引数の入力欄. 種類に合わせて真偽値か文字の欄を出し, 変えた場合だけ書き込む */
export function ParamField({
  spec,
  value,
  onChange,
}: {
  spec: ParamSpec
  value: unknown
  onChange: (value: unknown) => void
}) {
  const id = useId()
  const helpId = useId()
  const errorId = useId()
  // 値が無いか null の場合は空にして, 既定値は薄い文字で表示
  const initial = value === null || value === undefined ? '' : formatInput(value)
  const [text, setText] = useState(initial)
  // 入力のエラー (読めない値や範囲の外). エラーがある間は YAML に書き込まない
  // YAML の欄で直接書いた範囲の外の値も, 作り直した時点で示す
  const [error, setError] = useState<string | null>(() => checkParamValue(spec, value))
  const invalid = error !== null

  const commit = () => {
    if (text === initial) {
      setError(checkParamValue(spec, value))
      return
    }
    const parsed = parseInput(spec.kind, text)
    if (parsed === undefined && text.trim() !== '') {
      setError(`${spec.kind === 'list' ? '[1, 2] のような配列' : '値'}として読めません。`)
      return
    }
    const rangeError = checkParamValue(spec, parsed)
    if (rangeError) {
      setError(rangeError)
      return
    }
    setError(null)
    onChange(parsed)
  }

  const range = describeRange(spec)
  // エラーの間は, 同じ内容になりやすい範囲の説明を省略 (エラーは欄の下に別に出す)
  // 既定が null の欄は, 薄い文字の「-」だけでなく, 空のままなら既定のままになることを文で出す
  const noDefault =
    spec.kind !== 'bool' && spec.default === null
      ? '既定の値はありません (空のままなら書き込まず、既定のままにします)'
      : ''
  const help = [spec.description, error ? '' : range, noDefault].filter(Boolean).join(' · ')

  return (
    <div className="grid grid-cols-[minmax(0,10rem)_minmax(0,1fr)] items-start gap-2">
      <label htmlFor={id} className="pt-1.5 font-mono text-xs break-all text-ink-2">
        {spec.name}
        {spec.required && (
          <span className="text-critical-text" aria-hidden>
            {' '}
            *
          </span>
        )}
      </label>
      <div className="min-w-0">
        {spec.kind === 'bool' ? (
          <input
            id={id}
            type="checkbox"
            checked={value === true}
            onChange={(event) => onChange(event.target.checked)}
            aria-describedby={help ? helpId : undefined}
            className="mt-2 accent-[var(--accent)]"
          />
        ) : (
          <input
            id={id}
            value={text}
            onChange={(event) => setText(event.target.value)}
            onBlur={commit}
            onKeyDown={(event) => event.key === 'Enter' && commit()}
            placeholder={spec.default === null ? '-' : formatInput(spec.default)}
            aria-invalid={invalid}
            aria-required={spec.required}
            aria-describedby={describedBy(help && helpId, invalid && errorId)}
            className="h-8 w-full rounded-md border border-line bg-bg px-2 font-mono text-xs outline-none placeholder:text-ink-3 focus:border-accent aria-[invalid=true]:border-critical"
          />
        )}
        {help && (
          <p id={helpId} className="mt-0.5 text-[11px] text-ink-3">
            {help}
          </p>
        )}
        {error !== null && <FieldError id={errorId}>{error}</FieldError>}
      </div>
    </div>
  )
}

/** Optimizer か Scheduler の名前と引数の欄 */
export function ClassSection({
  title,
  section,
  kind,
  specs,
  config,
  allowNone,
  onEdit,
  disabled,
}: {
  title: string
  /** 書き換える config の場所 (optimizer, scheduler, optimizers.<名前> など) */
  section: string
  kind: 'optimizer' | 'scheduler'
  specs: ClassSpec[]
  config: Config
  allowNone: boolean
  disabled: boolean
  onEdit: (change: (text: string) => string) => void
}) {
  const selectId = useId()
  const noneId = useId()
  const intervalId = useId()
  const [advanced, setAdvanced] = useState(false)
  // 選び直した名前は, 読み直した config に反映されるまで先に表示
  const [chosen, setChosen] = useState<string | null | undefined>(undefined)
  const resolvedName = getIn(config, `${section}.name`) as string | null | undefined
  const pending = chosen !== undefined && chosen !== resolvedName
  const name = pending ? chosen : resolvedName
  const params = (getIn(config, `${section}.params`) ?? {}) as Config
  const spec = specs.find((item) => item.name === name)
  const shown = spec?.params.filter((param) => advanced || !param.advanced) ?? []
  const hidden = (spec?.params.length ?? 0) - shown.length
  const interval = getIn(config, `${section}.interval`) as string | undefined

  const choose = (value: string | null) => {
    setChosen(value)
    // クラスを変えると引数も変わるので, 新しいクラスにもある引数 (lr など) だけを残す
    const nextSpec = specs.find((item) => item.name === value)
    const kept = Object.fromEntries(
      Object.entries(params).filter(([key, param]) =>
        nextSpec?.params.some((item) => item.name === key && item.default !== param),
      ),
    )
    onEdit((text) => {
      let next = setYamlValue(text, `${section}.name`, value)
      if (value === null) {
        // Scheduler を使わない場合は, 引数と interval を消して名前だけを残す
        next = deleteYamlValue(next, `${section}.params`)
        return deleteYamlValue(next, `${section}.interval`)
      }
      next = setYamlValue(next, `${section}.params`, kept)
      if (kind === 'scheduler' && STEP_SCHEDULERS.has(value)) {
        next = setYamlValue(next, `${section}.interval`, 'step')
      }
      return next
    })
  }

  return (
    <fieldset disabled={disabled} aria-label={title} className="space-y-3 disabled:opacity-60">
      <div className="grid grid-cols-[minmax(0,10rem)_minmax(0,1fr)] items-center gap-2">
        <label htmlFor={selectId} className="text-sm font-semibold">
          {title}
        </label>
        <select
          id={selectId}
          value={name ?? ''}
          onChange={(event) => choose(event.target.value || null)}
          aria-describedby={allowNone ? noneId : undefined}
          className="h-8 rounded-md border border-line bg-bg px-2 font-mono text-xs"
        >
          {allowNone && <option value="">-</option>}
          {name && !spec && <option value={name}>{name} (自作)</option>}
          {specs.map((item) => (
            <option key={item.name} value={item.name} disabled={!item.supported}>
              {item.name}
              {item.supported ? '' : ' (使えません)'}
            </option>
          ))}
        </select>
        {allowNone && (
          <p id={noneId} className="col-start-2 text-[11px] text-ink-3">
            「-」は Scheduler を使いません (学習率を途中で変えません)
          </p>
        )}
      </div>
      {spec?.description && <p className="text-xs text-ink-3">{spec.description}</p>}
      {name && !spec && (
        <p className="text-xs text-ink-3">
          自作のクラスは引数が分からないので、YAML の欄で書いてください。
        </p>
      )}
      {kind === 'scheduler' && name && (
        <div className="grid grid-cols-[minmax(0,10rem)_minmax(0,1fr)] items-center gap-2">
          <label htmlFor={intervalId} className="font-mono text-xs text-ink-2">
            interval
          </label>
          <select
            id={intervalId}
            value={interval ?? 'epoch'}
            onChange={(event) =>
              onEdit((text) => setYamlValue(text, `${section}.interval`, event.target.value))
            }
            className="h-8 w-44 rounded-md border border-line bg-bg px-2 font-mono text-xs"
          >
            <option value="epoch">epoch (エポックごと)</option>
            <option value="step">step (バッチごと)</option>
          </select>
        </div>
      )}
      {/* 選び直した直後は, 前のクラスの引数を書き換えないように読み直すまで待機 */}
      {pending ? (
        <Spinner label="引数を読み込み中" />
      ) : (
        shown.map((param) => {
          const value = params[param.name] ?? param.default
          return (
            <ParamField
              // 外 (YAML の欄など) で値が変わったら入力欄を作り直して合わせる
              key={`${name}-${param.name}-${formatInput(value)}`}
              spec={param}
              value={value}
              onChange={(next) =>
                onEdit((text) =>
                  next === undefined
                    ? deleteYamlValue(text, `${section}.params.${param.name}`)
                    : setYamlValue(text, `${section}.params.${param.name}`, next),
                )
              }
            />
          )
        })
      )}
      {!pending && (hidden > 0 || advanced) && (
        <button
          type="button"
          onClick={() => setAdvanced((value) => !value)}
          className="inline-flex items-center gap-1 text-xs text-accent-text hover:underline"
        >
          {advanced ? (
            <ChevronDown className="size-3" aria-hidden />
          ) : (
            <ChevronRight className="size-3" aria-hidden />
          )}
          {advanced ? '詳細な引数をたたむ' : `詳細な引数 (${hidden})`}
        </button>
      )}
    </fieldset>
  )
}

/**
 * ML-Found の登録簿をもとに, 学習の回数, バッチサイズ, デバイス, 再開, Optimizer, Scheduler を選ぶフォーム.
 * 値を変えると experiment の config (YAML の文字) を書き換える
 */
export function ConfigForm({
  projectId,
  projectPath,
  script,
  place,
  text,
  autoFillMonitor,
  monitorFilledFrom,
  onMonitorCleared,
  onMonitorAutoFilled,
  onChange,
}: {
  projectId: string
  /** プロジェクトのディレクトリ (問題の設定の記録と比べる) */
  projectPath: string
  /** 学習のスクリプト (元にする default の config を選ぶのに使う) */
  script: string
  /** 学習する場所 (使えるデバイスが違う) */
  place: JobPlace
  text: string
  /** 問題の設定の監視する指標と向きを初めに入れるか */
  autoFillMonitor: boolean
  /** 欄の外で監視する指標を入れた問題の設定 (problem.yaml の場所) */
  monitorFilledFrom?: string | null
  /** ユーザーが監視する指標を空にしたとき */
  onMonitorCleared: () => void
  /** 問題の設定の監視する指標を自動で入れたとき */
  onMonitorAutoFilled?: (fill: AutoFilledMonitor) => void
  onChange: (text: string) => void
}) {
  const api = useApi()
  // 再開の欄に出す, 続きから学習できる実験
  const runs = useRuns(projectId)
  const registry = useQuery({
    queryKey: ['registry'],
    queryFn: api.getRegistry,
    staleTime: Infinity,
  })
  // default と合わせた今の config (フォームの初期値と, 書いていない項目の値)
  const resolved = useResolvedConfig(projectId, script, text, place)

  // 一時的に読めない config になっても, 最後に読めた値でフォームを出し続ける
  // 引数の値のエラー (範囲の外など) は読めた config も返るので, フォームで直せる
  const [lastGood, setLastGood] = useState<Config | null>(null)
  const loaded = resolved.data?.config
  const current =
    resolved.data?.ok || (loaded && Object.keys(loaded).length > 0) ? (loaded as Config) : null
  const valueError = current && resolved.data && !resolved.data.ok ? resolved.data.error : null
  if (current && current !== lastGood) setLastGood(current)
  const config = current ?? lastGood
  // 今の YAML が読めず, 前の値を出している状態 (フォームの値と YAML が合わない)
  const stale = !current && resolved.data !== undefined && !resolved.data.ok
  const [editError, setEditError] = useState<string | null>(null)

  // 続けて書き換える場合 (クラスの名前と引数) も, 直前の書き換えの結果に重ねる
  const latest = useRef(text)
  useEffect(() => {
    latest.current = text
  }, [text])
  // 監視する指標の欄の初めの書き込み (effect) から呼ぶので, 描画ごとに作り直さない
  const onChangeRef = useRef(onChange)
  useEffect(() => {
    onChangeRef.current = onChange
  }, [onChange])
  const onEdit = useCallback((change: (current: string) => string) => {
    try {
      latest.current = change(latest.current)
      onChangeRef.current(latest.current)
      setEditError(null)
    } catch (error) {
      setEditError(`YAML として読めないので、フォームから書き換えられません: ${String(error)}`)
    }
  }, [])

  return (
    <Card title="フォームで設定">
      {registry.isPending || (!config && resolved.isPending) ? (
        <Spinner />
      ) : registry.error ? (
        <ErrorBox error={registry.error} live={false} />
      ) : resolved.error && !config ? (
        <ErrorBox error={resolved.error} live={false} />
      ) : !config ? (
        <p className="text-sm text-ink-3">
          学習の設定にエラーがあるのでフォームを表示できません。YAML の欄を直すか、
          「確認する」で理由を見てください。
        </p>
      ) : (
        <div className="space-y-6">
          {valueError && <ErrorBox error={valueError} live={false} />}
          {stale && (
            <>
              <ErrorBox error={resolved.data?.error} live={false} />
              <p className="text-xs text-ink-3">
                最後に読めた学習の設定を表示しています。YAML
                の欄を直すまでフォームは書き換えられません。
              </p>
            </>
          )}
          {(resolved.data?.notes ?? []).map((note) => (
            <p key={note} className="flex items-start gap-1.5 text-xs text-ink-3">
              <Info className="mt-0.5 size-3.5 shrink-0" aria-hidden />
              {note}
            </p>
          ))}
          {resolved.data?.ok &&
            (resolved.data.warnings ?? []).map((warning) => (
              <p key={warning} className="flex items-start gap-1.5 text-xs text-warning-text">
                <TriangleAlert className="mt-0.5 size-3.5 shrink-0" aria-hidden />
                {warning}
              </p>
            ))}
          <div className="space-y-3">
            <IntegerField
              label="エポック数"
              path="trainer.epochs"
              config={config}
              disabled={stale}
              onEdit={onEdit}
              hint={writtenHint(config, 'trainer.epochs')}
            />
            {/* 検証の間隔を知らないバージョンの ML-Found の config では出さない */}
            {getIn(config, 'trainer.valid_every_n_epochs') !== undefined && (
              <IntegerField
                label="検証の間隔"
                path="trainer.valid_every_n_epochs"
                config={config}
                disabled={stale}
                onEdit={onEdit}
                hint={validHint(config)}
              />
            )}
            {/* 混合精度と勾配の蓄積を知らないバージョンの ML-Found の config では出さない */}
            {getIn(config, 'trainer.precision') !== undefined && (
              <PrecisionField
                config={config}
                disabled={stale}
                onEdit={onEdit}
                hint="bf16 では順伝播と loss を bfloat16 で計算します (重みとチェックポイントは元の型のまま)。使えるかは cpu では「確認する」で、cuda と mps では起動した学習の初めに分かります。mps では速さが少し上がるだけで、メモリを減らすのは勾配の蓄積の方です。"
              />
            )}
            {getIn(config, 'trainer.accumulate_grad_batches') !== undefined && (
              <IntegerField
                label="勾配の蓄積回数"
                path="trainer.accumulate_grad_batches"
                config={config}
                disabled={stale}
                onEdit={onEdit}
                hint="この数のバッチの勾配を貯めてから 1 回更新します (1 なら毎バッチ)。小さなバッチで大きなバッチと同じ更新にし、メモリを減らします。closure を使う Optimizer (LBFGS など) や、複数の Optimizer (optimizers) では使えません。"
              />
            )}
            {/* ML-Quest のテンプレートが書くバッチサイズの名前だけを見る. 無いスクリプトでは出さない */}
            {getIn(config, 'data.batch_size') !== undefined && (
              <IntegerField
                label="バッチサイズ"
                path="data.batch_size"
                config={config}
                disabled={stale}
                onEdit={onEdit}
                hint="メモリが足りないときは小さくします。小さくした分だけ勾配の蓄積回数を増やすと、1 回の更新に使うデータの数は変わりません。"
              />
            )}
            {getIn(config, 'experiment.device') !== undefined && (
              <DeviceField config={config} disabled={stale} onEdit={onEdit} />
            )}
            {getIn(config, 'trainer.resume_from') !== undefined && (
              <ResumeField
                runs={runs.data}
                loadError={runs.error}
                script={script}
                config={config}
                disabled={stale}
                onEdit={onEdit}
              />
            )}
          </div>
          <MonitorSection
            projectId={projectId}
            config={config}
            monitorInDefault={resolved.data?.monitor_in_default}
            modeWritten={
              resolved.data?.mode_in_default === true ||
              getYamlValue(text, 'trainer.mode') !== undefined
            }
            projectPath={projectPath}
            autoFill={autoFillMonitor}
            filledFrom={monitorFilledFrom}
            onCleared={onMonitorCleared}
            onAutoFilled={onMonitorAutoFilled}
            disabled={stale}
            onEdit={onEdit}
          />
          {/* 名前付きの複数の Optimizer (optimizers) は, 名前ごとに Optimizer と Scheduler */}
          {(namedOptimizers(config).length > 0
            ? namedOptimizers(config).map((name) => ({
                key: name,
                optimizer: `optimizers.${name}`,
                scheduler: `optimizers.${name}.scheduler`,
                suffix: ` (${name})`,
              }))
            : [{ key: '', optimizer: 'optimizer', scheduler: 'scheduler', suffix: '' }]
          ).map((entry) => (
            <div key={entry.key} className="space-y-6">
              <ClassSection
                title={`Optimizer${entry.suffix}`}
                section={entry.optimizer}
                kind="optimizer"
                specs={registry.data?.optimizers ?? []}
                config={config}
                allowNone={false}
                disabled={stale}
                onEdit={onEdit}
              />
              <ClassSection
                title={`Scheduler${entry.suffix}`}
                section={entry.scheduler}
                kind="scheduler"
                specs={registry.data?.schedulers ?? []}
                config={config}
                allowNone
                disabled={stale}
                onEdit={onEdit}
              />
            </div>
          ))}
          {editError && <ErrorBox error={editError} live={false} />}
          <p className="text-[11px] text-ink-3">
            フォームで変えた値は YAML の欄にも書き込まれます。* は必須の引数です。
          </p>
        </div>
      )}
    </Card>
  )
}
