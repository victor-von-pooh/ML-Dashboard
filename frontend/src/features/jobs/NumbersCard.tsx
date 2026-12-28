import clsx from 'clsx'
import { RotateCcw } from 'lucide-react'
import { Fragment, useId, useMemo, useState } from 'react'

import type { JobPlace, RunDetail } from '../../api/client'
import { Button, Card, ErrorBox, Spinner } from '../../components/ui'
import {
  hasModels,
  knownNumbers,
  limitLabel,
  numberEntries,
  readNumber,
  replaceSpot,
  sameNumber,
  scaleTable,
  spotLabel,
  tooLarge,
  type NumberEntry,
  type NumberSpot,
  type NumberValue,
  type Table,
} from '../../lib/composeNumbers'
import { formatDuration } from '../../lib/format'
import { STAGE_NAMES } from '../../lib/stage'
import { changedEntries, currentConfig, writeNumbers } from './numberEdits'
import { useResolvedConfig } from './useResolvedConfig'

/** default だけを読むときの, 実験用の学習の設定の中身 */
const NO_CHANGES = '{}\n'

/** 開いて始める, 数のある式の数の上限 (多いときはたたみ, 名前を付けた数を先に見せる) */
const OPEN_FORMULAS = 6

/** 欄に共通で渡すもの */
interface Editing {
  disabled: boolean
  /** エラーの文を出す要素 */
  messageId: string
  /** 問題での値. 問題に無い所は null */
  before: (entry: NumberEntry) => NumberEntry | null
  onChange: (entry: NumberEntry, value: NumberValue) => void
  onError: (key: string, message: string | null) => void
}

/** 1 つの数の欄. 読めない字の間は書き込まない */
function NumberInput({
  entry,
  spot,
  editing,
}: {
  entry: NumberEntry
  spot: NumberSpot
  editing: Editing
}) {
  const [raw, setRaw] = useState(spot.text)
  const [invalid, setInvalid] = useState(false)
  // 学習の設定の中身を直接書き換えたときなど, 外で値が変わったら合わせる
  const [seen, setSeen] = useState(spot.text)
  if (seen !== spot.text) {
    setSeen(spot.text)
    setRaw(spot.text)
    setInvalid(false)
  }
  const label = spotLabel(entry, spot)
  const key = JSON.stringify([entry.path, spot.at])
  const original = editing.before(entry)
  // 学習の設定の中身で式を書き直していれば, どの数が問題のどの数かは分からない
  const before =
    original?.spots.length === entry.spots.length
      ? original.spots.find((item) => JSON.stringify(item.at) === JSON.stringify(spot.at))
      : undefined
  const changed = before !== undefined && !sameNumber(before.text, spot.text)

  const fail = (message: string | null) => {
    setInvalid(message !== null)
    editing.onError(key, message)
  }
  const commit = () => {
    if (raw === spot.text) {
      fail(null)
      return
    }
    const number = readNumber(raw)
    if (number === null) fail(`「${label}」は、数で書いてください。`)
    else if (spot.positive && number.value < 0)
      fail(`「${label}」はべき乗の元の数なので、0 以上にしてください。`)
    else if (entry.whole && !Number.isInteger(number.value))
      fail(`「${label}」は番号か大きさに使うので、整数で書いてください。`)
    else {
      fail(null)
      setRaw(number.text)
      editing.onChange(entry, replaceSpot(entry.value, spot, number.text))
    }
  }
  return (
    <input
      value={raw}
      inputMode="decimal"
      onChange={(event) => setRaw(event.target.value)}
      onBlur={commit}
      onKeyDown={(event) => event.key === 'Enter' && commit()}
      disabled={editing.disabled}
      aria-label={changed ? `${label} (問題では ${before.text})` : label}
      title={changed ? `問題では ${before.text}` : undefined}
      aria-invalid={invalid}
      aria-describedby={invalid ? editing.messageId : undefined}
      style={{ width: `${Math.min(Math.max(raw.length, 4), 14) + 3}ch` }}
      className={clsx(
        'h-8 max-w-full rounded-md border bg-bg px-2 text-right font-mono text-xs tabular-nums outline-none focus:border-accent aria-[invalid=true]:border-critical',
        changed ? 'border-accent font-semibold text-ink' : 'border-line text-ink',
      )}
    />
  )
}

/** 表の全ての値に同じ数を掛ける (需要を 1 割増やすときに, 1 つずつ書き直さなくてよいように) */
function ScaleField({ entry, editing }: { entry: NumberEntry; editing: Editing }) {
  const [raw, setRaw] = useState('1.1')
  const factor = readNumber(raw)
  return (
    <div className="flex flex-wrap items-center gap-2 text-xs text-ink-2">
      <label className="flex items-center gap-2">
        全ての値に掛ける数
        <input
          value={raw}
          inputMode="decimal"
          onChange={(event) => setRaw(event.target.value)}
          disabled={editing.disabled}
          aria-label={`${entry.name} の全ての値に掛ける数`}
          className="h-8 w-16 rounded-md border border-line bg-bg px-2 text-right font-mono text-xs tabular-nums outline-none focus:border-accent"
        />
      </label>
      <Button
        disabled={editing.disabled || factor === null}
        onClick={() =>
          factor && editing.onChange(entry, scaleTable(entry.value as Table, factor.value))
        }
      >
        掛ける
      </Button>
    </div>
  )
}

/** 整数だけを持つ値か */
const integers = (entry: NumberEntry | null) =>
  entry !== null && entry.spots.every((spot) => Number.isInteger(Number(spot.text)))

/** 数の表の欄. 1 列の並びは番号を付けて横に並べ, 2 次元の表は行と列で並べる */
function TableField({ entry, editing }: { entry: NumberEntry; editing: Editing }) {
  const rows = entry.value as Table
  const flat = entry.spots.every((spot) => spot.at.length === 1)
  const input = (spot: NumberSpot) => <NumberInput entry={entry} spot={spot} editing={editing} />
  const columns = Math.max(0, ...entry.spots.map((spot) => (spot.at[1] ?? 0) + 1))
  const head = 'px-1 text-right text-[11px] font-normal text-ink-3 tabular-nums'
  return (
    <div className="space-y-2">
      {flat ? (
        <ul className="flex flex-wrap gap-2">
          {entry.spots.map((spot) => (
            <li key={spot.at[0]} className="flex flex-col items-end gap-0.5">
              <span aria-hidden className="px-1 text-[11px] text-ink-3 tabular-nums">
                {limitLabel(entry, spot) ?? spot.at[0]! + 1}
              </span>
              {input(spot)}
            </li>
          ))}
        </ul>
      ) : (
        <div className="relative overflow-x-auto">
          <table aria-label={entry.name}>
            <thead>
              <tr>
                <td />
                {Array.from({ length: columns }, (_, column) => (
                  <th key={column} scope="col" className={head}>
                    {column + 1} 列
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((_, row) => (
                <tr key={row}>
                  <th scope="row" className={clsx(head, 'whitespace-nowrap')}>
                    {row + 1} 行
                  </th>
                  {entry.spots
                    .filter((spot) => spot.at[0] === row)
                    .map((spot) => (
                      <td key={spot.at.join()} className="p-1">
                        {input(spot)}
                      </td>
                    ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {!entry.whole && entry.spots.length > 1 && limitLabel(entry, entry.spots[0]!) === null && (
        <ScaleField entry={entry} editing={editing} />
      )}
      {integers(editing.before(entry)) && !integers(entry) && (
        <p className="text-xs text-warning-text">
          整数だけの表に小数が入りました。番号や個数の表なら、整数に直してください。
        </p>
      )}
    </div>
  )
}

/** 式の欄. 式を見せたまま, 数の所だけを欄にする */
function FormulaField({ entry, editing }: { entry: NumberEntry; editing: Editing }) {
  const formula = entry.value as string
  // 数の前の字 (前の数の終わりから, その数の始めまで) と欄を交互に並べる
  const words = (index: number) =>
    formula.slice(entry.spots[index - 1]?.end ?? 0, entry.spots[index]?.start).trim()
  return (
    <div className="flex flex-wrap items-center gap-x-1.5 gap-y-1 font-mono text-xs [overflow-wrap:anywhere] text-ink-2">
      {entry.spots.map((spot, index) => (
        <Fragment key={index}>
          {words(index) && <span>{words(index)}</span>}
          <NumberInput entry={entry} spot={spot} editing={editing} />
        </Fragment>
      ))}
      <span>{words(entry.spots.length)}</span>
    </div>
  )
}

/** 値の種類に合わせた欄 */
function Field({ entry, editing }: { entry: NumberEntry; editing: Editing }) {
  if (typeof entry.value === 'string') return <FormulaField entry={entry} editing={editing} />
  if (Array.isArray(entry.value)) return <TableField entry={entry} editing={editing} />
  return <NumberInput entry={entry} spot={entry.spots[0]!} editing={editing} />
}

/** 名前と欄を並べる */
function Fields({ entries, editing }: { entries: NumberEntry[]; editing: Editing }) {
  return (
    <dl className="space-y-3">
      {entries.map((entry) => (
        <div
          key={entry.path.join('/')}
          className="grid grid-cols-1 items-start gap-x-4 gap-y-1 sm:grid-cols-[minmax(0,12rem)_minmax(0,1fr)]"
        >
          <dt className="pt-1.5 text-sm font-medium break-words text-ink">{entry.name}</dt>
          <dd className="min-w-0">
            <Field entry={entry} editing={editing} />
          </dd>
        </div>
      ))}
    </dl>
  )
}

/** 問題と違う数の一覧の文 (例: 単価 の 4 番目: 4 → 8). 推論の段階の答えの表と同じ言い方にする */
function changesText(changes: ReturnType<typeof changedEntries>): string {
  return changes
    .flatMap(({ entry, before }) => {
      if (before === null || before.spots.length !== entry.spots.length)
        return [`${entry.name} を書き直しました`]
      return entry.spots.flatMap((spot, index) => {
        const old = before.spots[index]!
        return sameNumber(old.text, spot.text)
          ? []
          : [`${spotLabel(entry, spot)}: ${old.text} → ${spot.text}`]
      })
    })
    .join('、')
}

/**
 * 式を組み立てた課題の, 式に書いた決まった数を変える欄.
 *
 * 変えた数は学習の設定の中身に書くので, 始め方 (環境, 学習する場所) は学習の起動の画面の
 * ものをそのまま使う. 式を組み立てた課題でないか, 変えられる数が無ければ何も出さない.
 *
 * 違いは, 元にした実験でなく, 問題に書いた数 (default) から数える. 数を変えた実験から開いたときに,
 * 問題と違う数のままだと分かり, 問題に書いた数に戻せば既知の値も戻せるようにするため
 */
export function NumbersCard({
  projectId,
  script,
  place,
  defaultConfig,
  text,
  run,
  onChange,
}: {
  projectId: string
  script: string
  place: JobPlace
  defaultConfig?: string
  /** 実験用の学習の設定の, 画面の今の中身 */
  text: string
  /** 元にした実験 (実験から開いたときだけ) */
  run?: RunDetail
  onChange: (text: string) => void
}) {
  const messageId = useId()
  const resolved = useResolvedConfig(projectId, script, NO_CHANGES, place, defaultConfig)
  const [errors, setErrors] = useState<Record<string, string>>({})
  // 問題に書いた数に戻したら, 読めない字の残った欄も作り直す
  const [version, setVersion] = useState(0)
  const config = resolved.data?.config
  const problem = config?.compose ? config : null
  const now = useMemo(() => (problem ? currentConfig(problem, text) : null), [problem, text])
  const title = run ? '数を変えて解き直す' : '式の中の数を変える'

  // 式を組み立てた実験から開いたときは, 欄を出すと分かっているので場所を取っておく
  if (problem === null) {
    const error = resolved.error ?? resolved.data?.error ?? null
    if (run === undefined || (resolved.data && !error)) return null
    return (
      <Card title={title} className="mb-4">
        {error ? (
          <ErrorBox error={error}>
            <p className="mt-1">学習の設定を読めないので、数の欄を出せません。</p>
          </ErrorBox>
        ) : (
          <Spinner />
        )}
      </Card>
    )
  }

  // 書きかけで読めない間は, 問題に書いた数を押せない形で出す
  const all = numberEntries(now ?? problem)
  if (all.length === 0) return null
  const entries = all.filter((entry) => !tooLarge(entry))
  const large = all.filter(tooLarge)
  const changes = now === null ? [] : changedEntries(problem, now)
  const originals = new Map(numberEntries(problem).map((item) => [item.path.join('/'), item]))
  const known = knownNumbers(problem)
  const write = (items: { path: string[]; value: NumberValue }[]) =>
    onChange(writeNumbers(text, problem, items))
  const editing: Editing = {
    disabled: now === null,
    messageId,
    before: (entry) => originals.get(entry.path.join('/')) ?? null,
    onChange: (entry, value) => write([{ path: entry.path, value }]),
    onError: (key, message) =>
      setErrors((current) => {
        const { [key]: _, ...rest } = current
        return message === null ? rest : { ...rest, [key]: message }
      }),
  }
  const constants = entries.filter((entry) => entry.part === 'constants')
  const formulas = entries.filter((entry) => entry.part === 'formulas')
  const ranges = entries.filter((entry) => entry.part === 'ranges')
  const message =
    now === null
      ? '学習の設定の中身を読めないので、数を変えられません。「調整する」の中の「学習の設定の中身」を直してください。'
      : Object.values(errors)[0]
  const duration = run?.duration_sec == null ? null : formatDuration(run.duration_sec)
  const heading = 'mb-2 text-sm font-semibold text-ink'

  return (
    <Card
      title={title}
      className={run ? 'mb-4' : undefined}
      actions={
        <Button
          icon={RotateCcw}
          disabled={changes.length === 0 && Object.keys(errors).length === 0}
          onClick={() => {
            setErrors({})
            setVersion((current) => current + 1)
            write(changes.flatMap(({ before }) => (before ? [before] : [])))
          }}
        >
          問題に書いた数に戻す
        </Button>
      }
    >
      <div key={version} className="space-y-5">
        <div className="space-y-1 text-sm text-ink-2">
          <p>
            数だけを変えて「学習を開始」を押すと、同じ式を新しい数で解きます。
            {run &&
              hasModels(problem) &&
              `この課題はモデルを学習するので、数を変えると学習を初めからやり直します${duration ? ` (前の実験の学習時間は ${duration})` : ''}。`}
            {duration && !hasModels(problem) && `前の実験は ${duration}で解けました。`}
            {run && '終わると、実験の画面から前の答えと並べて比べられます。'}
          </p>
          {known.length > 0 && (
            <p>
              既知の値 ({known.map((item) => `${item.name} ${item.value}`).join('、')})
              は問題に書いた数での値なので、数を変えると外します。
            </p>
          )}
        </div>
        {constants.length > 0 && (
          <section>
            <h3 className={heading}>名前を付けた数</h3>
            <Fields entries={constants} editing={editing} />
          </section>
        )}
        {formulas.length > 0 && (
          <details open={constants.length === 0 || formulas.length <= OPEN_FORMULAS}>
            <summary className={clsx(heading, 'cursor-pointer')}>
              式の中に書いた数 ({formulas.length} つの式)
            </summary>
            <Fields entries={formulas} editing={editing} />
          </details>
        )}
        {ranges.length > 0 && (
          <section>
            <h3 className={heading}>範囲</h3>
            <Fields entries={ranges} editing={editing} />
          </section>
        )}
        {/* 文の行数が変わると下の開始のボタンが動き, 押した操作が失われるので, 1 行の場所を取る */}
        <p
          id={messageId}
          role="status"
          title={message ?? changesText(changes)}
          className={clsx('h-5 truncate text-sm', message ? 'text-critical-text' : 'text-ink')}
        >
          {message ??
            (changes.length > 0
              ? `問題と違う数: ${changesText(changes)}`
              : '問題に書いた数のままです。')}
        </p>
        <p className="text-xs text-ink-3">
          {large.length > 0 &&
            `大きい表 (${large.map((entry) => entry.name).join('、')}) は欄が多くなるので出していません。`}
          式の形、表の大きさ
          {problem.data !== undefined && '、データから読む値'}
          は、ここでは変えられません。{STAGE_NAMES.problem}の段階で直してください。
        </p>
      </div>
    </Card>
  )
}
