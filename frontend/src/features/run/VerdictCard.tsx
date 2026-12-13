import clsx from 'clsx'
import { CircleCheck, CircleHelp, CircleX, TriangleAlert, type LucideIcon } from 'lucide-react'
import { useEffect, useId, useRef, useState } from 'react'
import { Link } from 'react-router'
import type { Verdict } from '../../api/client'
import { Button } from '../../components/common'
import { formatMetric } from '../../lib/format'

type Level = Verdict['level']
type ColumnVerdict = Verdict['columns'][number]

// 判定ごとの枠と見出しの色, アイコン (色だけで伝えないため, アイコンと見出しの文も付ける)
const TONES: Record<Level, { border: string; text: string; icon: LucideIcon }> = {
  good: { border: 'border-l-good', text: 'text-good-text', icon: CircleCheck },
  unclear: { border: 'border-l-warning', text: 'text-warning-text', icon: TriangleAlert },
  bad: { border: 'border-l-critical', text: 'text-critical-text', icon: CircleX },
  unknown: { border: 'border-l-line', text: 'text-ink-2', icon: CircleHelp },
}

// 差が小さいとみなす差の割合のしきい値 (ML-Quest の判定と同じ 20%)
const SMALL_SKILL = 0.2

// 列ごとの判定の印と語と色. 印は ML-Mobile の状態の印に, 語は ML-Provide の結論の画面に合わせる
const COLUMN_MARKS: Record<Level, { mark: string; label: string; text: string }> = {
  good: { mark: '✓', label: '上回る', text: 'text-good-text' },
  unclear: { mark: '▲', label: '差がはっきりしない', text: 'text-warning-text' },
  bad: { mark: '✕', label: '下回る', text: 'text-critical-text' },
  unknown: { mark: '?', label: '判定できない', text: 'text-ink-2' },
}

/** 列ごとの判定の値. accuracy は文献と同じく % で出す */
function columnValue(column: ColumnVerdict, value: number): string {
  if (column.metric === 'accuracy') return `${(value * 100).toFixed(1)}%`
  return formatMetric(value)
}

/** 列ごとの判定の印と語と色 (緑でも差の割合が小さい列は, 黄の「差が小さい」と差の割合) */
function columnMark(column: ColumnVerdict): { mark: string; label: string; text: string } {
  const small = column.level === 'good' && column.small
  const mark = small ? COLUMN_MARKS.unclear : COLUMN_MARKS[column.level]
  // 差が小さいかは今のやり方との差の割合でも決まるので, 表の相手の割合が
  // しきい値以上のときは割合を出さない (「差が小さい (35%)」と食い違うため)
  const label =
    small && column.skill != null && column.skill < SMALL_SKILL
      ? `差が小さい (${Math.round(column.skill * 100)}%)`
      : small
        ? '差が小さい'
        : mark.label
  return { ...mark, label }
}

/**
 * 予測する列ごとの判定 (列, 判定, 指標, モデルの値, 最も手強い相手とその値).
 * 幅が sm (640px) 以上では表にし, 判定を列の名前のすぐ後ろに置く. 狭い幅では列ごとに 1 枚のカードを
 * 縦に並べる (表を横にスクロールすると, 判定が画面の外に出て, スクロールできることも分からないため).
 * 緑でも差の割合が小さい列は, 黄の「差が小さい」と差の割合を出す (全体の判定の色は変えない)
 */
function ColumnTable({ columns }: { columns: ColumnVerdict[] }) {
  return (
    <>
      <ul
        // Safari と VoiceOver は list-style: none のリストを読み上げでリストと扱わないので, 役割を明示する
        role="list"
        aria-label="予測する列ごとの判定"
        className="mt-2 space-y-2 sm:hidden"
      >
        {columns.map((column, index) => {
          const mark = columnMark(column)
          return (
            <li
              key={`${column.column}-${index}`}
              className="rounded-lg border border-line px-3 py-2 text-sm"
            >
              <p className="flex flex-wrap items-baseline justify-between gap-x-3">
                <span className="break-all font-medium text-ink">{column.column}</span>
                <span className={clsx('whitespace-nowrap', mark.text)}>
                  <span aria-hidden>{mark.mark} </span>
                  {mark.label}
                </span>
              </p>
              {/* 名前が折り返しても値を右端に置き, 名前と値の境目を分かりやすくする */}
              <p className="mt-1 flex justify-between gap-3 text-ink-2">
                <span>{column.metric_name}</span>
                <span className="shrink-0 tabular-nums text-ink">
                  {columnValue(column, column.value)}
                </span>
              </p>
              <p className="flex justify-between gap-3 text-ink-2">
                <span>{column.trivial_name}</span>
                <span className="shrink-0 tabular-nums">
                  {columnValue(column, column.trivial_value)}
                </span>
              </p>
            </li>
          )
        })}
      </ul>
      {/* 広い幅で相手の名前が長いときは, 表を縮めず横にスクロールする (1 語ずつ折り返して読めなくなるため) */}
      <div className="mt-2 hidden relative overflow-x-auto sm:block">
        <table className="w-full min-w-[36rem] text-sm">
          <caption className="sr-only">予測する列ごとの判定</caption>
          <thead className="text-left text-xs text-ink-3">
            <tr className="border-b border-line">
              <th className="py-1.5 pr-3 font-medium">列</th>
              <th className="py-1.5 pr-3 font-medium">判定</th>
              <th className="py-1.5 pr-3 font-medium">指標</th>
              <th className="py-1.5 pr-3 text-right font-medium">値</th>
              <th className="py-1.5 pr-3 font-medium">比べる相手</th>
              <th className="py-1.5 text-right font-medium">相手の値</th>
            </tr>
          </thead>
          <tbody>
            {columns.map((column, index) => {
              const mark = columnMark(column)
              return (
                <tr
                  key={`${column.column}-${index}`}
                  className="border-b border-line last:border-b-0"
                >
                  <th scope="row" className="py-1.5 pr-3 text-left font-medium text-ink">
                    {column.column}
                  </th>
                  <td className={clsx('whitespace-nowrap py-1.5 pr-3', mark.text)}>
                    <span aria-hidden>{mark.mark} </span>
                    {mark.label}
                  </td>
                  <td className="py-1.5 pr-3 text-ink-2">{column.metric_name}</td>
                  <td className="py-1.5 pr-3 text-right tabular-nums text-ink">
                    {columnValue(column, column.value)}
                  </td>
                  <td className="py-1.5 pr-3 text-ink-2">{column.trivial_name}</td>
                  <td className="py-1.5 text-right tabular-nums text-ink-2">
                    {columnValue(column, column.trivial_value)}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </>
  )
}

/**
 * 実験の結果の良し悪しの判定 (単純な答えと比べた赤・黄・緑と, 判定できない場合の灰).
 * 赤では次に試すことへ移るボタンと, 承知の上で次の段階への案内を出すボタンを置く
 */
export function VerdictCard({
  verdict,
  proceeded,
  onProceed,
  onShowFixes,
}: {
  verdict: Verdict
  /** 赤で「承知の上で進む」を押したか (押したら次の段階への案内を出す) */
  proceeded: boolean
  onProceed: () => void
  /**
   * 赤の「直し方を見る」の行き先. 関数なら押したときに呼ぶ (実験の詳細ですぐ下の「次に試すこと」へ
   * 移る). 文字なら, 次に試すことのある実験の詳細へのリンクにする (ジョブの画面)
   */
  onShowFixes: (() => void) | string
}) {
  // 「承知の上で進む」を押して消えたボタンの代わりに, 押した後の文へフォーカスを移す
  const proceededRef = useRef<HTMLParagraphElement>(null)
  const [justProceeded, setJustProceeded] = useState(false)
  useEffect(() => {
    if (justProceeded) proceededRef.current?.focus()
  }, [justProceeded])
  const titleId = useId()
  const tone = TONES[verdict.level]
  const Icon = tone.icon
  return (
    <section
      aria-labelledby={titleId}
      className={clsx('mb-4 rounded-xl border border-l-4 border-line bg-surface p-4', tone.border)}
    >
      <h2 id={titleId} className={clsx('flex items-center gap-2 font-semibold', tone.text)}>
        <Icon className="size-5 shrink-0" aria-hidden />
        {verdict.title}
      </h2>
      {verdict.text && <p className="mt-1.5 text-sm text-ink">{verdict.text}</p>}
      {/* 予測する列が 1 つのときは表を出さず, 1 文だけにする (文に値が全て入っているため) */}
      {/* columns の無い応答でも画面を落とさないように, 無ければ空とみなす */}
      {(verdict.columns ?? []).length > 1 && <ColumnTable columns={verdict.columns} />}
      {verdict.chance && (
        <p className="mt-1 text-xs text-ink-2">
          {verdict.chance}
          {verdict.level === 'unclear' && '良いとも悪いとも言えません。'}
        </p>
      )}
      {verdict.reason && <p className="mt-1.5 text-sm text-ink-2">{verdict.reason}</p>}
      {verdict.level === 'unclear' && (
        <p className="mt-1 text-xs text-warning-text">
          次の段階へ進めますが、差がはっきりしないまま進めることになります。
        </p>
      )}
      {verdict.level === 'bad' && (
        <>
          <div className="mt-3 flex flex-wrap items-center gap-2">
            {typeof onShowFixes === 'string' ? (
              <Link
                to={onShowFixes}
                className="inline-flex h-8 items-center rounded-lg border border-line bg-surface-2 px-3 text-sm text-ink hover:bg-line/40"
              >
                直し方を見る
              </Link>
            ) : (
              <Button onClick={onShowFixes}>直し方を見る</Button>
            )}
            {!proceeded && (
              <Button
                variant="ghost"
                onClick={() => {
                  setJustProceeded(true)
                  onProceed()
                }}
              >
                承知の上で進む
              </Button>
            )}
          </div>
          {proceeded && (
            <p ref={proceededRef} tabIndex={-1} className="mt-2 text-xs text-ink-2">
              比べる相手を下回ったことを承知の上で、次の段階への案内を出しています。
            </p>
          )}
        </>
      )}
    </section>
  )
}
