import clsx from 'clsx'
import {
  CircleCheck,
  CircleHelp,
  CircleX,
  Info,
  TriangleAlert,
  type LucideIcon,
} from 'lucide-react'
import { useEffect, useId, useRef, useState } from 'react'
import { Link } from 'react-router'
import type { Verdict } from '../../api/client'
import { Button } from '../../components/common'
import { formatMetric } from '../../lib/format'
import { STAGE_NAMES, useStage } from '../../lib/stage'
import { evaluationColumnName } from '../../lib/names'
import type { Unfinished } from '../../lib/nextTries'
import { chainCopy, headingLevel, isUndecided, type ChainCopy } from '../../lib/verdicts'

type Level = Verdict['level']
type ColumnVerdict = Verdict['columns'][number]

// 判定ごとの枠と見出しの色, アイコン (色だけで伝えないため, アイコンと見出しの文も付ける)
const TONES: Record<Level, { border: string; text: string; icon: LucideIcon }> = {
  good: { border: 'border-l-good', text: 'text-good-text', icon: CircleCheck },
  unclear: { border: 'border-l-warning', text: 'text-warning-text', icon: TriangleAlert },
  bad: { border: 'border-l-critical', text: 'text-critical-text', icon: CircleX },
  unknown: { border: 'border-l-line', text: 'text-ink-2', icon: CircleHelp },
}

// 列ごとの判定の印と色. 印は ML-Mobile の状態の印に合わせる. 語はバックエンドが返す
// column.label (ML-Quest の column_label. ML-Provide の結論の画面と同じ語) を出す
const COLUMN_MARKS: Record<Level, { mark: string; text: string }> = {
  good: { mark: '✓', text: 'text-good-text' },
  unclear: { mark: '▲', text: 'text-warning-text' },
  bad: { mark: '✕', text: 'text-critical-text' },
  unknown: { mark: '?', text: 'text-ink-2' },
}

// 黄の注意の文の途中 (「進めることになります。」に続く). 比べ終えていなければ, 何が残っているかで変える
const LEFT: Record<Unfinished | 'close' | 'composed', string> = {
  evaluations: '評価がそろわないまま',
  payoff: '答えた損得で数えないまま',
  no_prediction: '予測を使わずに決める場合と比べないまま',
  current: '今のやり方と比べないまま',
  close: '差がはっきりしないまま',
  composed: '注意する所を残したまま',
}

/** 列ごとの判定の値. accuracy は文献と同じく % で出す */
function columnValue(column: ColumnVerdict, value: number): string {
  if (column.metric === 'accuracy') return `${(value * 100).toFixed(1)}%`
  return formatMetric(value)
}

/** 列ごとの判定の印と語と色 (緑でも差の割合が小さい列は, 黄の印と色で「差が小さい」の語を出す) */
function columnMark(column: ColumnVerdict): { mark: string; label: string; text: string } {
  const small = column.level === 'good' && column.small
  const mark = small ? COLUMN_MARKS.unclear : COLUMN_MARKS[column.level]
  return { ...mark, label: column.label }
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
              {/* 相手の名前と値の見出しは, 比べる相手との比較の評価 (trivial) の列の名前 */}
              <th className="py-1.5 pr-3 font-medium">
                {evaluationColumnName('trivial', 'trivial_name') ?? 'trivial_name'}
              </th>
              <th className="py-1.5 text-right font-medium">
                {evaluationColumnName('trivial', 'trivial_value') ?? 'trivial_value'}
              </th>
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
 * 損の差で判定したときに添える「学習の当たり方」. 指標での判定 (metric_verdict) と, 見逃しと空振りの数
 * (outcomes) を並べる. 全体の判定 (損の差) と色が違いうるので, 指標の判定は見出しの代わりに印と色と文字で
 * 小さく出す. 文と列ごとの表は ML-Quest の判定を, 数の文はバックエンドの文をそのまま出す
 */
function LearningFit({ metric, outcomes }: { metric?: Verdict | null; outcomes?: string | null }) {
  const mark = metric ? COLUMN_MARKS[metric.level] : null
  const columns = metric?.columns ?? []
  return (
    <div className="mt-3 border-t border-line pt-3">
      <h3 className="text-sm font-semibold text-ink">学習の当たり方</h3>
      {metric && mark && (
        <>
          <p className={clsx('mt-1 text-sm', mark.text)}>
            <span aria-hidden>{mark.mark} </span>
            {metric.title}
          </p>
          {metric.text && <p className="mt-1 text-sm text-ink">{metric.text}</p>}
          {columns.length > 1 && <ColumnTable columns={columns} />}
          {metric.chance && <p className="mt-1 text-xs text-ink-2">{metric.chance}</p>}
          {metric.reason && <p className="mt-1 text-sm text-ink-2">{metric.reason}</p>}
        </>
      )}
      {outcomes && <p className="mt-1 text-sm text-ink">{outcomes}</p>}
    </div>
  )
}

/**
 * 段に分けた問題の最後の段で, 推論の段階 (ML-Provide) が数えた段をつないだ判定を見出しにしたときの, 見出しの下の
 * 中身. 理由の見出しと理由の文は, 推論の段階が結果に残したコピーをそのまま出す (結論の画面と同じ判定と文).
 * 元の実験の評価がコピーの後に変わっていれば, その文 (stale_note) を添え, ML-Studio の下では推論の段階で結果を
 * 見るボタンも出す (単独の起動では文だけ. 次の段階への案内のボタンと紛れないように名前を分ける)
 */
function ChainBody({ chain }: { chain: ChainCopy }) {
  const { onStageChange } = useStage()
  return (
    <>
      {/* 評価が変わった後のコピーは今の結論と違いうるので, 同じ判定だとは言い切らない */}
      <p className="mt-1 text-sm text-ink-2">
        {chain.stale_note
          ? '前の段の予測を入れて段をつないだ判定です。推論の段階が前に数えた判定です。'
          : '前の段の予測を入れて段をつないだ判定です。推論の段階の結論と同じ判定です。'}
      </p>
      {chain.heading && <p className="mt-1.5 text-xs text-ink-2">{chain.heading}</p>}
      {chain.reason && <p className="mt-0.5 text-sm text-ink">{chain.reason}</p>}
      {chain.stale_note && (
        <>
          <p className="mt-2 text-xs text-warning-text">{chain.stale_note}</p>
          {onStageChange && (
            <div className="mt-2">
              <Button onClick={() => onStageChange('infer')}>
                {STAGE_NAMES.infer}の段階で結果を見る
              </Button>
            </div>
          )}
        </>
      )}
    </>
  )
}

/**
 * この段の判定 (ML-Quest の判定) の, 見出しの下の中身. 段に分けた問題の後ろの段は, この段だけで数えた判定で
 * あることの文 (part_note) を先に添える
 */
function PartBody({ verdict }: { verdict: Verdict }) {
  const decision = verdict.measure === 'decision'
  return (
    <>
      {verdict.part_note && <p className="mt-1 text-sm text-ink-2">{verdict.part_note}</p>}
      {verdict.text && <p className="mt-1.5 text-sm text-ink">{verdict.text}</p>}
      {/* 予測する列が 1 つのときは表を出さず, 1 文だけにする (文に値が全て入っているため) */}
      {/* columns の無い応答でも画面を落とさないように, 無ければ空とみなす */}
      {/* 損の差で判定したときの列ごとの表は指標の判定なので, 下の「学習の当たり方」に出す */}
      {!decision && (verdict.columns ?? []).length > 1 && <ColumnTable columns={verdict.columns} />}
      {verdict.chance && (
        <p className="mt-1 text-xs text-ink-2">
          {verdict.chance}
          {verdict.level === 'unclear' && '良いとも悪いとも言えません。'}
        </p>
      )}
      {verdict.reason && <p className="mt-1.5 text-sm text-ink-2">{verdict.reason}</p>}
    </>
  )
}

/**
 * 段をつないだ判定を見出しにしたときに, カードの下に並べるこの段だけの判定. 見出しと色が違いうるので,
 * 判定の見出しは見出しの代わりに印と色と文字で小さく出す
 */
function PartSection({ verdict }: { verdict: Verdict }) {
  const headingId = useId()
  const mark = COLUMN_MARKS[verdict.level]
  return (
    <section aria-labelledby={headingId} className="mt-3 border-t border-line pt-3">
      <h3 id={headingId} className="text-sm font-semibold text-ink">
        この段だけで数えた判定
      </h3>
      <p className={clsx('mt-1 text-sm font-medium', mark.text)}>
        <span aria-hidden>{mark.mark} </span>
        {verdict.title}
      </p>
      <PartBody verdict={verdict} />
    </section>
  )
}

/** 段をつないだ判定がまだ無い最後の段で, 推論の段階で出ることを伝える欄 */
function ChainNote({ note }: { note: string }) {
  const headingId = useId()
  return (
    <section aria-labelledby={headingId} className="mt-3 border-t border-line pt-3">
      <h3 id={headingId} className="text-sm font-semibold text-ink">
        段をつないだ判定
      </h3>
      <p className="mt-1 text-sm text-ink-2">{note}</p>
    </section>
  )
}

/**
 * 実験の結果の良し悪しの判定 (単純な答えと比べた赤・黄・緑と, 判定できない場合の灰).
 * 損の差で判定した実験 (measure が decision) は, 損の差の判定を全体の判定として出し, 指標の判定
 * (metric_verdict) と見逃しと空振りの数 (outcomes) を下に「学習の当たり方」として添える. 段に分けた問題の後ろの段は, この段だけで
 * 数えた判定であることの文 (part_note) を添える. 最後の段で, 推論の段階が数えた段をつないだ判定 (chain) の
 * コピーがあれば, それを見出しにし, この段だけの判定を下に並べる (結論の画面と同じ判定を見出しにするため).
 * 赤では次に試すことへ移るボタンと, 承知の上で次の段階への案内を出すボタンを置く. 赤と黄は見出しの判定の色で決める
 */
export function VerdictCard({
  verdict,
  unfinished = null,
  composed = false,
  proceeded,
  onProceed,
  onShowFixes,
}: {
  verdict: Verdict
  /** 比べ終えていないもの (黄の注意の文を変える. 無ければ null) */
  unfinished?: Unfinished | null
  /** 式を組み立てて学習した実験か (黄の注意の文を変える) */
  composed?: boolean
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
  const chain = chainCopy(verdict)
  const level = headingLevel(verdict)
  const tone = TONES[level]
  // 比べた結果だけを伝える判定には, 分からないと読まれる ? の印を付けない
  const Icon = !chain && isUndecided(verdict) ? Info : tone.icon
  const decision = verdict.measure === 'decision'
  return (
    <section
      aria-labelledby={titleId}
      className={clsx('mb-4 rounded-xl border border-l-4 border-line bg-surface p-4', tone.border)}
    >
      <h2 id={titleId} className={clsx('flex items-center gap-2 font-semibold', tone.text)}>
        <Icon className="size-5 shrink-0" aria-hidden />
        {chain ? chain.label : verdict.title}
      </h2>
      {chain ? <ChainBody chain={chain} /> : <PartBody verdict={verdict} />}
      {level === 'unclear' && (
        <p className="mt-1 text-xs text-warning-text">
          次の段階へ進めますが、{LEFT[unfinished ?? (composed ? 'composed' : 'close')]}
          進めることになります。
        </p>
      )}
      {chain && <PartSection verdict={verdict} />}
      {decision && (verdict.metric_verdict || verdict.outcomes) && (
        <LearningFit metric={verdict.metric_verdict} outcomes={verdict.outcomes} />
      )}
      {!chain && verdict.chain?.note && <ChainNote note={verdict.chain.note} />}
      {level === 'bad' && (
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
