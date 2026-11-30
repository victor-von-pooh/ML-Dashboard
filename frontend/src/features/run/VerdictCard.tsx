import clsx from 'clsx'
import { CircleCheck, CircleHelp, CircleX, TriangleAlert, type LucideIcon } from 'lucide-react'
import { useEffect, useId, useRef, useState } from 'react'
import type { Verdict } from '../../api/client'
import { Button } from '../../components/common'

type Level = Verdict['level']

// 判定ごとの枠と見出しの色, アイコン (色だけで伝えないため, アイコンと見出しの文も付ける)
const TONES: Record<Level, { border: string; text: string; icon: LucideIcon }> = {
  good: { border: 'border-l-good', text: 'text-good-text', icon: CircleCheck },
  unclear: { border: 'border-l-warning', text: 'text-warning-text', icon: TriangleAlert },
  bad: { border: 'border-l-critical', text: 'text-critical-text', icon: CircleX },
  unknown: { border: 'border-l-line', text: 'text-ink-2', icon: CircleHelp },
}

/**
 * 実験の結果の良し悪しの判定 (単純な答えと比べた赤・黄・緑と, 判定できない場合の灰).
 * 赤では直し方の案内を開くボタンと, 承知の上で次の段階への案内を出すボタンを置く
 */
export function VerdictCard({
  verdict,
  proceeded,
  onProceed,
}: {
  verdict: Verdict
  /** 赤で「承知の上で進む」を押したか (押したら次の段階への案内を出す) */
  proceeded: boolean
  onProceed: () => void
}) {
  const [fixOpen, setFixOpen] = useState(false)
  // 「承知の上で進む」を押して消えたボタンの代わりに, 押した後の文へフォーカスを移す
  const proceededRef = useRef<HTMLParagraphElement>(null)
  const [justProceeded, setJustProceeded] = useState(false)
  useEffect(() => {
    if (justProceeded) proceededRef.current?.focus()
  }, [justProceeded])
  const fixId = useId()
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
      {verdict.chance && (
        <p className="mt-1 text-xs text-ink-2">
          {verdict.chance}
          {verdict.level === 'unclear' && '. 良いとも悪いとも言えません'}
        </p>
      )}
      {verdict.reason && <p className="mt-1.5 text-sm text-ink-2">{verdict.reason}</p>}
      {verdict.level === 'unclear' && (
        <p className="mt-1 text-xs text-warning-text">
          次の段階へ進めますが, 差がはっきりしないまま進めることになります.
        </p>
      )}
      {verdict.level === 'bad' && (
        <>
          <div className="mt-3 flex flex-wrap items-center gap-2">
            <Button
              variant="primary"
              aria-expanded={fixOpen}
              aria-controls={fixId}
              onClick={() => setFixOpen((open) => !open)}
            >
              直し方を見る
            </Button>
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
          <FixHints id={fixId} rows={verdict.rows ?? null} hidden={!fixOpen} />
          {proceeded && (
            <p ref={proceededRef} tabIndex={-1} className="mt-2 text-xs text-ink-2">
              比べる相手を下回ったことを承知の上で, 次の段階への案内を出しています.
            </p>
          )}
        </>
      )}
    </section>
  )
}

/** 赤のときの直し方の案内 (よくある原因の順) */
function FixHints({ id, rows, hidden }: { id: string; rows: number | null; hidden: boolean }) {
  return (
    <ol id={id} hidden={hidden} className="mt-3 list-decimal space-y-1.5 pl-5 text-sm text-ink">
      <li>
        {rows != null ? `評価の行は ${rows.toLocaleString()} 行です. ` : ''}
        学習に使う行が少ないと, いつも同じ答えを返す方が当たることがあります.
        データを足すと確かになります.
      </li>
      <li>
        学習曲線で, 検証用の値が学ぶほど悪くなっていないかを確認します.
        悪くなっていれば覚えすぎなので, エポックを減らすか Early Stopping を使います.
      </li>
      <li>
        答えの手がかりになる列が足りないことがあります. データの分析の段階で入力の列を見直します.
      </li>
      <li>上の「この設定でもう一度起動」で, 学習率やモデルの大きさを変えて学び直します.</li>
    </ol>
  )
}
