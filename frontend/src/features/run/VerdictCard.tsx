import clsx from 'clsx'
import { CircleCheck, CircleHelp, CircleX, TriangleAlert, type LucideIcon } from 'lucide-react'
import { useEffect, useId, useRef, useState } from 'react'
import { Link } from 'react-router'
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
