import { forwardRef, useId } from 'react'
import { Link } from 'react-router'

import { Button } from '../../components/common'
import type { TryItem } from '../../lib/nextTries'
import { STAGE_NAMES, useStage, type StageKey } from '../../lib/stage'

/** 他の段階で試す候補の行き先 */
const STAGES: Partial<Record<TryItem['kind'], StageKey>> = { model: 'model', data: 'data' }

/**
 * 実験の詳細の「次に試すこと」(判断のための候補を並べる. ML-Studio のバーは次の 1 手だけ).
 * 各候補に理由と行き先のボタンを付ける. 他の段階へは onStageChange で段階の先頭を開き,
 * 単独の起動では文だけを出す
 */
export const NextTries = forwardRef<
  HTMLHeadingElement,
  {
    items: TryItem[]
    /** 推論の段階へ進めるときの行き先 (進めなければ null) */
    inferTarget: StageKey | null
    /** 推論へ進めないときの理由と次にすること (読み込み中などで出さなければ null) */
    inferNote: string | null
    /** ログのタブを開く */
    onShowLog: () => void
    /** 学習の起動の画面 (この実験の設定から始める. 再実行できなければ null) */
    relaunchTo: string | null
    /** 再実行できない理由 */
    relaunchReason: string | null
  }
>(function NextTries(
  { items, inferTarget, inferNote, onShowLog, relaunchTo, relaunchReason },
  ref,
) {
  const { onStageChange } = useStage()
  const titleId = useId()
  if (items.length === 0) return null
  const action = (item: TryItem) => {
    if (item.kind === 'log') return <Button onClick={onShowLog}>ログを開く</Button>
    if (item.kind === 'infer')
      return inferTarget !== null && onStageChange ? (
        <Button onClick={() => onStageChange(inferTarget)}>{STAGE_NAMES.infer}へ進む</Button>
      ) : inferNote ? (
        <p className="text-xs text-ink-3">{inferNote}</p>
      ) : null
    if (item.kind === 'overfit' || item.kind === 'settings')
      return relaunchTo !== null ? (
        <Link
          to={relaunchTo}
          className="inline-flex h-8 items-center rounded-lg border border-line bg-surface-2 px-3 text-sm text-ink hover:bg-line/40"
        >
          {item.title}
        </Link>
      ) : (
        <p className="text-xs text-ink-3">
          再実行できません: {relaunchReason ?? '理由が分かりません。'}
        </p>
      )
    const stage = STAGES[item.kind]
    return stage && onStageChange ? (
      <Button onClick={() => onStageChange(stage)}>{STAGE_NAMES[stage]}の段階へ</Button>
    ) : null
  }
  return (
    <section
      aria-labelledby={titleId}
      className="mb-4 rounded-xl border border-line bg-surface p-4"
    >
      <h2 id={titleId} ref={ref} tabIndex={-1} className="font-semibold text-ink">
        次に試すこと
      </h2>
      <p className="mt-1 text-xs text-ink-2">
        結果に合わせた候補です。上ほど勧めます。どれを試すかは自分で決めます。
      </p>
      <ol className="mt-3 space-y-3">
        {items.map((item) => (
          <li key={item.kind} className="space-y-1.5">
            <h3 className="text-sm font-medium text-ink">{item.title}</h3>
            <p className="text-sm text-ink-2">{item.reason}</p>
            {action(item)}
          </li>
        ))}
      </ol>
    </section>
  )
})
