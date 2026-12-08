import clsx from 'clsx'
import { CircleCheck, Circle, Loader2 } from 'lucide-react'

import { WAIT_STEPS, type WaitStep } from '../../lib/waitSteps'

/**
 * 学習を待つ間の流れの並び (環境を作る, データを読む, 学習する, 結果を書き出す).
 * 済んだものは ✓, 今のものは回るアイコンと太字で示す (色だけで伝えないため)
 */
export function WaitSteps({ current }: { current: WaitStep }) {
  const at = WAIT_STEPS.findIndex((step) => step.key === current)
  return (
    <ol
      role="list"
      aria-label="学習が終わるまでの流れ"
      className="flex flex-wrap items-center gap-x-1 gap-y-1 text-xs"
    >
      {WAIT_STEPS.map((step, index) => {
        const done = index < at
        const now = index === at
        const Icon = done ? CircleCheck : now ? Loader2 : Circle
        return (
          <li
            key={step.key}
            aria-current={now ? 'step' : undefined}
            className={clsx(
              'flex items-center gap-1',
              done && 'text-good-text',
              now && 'font-semibold text-ink',
              !done && !now && 'text-ink-3',
            )}
          >
            {index > 0 && (
              <span aria-hidden className="mr-1 text-ink-3">
                →
              </span>
            )}
            <Icon
              className={clsx('size-3.5', now && 'animate-spin motion-reduce:animate-none')}
              aria-hidden
            />
            {step.label}
            {done && <span className="sr-only"> (済み)</span>}
            {now && <span className="sr-only"> (今ここ)</span>}
          </li>
        )
      })}
    </ol>
  )
}
