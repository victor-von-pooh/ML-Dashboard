import { SlidersHorizontal } from 'lucide-react'
import { Link } from 'react-router'

import type { RunDetail } from '../../api/client'
import { Card } from '../../components/ui'
import { hasModels, numberEntries } from '../../lib/composeNumbers'

/**
 * 式を組み立てて学習した実験から, 式に書いた数だけを変えて解き直す画面への入口.
 * 変えられる数が無いか, 再実行できない実験では何も出さない
 */
export function SolveAgainCard({
  run,
  relaunchTo,
}: {
  run: RunDetail
  /** 学習の起動の画面 (この実験の設定から始める. 再実行できなければ null) */
  relaunchTo: string | null
}) {
  if (relaunchTo === null || numberEntries(run.config).length === 0) return null
  return (
    <Card title="数を変えて解き直す" className="mb-6">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-3 text-sm text-ink-2">
        <p className="min-w-0 flex-1 basis-80">
          単価や上限など、式に書いた数だけを変えて、同じ式をもう一度解けます。
          {hasModels(run.config) &&
            'モデルを学習し直すので、この実験と同じくらいの時間がかかります。'}
        </p>
        <Link
          to={relaunchTo}
          className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-line bg-surface-2 px-3 font-medium text-ink hover:bg-line/40 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
        >
          <SlidersHorizontal className="size-4" aria-hidden />
          数を変える
        </Link>
      </div>
    </Card>
  )
}
