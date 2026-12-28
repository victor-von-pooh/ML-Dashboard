import { GitCompareArrows, SlidersHorizontal } from 'lucide-react'
import { Link } from 'react-router'

import type { RunDetail } from '../../api/client'
import { Card } from '../../components/ui'
import { hasModels, numberEntries } from '../../lib/composeNumbers'
import { useSolvedRuns } from './useSolvedRuns'

const LINK =
  'inline-flex h-8 items-center gap-1.5 rounded-lg border border-line bg-surface-2 px-3 font-medium text-ink hover:bg-line/40 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent'

/**
 * 式を組み立てて学習した実験から, 式に書いた数だけを変えて解き直す画面への入口.
 * 同じ式を解いた実験がほかにあれば, 答えを並べて比べる画面へも進める.
 * 変えられる数が無いか, 再実行できない実験では何も出さない
 */
export function SolveAgainCard({
  projectId,
  run,
  relaunchTo,
}: {
  projectId: string
  run: RunDetail
  /** 学習の起動の画面 (この実験の設定から始める. 再実行できなければ null) */
  relaunchTo: string | null
}) {
  const others = useSolvedRuns(projectId, run)
  if (relaunchTo === null || numberEntries(run.config).length === 0) return null
  // 比べる画面では 1 つ目の実験からの違いを出すので, 始めた順に並べる
  const compareTo = (runs: RunDetail[]) => {
    const ids = [...runs, run]
      .sort((a, b) => a.started_at.localeCompare(b.started_at))
      .map((item) => ['run', item.id])
    return `/projects/${projectId}/compare?${new URLSearchParams(ids).toString()}`
  }
  const previous = others.find((item) => item.started_at < run.started_at)
  const nearest = previous ?? others.at(-1)
  return (
    <Card title="数を変えて解き直す" className="mb-6">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-3 text-sm text-ink-2">
        <p className="min-w-0 flex-1 basis-80">
          単価や上限など、式に書いた数だけを変えて、同じ式をもう一度解けます。
          {hasModels(run.config) &&
            'モデルを学習し直すので、この実験と同じくらいの時間がかかります。'}
        </p>
        {nearest && (
          <Link to={compareTo([nearest])} className={LINK}>
            <GitCompareArrows className="size-4" aria-hidden />
            {previous ? '前の答えと比べる' : '次に解いた答えと比べる'}
          </Link>
        )}
        {others.length > 1 && (
          <Link to={compareTo(others)} className={LINK}>
            <GitCompareArrows className="size-4" aria-hidden />
            {others.length + 1} つの答えを並べる
          </Link>
        )}
        <Link to={relaunchTo} className={LINK}>
          <SlidersHorizontal className="size-4" aria-hidden />
          数を変える
        </Link>
      </div>
    </Card>
  )
}
