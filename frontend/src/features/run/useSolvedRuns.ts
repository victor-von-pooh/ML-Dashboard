import type { RunDetail } from '../../api/client'
import { useRunDetails, useRuns } from '../../api/hooks'
import { formulaShape } from '../../lib/composedCompare'
import { MAX_COMPARE } from '../../lib/metrics'

/**
 * 同じ式を解いて終わったほかの実験 (新しい順. 数は違ってもよい).
 *
 * 式は実験の詳細を読まないと分からないので, 並べて比べられる数だけ, 新しい順に読む
 */
export function useSolvedRuns(projectId: string, run: RunDetail): RunDetail[] {
  const shape = formulaShape(run.config)
  const runs = useRuns(projectId)
  const candidates = (shape === null ? [] : (runs.data ?? []))
    .filter((item) => item.id !== run.id && item.name === run.name && item.status === 'completed')
    .sort((a, b) => b.started_at.localeCompare(a.started_at))
    .slice(0, MAX_COMPARE - 1)
  const details = useRunDetails(
    projectId,
    candidates.map((item) => item.id),
  )
  return details.flatMap(({ data }) => (data && formulaShape(data.config) === shape ? [data] : []))
}
