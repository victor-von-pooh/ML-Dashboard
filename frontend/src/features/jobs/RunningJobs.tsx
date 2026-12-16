import { JobCard } from './JobCard'
import { useRunningJobsOf } from './useRunningJobsOf'

/**
 * プロジェクトの動いている学習の進み具合. 起動の画面とプロジェクトの画面の頭に出す
 *
 * 学習の途中で画面を開き直したユーザーが, 進み具合をここで見られるようにする (ジョブの画面を
 * 探さずに済み, 終わっていないと気付かずに同じ学習をもう一度始めないため). 動いている学習が
 * 無ければ何も出さない
 */
export function RunningJobs({ projectId, className }: { projectId: string; className?: string }) {
  const running = useRunningJobsOf(projectId)
  if (running.length === 0) return null
  return (
    <section aria-labelledby={`running-jobs-${projectId}`} className={className}>
      <h2 id={`running-jobs-${projectId}`} className="mb-1 text-[15px] font-bold">
        学習が動いています ({running.length})
      </h2>
      <p className="mb-3 text-sm text-ink-2">
        終わると、結果をこのプロジェクトの実験の一覧で確認できます。
      </p>
      <div className="space-y-3">
        {running.map((job) => (
          <JobCard key={job.id} job={job} />
        ))}
      </div>
    </section>
  )
}
