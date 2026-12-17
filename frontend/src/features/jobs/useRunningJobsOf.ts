import { useJobs } from '../../api/hooks'

/** プロジェクトの動いている学習 (ジョブの一覧を読めなければ無いものとする) */
export function useRunningJobsOf(projectId: string) {
  const jobs = useJobs()
  return jobs.data?.filter((job) => job.project_id === projectId && job.status === 'running') ?? []
}

/**
 * ほかのプロジェクトの動いている学習 (同時に動かすと GPU とメモリを取り合う. ジョブの一覧を
 * 読めなければ無いものとする)
 */
export function useOtherRunningJobs(projectId: string) {
  const jobs = useJobs()
  return jobs.data?.filter((job) => job.project_id !== projectId && job.status === 'running') ?? []
}
