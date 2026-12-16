import { useJobs } from '../../api/hooks'

/** プロジェクトの動いている学習 (ジョブの一覧を読めなければ無いものとする) */
export function useRunningJobsOf(projectId: string) {
  const jobs = useJobs()
  return jobs.data?.filter((job) => job.project_id === projectId && job.status === 'running') ?? []
}
