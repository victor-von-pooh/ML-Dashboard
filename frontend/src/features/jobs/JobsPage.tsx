import { OctagonX, Play, Terminal } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { useParams } from 'react-router'

import { useBatches, useJob, useJobOutput, useJobs } from '../../api/hooks'
import { Card, EmptyState, ErrorBox, PageHeader, Spinner, StageCrumbs } from '../../components/ui'
import { batchLabels } from '../../lib/batches'
import { lastLines } from '../../lib/output'
import { BatchCard } from './BatchCard'
import { JobCard } from './JobCard'
import { LossGuide } from '../run/LossGuide'

/** この段階から起動した学習の一覧 */
export function JobsPage() {
  const jobs = useJobs()
  const running = jobs.data?.filter((job) => job.status === 'running') ?? []
  const finished = jobs.data?.filter((job) => job.status !== 'running') ?? []
  const batches = useBatches()
  const labels = batchLabels(batches.data ?? [])

  return (
    <>
      <PageHeader
        breadcrumb={<StageCrumbs />}
        title="ジョブ"
        subtitle="この段階から起動した学習の進み具合を確かめ、必要なら止める。"
      />
      {jobs.isPending && <Spinner />}
      {jobs.error && <ErrorBox error={jobs.error} live={false} />}
      {jobs.data?.length === 0 && (
        <EmptyState icon={Play} title="まだ学習を起動していません">
          プロジェクトの実験の一覧にある「学習を起動」から, config を選んで学習を始められます.
        </EmptyState>
      )}
      {batches.error && <ErrorBox error={batches.error} live={false} />}
      {(batches.data?.length ?? 0) > 0 && (
        <section className="mb-8">
          <h2 className="mb-3 text-sm font-semibold">候補のまとまり ({batches.data?.length})</h2>
          <div className="space-y-3">
            {batches.data?.map((batch) => (
              <BatchCard key={batch.id} batch={batch} jobs={jobs.data ?? []} />
            ))}
          </div>
        </section>
      )}
      {running.length > 0 && (
        <section className="mb-8">
          <h2 className="mb-3 text-sm font-semibold">実行中 ({running.length})</h2>
          <div className="space-y-3">
            {running.map((job) => (
              <JobCard key={job.id} job={job} batchLabel={labels.get(job.id)} />
            ))}
          </div>
        </section>
      )}
      {finished.length > 0 && (
        <section>
          <h2 className="mb-3 text-sm font-semibold">終了 ({finished.length})</h2>
          <div className="space-y-3">
            {finished.map((job) => (
              <JobCard key={job.id} job={job} batchLabel={labels.get(job.id)} />
            ))}
          </div>
        </section>
      )}
    </>
  )
}

// 失敗したときに「失敗の理由」に出す標準出力の末尾の行の数
const FAILURE_LINES = 10

/** 1 つのジョブの状態, 進捗, 失敗の理由. 標準出力は「詳しく」の中に置く */
export function JobDetailPage() {
  const { jobId = '' } = useParams()
  const job = useJob(jobId)
  const running = job.data?.status === 'running'
  const output = useJobOutput(jobId, running)
  const consoleRef = useRef<HTMLPreElement>(null)
  const following = useRef(true)
  const failed = job.data?.state === 'failed'
  // 標準出力を入れた「詳しく」を開いているか. 失敗したら理由を探せるように開く
  const [outputOpen, setOutputOpen] = useState(failed)
  // 見ている間に失敗に変わったら開く (描画の中で前の状態と比べて合わせる)
  const [wasFailed, setWasFailed] = useState(failed)
  if (failed !== wasFailed) {
    setWasFailed(failed)
    if (failed) setOutputOpen(true)
  }

  // 学習が終わったら, 最後の出力を読むためにもう一度読み直す
  const wasRunning = useRef(false)
  const refetchOutput = output.refetch
  useEffect(() => {
    if (wasRunning.current && !running) void refetchOutput()
    wasRunning.current = running
  }, [running, refetchOutput])

  // 末尾を見ている場合だけ, 新しい出力に合わせて末尾まで送る
  useEffect(() => {
    const element = consoleRef.current
    if (element && following.current) element.scrollTop = element.scrollHeight
  }, [output.data?.text, outputOpen])

  return (
    <>
      <PageHeader
        breadcrumb={<StageCrumbs links={[{ to: '/jobs', label: 'ジョブ' }]} />}
        title={
          job.data
            ? `${job.data.project_name ?? job.data.project_id} / ${job.data.script}`
            : job.error
              ? 'ジョブを開けません'
              : jobId
        }
        subtitle="学習の進み具合と結果を確かめる。"
      />
      {job.isPending && <Spinner />}
      {job.error && <ErrorBox error={job.error} live={false} />}
      {job.data && (
        <div className="space-y-4">
          <JobCard job={job.data} detail />
          {failed && (
            <Card
              title={
                <span className="flex items-center gap-2 text-critical-text">
                  <OctagonX className="size-4" aria-hidden />
                  失敗の理由
                </span>
              }
            >
              <div className="space-y-2 text-sm">
                {job.data.run?.error && <p className="text-critical-text">{job.data.run.error}</p>}
                <LossGuide error={job.data.run?.error} />
                <p className="text-xs text-ink-3">
                  標準出力の最後の {FAILURE_LINES} 行です. 全体は下の「詳しく」で読めます.
                </p>
                <pre
                  aria-label="標準出力の最後の行"
                  className="overflow-auto rounded-lg bg-surface-2/60 p-3 font-mono text-xs leading-relaxed whitespace-pre-wrap text-ink-2"
                >
                  {output.isPending
                    ? '読み込み中'
                    : lastLines(output.data?.text ?? '', FAILURE_LINES) || '(出力はありません)'}
                </pre>
              </div>
            </Card>
          )}
          <details
            open={outputOpen}
            onToggle={(event) => setOutputOpen(event.currentTarget.open)}
            className="rounded-xl border border-line bg-surface"
          >
            <summary className="cursor-pointer px-6 py-4 text-[15px] font-medium">
              <span className="inline-flex items-center gap-2">
                <Terminal className="size-4" aria-hidden />
                詳しく (標準出力の末尾)
              </span>
            </summary>
            <div className="border-t border-line">
              {output.error && <ErrorBox error={output.error} live={false} />}
              <pre
                ref={consoleRef}
                onScroll={(event) => {
                  const element = event.currentTarget
                  following.current =
                    element.scrollHeight - element.scrollTop - element.clientHeight < 40
                }}
                tabIndex={0}
                aria-label="学習の標準出力"
                className="max-h-[480px] overflow-auto bg-surface-2/40 p-4 font-mono text-xs leading-relaxed whitespace-pre-wrap text-ink-2"
              >
                {output.isPending ? '読み込み中' : output.data?.text || '(まだ出力はありません)'}
              </pre>
            </div>
          </details>
        </div>
      )}
    </>
  )
}
