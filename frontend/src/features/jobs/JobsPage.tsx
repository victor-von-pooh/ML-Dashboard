import clsx from 'clsx'
import { FlaskConical, Play, Terminal } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { Link, useParams } from 'react-router'

import { encodeRunId, type JobInfo } from '../../api/client'
import { useBatches, useJob, useJobOutput, useJobs } from '../../api/hooks'
import { EmptyState, ErrorBox, Fold, PageHeader, Spinner, StageCrumbs } from '../../components/ui'
import { batchLabels } from '../../lib/batches'
import { useMainVariant } from '../../lib/stage'
import { BatchCard } from './BatchCard'
import { FailureCard } from './FailureCard'
import { JobCard } from './JobCard'

/** この段階から起動した学習の一覧 */
export function JobsPage() {
  const jobs = useJobs()
  const running = jobs.data?.filter((job) => job.status === 'running') ?? []
  const finished = jobs.data?.filter((job) => job.status !== 'running') ?? []
  const batches = useBatches()
  const labels = batchLabels(batches.data ?? [])
  // 最後に終わった学習が失敗していれば, 実行中の学習があっても ① で知らせる (終わったジョブは
  // ③ にたたむので, 失敗に気付けるように)
  const endedAt = (job: (typeof finished)[number]) => job.finished_at ?? job.created_at
  const last = finished.reduce<(typeof finished)[number] | undefined>(
    (newest, job) => (!newest || endedAt(job) > endedAt(newest) ? job : newest),
    undefined,
  )
  const lastFailed = last?.state === 'failed' ? last : undefined
  // 最後に終わった学習が完了していれば, その結果へ移るボタンを出す (学習が短いと, 起動して
  // 待つ間に終わり, 結果をどこで見るかが分からないため)
  const lastCompleted = last?.state === 'completed' && last.run_id ? last : undefined

  return (
    <>
      <PageHeader
        breadcrumb={<StageCrumbs />}
        title="ジョブ"
        subtitle="この段階から起動した学習の進み具合を確認し、必要なら止める。"
      />
      {jobs.isPending && <Spinner />}
      {jobs.error && <ErrorBox error={jobs.error} live={false} />}
      {jobs.data?.length === 0 && (
        <EmptyState icon={Play} title="まだ学習を起動していません">
          プロジェクトの実験の一覧にある「学習を起動」から、学習の設定を選んで学習を始められます。
        </EmptyState>
      )}
      {batches.error && <ErrorBox error={batches.error} live={false} />}
      {/* ① 決める欄. 候補のまとまりと実行中の学習は, 進み具合を見て止めるかを決めるので上に並べる */}
      {lastFailed && (
        <p className="mb-6 text-[15px]">
          <span className="text-critical-text">最後に終わった学習は失敗しました。</span>{' '}
          <Link to={`/jobs/${lastFailed.id}`} className="text-accent-text hover:underline">
            失敗の理由を見る
          </Link>
        </p>
      )}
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
      {jobs.data && jobs.data.length > 0 && running.length === 0 && (
        <>
          <p className="mb-4 text-[15px] text-ink-2">
            実行中の学習はありません。終わった学習の結果は、プロジェクトの実験の一覧で読めます。
          </p>
          {lastCompleted && <LastResult job={lastCompleted} />}
        </>
      )}
      {/* ③ 詳しく見る欄. 終わったジョブは結果を実験の一覧で読むので, 履歴としてたたんで置く */}
      {finished.length > 0 && (
        <Fold title="詳しく見る" summary={`終わったジョブ ${finished.length} 件`}>
          <h3 className="mb-3 text-sm font-semibold">終了 ({finished.length})</h3>
          <div className="space-y-3">
            {finished.map((job) => (
              <JobCard key={job.id} job={job} batchLabel={labels.get(job.id)} />
            ))}
          </div>
        </Fold>
      )}
    </>
  )
}

/**
 * 最後に終わった学習の結果へのボタン. 実行中の学習が無いときに, ジョブの画面の上に出す
 *
 * 単独で起動したときは緑の主なボタンにする. ML-Studio の下で問題を選んでいる間は, 次にすることの
 * バーが緑のボタンを持つので, ほかの操作の見た目にする (緑のボタンは 1 画面に 1 つ)
 */
function LastResult({ job }: { job: JobInfo }) {
  const variant = useMainVariant()
  return (
    <section
      aria-labelledby={`last-result-${job.id}`}
      className="mb-8 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-line bg-surface p-4"
    >
      <div className="min-w-0">
        <h2 id={`last-result-${job.id}`} className="text-[15px] font-bold">
          最後の学習が終わりました
        </h2>
        <p className="mt-1 text-sm text-ink">
          {job.missing_evaluations
            ? '推論パッケージは出来ていますが、学習の後の評価にできていないものがあります。何ができていないかは、結果の画面で確認できます。'
            : '学習の評価と、テスト用のデータで測った指標を確認できます。'}
        </p>
        <p className="mt-0.5 text-xs text-ink-3">
          {job.project_name ?? job.project_id} / {job.script}
        </p>
      </div>
      <Link
        to={`/projects/${job.project_id}/runs/${encodeRunId(job.run_id ?? '')}`}
        className={clsx(
          'inline-flex h-8 items-center gap-1.5 rounded-lg border px-3 text-[15px]',
          variant === 'primary'
            ? 'border-primary-border bg-primary-bg font-bold text-primary-text hover:brightness-90'
            : 'border-line bg-surface-2 font-medium text-ink hover:bg-line/40',
        )}
      >
        <FlaskConical className="size-4" aria-hidden />
        結果を見る
      </Link>
    </section>
  )
}

/** 読んだ出力が, ジョブが終わる前のものか (終わった時刻が分からなければ, 前のものとみなさない) */
function finishedAfter(finishedAt: string | null | undefined, readAt: number): boolean {
  const finished = finishedAt ? Date.parse(finishedAt) : Number.NaN
  return Number.isFinite(finished) && readAt < finished
}

/** 1 つのジョブの状態, 進捗, 失敗の理由と直し方. 標準出力は「詳しく見る」の中に置く */
export function JobDetailPage() {
  const { jobId = '' } = useParams()
  const job = useJob(jobId)
  const running = job.data?.status === 'running'
  const output = useJobOutput(jobId, running)
  const consoleRef = useRef<HTMLPreElement>(null)
  const following = useRef(true)
  const failed = job.data?.state === 'failed'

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
  }, [output.data?.text])
  // 「詳しく見る」を開いて標準出力の欄が見えたときも, 末尾まで送る. Fold はたたんでも中身を
  // 隠すだけで, 隠れている間は送れないので, 見えるようになったことを見張る
  const watcher = useRef<IntersectionObserver | null>(null)
  // 「標準出力を見る」で ③ を開いた回数 (開いて作り直すために Fold の key に使う) と,
  // 開いた後に標準出力の欄へ送るか
  const [shown, setShown] = useState(0)
  const showing = useRef(false)
  const attachConsole = useCallback((element: HTMLPreElement | null) => {
    consoleRef.current = element
    watcher.current?.disconnect()
    watcher.current = null
    if (!element) return
    if (following.current) element.scrollTop = element.scrollHeight
    if (showing.current) {
      showing.current = false
      element.scrollIntoView?.({ block: 'nearest' })
      element.focus()
    }
    if (typeof IntersectionObserver === 'undefined') return
    watcher.current = new IntersectionObserver((entries) => {
      if (entries.some((entry) => entry.isIntersecting) && following.current)
        element.scrollTop = element.scrollHeight
    })
    watcher.current.observe(element)
  }, [])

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
        subtitle="学習の進み具合と結果を確認する。"
      />
      {job.isPending && <Spinner />}
      {job.error && <ErrorBox error={job.error} live={false} />}
      {job.data && (
        <div className="space-y-4">
          <JobCard
            job={job.data}
            detail
            onShowOutput={() => {
              showing.current = true
              setShown((count) => count + 1)
            }}
          />
          {failed && (
            <FailureCard
              job={job.data}
              output={output.data?.text ?? ''}
              loading={
                output.isPending ||
                (output.isFetching && finishedAfter(job.data.finished_at, output.dataUpdatedAt))
              }
              outputError={output.isError}
            />
          )}
          {/* ③ 詳しく見る欄. 標準出力は見るだけなので, たたんで置く. 失敗したときの末尾は
              ① の「失敗の理由」に出す */}
          <Fold
            key={`fold:${jobId}:${shown}`}
            title="詳しく見る"
            summary="標準出力の末尾"
            defaultOpen={shown > 0}
          >
            <h3 className="mb-3 inline-flex items-center gap-2 text-[15px] font-bold">
              <Terminal className="size-4" aria-hidden />
              標準出力の末尾
            </h3>
            {output.error && <ErrorBox error={output.error} live={false} />}
            <pre
              ref={attachConsole}
              onScroll={(event) => {
                const element = event.currentTarget
                following.current =
                  element.scrollHeight - element.scrollTop - element.clientHeight < 40
              }}
              tabIndex={0}
              aria-label="学習の標準出力"
              className="relative max-h-[480px] overflow-auto rounded-lg bg-surface-2/40 p-4 font-mono text-xs leading-relaxed whitespace-pre-wrap text-ink-2"
            >
              {output.isPending ? '読み込み中' : output.data?.text || '(まだ出力はありません)'}
            </pre>
          </Fold>
        </div>
      )}
    </>
  )
}
