import clsx from 'clsx'
import {
  ExternalLink,
  Info,
  OctagonX,
  RotateCcw,
  SkipBack,
  Square,
  Terminal,
  TriangleAlert,
} from 'lucide-react'
import { useId, useState } from 'react'
import { Link, useNavigate } from 'react-router'

import { encodeRunId, isCopyRefused, type JobInfo, type Progress } from '../../api/client'
import {
  useJobs,
  usePartsProgress,
  useRerunJob,
  useResults,
  useRun,
  useStopJob,
} from '../../api/hooks'
import { Button, ErrorBox, StatusBadge } from '../../components/ui'
import { formatDateTime, formatDuration } from '../../lib/format'
import { rerunLabel } from '../../lib/failure'
import { summarizeDiff } from '../../lib/metrics'
import { jobPhaseOf, nextStage } from '../../lib/nextStage'
import { remainingParts, remainingSentences } from '../../lib/parts'
import { jobStatus, phaseLabel, progressRatio } from '../../lib/progress'
import { useNow } from '../../lib/useNow'
import { headingLevel } from '../../lib/verdicts'
import {
  formatWait,
  jobWaitStep,
  progressSentence,
  remainingLabel,
  remainingSentence,
  secondsSince,
} from '../../lib/waitSteps'
import { STAGE_NAMES, useMainVariant, useStage } from '../../lib/stage'
import { ClassNoteCard } from '../run/ClassNoteCard'
import { VerdictCard } from '../run/VerdictCard'
import { WaitSteps } from './WaitSteps'
import { KeepAwakeNote } from './KeepAwake'
import { carryLaunch } from './launchDraft'
import { earlyStopText } from '../../lib/earlyStop'

/** 割合の進捗バー. 読み上げ用に値も持たせる */
export function ProgressBar({
  label,
  value,
  max,
  detail,
}: {
  label: string
  value: number
  max: number | null
  detail: string
}) {
  const ratio = max ? Math.min(1, value / max) : null
  return (
    <div>
      <div className="mb-1 flex items-baseline justify-between gap-3 text-xs">
        <span className="font-medium text-ink-2">{label}</span>
        <span className="tabular-nums text-ink-3">{detail}</span>
      </div>
      <div
        role="progressbar"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={max ?? undefined}
        // 読み上げの値は済んだ数の整数 (今のエポックは含まない. 途中の 1.5 などを
        // 読ませない). 0 から全体の数の間に収め, 数でない値は出さない
        aria-valuenow={
          max && Number.isFinite(value) ? Math.max(0, Math.min(max, Math.floor(value))) : undefined
        }
        aria-valuetext={detail}
        className="h-2 overflow-hidden rounded-full bg-surface-2"
      >
        <div
          className={clsx(
            'h-full rounded-full bg-accent transition-[width] duration-500',
            ratio === null && 'w-1/3 animate-pulse',
          )}
          style={ratio === null ? undefined : { width: `${ratio * 100}%` }}
        />
      </div>
    </div>
  )
}

/** エポックとバッチの進捗バー */
export function ProgressBars({
  progress,
  remaining,
  mayStopEarly = false,
}: {
  progress: Progress
  /** 残りの秒の目安 (バックエンドの値. 見積もれなければ null) */
  remaining: number | null
  /** 早期終了で早く終わりうるか (真なら残りを上限として書く) */
  mayStopEarly?: boolean
}) {
  const phase = phaseLabel(progress.phase, progress.stage)
  return (
    <div className="space-y-3">
      <ProgressBar
        label="エポック"
        value={progress.epoch - 1 + progressRatio(progress)}
        max={progress.total_epochs}
        detail={`${progress.epoch} / ${progress.total_epochs} · 経過 ${formatDuration(
          progress.elapsed_sec,
        )}${remaining != null ? ` · ${remainingLabel(remaining, mayStopEarly)}` : ''}`}
      />
      <ProgressBar
        label={`エポックの中 (${phase})`}
        value={progress.batch}
        max={progress.total_batches ?? null}
        detail={`${progress.batch}${progress.total_batches != null ? ` / ${progress.total_batches}` : ''} バッチ`}
      />
    </div>
  )
}

/**
 * 完了したジョブの結果と次にすること
 *
 * 実験の詳細と同じ判定のカードを出し, 結果が良かったかを実験を開かずに読めるようにする. 次にする
 * ことは, 段に分けた問題でまだ学習が済んでいない段があれば, その段を選んで学習する案内にする
 * (推論の段階は全ての段の学習の結果を使うため). 無ければ, 実験が次の段階 (推論) で使えるなら,
 * その段階へ進むボタンを出す (ML-Studio に載せていて, 次の段階がある場合だけ. 実験の詳細の案内と
 * 同じ条件). カードの見出しの判定が赤なら, 承知の上で進むまで次にすることを出さない
 */
function JobOutcome({ projectId, runId }: { projectId: string; runId: string }) {
  const { onStageChange, nextStage: next, project } = useStage()
  const mainVariant = useMainVariant()
  const run = useRun(projectId, runId)
  // 結果の良し悪しの判定 (読む間は何も出さない. 読めなければ判定が無いものとして出す)
  const results = useResults(projectId, runId)
  // 段ごとの進捗 (ML-Studio で問題を選んでいるときだけ読む)
  const staged = onStageChange !== undefined && project !== null
  const parts = usePartsProgress(staged ? project : null)
  const [proceeded, setProceeded] = useState(false)
  // 同じ実験で別のジョブが動いているか終了処理で止まっていれば出さない (実験の詳細と同じ判定).
  // ジョブの一覧を読めなかった場合は, 実験の詳細と同じくジョブが無いものとみなす
  const jobs = useJobs()
  const phase = jobs.error
    ? 'none'
    : jobs.data
      ? jobPhaseOf(jobs.data, projectId, runId).phase
      : null
  if (!run.data || results.isPending) return null
  const verdict = run.data.status === 'completed' ? (results.data?.verdict ?? null) : null
  const held = verdict != null && headingLevel(verdict) === 'bad' && !proceeded
  // 開いた後に段ごとの進捗を読み終えるまで, 次にすることを決めない (前に開いたときの古い進捗で
  // 案内しないため. 読めなければ推論へ進ませない. 開いた後の読み直しでは消さない)
  const partsReady = !staged || (parts.isSuccess && parts.isFetchedAfterMount)
  const sentences = staged && parts.data ? remainingSentences(remainingParts(parts.data)) : []
  const showNext =
    onStageChange !== undefined &&
    !!next &&
    partsReady &&
    sentences.length === 0 &&
    nextStage({ ...run.data, job: phase }).show
  return (
    <div className="mt-3">
      {results.data?.class_note && <ClassNoteCard note={results.data.class_note} />}
      {verdict && (
        <VerdictCard
          verdict={verdict}
          unfinished={results.data?.unfinished}
          composed={results.data?.composed}
          proceeded={proceeded}
          onProceed={() => setProceeded(true)}
          onShowFixes={`/projects/${projectId}/runs/${encodeRunId(runId)}`}
        />
      )}
      {!held && partsReady && sentences.length > 0 && (
        <p role="status" className="text-sm text-ink">
          次にすること: {sentences.join('')}
        </p>
      )}
      {!held && staged && parts.isError && (
        <p role="status" className="text-sm text-ink-2">
          段ごとの学習の進捗を読めませんでした。上部のバーの「段」の欄で段を切り替え、全ての段の学習が済んでいるかを確認してから、
          {STAGE_NAMES.infer}の段階へ進んでください。
        </p>
      )}
      {!held && showNext && next && (
        <Button variant={mainVariant} onClick={() => onStageChange(next)}>
          {STAGE_NAMES[next]}の段階へ
        </Button>
      )}
    </div>
  )
}

/**
 * 推論パッケージは出来ていて, 学習の後の評価だけが欠けていることの知らせ
 *
 * 学習のスクリプトは終了コード 1 で終わるので, 学習が無駄になっていないことを先に書く
 */
function MissingNote({ names, logTo }: { names: string[]; logTo: string }) {
  const what =
    names.length > 0
      ? `学習の後の評価のうち${names.map((name) => `「${name}」`).join('と')}は、`
      : '学習の後の評価の一部は、'
  return (
    <p className="mt-3 flex items-start gap-1.5 text-sm text-warning-text">
      <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
      <span>
        推論パッケージは出来ています。{what}途中でエラーが出たのでできていません。{' '}
        <Link to={logTo} className="text-accent-text hover:underline">
          ログでエラーを確認する
        </Link>
      </span>
    </p>
  )
}

// 学習が始まる前に, 進み具合が出ないことを添えるまでの秒
const LONG_WAIT = 600

/** 学習が始まる前 (データを読んでいる間) の様子と待った時間 */
function PreparingNote({ job, onShowOutput }: { job: JobInfo; onShowOutput?: () => void }) {
  const now = useNow(true)
  const waited = secondsSince(job.created_at, now)
  // Colab では, 実験ができるまでに計算機の準備がある. 今していることをサーバーから受け取って出す
  if (job.place === 'colab' && job.run_id === null) {
    return (
      <div className="mt-3 space-y-1 text-sm text-ink">
        <p role="status">{job.colab_status ?? 'Colab で学習を始める準備をしています。'}</p>
        <p className="text-xs text-ink-2">
          {waited !== null && `始めてから ${formatWait(waited)} たちました。`}
          学習が始まると、進み具合と残り時間が出ます。
        </p>
      </div>
    )
  }
  return (
    <div className="mt-3 space-y-1 text-sm text-ink">
      <p>
        データを読み込んでいます{waited !== null ? ` (経過 ${formatWait(waited)})` : ''}
        。学習が始まると、進み具合と残り時間が出ます。
      </p>
      {waited !== null && waited >= LONG_WAIT && (
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <p className="text-xs text-ink-2">
            10
            分たっても進み具合が出ません。学習のスクリプトが進み具合を書かないか、止まっているかもしれません。
            {onShowOutput
              ? '標準出力を確認してください。'
              : 'ジョブの詳細で標準出力を確認してください。'}
          </p>
          {onShowOutput && (
            <Button icon={Terminal} onClick={onShowOutput}>
              標準出力を見る
            </Button>
          )}
        </div>
      )}
    </div>
  )
}

/** ジョブの概要と操作 */
export function JobCard({
  job,
  detail = false,
  batchLabel,
  onShowOutput,
}: {
  job: JobInfo
  detail?: boolean
  /** 候補のまとまりのジョブなら, どの定義の何番目か */
  batchLabel?: string
  /** ③ 詳しく見る欄を開いて標準出力へ送る (ジョブの詳細だけ) */
  onShowOutput?: () => void
}) {
  const stop = useStopJob()
  const running = job.status === 'running'
  const status = jobStatus(job)
  // 学習を終え, スクリプトが評価や推論パッケージを書き出している間
  const finishing = status === 'finishing'
  // 起動し直した後の終了処理中のプロセスには, 同じプロセスと確かめられた場合
  // (attached) だけ割り込む. run.json が完了の後は, run.json だけでは同じ pid を
  // 使い回した別のプロセスと見分けられないため
  const detached = finishing && !job.attached
  const forceNoteId = useId()
  const run = job.run
  const rerun = useRerunJob()
  const navigate = useNavigate()
  const batchNoteId = useId()
  // 候補のジョブの中断のボタンには, 次の候補へ進むことの添え書きを結ぶ
  const describedBy = batchLabel && running ? batchNoteId : undefined
  // 進み具合のバーを出す間 (学習中で進捗のファイルがある間)
  const progressing = running && !finishing && job.progress != null

  return (
    <section className="rounded-xl border border-line bg-surface p-4 shadow-sm shadow-black/[0.03]">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <StatusBadge status={status} />
            {job.place === 'colab' && (
              <span className="rounded-full border border-line px-2 py-0.5 text-xs text-ink-2">
                Google Colab ({job.gpu})
              </span>
            )}
            {/* 詳細の画面では見出しと重ならないように名前を出さない */}
            {!detail && (
              <h3 className="truncate font-semibold">
                <Link to={`/jobs/${job.id}`} className="hover:text-accent-text">
                  {job.project_name ?? job.project_id} / {job.script}
                </Link>
              </h3>
            )}
          </div>
          {batchLabel && (
            <p id={batchNoteId} className="mt-1 text-xs text-accent-text">
              候補のまとまり: {batchLabel}
              {running && ' (中断しても、まとまりは次の候補へ進みます)'}
            </p>
          )}
          <p className="mt-1 truncate font-mono text-xs text-ink-3" title={job.config}>
            {batchLabel
              ? '候補のまとまりの学習の設定'
              : job.config_text != null
                ? '画面で書き換えた学習の設定'
                : job.config.split('/').slice(-3).join('/')}
          </p>
          {/* 同じスクリプトのジョブを見分けるための, 進んだエポックと config の違い.
              進み具合のバーを出す間は, 終えたエポックの数を出さず, 予定のエポック数だけを出す. 終えたエポックの数は
              毎エポック増えるが, 進捗のファイルは一定の間隔でしか書かれない. 速い学習では
              2 つの数がずれて, どちらが今の進み具合か分からなくなるため */}
          {run && (
            <p className="tabular-nums truncate text-xs text-ink-2">
              {progressing
                ? `${run.planned_epochs ?? job.progress?.total_epochs} エポックの予定`
                : `${run.epochs}${run.planned_epochs != null ? ` / ${run.planned_epochs}` : ''} エポック`}
              {' · '}
              {summarizeDiff(run.diff)
                .slice(0, 3)
                .map((item) => item.text)
                .join('、') || '既定との違いなし'}
              {Object.keys(run.diff).length > 3 && ' …'}
            </p>
          )}
          {/* Early Stopping で止めたときは, 予定より少ないエポックで終えた理由を 1 行で出す */}
          {run && !progressing && earlyStopText(run.early_stop) && (
            <p className="text-xs text-ink-2">{earlyStopText(run.early_stop)}</p>
          )}
          <p className="tabular-nums text-xs text-ink-3">
            開始 {formatDateTime(job.created_at)}
            {job.finished_at && ` · 終了 ${formatDateTime(job.finished_at)}`}
            {job.return_code != null && ` · 終了コード ${job.return_code}`}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {run && job.run_id && (
            <Link
              to={`/projects/${job.project_id}/runs/${encodeRunId(job.run_id)}`}
              className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-line px-3 text-sm hover:bg-surface-2"
            >
              <ExternalLink className="size-4" aria-hidden />
              実験を開く
            </Link>
          )}
          {/* ジョブの詳細で失敗したときは, 「失敗の理由」の直し方の隣に出す */}
          {!running && !(detail && status === 'failed') && (
            <Button
              icon={RotateCcw}
              disabled={rerun.isPending}
              onClick={() =>
                rerun.mutate(job.id, {
                  onSuccess: (next) => {
                    carryLaunch(job.id, next.id)
                    void navigate(`/jobs/${next.id}`)
                  },
                })
              }
              title="同じスクリプトと学習の設定で、もう一度学習を起動する (モデルは学習の設定の model.spec が指す定義で組み立てる。models/ なら今の中身)"
            >
              {rerunLabel(job.place === 'colab')}
            </Button>
          )}
          {/* 学習を終えた終了処理の間は, エポックで止める要求を読む学習が無い */}
          {running && !finishing && (
            <>
              <Button
                icon={Square}
                disabled={stop.isPending || job.stop_requested}
                onClick={() => stop.mutate({ jobId: job.id, force: false })}
                aria-describedby={describedBy}
              >
                {job.stop_requested ? '止めています' : 'エポックの区切りで止める'}
              </Button>
              <Button
                icon={SkipBack}
                disabled={stop.isPending}
                aria-describedby={describedBy}
                onClick={() => {
                  if (
                    window.confirm(
                      'エポックの途中で学習を止めますか (途中のエポックは捨て、最後に終えたエポックの状態に戻します。設定によっては途中までの重みが残ります)',
                    )
                  ) {
                    stop.mutate({ jobId: job.id, force: false, now: true })
                  }
                }}
              >
                エポックの途中で止める
              </Button>
            </>
          )}
          {running && (
            <Button
              variant="danger"
              icon={OctagonX}
              disabled={stop.isPending || detached}
              aria-describedby={detached ? forceNoteId : describedBy}
              onClick={() => {
                if (
                  window.confirm(
                    finishing
                      ? 'プロセスに割り込んで、学習後の処理を止めますか (Ctrl-C と同じ。推論パッケージは残りません)'
                      : 'プロセスに割り込んで学習を止めますか (Ctrl-C と同じ。今のエポックの結果は記録されません)',
                  )
                ) {
                  stop.mutate({ jobId: job.id, force: true })
                }
              }}
            >
              すぐに止める
            </Button>
          )}
        </div>
      </div>

      {rerun.error && (
        <div className="mt-3">
          <ErrorBox error={rerun.error}>
            {isCopyRefused(rerun.error) && (
              <p className="mt-1">
                今の定義で起動し直す場合は、{run && job.run_id ? '「実験を開く」から' : ''}
                実験の詳細を開き、「この設定で再実行」で開き直してください。
              </p>
            )}
          </ErrorBox>
        </div>
      )}
      {job.missing_evaluations && job.run_id && (
        <MissingNote
          names={job.missing_evaluations}
          logTo={`/projects/${job.project_id}/runs/${encodeRunId(job.run_id)}?tab=log&level=error`}
        />
      )}
      {detail && status === 'completed' && job.run_id && (
        <JobOutcome projectId={job.project_id} runId={job.run_id} />
      )}
      {stop.error && (
        <div className="mt-3">
          <ErrorBox error={stop.error} />
        </div>
      )}
      {detail && running && (
        <div className="mt-3 space-y-2">
          <WaitSteps current={jobWaitStep(job)} />
          <KeepAwakeNote state={job.keep_awake} place={job.place} />
        </div>
      )}
      {finishing && (
        <p className="mt-3 text-xs text-ink-2">
          学習を終えました。スクリプトが学習後の処理 (評価や推論パッケージの書き出しなど)
          をしています。プロセスが終わると「完了」になります。
          {detached ? (
            <span id={forceNoteId}>
              {' '}
              サーバーを起動し直した後で、同じプロセスだと確認できないので、
              終了処理中のプロセスには割り込めません。終わるのを待つか、端末で止めてください。
            </span>
          ) : (
            ' 止める場合は「すぐに止める」を使います。推論パッケージは残りません。'
          )}
        </p>
      )}
      {/* 学習が始まった後に, Colab に接続できない間の文 (その間は進み具合が止まって見えるため) */}
      {running && job.run_id !== null && job.colab_status && (
        <p role="status" className="mt-3 flex items-start gap-1.5 text-sm text-ink">
          <Info className="mt-0.5 size-4 shrink-0" aria-hidden />
          {job.colab_status}
        </p>
      )}
      {running && !finishing && job.progress && (
        <div className="mt-4 space-y-3">
          <p className="text-sm text-ink">
            {progressSentence(job.progress)}
            {remainingSentence(job.remaining_sec, job.may_stop_early, job.remaining_after)}
          </p>
          <ProgressBars
            progress={job.progress}
            remaining={job.remaining_sec}
            mayStopEarly={job.may_stop_early}
          />
        </div>
      )}
      {running && !finishing && !job.progress && (
        <PreparingNote job={job} onShowOutput={onShowOutput} />
      )}
      {/* 止め方の違いは, 進み具合の後ろに閉じて置く (学習中に最初に知りたいのは,
          今どこまで進んだかで, 止め方ではないため) */}
      {running && !finishing && (
        <details className="mt-3 text-xs">
          <summary className="cursor-pointer text-ink-2">3 つの止め方の違い</summary>
          <p className="mt-2 text-ink-3">
            「エポックの区切りで止める」は今のエポックを終えて結果を保存してから止めます。
            「エポックの途中で止める」は次のバッチを終えたところで (多くは数秒以内に) 止め、
            途中のエポックを捨てて最後に終えたエポックの状態に戻します。ML-Found
            が古いバージョンの場合は、エポックの区切りで止めます。
            「すぐに止める」はプロセスに割り込むので、今のエポックの結果を残しません。
          </p>
        </details>
      )}
      {/* ジョブの詳細で失敗したときは, 「失敗の理由」の欄に出す */}
      {!running && run?.error && !(detail && status === 'failed') && (
        <p className="mt-3 text-xs text-critical-text">{run.error}</p>
      )}
      {job.config_text != null && (
        <details className="mt-3 text-xs">
          <summary className="cursor-pointer text-ink-2">書き換えた学習の設定の中身</summary>
          <pre className="relative mt-2 overflow-auto rounded-lg bg-surface-2/60 p-3 font-mono text-ink-2">
            {job.config_text || '(空: 既定のまま)'}
          </pre>
        </details>
      )}
    </section>
  )
}
