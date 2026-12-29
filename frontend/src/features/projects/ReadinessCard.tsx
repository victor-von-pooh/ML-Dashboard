import clsx from 'clsx'
import { CheckCircle2, ExternalLink, Loader2, PackagePlus, RefreshCw, XCircle } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'

import type { EnvironmentJob, ProjectReadiness } from '../../api/client'
import {
  useBlockedBack,
  useEnvironmentJob,
  useOwnsProject,
  useReadiness,
  useRecheckReadiness,
  useStartEnvironmentJob,
} from '../../api/hooks'
import { Badge, Button, Card, ErrorBox, type BadgeTone } from '../../components/ui'
import {
  environmentJobState,
  environmentAction,
  readinessItems,
  type ReadinessState,
} from '../../lib/readiness'
import { safeUrl } from '../../lib/requirements'
import { STAGE_NAMES, useStage, type StageKey } from '../../lib/stage'
import { useShortPath } from '../../lib/useShortPath'

// 項目の状態のラベル (色の付いたラベルで状態を見せる)
const STATE: Record<ReadinessState, { tone: BadgeTone; label: string }> = {
  ok: { tone: 'done', label: '済み' },
  missing: { tone: 'fail', label: '不足' },
  unknown: { tone: 'todo', label: '不明' },
  notice: { tone: 'warn', label: '注意' },
}

/** プロジェクトの学習の準備 (データセット, モデルの定義, 環境) と, 環境を作るボタン */
export function ReadinessCard({ projectId }: { projectId: string }) {
  const readiness = useReadiness(projectId)
  const recheck = useRecheckReadiness(projectId)
  const job = useEnvironmentJob(projectId)
  const start = useStartEnvironmentJob(projectId)
  const [confirming, setConfirming] = useState(false)
  // ML-Studio で選んだ問題がこのプロジェクトを記録しているときだけ, 進みの戻る段階のボタンを出す
  const { project: problemId, onStageChange } = useStage()
  const own = useOwnsProject(projectId) === true
  const back = useBlockedBack(own ? problemId : null)
  // 読み込む前だけ準備の結果のジョブを使う (読めない間に古い実行中を出し続けないため)
  const currentJob = job.isPending ? (readiness.data?.job ?? null) : (job.data ?? null)
  const running = currentJob?.status === 'running'

  const body = readiness.data && (
    <ReadinessBody
      readiness={readiness.data}
      job={currentJob}
      checking={readiness.isFetching || recheck.isPending}
      confirming={confirming && !running}
      onConfirm={() => {
        start.reset()
        setConfirming(true)
      }}
      onCancel={() => setConfirming(false)}
      onStart={() => {
        start.mutate(readiness.data.commands, {
          onSettled: () => setConfirming(false),
          // 確かめた後に変わった場合は, 確かめ直して新しいコマンドを出す
          onError: () => recheck.mutate(),
        })
      }}
      starting={start.isPending}
      startError={start.error}
      back={back}
      onBack={onStageChange}
      own={own}
      recheckError={recheck.error}
    />
  )
  const recheckButton = (
    <Button
      icon={RefreshCw}
      onClick={() => {
        start.reset()
        recheck.mutate()
      }}
      disabled={recheck.isPending || readiness.isFetching || running}
    >
      {recheck.isPending || readiness.isFetching ? '確認しています' : '再確認'}
    </Button>
  )

  // 全て済んでいれば 1 行に畳む (済んだ準備は読まなくてよく, 実験の表を画面の上に出すため)
  if (
    readiness.data &&
    isAllReady(readiness.data, currentJob, onStageChange !== undefined) &&
    !confirming &&
    !start.error &&
    !recheck.error
  ) {
    return (
      <section aria-label="学習の準備">
        <details className="group rounded-xl border border-line bg-surface">
          <summary className="flex cursor-pointer items-center gap-3 px-6 py-3 text-[15px]">
            <Badge tone="done">済み</Badge>
            <span>
              <span className="font-medium">学習の準備</span>
              <span className="text-ink-2">
                :{' '}
                {readinessItems(readiness.data, onStageChange !== undefined)
                  .map((item) => item.label)
                  .join('、')}
              </span>
            </span>
            <span className="ml-auto shrink-0 text-[13px] whitespace-nowrap text-ink-3 group-open:hidden">
              詳しく
            </span>
          </summary>
          <div className="border-t border-line">
            {body}
            <div className="px-6 pb-4">{recheckButton}</div>
          </div>
        </details>
      </section>
    )
  }

  // 読み込み中は畳んだ行と同じ高さの 1 行にする (読み終えて畳んだときに, 下の実験の表が
  // 上下にずれないため)
  if (readiness.isPending) {
    return (
      <section aria-label="学習の準備" className="rounded-xl border border-line bg-surface">
        <p role="status" className="flex items-center gap-3 px-6 py-3 text-[15px] text-ink-3">
          <Loader2 className="size-4 animate-spin motion-reduce:animate-none" aria-hidden />
          学習の準備を確認しています
        </p>
      </section>
    )
  }

  return (
    <Card title="学習の準備" padded={false} actions={recheckButton}>
      {readiness.error ? (
        <div className="p-6">
          <ErrorBox error={readiness.error} live={false} />
        </div>
      ) : (
        body
      )}
    </Card>
  )
}

/**
 * 学習の準備が全て済んでいるか (全ての項目が済みで, 環境のジョブが動いていない, 失敗していない,
 * 手で入れるものと確かめられない機能とエラーが無い)
 */
function isAllReady(
  readiness: ProjectReadiness,
  job: EnvironmentJob | null,
  inStudio: boolean,
): boolean {
  return (
    readiness.ready &&
    readinessItems(readiness, inStudio).every((item) => item.state === 'ok') &&
    environmentAction(readiness) === null &&
    readiness.manual.length === 0 &&
    readiness.unknown.length === 0 &&
    !readiness.requires_error &&
    !readiness.check_error &&
    (job === null || job.status === 'succeeded')
  )
}

function ReadinessBody({
  readiness,
  job,
  checking,
  confirming,
  onConfirm,
  onCancel,
  onStart,
  starting,
  startError,
  back,
  onBack,
  own,
  recheckError,
}: {
  readiness: ProjectReadiness
  job: EnvironmentJob | null
  checking: boolean
  confirming: boolean
  onConfirm: () => void
  onCancel: () => void
  onStart: () => void
  starting: boolean
  startError: Error | null
  /** 進みが blocked のときに戻る段階 (戻らないなら null) */
  back: StageKey | null
  onBack: ((stage: StageKey) => void) | undefined
  /** ML-Studio で選んだ問題がこのプロジェクトを記録しているか */
  own: boolean
  recheckError: Error | null
}) {
  const short = useShortPath()
  const items = readinessItems(readiness, onBack !== undefined)
  const action = environmentAction(readiness)
  const running = job?.status === 'running'
  // 確認を開いたら「実行する」へ, 閉じたら元のボタンへフォーカスを移す
  const runRef = useRef<HTMLButtonElement>(null)
  const actionRef = useRef<HTMLButtonElement>(null)
  const opened = useRef(false)
  useEffect(() => {
    if (confirming) runRef.current?.focus()
    else if (opened.current) actionRef.current?.focus()
    opened.current = confirming
  }, [confirming])
  return (
    <div className="text-[15px]">
      <ul aria-label="学習の準備の項目">
        {items.map((item) => {
          const state = STATE[item.state]
          // 進みの戻る段階 (back) と同じ項目か, 直す所がその段階にある項目に段階へのボタン.
          // 項目の文との食い違いは back を正とする
          const stage =
            back !== null && item.stage === back
              ? back
              : item.goStage && own && item.stage
                ? item.stage
                : null
          return (
            <li
              key={item.label}
              className="flex items-start gap-3.5 border-b border-line px-6 py-3.5"
            >
              <span className="w-[4.5rem] shrink-0 text-center">
                <Badge tone={state.tone}>{state.label}</Badge>
              </span>
              <div className="min-w-0 flex-1">
                <p>
                  <span className="font-medium">{item.label}</span>: {item.text}
                </p>
                {item.detail && (
                  <p className="font-mono text-[13px] break-all text-ink-3" title={item.detail}>
                    {short(item.detail)}
                  </p>
                )}
                {item.problems && item.problems.length > 0 && (
                  <ul
                    className="my-1 list-disc space-y-0.5 pl-5 text-[13px]"
                    aria-label={`${item.label}の直す所`}
                  >
                    {item.problems.map((problem, index) => (
                      <li key={`${index}-${problem}`}>{problem}</li>
                    ))}
                  </ul>
                )}
                {item.hint && <p className="text-[13px] text-ink-2">{item.hint}</p>}
                {item.note && <p className="text-[13px] text-ink-3">{item.note}</p>}
                {stage !== null && onBack && (
                  <Button className="mt-1" onClick={() => onBack(stage)}>
                    {STAGE_NAMES[stage]}の段階へ
                  </Button>
                )}
              </div>
            </li>
          )
        })}
      </ul>
      <div className="space-y-3 px-6 py-4 empty:hidden">
        {readiness.manual.length > 0 && (
          <div className="text-xs text-ink-2">
            pip では入らない追加の依存は公式の手順で入れます:{' '}
            {readiness.manual.map((requirement) => {
              const url = safeUrl(requirement.install.url)
              return url ? (
                <a
                  key={requirement.name}
                  href={url}
                  target="_blank"
                  rel="noreferrer"
                  className="mr-2 inline-flex items-center gap-0.5 text-accent-text hover:underline"
                >
                  {requirement.name}
                  <ExternalLink className="size-3" aria-hidden />
                </a>
              ) : (
                <span key={requirement.name} className="mr-2">
                  {requirement.name}
                </span>
              )
            })}
          </div>
        )}
        {readiness.unknown.length > 0 && (
          <p className="text-xs text-ink-2">
            {readiness.unknown.join('、')} は確認できる追加の依存の一覧に無いため、
            ここでは入れられません (プロジェクト固有の追加の依存は、学習のスクリプトが確認します)。
          </p>
        )}
        {readiness.requires_error && <ErrorBox error={readiness.requires_error} live={false} />}
        {readiness.check_error && <ErrorBox error={readiness.check_error} live={false} />}
        {startError && <ErrorBox error={startError} />}
        {recheckError && <ErrorBox error={recheckError} />}

        {readiness.ready && !running && (
          <p className="flex items-center gap-2 text-good-text">
            <CheckCircle2 className="size-4" aria-hidden />
            学習を始める準備ができています。
          </p>
        )}

        {action && !running && !confirming && (
          <Button ref={actionRef} icon={PackagePlus} onClick={onConfirm} disabled={checking}>
            {action}
          </Button>
        )}
        {confirming && (
          <section
            aria-label="入れる内容の確認"
            className="space-y-2 rounded-lg border border-line bg-surface-2 p-3"
          >
            {readiness.commands.length > 0 ? (
              <>
                <p>
                  次のコマンドを順に実行します。パッケージをネットワークから取得するので、
                  数分かかることがあります。
                </p>
                <CommandList commands={readiness.commands} />
              </>
            ) : null}
            {readiness.switch_python && (
              <p className="text-xs text-ink-2">
                終わったら、学習に使う Python を{' '}
                <code className="font-mono break-all" title={readiness.target_python}>
                  {short(readiness.target_python)}
                </code>{' '}
                にします。
              </p>
            )}
            <div className="flex gap-2">
              <Button ref={runRef} onClick={onStart} disabled={starting}>
                {starting ? '始めています…' : '実行する'}
              </Button>
              <Button variant="ghost" onClick={onCancel} disabled={starting}>
                やめる
              </Button>
            </div>
          </section>
        )}

        {job && <JobLog job={job} />}
      </div>
    </div>
  )
}

/** 順に実行するコマンドの並び */
export function CommandList({ commands }: { commands: string[][] }) {
  return (
    <ol className="list-decimal space-y-1 pl-5">
      {commands.map((command) => (
        <li key={command.join(' ')}>
          <code className="font-mono text-xs break-all">{command.join(' ')}</code>
        </li>
      ))}
    </ol>
  )
}

export function JobLog({
  job,
  quiet = false,
}: {
  job: EnvironmentJob
  /** 動いている間も出力を閉じておくか (進み具合を別に出す画面で, コマンドの出力を慣れた人向けにするため) */
  quiet?: boolean
}) {
  const running = job.status === 'running'
  const failed = job.status === 'failed' || job.status === 'interrupted'
  const Icon = running ? Loader2 : failed ? XCircle : CheckCircle2
  return (
    <>
      <p role="status" className="sr-only">
        環境のジョブ: {environmentJobState(job.status)}
      </p>
      <details open={(running && !quiet) || failed} className="rounded-lg border border-line">
        <summary className="flex cursor-pointer items-center gap-2 px-3 py-2">
          <Icon
            className={clsx(
              'size-4',
              running && 'animate-spin text-accent-text',
              failed && 'text-critical-text',
              !running && !failed && 'text-good-text',
            )}
            aria-hidden
          />
          <span>
            環境のジョブ: {environmentJobState(job.status)}
            {quiet && <span className="text-ink-3"> (コマンドの出力)</span>}
          </span>
          {job.return_code != null && job.return_code !== 0 && (
            <span className="text-xs text-ink-3">(終了コード {job.return_code})</span>
          )}
        </summary>
        <pre
          role="log"
          tabIndex={0}
          aria-label="環境のジョブの出力"
          className="relative max-h-72 overflow-auto border-t border-line bg-surface-2 px-3 py-2 font-mono text-xs whitespace-pre-wrap"
        >
          {job.output || '(出力はまだありません)'}
        </pre>
      </details>
    </>
  )
}
