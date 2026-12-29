import { Loader2 } from 'lucide-react'

import type { EnvironmentJob, ProjectReadiness } from '../../api/client'
import { Button, ErrorBox } from '../../components/ui'
import { environmentFailureCause } from '../../lib/failure'
import { keptText, librariesWith, prepareText } from '../../lib/readiness'
import { useNow } from '../../lib/useNow'
import { environmentStep, formatWait, secondsSince } from '../../lib/waitSteps'
import { ProgressBar } from './JobCard'
import { WaitSteps } from './WaitSteps'
import { CommandList, JobLog } from '../projects/ReadinessCard'
import {
  ENVIRONMENT_FAILED,
  INSTALL_FAILED,
  type EnvironmentFirstState,
} from './useEnvironmentFirst'

// コミットを画面に出す桁の数
const COMMIT_CHARS = 7

/**
 * 動いている環境のジョブの今の手順のバー, 経過の時間, 待つ時間の目安. 経過の時間を 1 秒ごとに
 * 描画し直すので, 出力を持つパネルの本体と分ける
 */
function EnvironmentProgress({ job, creates }: { job: EnvironmentJob; creates: boolean }) {
  const step = environmentStep(job)
  const now = useNow(true)
  const elapsed = secondsSince(job.started_at, now)
  const waited = elapsed !== null ? `経過 ${formatWait(elapsed)}` : ''
  return (
    <>
      {step ? (
        <ProgressBar
          label={step.label}
          value={step.index - 0.5}
          max={step.total}
          detail={`手順 ${step.index} / ${step.total}${waited ? ` · ${waited}` : ''}`}
        />
      ) : (
        waited && <p className="text-xs text-ink-3 tabular-nums">{waited}</p>
      )}
      <p className="text-xs text-ink-3">
        {creates
          ? '環境を初めて作るときは、数分かかることがあります。'
          : '数分かかることがあります。'}
        学習が始まると、学習の残り時間が出ます。
      </p>
    </>
  )
}

/** 押すと何を入れるか (違うバージョンのライブラリと, 動かすコマンド). 押す前に確かめられるように, 閉じて置く */
function PrepareDetails({ readiness }: { readiness: ProjectReadiness }) {
  const replaced = librariesWith(readiness, 'replace')
  if (readiness.commands.length === 0) return null
  return (
    <details className="rounded-lg border border-line text-xs">
      <summary className="cursor-pointer px-3 py-2 text-ink-2">詳しく見る (入れるもの)</summary>
      <div className="space-y-2 border-t border-line p-3 text-ink-2">
        {replaced.length > 0 && (
          <ul aria-label="入れ直すライブラリ" className="list-disc space-y-0.5 pl-5">
            {replaced.map((item) => (
              <li key={item.name}>
                {item.name}:{' '}
                {item.installed ? (
                  <>
                    入っているのは{' '}
                    <code className="font-mono" title={item.installed}>
                      {item.installed.slice(0, COMMIT_CHARS)}
                    </code>
                  </>
                ) : (
                  '入れている途中で止まっています'
                )}
                {item.installed ? '、' : '。'}このアプリは{' '}
                <code className="font-mono" title={item.wanted}>
                  {item.wanted.slice(0, COMMIT_CHARS)}
                </code>
              </li>
            ))}
          </ul>
        )}
        <p>次のコマンドを順に実行します。パッケージはネットワークから取得します。</p>
        <CommandList commands={readiness.commands} />
      </div>
    </details>
  )
}

/** 「学習を開始」の前に環境を作るか足りないものを入れる流れの, 押す前の説明, 進み具合, 失敗の理由, ジョブの出力 */
export function EnvironmentPanel({
  state,
  onStartAsIs,
}: {
  state: EnvironmentFirstState
  /** 入れられなかった後に, 今の環境のまま始める */
  onStartAsIs: () => void
}) {
  const { readiness, needed, creates, skippable, ours, launches, pending, job, failure } = state
  const running = job?.status === 'running' || pending || (ours && job?.status !== 'succeeded')
  // 環境のジョブが失敗したときの原因 (ネットワークなど. 決められなければ今の文のまま)
  const failed = failure === ENVIRONMENT_FAILED || failure === INSTALL_FAILED
  const cause = failed && job ? environmentFailureCause(job.output, creates) : null
  if (!running && failure === null) {
    if (readiness === null) return null
    const kept = keptText(readiness)
    if (!needed) return kept === null ? null : <p className="text-xs text-ink-2">{kept}</p>
    return (
      <div className="space-y-2">
        <p className="text-xs text-ink-2">{prepareText(readiness)}</p>
        <PrepareDetails readiness={readiness} />
      </div>
    )
  }
  return (
    <section aria-label="学習に使う環境" className="space-y-2 text-sm">
      {running && failure === null && (
        <div className="space-y-2">
          {(pending || ours || launches) && (
            <WaitSteps current={pending ? 'data' : 'environment'} />
          )}
          <p role="status" className="flex items-center gap-2 text-ink-2">
            <Loader2 className="size-4 animate-spin motion-reduce:animate-none" aria-hidden />
            {pending
              ? '学習に使う環境ができました。学習を始めています。'
              : ours || launches
                ? `${creates ? '学習に使う環境を作っています' : '学習に使うライブラリを入れています'}。終わると学習を始めます。この画面を離れても始まります。`
                : '環境のジョブが動いています。終わるまで学習を開始できません。終わったら「学習を開始」を押してください。'}
          </p>
          {!pending && job?.status === 'running' && (
            <EnvironmentProgress job={job} creates={creates} />
          )}
        </div>
      )}
      {failure !== null && (
        <ErrorBox error={cause && cause.kind !== 'unknown' ? cause.title : failure}>
          <p className="mt-1 text-xs text-ink-2">
            {cause && cause.kind !== 'unknown'
              ? cause.fix
              : creates
                ? '直してから、もう一度「学習を開始」を押すと環境を作り直します。'
                : 'もう一度「学習を開始」を押すと、やり直します。'}
          </p>
          {skippable && (
            <div className="mt-2 space-y-1 text-xs text-ink-2">
              <p>
                入れ直さずに、前に入れたバージョンのままで始めることもできます。前のバージョンに無い機能を使う課題では、学習が失敗します。
              </p>
              <Button onClick={onStartAsIs}>入れ直さずに学習を開始</Button>
            </div>
          )}
        </ErrorBox>
      )}
      {job && <JobLog job={job} quiet={failure === null} />}
    </section>
  )
}
