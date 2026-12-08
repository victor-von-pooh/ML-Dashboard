import { Loader2 } from 'lucide-react'

import type { EnvironmentJob } from '../../api/client'
import { ErrorBox } from '../../components/ui'
import { environmentFailureCause } from '../../lib/failure'
import { useNow } from '../../lib/useNow'
import { environmentStep, formatWait, secondsSince } from '../../lib/waitSteps'
import { ProgressBar } from './JobCard'
import { WaitSteps } from './WaitSteps'
import { JobLog } from '../projects/ReadinessCard'
import { ENVIRONMENT_FAILED, type EnvironmentFirstState } from './useEnvironmentFirst'

/**
 * 動いている環境のジョブの今の手順のバー, 経過の時間, 待つ時間の目安. 経過の時間を 1 秒ごとに
 * 描画し直すので, 出力を持つパネルの本体と分ける
 */
function EnvironmentProgress({ job }: { job: EnvironmentJob }) {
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
        環境を初めて作るときは、数分かかることがあります。学習が始まると、学習の残り時間が出ます。
      </p>
    </>
  )
}

/** 「学習を開始」の前に環境を作る流れの進み具合, 失敗の理由, ジョブの出力 */
export function EnvironmentPanel({ state }: { state: EnvironmentFirstState }) {
  const { needed, switchOnly, ours, launches, pending, job, failure } = state
  const running = job?.status === 'running' || pending || (ours && job?.status !== 'succeeded')
  // 環境のジョブが失敗したときの原因 (ネットワークなど. 決められなければ今の文のまま)
  const cause = failure === ENVIRONMENT_FAILED && job ? environmentFailureCause(job.output) : null
  if (!running && failure === null) {
    if (!needed) return null
    return switchOnly ? (
      <p className="text-xs text-ink-3">
        学習に使う Python がまだプロジェクトの .venv ではありません。「学習を開始」を押すと、.venv
        の Python に付け替えてから学習を始めます (何も入れません)。
      </p>
    ) : (
      <p className="text-xs text-ink-3">
        学習に使う環境 (プロジェクトの .venv) がまだそろっていません。「学習を開始」を押すと、
        環境を作ってから学習を始めます。初回は数分かかることがあります。
      </p>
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
                ? '学習に使う環境を作っています。終わると学習を始めます。この画面を離れても始まります。'
                : '環境のジョブが動いています。終わるまで学習を開始できません。終わったら「学習を開始」を押してください。'}
          </p>
          {!pending && job?.status === 'running' && <EnvironmentProgress job={job} />}
        </div>
      )}
      {failure !== null && (
        <ErrorBox error={cause && cause.kind !== 'unknown' ? cause.title : failure}>
          <p className="mt-1 text-xs text-ink-2">
            {cause && cause.kind !== 'unknown'
              ? cause.fix
              : '直してから、もう一度「学習を開始」を押すと環境を作り直します。'}
          </p>
        </ErrorBox>
      )}
      {job && <JobLog job={job} quiet={failure === null} />}
    </section>
  )
}
