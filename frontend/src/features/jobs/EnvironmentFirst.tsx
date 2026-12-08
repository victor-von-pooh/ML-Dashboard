import { Loader2 } from 'lucide-react'

import { ErrorBox } from '../../components/ui'
import { failureCause } from '../../lib/failure'
import { JobLog } from '../projects/ReadinessCard'
import type { EnvironmentFirstState } from './useEnvironmentFirst'

/** 「学習を開始」の前に環境を作る流れの進み具合, 失敗の理由, ジョブの出力 */
export function EnvironmentPanel({ state }: { state: EnvironmentFirstState }) {
  const { needed, switchOnly, ours, launches, pending, job, failure } = state
  const running = job?.status === 'running' || pending || (ours && job?.status !== 'succeeded')
  // 環境のジョブが失敗したときの原因 (ネットワークなど. 決められなければ今の文のまま)
  const cause =
    failure !== null && (job?.status === 'failed' || job?.status === 'interrupted')
      ? failureCause({
          error: null,
          output: job.output,
          returnCode: job.return_code,
          environment: true,
        })
      : null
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
        <p role="status" className="flex items-center gap-2 text-ink-2">
          <Loader2 className="size-4 animate-spin motion-reduce:animate-none" aria-hidden />
          {pending
            ? '学習に使う環境ができました。学習を始めています。'
            : ours || launches
              ? '学習に使う環境を作っています。終わると学習を始めます。この画面を離れても始まります。'
              : '環境のジョブが動いています。終わるまで学習を開始できません。終わったら「学習を開始」を押してください。'}
        </p>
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
      {job && <JobLog job={job} />}
    </section>
  )
}
