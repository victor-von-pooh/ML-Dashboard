import { Loader2 } from 'lucide-react'

import { ErrorBox } from '../../components/ui'
import { JobLog } from '../projects/ReadinessCard'
import type { EnvironmentFirstState } from './useEnvironmentFirst'

/** 「学習を開始」の前に環境を作る流れの進み具合, 失敗の理由, ジョブの出力 */
export function EnvironmentPanel({ state }: { state: EnvironmentFirstState }) {
  const { needed, ours, job, failure } = state
  const running = job?.status === 'running' || (ours && job?.status !== 'succeeded')
  if (!running && failure === null) {
    return needed ? (
      <p className="text-xs text-ink-3">
        学習に使う環境 (プロジェクトの .venv) がまだそろっていません. 「学習を開始」を押すと,
        環境を作ってから学習を始めます. 初回は数分かかることがあります.
      </p>
    ) : null
  }
  return (
    <section aria-label="学習に使う環境" className="space-y-2 text-sm">
      {running && failure === null && (
        <p role="status" className="flex items-center gap-2 text-ink-2">
          <Loader2 className="size-4 animate-spin motion-reduce:animate-none" aria-hidden />
          {ours
            ? '学習に使う環境を作っています. 終わると学習を始めます.'
            : '学習の準備で始めた環境のジョブが動いています. 終わるまで学習を開始できません.'}
        </p>
      )}
      {failure !== null && (
        <ErrorBox error={failure}>
          <p className="mt-1 text-xs text-ink-2">
            直してから, もう一度「学習を開始」を押すと環境を作り直します.
          </p>
        </ErrorBox>
      )}
      {job && <JobLog job={job} />}
    </section>
  )
}
