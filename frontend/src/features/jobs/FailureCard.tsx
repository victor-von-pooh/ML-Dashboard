import { OctagonX, RotateCcw } from 'lucide-react'
import { useNavigate } from 'react-router'

import { isCopyRefused, type JobInfo } from '../../api/client'
import { useReadiness, useRerunJob, useRun } from '../../api/hooks'
import { Button, Card, ErrorBox } from '../../components/ui'
import { failureCause, rerunLabel } from '../../lib/failure'
import { lastLines } from '../../lib/output'
import { STAGE_NAMES, useMainVariant, useStage } from '../../lib/stage'
import { carryLaunch, reopenLaunch } from './launchDraft'

// 「エラーの文」に出す標準出力の末尾の行の数
const FAILURE_LINES = 10

/**
 * 失敗したジョブの原因, 直し方, 同じ設定でやり直すボタン
 *
 * 原因はエラーの文と標準出力の末尾から決める (lib/failure). 直す場所が前の段階なら, ML-Studio の
 * 下でその段階へのボタンを添える. 原因が分からなければそう書き, 出力の末尾を開いて見せる
 */
export function FailureCard({
  job,
  output,
  loading,
  outputError,
}: {
  job: JobInfo
  /** 標準出力の末尾 */
  output: string
  /** 失敗した後の標準出力を読んでいる途中か (学習中に読んだ古い出力で原因を決めないため) */
  loading: boolean
  /** 標準出力を読めなかったか */
  outputError: boolean
}) {
  const { onStageChange } = useStage()
  const mainVariant = useMainVariant()
  const rerun = useRerunJob()
  const navigate = useNavigate()
  const error = job.run?.error ?? null
  const onColab = job.place === 'colab'
  const label = rerunLabel(onColab)
  const found = failureCause({ error, output, returnCode: job.return_code, onColab })
  // メモリが足りないときは, 実験の config のバッチサイズから下げる値を出す (実験の詳細を読む)
  const needsConfig =
    !loading && (found.kind === 'memory' || found.kind === 'killed') && !!job.run_id
  const run = useRun(job.project_id, job.run_id ?? '', needsConfig)
  // 原因が分からないときは, 学習に使う環境に足りないものか違うバージョンのライブラリが無いかを
  // 見る. あれば, 同じ環境でやり直しても同じ所で失敗しうるので, 入れてから始める起動の画面に
  // 案内する (Colab では Colab の計算機に環境を作るので見ない)
  const checksEnvironment = !loading && !onColab && found.kind === 'unknown'
  const readiness = useReadiness(job.project_id, checksEnvironment)
  const prepares = checksEnvironment && readiness.data?.prepares === true
  // 読み終えるまでは原因を調べている途中とする (直し方の値が後から変わらないため)
  const reading = (needsConfig && run.isPending) || (checksEnvironment && readiness.isPending)
  const cause = needsConfig
    ? failureCause({
        error,
        output,
        returnCode: job.return_code,
        config: run.data?.config,
        onColab,
      })
    : found
  const unknown = cause.kind === 'unknown'
  const stage = cause.stage
  const relaunch = cause.relaunch === true || prepares
  const tail = lastLines(output, FAILURE_LINES)

  return (
    <Card
      title={
        <span className="flex items-center gap-2 text-critical-text">
          <OctagonX className="size-4" aria-hidden />
          失敗の理由
        </span>
      }
    >
      <div className="space-y-3 text-sm">
        <div role="status" className="space-y-1">
          {loading || reading ? (
            <p className="text-ink-3">原因を調べています。</p>
          ) : (
            <>
              <p className="font-semibold text-critical-text">{cause.title}</p>
              <p className="text-ink">
                {prepares
                  ? '学習に使う環境に、足りないものか、このアプリと違うバージョンのライブラリがあります。それが原因かもしれません。「学習を起動する画面を開く」から始めると、入れてから学習を始めます。'
                  : unknown
                    ? `下の「エラーの文」に原因の手がかりがあります。読んで直せそうなら直してから、「${label}」を押してください。一時的なエラーなら、そのままやり直すと成功することもあります。`
                    : cause.rerun
                      ? `${cause.fix}直したら「${label}」を押すと、同じ設定で学習し直します。`
                      : cause.fix}
              </p>
            </>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {stage && onStageChange && (
            <Button variant={mainVariant} onClick={() => onStageChange(stage)}>
              {STAGE_NAMES[stage]}の段階へ
            </Button>
          )}
          {relaunch && (
            <Button
              variant={mainVariant}
              onClick={() =>
                // 実験があればその設定を, 無ければ始めたときに選んでいたものを入れた状態で開く
                void navigate(reopenLaunch(job))
              }
            >
              学習を起動する画面を開く
            </Button>
          )}
          <Button
            variant={(stage && onStageChange) || relaunch ? 'secondary' : mainVariant}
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
          >
            {label}
          </Button>
        </div>
        {rerun.error && (
          <ErrorBox error={rerun.error}>
            {isCopyRefused(rerun.error) && (
              <p className="mt-1">
                今の定義で起動し直す場合は、{job.run && job.run_id ? '「実験を開く」から' : ''}
                実験の詳細を開き、「この設定で再実行」で開き直してください。
              </p>
            )}
          </ErrorBox>
        )}
        {/* 原因が分かれば畳み, 分からなければ開いて見せる */}
        <details open={unknown && !loading} className="rounded-lg border border-line">
          <summary className="cursor-pointer px-3 py-2 text-xs text-ink-2">
            エラーの文 (標準出力の最後の {FAILURE_LINES} 行)
          </summary>
          <div className="space-y-2 border-t border-line p-3">
            {error && <p className="text-xs text-critical-text">{error}</p>}
            <pre
              aria-label="標準出力の最後の行"
              className="relative overflow-auto rounded-lg bg-surface-2/60 p-3 font-mono text-xs leading-relaxed whitespace-pre-wrap text-ink-2"
            >
              {loading
                ? '読み込み中'
                : outputError
                  ? '標準出力を読めませんでした。下の「詳しく見る」でもう一度読み込めます。'
                  : tail || '(出力はありません)'}
            </pre>
            <p className="text-xs text-ink-3">全体は下の「詳しく見る」で読めます。</p>
          </div>
        </details>
      </div>
    </Card>
  )
}
