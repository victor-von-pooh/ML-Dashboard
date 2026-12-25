import { TriangleAlert } from 'lucide-react'

import { failureCause } from '../../lib/failure'

/**
 * 学習がメモリ不足か OS による強制終了で止まった実験の, 理由と下げるバッチサイズの案内
 *
 * 原因はジョブの詳細の「失敗の理由」と同じ決め方 (lib/failure) で, 実験のエラーと, その実験を
 * 学習したジョブの終了コードから決める. 下げる値は実験の config の `data.batch_size` の半分.
 * 実験のエラーがあれば, その欄の中に続けて出す (inline). 強制終了で実験のエラーが無いときは,
 * 注意として単独で出す
 */
export function MemoryGuide({
  error,
  returnCode,
  config,
  onColab = false,
  inline = false,
}: {
  /** 実験のエラーの文 (無ければ null) */
  error: string | null | undefined
  /** 実験を学習したジョブの終了コード (分からなければ null) */
  returnCode: number | null | undefined
  /** 実験の config (default と合わせたもの) */
  config: unknown
  /** Colab で学習したか (分からなければ false) */
  onColab?: boolean
  /** 実験のエラーの欄の中に出すか */
  inline?: boolean
}) {
  const cause = failureCause({ error, output: '', returnCode, config, place: 'run', onColab })
  if (cause.kind !== 'memory' && cause.kind !== 'killed') return null
  if (inline) {
    return (
      <div className="mt-2 space-y-1 text-sm text-ink">
        <p className="font-semibold">{cause.title}</p>
        <p>{cause.fix}</p>
      </div>
    )
  }
  return (
    <div role="note" className="mb-4 flex items-start gap-1.5 text-sm">
      <TriangleAlert className="mt-0.5 size-4 shrink-0 text-warning-text" aria-hidden />
      <div className="space-y-1">
        <p className="font-semibold text-warning-text">{cause.title}</p>
        <p className="text-ink">{cause.fix}</p>
      </div>
    </div>
  )
}
