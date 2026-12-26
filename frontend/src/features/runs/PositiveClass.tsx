import { TriangleAlert } from 'lucide-react'

import type { RunEvaluations } from '../../api/client'
import { Badge } from '../../components/common'

/**
 * 当たりとして数えたクラスの違う実験が並んでいることの知らせ. 損と見逃しの数は当たりのクラスで
 * 変わるので, 数の大小だけで選ばないように表の上に出す
 */
export function PositiveNote() {
  return (
    <p className="flex items-start gap-1.5 text-sm text-warning-text">
      <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
      当たりとして数えたクラスが違う実験が混ざっています。損や見逃しの数は、同じクラスを数えた実験どうしで比べてください。
    </p>
  )
}

/** 実験が当たりとして数えたクラスのバッジ (分からない実験には出さない) */
export function PositiveBadge({ evaluations }: { evaluations?: RunEvaluations | null }) {
  if (evaluations?.positive == null) return null
  return <Badge tone="warn" mark={false}>{`当たりは「${evaluations.positive}」`}</Badge>
}
