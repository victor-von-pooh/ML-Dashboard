import { TriangleAlert } from 'lucide-react'

import type { RunEvaluations } from '../../api/client'
import { Badge } from '../../components/common'

/**
 * テスト用のずれを数えた値の単位が違う実験が並んでいることの知らせ. 対数などをかけた値で数えた
 * ずれは元の単位のずれより小さく見えやすいので, 数の大小だけで選ばないように表の上に出す.
 * 検証用の MAE は, どの学習のスクリプトも元の単位に戻さずに数えるので, テスト用と書き分ける
 */
export function UnitNote() {
  return (
    <p className="flex items-start gap-1.5 text-sm text-warning-text">
      <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
      テスト用のずれを数えた値の単位が違う実験が混ざっています。ずれの大きさは、同じ単位で数えた実験どうしで比べてください。
    </p>
  )
}

/** 実験がテスト用のずれを数えた値の単位のバッジ (分からない実験には出さない) */
export function UnitBadge({ evaluations }: { evaluations?: RunEvaluations | null }) {
  if (evaluations?.value_unit == null) return null
  return <Badge tone="warn" mark={false}>{`テスト用のずれは${evaluations.value_unit}`}</Badge>
}
