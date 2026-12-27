import { TriangleAlert } from 'lucide-react'
import type { ReactNode } from 'react'

import type { RunEvaluations } from '../../api/client'
import { Badge } from '../../components/common'
import { mixedUnits, type NamedRun } from '../../lib/evaluations'
import { mixedTargets, sharedTestUnit } from '../../lib/units'

/**
 * テスト用のずれを数えた値の単位が違う実験が並んでいることの知らせ. 対数などをかけた値で数えた
 * ずれは元の単位のずれより小さく見えやすいので, 数の大小だけで選ばないように表の上に出す
 */
export function UnitNote() {
  return (
    <Note>
      テスト用のずれを数えた値の単位が違う実験が混ざっています。ずれの大きさは、同じ単位で数えた実験どうしで比べてください。
    </Note>
  )
}

/**
 * 検証用の値の単位が違う実験が並んでいることの知らせと, 代わりの比べ方. 検証用の値は, どの学習の
 * スクリプトも元の単位に戻さずに数えるので, 今の雛形で学習した実験どうしでも出る.
 * noBest はベストを選ぶ画面で, 選ばなかったことも伝えるか. 混ざっていなければ何も出さない
 */
export function TargetNote({ runs, noBest = false }: { runs: NamedRun[]; noBest?: boolean }) {
  const names = mixedTargets(runs)
  if (names.size === 0) return null
  const mixed = runs.filter((run) => names.has(run.name))
  const shared = sharedTestUnit(mixed)
  const way = shared
    ? `テスト用のずれは${shared}でそろっているので、どの実験が良いかはテスト用の値で比べてください。`
    : `${mixedUnits(mixed).size > 0 ? 'テスト用のずれも単位が違うので、' : ''}前処理が同じ実験どうしで比べてください。`
  return (
    <Note>
      目的変数にかけた前処理 (対数変換など)
      が違う実験が混ざっています。検証用の値と学習曲線は前処理の後の単位なので、大小を比べられません。
      {noBest && 'そのため、ベストは選んでいません。'}
      {way}
    </Note>
  )
}

function Note({ children }: { children: ReactNode }) {
  return (
    <p className="flex items-start gap-1.5 text-sm text-warning-text">
      <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
      <span>{children}</span>
    </p>
  )
}

/** 実験がテスト用のずれを数えた値の単位のバッジ (分からない実験には出さない) */
export function UnitBadge({ evaluations }: { evaluations?: RunEvaluations | null }) {
  const unit = evaluations?.value_unit
  if (unit == null) return null
  return <Badge tone="warn" mark={false}>{`テスト用のずれは${unit.name}`}</Badge>
}
