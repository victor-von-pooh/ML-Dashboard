import { Button } from '../../components/common'
import { isNonfiniteLoss } from '../../lib/nonfiniteLoss'
import { STAGE_NAMES, useMainVariant, useStage } from '../../lib/stage'

/**
 * loss が nan か無限大になって学習が止まったときの, 確かめる場所の案内
 *
 * よくある原因は ML-Found のエラーの文に入っているので繰り返さず, 確かめる場所だけを 1 文で出す.
 * 欠損の残ったデータセットで起きやすく, 直す場所はデータの分析の段階なので, ML-Studio の下では
 * その段階へのボタンを添える (単独では文だけ)
 */
export function LossGuide({ error }: { error: string | null | undefined }) {
  const { onStageChange } = useStage()
  const mainVariant = useMainVariant()
  if (!isNonfiniteLoss(error)) return null
  return (
    <div className="mt-2 space-y-1.5 text-sm text-ink">
      <p>
        {STAGE_NAMES.data}
        の段階で、学習に使う列に欠損か無限大が残っていないかを確かめ、残っていれば埋める手順を足して書き出し直します。
      </p>
      {onStageChange && (
        <Button variant={mainVariant} onClick={() => onStageChange('data')}>
          {STAGE_NAMES.data}の段階へ
        </Button>
      )}
    </div>
  )
}
