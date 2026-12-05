import { Button } from '../../components/common'
import { isNonfiniteLoss } from '../../lib/nonfiniteLoss'
import { STAGE_NAMES, useStage } from '../../lib/stage'

/**
 * loss が nan か無限大になって学習が止まったときの, よくある原因と確かめる場所の案内
 *
 * 欠損の残ったデータセットで起きやすく, 直す場所はデータの分析の段階なので, ML-Studio の下では
 * その段階へのボタンを添える (単独では文だけ)
 */
export function LossGuide({ error }: { error: string | null | undefined }) {
  const { onStageChange } = useStage()
  if (!isNonfiniteLoss(error)) return null
  return (
    <div className="mt-2 space-y-1.5 text-sm text-ink">
      <p>
        loss が数でない値 (nan) か無限大になって、学習が止まりました。よくある原因は次の 2 つです。
      </p>
      <ol className="list-decimal space-y-1 pl-5">
        <li>
          データセットに欠損か無限大が残っている。{STAGE_NAMES.data}
          の段階で、学習に使う列に欠損が残っていないかを確かめ、欠損を埋める手順を足して書き出し直します。
        </li>
        <li>学習率が大きすぎる。データに問題が無ければ、学習率を下げて学習し直します。</li>
      </ol>
      {onStageChange && (
        <Button variant="primary" onClick={() => onStageChange('data')}>
          {STAGE_NAMES.data}の段階へ
        </Button>
      )}
    </div>
  )
}
