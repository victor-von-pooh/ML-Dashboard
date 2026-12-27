import { afterEach, expect, test } from 'vitest'

import names from '../test/names.json'
import { metricLabel } from './metrics'
import {
  decisionFieldName,
  endName,
  evaluationColumnName,
  getNames,
  levelBadge,
  metricName,
  rowUnitName,
  setNames,
  stepName,
  subscribeNames,
} from './names'
import { labelOf } from './results'

afterEach(() => {
  setNames(names)
})

test('読んだ表から指標の名前を引き, 表に無いキーはそのまま出す', () => {
  expect(metricName('ari')).toBe('調整ランド指数 (ARI) の平均')
  expect(metricName('qini')).toBe('Qini 係数')
  expect(metricName('my_metric')).toBe('my_metric')
  // Object の持つ名前も表に無いキーとして扱う
  expect(metricName('toString')).toBe('toString')
})

test('名前の表を読む前と, 読めなかったときは, キーのまま出して説明も出さない', () => {
  setNames({})
  expect(metricName('precision_at_k')).toBe('precision_at_k')
  // 意味の文も名前の表と一緒に読むので, 読む前は名前の分かる指標として扱わない
  expect(metricLabel('valid/qini')).toBeNull()
})

test('名前の表を置き直すと購読している関数に通知し, 購読を外した後は通知しない', () => {
  let count = 0
  const stop = subscribeNames(() => {
    count += 1
  })
  const before = getNames()
  setNames({ metrics: { loss: 'loss' } })
  expect(count).toBe(1)
  expect(getNames()).not.toBe(before)
  stop()
  setNames(names)
  expect(count).toBe(1)
})

test('受け取った役割, 出力の形, 正解の出どころ, 終わり方の名前を引き, 表に無いキーはキーのまま出す', () => {
  expect(labelOf(getNames().roles, 'generate')).toBe('生成する (generate)')
  expect(labelOf(getNames().outputs, 'effect')).toBe('行動ごとの差 (effect)')
  expect(labelOf(getNames().origins, 'none')).toBe('正解なし (none)')
  expect(endName('handover')).toBe('安全上の制約で元の制御に戻した')
  expect(labelOf(getNames().roles, 'my_role')).toBe('my_role')
  expect(endName('my_end')).toBe('my_end')
  expect(stepName('my_step')).toBe('my_step')
})

test('名前の表が空なら、役割, 出力の形, 正解の出どころ, 終わり方はキーのまま出す', () => {
  setNames({})
  expect(labelOf(getNames().roles, 'generate')).toBe('generate')
  expect(labelOf(getNames().outputs, 'effect')).toBe('effect')
  expect(labelOf(getNames().origins, 'none')).toBe('none')
  expect(endName('handover')).toBe('handover')
})

test('意思決定の欄の名前は, 型で名前の変わる欄を先に引き, 表に無い欄と表が空なら null', () => {
  expect(decisionFieldName('treat', 'budget')).toBe('配る数の上限')
  expect(decisionFieldName('select', 'budget')).toBe('行動する件数の上限')
  expect(decisionFieldName('order', 'shortage_cost')).toBe('品切れの損')
  expect(decisionFieldName('order', 'my_field')).toBeNull()
  expect(decisionFieldName('order', 'toString')).toBeNull()
  setNames({})
  expect(decisionFieldName('treat', 'budget')).toBeNull()
})

test('判定のバッジの語は ML-Quest の表から引き, 表を読む前はキーのまま出す', () => {
  expect(levelBadge('good')).toBe('良い')
  expect(levelBadge('unclear')).toBe('注意')
  expect(levelBadge('bad')).toBe('失敗')
  expect(levelBadge('unknown')).toBe('判定できない')
  setNames({})
  expect(levelBadge('good')).toBe('good')
})

test('判定を件で数えた実験の評価の列は, 件で数える名前を先に引き, 無い列は行の実験と同じ名前', () => {
  expect(evaluationColumnName('trivial', 'rows')).toBe('比べた行の数')
  expect(evaluationColumnName('trivial', 'rows', '件')).toBe('比べた件の数')
  expect(evaluationColumnName('trivial', 'error', '件')).toBe('モデルのエラー')
  expect(evaluationColumnName('decision', 'rows', '件')).toBe('数えた件の数')
  // 件で数える名前の無い列は, 行の実験と同じ名前
  expect(evaluationColumnName('trivial', 'trivial_name', '件')).toBe('比べる相手')
  // 評価の表の見出しも同じ名前を引く
  expect(metricLabel('better_rows', 'trivial_test', undefined, '件')?.label).toBe(
    'モデルのエラーが少ない件の数',
  )
})

test('名前がデータで決まる列は名前の始まりから引き, 判定の表の unit の値は数える単位にする', () => {
  // 数値の配列の 1 件ごとの誤差の rmse:<チャンネル> (決まった名前の列を先に引く)
  expect(evaluationColumnName('items', 'rmse')).toBe('RMSE')
  expect(evaluationColumnName('items', 'rmse:y0')).toBe('y0 の RMSE')
  expect(evaluationColumnName('items', 'rmse:温度')).toBe('温度 の RMSE')
  // 置き換えの記号に読める名前もそのまま出す
  expect(evaluationColumnName('items', "rmse:$&$'")).toBe("$&$' の RMSE")
  // 始まりだけで名前の無い列と, 始まりの無い種類は引けない
  expect(evaluationColumnName('items', 'rmse:')).toBeNull()
  expect(evaluationColumnName('trivial', 'rmse:y0')).toBeNull()
  expect(metricLabel('rmse:y0', 'items_test')?.label).toBe('y0 の RMSE')
  // 名前の表を読めなければ引けない
  setNames({})
  expect(evaluationColumnName('items', 'rmse:y0')).toBeNull()
  setNames(names)
  // 判定の表の unit の値は, 判定の文で数える単位にする (知らない値はそのまま)
  expect(rowUnitName('item')).toBe('件')
  expect(rowUnitName('日')).toBe('日')
})
