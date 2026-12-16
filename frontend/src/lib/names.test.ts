import { afterEach, expect, test } from 'vitest'

import names from '../test/names.json'
import { metricLabel } from './metrics'
import {
  decisionFieldName,
  endName,
  getNames,
  levelBadge,
  metricName,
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

test('名前の表を読む前と, 読めなかったときは, キーのまま出して説明は残す', () => {
  setNames({})
  expect(metricName('precision_at_k')).toBe('precision_at_k')
  expect(metricLabel('valid/qini')).toEqual({
    label: 'qini',
    note: '効果の見積もりが高い順に並べたときの並びの良さ。1 は理想の並び、0 はランダムに割り当てた場合と同じ。',
  })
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
