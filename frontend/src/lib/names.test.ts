import { afterEach, expect, test } from 'vitest'

import names from '../test/names.json'
import { metricLabel } from './metrics'
import { getNames, metricName, setNames, subscribeNames } from './names'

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
