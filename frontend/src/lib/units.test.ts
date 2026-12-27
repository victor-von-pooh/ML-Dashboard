import { describe, expect, it } from 'vitest'

import type { RunSummary, ValueUnit } from '../api/client'
import { mixedUnits } from './evaluations'
import { changedUnit, chooseBest, sharedTestUnit } from './units'

const RAW: ValueUnit = { name: '元の単位', key: '元の単位' }
const LOG: ValueUnit = { name: '対数変換をかけた後の単位', key: 'log' }

function run(
  id: string,
  value: number | null,
  target_unit: ValueUnit | null = null,
  extra: Partial<RunSummary> = {},
): RunSummary {
  return {
    id,
    name: 'demo',
    best: value === null ? null : { monitor: 'valid/mae', mode: 'min', epoch: 1, value },
    target_unit,
    ...extra,
  } as RunSummary
}

describe('chooseBest', () => {
  it('単位が同じか, どの実験の単位も分からなければ, 一番良い実験を選ぶ', () => {
    for (const unit of [RAW, LOG, null]) {
      const runs = [run('a', 3, unit), run('b', 2, unit), run('c', null, unit)]
      expect(chooseBest(runs, runs[0])).toEqual({ run: runs[1], mixed: false, unknown: 0 })
    }
  })

  it('大きいほど良い指標では, 大きい実験を選ぶ', () => {
    const high = (id: string, value: number) =>
      run(id, null, null, { best: { monitor: 'valid/accuracy', mode: 'max', epoch: 1, value } })
    const runs = [high('a', 0.8), high('b', 0.9)]
    expect(chooseBest(runs, runs[0]).run?.id).toBe('b')
  })

  it('単位が違えば選ばず, 名前か指標の違う実験の単位は見ない', () => {
    const runs = [run('a', 500, RAW), run('b', 0.2, LOG)]
    expect(chooseBest(runs, runs[0])).toEqual({ mixed: true, unknown: 0 })
    const other = run('b', 0.2, LOG, { name: 'other' })
    expect(chooseBest([runs[0]!, other], runs[0]).run?.id).toBe('a')
    const loss = run('b', 0.2, LOG, {
      best: { monitor: 'valid/loss', mode: 'min', epoch: 1, value: 0.2 },
    })
    expect(chooseBest([runs[0]!, loss], runs[0]).run?.id).toBe('a')
  })

  it('名前が同じでも中身の違う単位 (割った値の違う標準化) なら選ばない', () => {
    const scaled = (key: string): ValueUnit => ({ name: '標準化をかけた後の単位', key })
    const runs = [run('a', 0.8, scaled('one')), run('b', 0.7, scaled('two'))]
    expect(chooseBest(runs, runs[0]).mixed).toBe(true)
    const tested = runs.map(({ name, target_unit }) => ({
      name,
      evaluations: { value_unit: target_unit },
    }))
    expect(mixedUnits(tested)).toEqual(new Set(['demo']))
    expect(sharedTestUnit(tested)).toBeNull()
  })

  it('単位の分からない実験は, 値が一番小さくても選ばずに数える', () => {
    const runs = [run('a', 500, RAW), run('b', 0.2), run('c', 480, RAW)]
    expect(chooseBest(runs, runs[0])).toEqual({ run: runs[2], mixed: false, unknown: 1 })
  })

  it('実験が無ければ何も選ばない', () => {
    expect(chooseBest([], undefined)).toEqual({ run: undefined, mixed: false, unknown: 0 })
  })
})

describe('単位の名前', () => {
  const tested = (unit: ValueUnit | null) => ({ name: 'demo', evaluations: { value_unit: unit } })

  it('テスト用のずれの単位は, 2 つ以上の実験で分かって全て同じときだけ返す', () => {
    expect(sharedTestUnit([tested(RAW), tested(RAW), tested(null)])).toBe('元の単位')
    expect(sharedTestUnit([tested(RAW), tested(LOG)])).toBeNull()
    expect(sharedTestUnit([tested(RAW), tested(null)])).toBeNull()
  })

  it('元の単位と違うときだけ名前を返す', () => {
    expect(changedUnit(LOG)).toBe('対数変換をかけた後の単位')
    expect(changedUnit(RAW)).toBeNull()
    expect(changedUnit(null)).toBeNull()
  })
})
