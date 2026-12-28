import { describe, expect, it } from 'vitest'

import {
  formulaSpots,
  hasModels,
  knownNumbers,
  numberEntries,
  readNumber,
  replaceSpot,
  scaleTable,
  spotLabel,
  tooLarge,
} from './composeNumbers'

/** 式の中の変えられる数の字 */
const texts = (formula: string) => formulaSpots(formula).map((spot) => spot.text)

describe('formulaSpots', () => {
  it('守る条件や係数に書いた数を見つける', () => {
    expect(texts('sum(出力) / 150 == 1')).toEqual(['150', '1'])
    expect(texts('dist(p) >= 1')).toEqual(['1'])
    expect(texts('0.8 * x1 + 1.8 * 単価2 <= 20')).toEqual(['0.8', '1.8', '20'])
    expect(texts('u(1, t) == 0')).toEqual(['1', '0'])
    expect(texts('at(u, x=0.5) == 1e-3')).toEqual(['0.5', '1e-3'])
  })

  it('大きさと番号を決める引数の中の数を除く', () => {
    expect(texts('sum_at(重さ, 車, 4) <= 10')).toEqual(['10'])
    expect(texts('ones(3, 2) * 5 + zeros(3, 2)')).toEqual(['5'])
    expect(texts('reshape(2 * x, 3, 4) + linspace(0, 1, 50)')).toEqual(['2', '0', '1'])
  })

  it('負の符号は数に含め、引き算の記号は含めない', () => {
    expect(texts('x^3 + y^3 = -1')).toEqual(['-1'])
    expect(texts('-0.5 * (x - 8) >= -30')).toEqual(['-0.5', '8', '-30'])
    expect(texts('abs(x - -0.3) + 2')).toEqual(['-0.3', '2'])
  })

  it('変えると式の形が変わる数は出さない', () => {
    // べき乗の指数, 番号, 軸, 大きさ
    expect(texts('x**2 + x^-2 + x^(1/3) + x²')).toEqual([])
    expect(texts('x[0] + u[2:] - cost[int(o * 0.5)]')).toEqual([])
    expect(texts('sum(q, dim=1) - conv(x, w, stride=2, pad=1)')).toEqual([])
    expect(texts('zeros(3, 2) + arange(24) + normal(256, 4) + roll(x, 1)')).toEqual([])
    expect(texts("einsum('ij,jk->ik', a, b)")).toEqual([])
    // 並びの端は変えられる値で, 点の数は大きさ
    expect(texts('linspace(0, 10, 50)')).toEqual(['0', '10'])
    expect(texts('nce(a, b, temperature=0.1)')).toEqual(['0.1'])
  })

  it('べき乗の元の数は負にできない', () => {
    const [spot] = formulaSpots('-0.95 ** arange(10)')
    expect(spot).toMatchObject({ text: '0.95', positive: true })
  })
})

describe('replaceSpot', () => {
  const change = (formula: string, index: number, raw: string) =>
    replaceSpot(formula, formulaSpots(formula)[index]!, raw)

  it('式のほかの所を変えずに、選んだ数だけを変える', () => {
    expect(change('sum(出力) / 150 == 1', 0, '180')).toBe('sum(出力) / 180 == 1')
    expect(change('x - 8 >= -30', 0, '-2')).toBe('x - -2 >= -30')
    expect(change('x - 8 >= -30', 1, '5')).toBe('x - 8 >= 5')
  })

  it('負の数にした後も、同じ数を選べる', () => {
    const changed = change('x - 8 >= 30', 0, '-2') as string
    expect(texts(changed)).toEqual(['-2', '30'])
    expect(change(changed, 0, '8')).toBe('x - 8 >= 30')
  })

  it('表の 1 つの値だけを変える', () => {
    const entry = numberEntries({
      compose: {
        constants: {
          費用: [
            [1, 3],
            [4, 2],
          ],
        },
      },
    })[0]!
    expect(replaceSpot(entry.value, entry.spots[2]!, '9')).toEqual([
      [1, 3],
      [9, 2],
    ])
  })

  it('読めない字では変えない', () => {
    expect(
      replaceSpot(150, numberEntries({ compose: { constants: { a: 150 } } })[0]!.spots[0]!, '多め'),
    ).toBe(150)
  })
})

describe('numberEntries', () => {
  const CONFIG = {
    compose: {
      constants: { 単価: [2, 3], D: 0.1, 需要: '100 + 50 * sin(arange(24))', 表: [[[1]]] },
      unknowns: { 出力: { shape: [2], low: 0, high: 60 }, z: { shape: [2, 3] } },
      places: { x: [0, 1], t: { low: 0, high: 2, size: 1 } },
      models: { u: { inputs: ['x'] } },
      values: { 正解: 'exp(-D * t)' },
      loops: { '50 回': { steps: 50, state: { pos: { start: '0', next: 'pos + 0.02 * vel' } } } },
      terms: { 需給: { formula: 'sum(出力) / 150 == 1', weight: 5 } },
      measures: {
        合計: { formula: 'sum(単価 * 出力) / 100', known: 13 },
        差: { formula: 'max(出力)', known: 'D * 2' },
      },
      uses: { 計画: { formula: '出力 * 24' } },
      steps: 20,
    },
  }

  it('名前を付けた数、式の中の数、範囲を集める', () => {
    const entries = numberEntries(CONFIG)
    expect(entries.map((entry) => [entry.part, entry.name, entry.path.join('/')])).toEqual([
      ['constants', '単価', 'compose/constants/単価'],
      ['constants', 'D', 'compose/constants/D'],
      ['formulas', '需要', 'compose/constants/需要'],
      ['constants', '表', 'compose/constants/表'],
      ['formulas', 'pos の始めの値', 'compose/loops/50 回/state/pos/start'],
      ['formulas', 'pos の次の値', 'compose/loops/50 回/state/pos/next'],
      ['formulas', '需給', 'compose/terms/需給/formula'],
      ['formulas', '合計', 'compose/measures/合計/formula'],
      ['formulas', '計画', 'compose/uses/計画/formula'],
      ['ranges', '出力 の下限', 'compose/unknowns/出力/low'],
      ['ranges', '出力 の上限', 'compose/unknowns/出力/high'],
      ['ranges', 'x の範囲', 'compose/places/x'],
      ['ranges', 't の下限', 'compose/places/t/low'],
      ['ranges', 't の上限', 'compose/places/t/high'],
    ])
  })

  it('数の場所を、表なら番号、範囲なら下限と上限、式なら何番目の数かで呼ぶ', () => {
    const labels = (name: string) => {
      const entry = numberEntries(CONFIG).find((item) => item.name === name)!
      return entry.spots.map((spot) => spotLabel(entry, spot))
    }
    expect(labels('単価').slice(0, 2)).toEqual(['単価 の 1 番目', '単価 の 2 番目'])
    expect(labels('x の範囲')).toEqual(['x の範囲 の下限', 'x の範囲 の上限'])
    expect(labels('t の下限')).toEqual(['t の下限'])
    expect(labels('D')).toEqual(['D'])
  })

  it('値ごとに違う範囲も集め、番号で呼ぶ', () => {
    const [low, high] = numberEntries({
      compose: { unknowns: { 出力: { shape: [2], low: [150, 100], high: 600 } } },
    })
    expect(low!.spots.map((spot) => spotLabel(low!, spot))).toEqual([
      '出力 の下限 の 1 番目',
      '出力 の下限 の 2 番目',
    ])
    expect(spotLabel(high!, high!.spots[0]!)).toBe('出力 の上限')
  })

  it('番号か大きさに使う数と表を見分ける', () => {
    const whole = (compose: object) =>
      numberEntries({ compose })
        .filter((entry) => entry.whole)
        .map((entry) => entry.name)
    const constants = { 組: [[0, 1]], 台数: 4, 単価: [2, 3], 番: [0, 1], 重さ: [3, 1] }
    expect(
      whole({
        constants,
        // 途中の計算を通して番号に使う表も含める
        values: { 左: '組[:, 0]', 積: 'sum_at(重さ, 番, 台数)' },
        terms: { 差: { formula: 'sum(単価 * (x[左] - x[int(重さ / 2)]))' } },
      }),
    ).toEqual(['組', '台数', '番'])
    expect(whole({ constants, terms: { 差: { formula: 'sum(単価[0] * x)' } } })).toEqual([])
  })

  it('重み、更新の回数、求める値の大きさは数に入れない', () => {
    const paths = numberEntries(CONFIG).map((entry) => entry.path.join('/'))
    expect(paths.filter((path) => /(weight|steps|shape|known|size)$/.test(path))).toEqual([])
  })

  it('3 次元以上の表と、値の多い表は欄に出さない', () => {
    const entries = numberEntries(CONFIG)
    expect(entries.filter(tooLarge).map((entry) => entry.name)).toEqual(['表'])
    const wide = numberEntries({
      compose: { constants: { 費用: Array.from({ length: 201 }, () => 1) } },
    })
    expect(tooLarge(wide[0]!)).toBe(true)
  })

  it('式を組み立てる課題でなければ、何も集めない', () => {
    expect(numberEntries({ data: { batch_size: 32 } })).toEqual([])
    expect(numberEntries(undefined)).toEqual([])
  })

  it('数で書いた既知の値だけを、外すものとして返す', () => {
    expect(knownNumbers(CONFIG)).toEqual([
      { name: '合計', path: ['compose', 'measures', '合計', 'known'], value: 13 },
    ])
  })

  it('学習するモデルがあるかを見分ける', () => {
    expect(hasModels(CONFIG)).toBe(true)
    expect(hasModels({ compose: { constants: { a: 1 }, models: {} } })).toBe(false)
  })
})

describe('readNumber と scaleTable', () => {
  it('全角の数字と桁の区切りを読み、数でない字は断る', () => {
    expect(readNumber('１，２００')).toEqual({ text: '1200', value: 1200 })
    expect(readNumber('−0.5')).toEqual({ text: '-0.5', value: -0.5 })
    expect(readNumber(' 1e-3 ')).toEqual({ text: '1e-3', value: 0.001 })
    for (const raw of ['', '多め', '1/3', '1e999', '0x10']) expect(readNumber(raw)).toBeNull()
  })

  it('全ての値に掛け、小数の計算の端数を残さない', () => {
    expect(
      scaleTable(
        [
          [150, 10],
          [0, 3],
        ],
        1.1,
      ),
    ).toEqual([
      [165, 11],
      [0, 3.3],
    ])
  })
})
