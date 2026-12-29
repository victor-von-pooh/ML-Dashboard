import { describe, expect, it } from 'vitest'

import type { Evaluation, RunResults } from '../api/client'
import {
  alignTables,
  changedNumbers,
  csvCells,
  differenceText,
  evaluationCells,
  formulaShape,
  numberingIn,
  resultRows,
  writtenDifference,
} from './composedCompare'
import { parseCsv } from './csv'

/** 発電所の配分の課題. 引数で数を変える */
function plan(
  { prices = [2, 3], demand = 150, upper = 60 }: Record<string, unknown> = {},
  extra: Record<string, unknown> = {},
) {
  return {
    compose: {
      constants: { 単価: prices },
      unknowns: { 出力: { shape: [2], low: 0, high: upper } },
      terms: {
        費用: { formula: 'sum(単価 * 出力)', weight: 1 },
        需給: { formula: `sum(出力) >= ${String(demand)}` },
      },
      measures: { 費用: { formula: 'sum(単価 * 出力)', known: 400 } },
      steps: 2000,
      ...extra,
    },
  }
}

const evaluation = (name: string, columns: string[], rows: Record<string, unknown>[]) =>
  ({ name, kind: 'table', columns, rows }) as unknown as Evaluation

const results = (...evaluations: Evaluation[]) => ({ evaluations }) as unknown as RunResults

describe('formulaShape', () => {
  it('数, 重み, 更新の回数, 既知の値, 使う値だけが違えば同じ', () => {
    const same = plan(
      { prices: [2, 8], demand: 180, upper: [60, 80] },
      { steps: 500, uses: { 出力: {} }, measures: { 費用: { formula: 'sum(単価 * 出力)' } } },
    )
    const base = plan({ upper: [50, 60] })
    expect(formulaShape(same)).toBe(formulaShape(base))
  })

  it('式か表の大きさが違えば違う', () => {
    const base = formulaShape(plan())
    expect(formulaShape(plan({ prices: [2, 3, 4] }))).not.toBe(base)
    expect(formulaShape(plan({}, { terms: { 費用: { formula: 'max(単価 * 出力)' } } }))).not.toBe(
      base,
    )
  })

  it('式を組み立てていない設定は null', () => {
    expect(formulaShape({ trainer: { epochs: 1 } })).toBeNull()
  })
})

describe('changedNumbers', () => {
  it('違う数だけを, 実験の画面と同じ名前で並べる', () => {
    expect(
      changedNumbers([plan(), plan({ prices: [2, 8] }), plan({ demand: 180, upper: 80 })]),
    ).toEqual([
      { name: '単価 の 2 番目', written: 'number', values: ['3', '8', '3'] },
      { name: '需給 の式の数', written: 'number', values: ['150', '150', '180'] },
      { name: '出力 の上限', written: 'number', values: ['60', '60', '80'] },
    ])
  })

  it('桁の多い数の, 小さい違いも見える', () => {
    const [demand] = changedNumbers([plan({ demand: 123456 }), plan({ demand: 123457 })])
    expect(demand!.values).toEqual(['123456', '123457'])
    const [price] = changedNumbers([plan({ prices: [2, 1234.56] }), plan({ prices: [2, 1234.58] })])
    expect(price!.values).toEqual(['1234.56', '1234.58'])
  })

  it('表の大きさが違うか, 片方に無い表は, 書いたままの字で並べる', () => {
    const other = plan({ prices: [2, 3, 4] })
    expect(changedNumbers([plan(), other])).toEqual([
      { name: '単価', written: 'text', values: ['[2,3]', '[2,3,4]'] },
    ])
    expect(changedNumbers([plan(), plan({}, { constants: {} })])).toEqual([
      { name: '単価', written: 'text', values: ['[2,3]', null] },
    ])
  })
})

describe('writtenDifference', () => {
  it('書いた数の差を, 丸めずに書いた桁で出す', () => {
    expect(writtenDifference('100000', '100005')).toBe('+5')
    expect(writtenDifference('1234.56', '1234.58')).toBe('+0.02')
    expect(writtenDifference('0.3', '0.1')).toBe('-0.2')
    expect(writtenDifference('100', '1200')).toBe('+1100')
    expect(writtenDifference('-0.5', '0.50')).toBe('+1')
    expect(writtenDifference('1e-5', '3e-5')).toBe('+0.00002')
  })
})

describe('numberingIn', () => {
  const config = {
    compose: { unknowns: { 担当: { shape: [3], choice: 4 }, 道順: { order: 5 }, 量: {} } },
  }

  it('順番か割り当てで求めた値の表の列を見分ける', () => {
    const all = numberingIn({ key: 'solution', unknown: null }, [config])
    const columns = ['番号', '担当', '担当_1', '道順 東', '担当者', '量']
    expect(columns.filter(all)).toEqual(['担当', '担当_1', '道順 東'])
    expect(numberingIn({ key: 'solution_1', unknown: '担当' }, [config])('月曜')).toBe(true)
    expect(numberingIn({ key: 'solution_3', unknown: '量' }, [config])('月曜')).toBe(false)
  })

  it('使う値の表では, 列の名前が同じでも番号とみなさない', () => {
    expect(numberingIn({ key: 'use_1', unknown: null }, [config])('担当')).toBe(false)
  })
})

describe('resultRows', () => {
  it('小さくする式の値, 守る式を破った量, 確認に使う値の順に, 名前でそろえる', () => {
    const first = results(
      evaluation(
        'terms',
        [],
        [
          { name: '費用', kind: '小さくする', value: 545.8, worst: null },
          { name: '需給', kind: '満たす', value: 0, worst: 0.001 },
        ],
      ),
      evaluation(
        'measures',
        ['費用', '費用_baseline', '費用_known'],
        [{ 費用: 545.8, 費用_baseline: 900, 費用_known: 545 }],
      ),
    )
    const second = results(
      evaluation('terms', [], [{ name: '費用', kind: '小さくする', value: 773.8, worst: null }]),
    )
    expect(resultRows([first, second, undefined])).toEqual([
      { name: '費用', note: '小さくする式の値', relative: true, values: [545.8, 773.8, null] },
      {
        name: '需給',
        note: '守る式を最も大きく破った量',
        relative: false,
        values: [0.001, null, null],
      },
      { name: '費用', note: '確認に使う値', relative: true, values: [545.8, null, null] },
    ])
  })
})

describe('alignTables', () => {
  it('同じ列は 1 回だけ出し, 違う列は 1 つ目の実験と違う値に印を付ける', () => {
    const [place, value] = alignTables([
      csvCells(parseCsv('場所,量\n東,4\n西,100\n')),
      csvCells(parseCsv('場所,量\n東,4.001\n西,80\n')),
    ])!
    expect(place).toMatchObject({ name: '場所', numeric: false, shared: true })
    // 列の一番大きい値に比べて十分小さい違いは, 計算の誤差とみなす
    expect(value).toMatchObject({
      name: '量',
      numeric: true,
      shared: false,
      differs: [
        [false, false],
        [false, true],
      ],
    })
  })

  it('順番か割り当ての番号は, 大きくても 1 つの違いを見逃さない', () => {
    const tables = [20000, 20001].map((value) => ({ columns: ['担当'], rows: [[value]] }))
    expect(alignTables(tables)![0]).toMatchObject({ numbering: false, shared: true })
    expect(alignTables(tables, () => true)![0]).toMatchObject({ numbering: true, shared: false })
  })

  it('列か行の数が違うか, 行が無ければそろえない', () => {
    const table = { columns: ['a'], rows: [[1]] }
    expect(alignTables([table, { columns: ['b'], rows: [[1]] }])).toBeNull()
    expect(alignTables([table, { columns: ['a'], rows: [[1], [2]] }])).toBeNull()
    expect(alignTables([{ columns: ['a'], rows: [] }])).toBeNull()
  })

  it('0 から数えた番号の列は, 1 から数える', () => {
    expect(
      evaluationCells(evaluation('solution', ['name', 'index'], [{ name: 'p', index: 0 }])),
    ).toEqual({ columns: ['name', '番号'], rows: [['p', 1]] })
  })

  it('書かせた文の列は, 実験の画面と同じ名前で出す', () => {
    const written = evaluation(
      'written_test',
      ['prompt', 'before', 'teacher_text'],
      [{ prompt: 'a', before: 'b', teacher_text: 'c' }],
    )
    expect(evaluationCells(written)).toEqual({
      columns: ['読ませた文', '学習する前に書いた文', 'teacher_text'],
      rows: [['a', 'b', 'c']],
    })
  })
})

describe('differenceText', () => {
  it('差に向きの符号を付け, 値には割合も添える', () => {
    expect(differenceText(3, 8)).toBe('+5')
    expect(differenceText(500, 400, true)).toBe('-100 (-20.0 %)')
  })

  it('計算の誤差だけの違いは 0 とし, 0 からの割合は言わない', () => {
    expect(differenceText(100, 100.001, true)).toBe('0')
    expect(differenceText(0, 2, true)).toBe('+2')
  })

  it('数でない値の差は言えない', () => {
    expect(differenceText('[2,3]', '[2,3,4]')).toBeNull()
    expect(differenceText(null, 1)).toBeNull()
  })
})
