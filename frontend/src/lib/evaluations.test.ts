import { describe, expect, it } from 'vitest'

import type { EvaluationValue, RunEvaluations, RunSummary } from '../api/client'
import {
  NO_COLUMNS,
  chooseColumns,
  collectColumns,
  columnText,
  diffTone,
  findValue,
  initialDesc,
  matchesValueFilters,
  parseValueFilters,
  problemMetrics,
  readEvaluationSort,
  writeEvaluationSort,
} from './evaluations'

function value(patch: Partial<EvaluationValue>): EvaluationValue {
  return {
    evaluation: 'baseline_test',
    column: 'mae',
    value: 0.4,
    guard: false,
    diff: false,
    better: 'lower',
    baseline: '今のやり方',
    ...patch,
  }
}

const first: RunEvaluations = {
  values: [
    value({}),
    value({ column: 'mae_diff', value: -0.1, diff: true }),
    value({ evaluation: 'other', column: 'score', value: 3, better: null }),
  ],
  guard: { state: 'kept', dropped: [], unknown: [] },
}
const second: RunEvaluations = {
  values: [
    value({ evaluation: 'guard_test', column: 'acc', value: 0.9, guard: true, better: 'higher' }),
    value({ value: 0.6 }),
    value({ column: 'mae_diff', value: 0.1, diff: true }),
  ],
  guard: { state: 'dropped', dropped: ['guard_test: acc (差 -0.01)'], unknown: [] },
}

describe('collectColumns', () => {
  it('守る指標の表を先に, 評価の名前, 列の順で全ての実験の列を集める', () => {
    const columns = collectColumns([first, undefined, second])
    expect(columns.map((column) => column.key)).toEqual([
      'guard_test:acc',
      'baseline_test:mae',
      'baseline_test:mae_diff',
      'other:score',
    ])
    expect(columns[0]!.guard).toBe(true)
  })

  it('実験で向きが違う列は向きを分からないとする', () => {
    const flipped: RunEvaluations = { values: [value({ better: 'higher' })] }
    const [column] = collectColumns([first, flipped])
    expect(column!.better).toBeNull()
  })
})

// 判定の表の相手ごとの値 (相手の数だけ. 1 行目は番号を付けない)
const RIVALS = [
  '常に「関係しない」を返すモデル',
  '今のやり方',
  '既製の特徴の上に頭だけ学習したモデル (backbone: openai/whisper-tiny)',
]

function rivalRun(count: number, names: string[] = RIVALS): RunEvaluations {
  const shared = value({
    evaluation: 'trivial_test',
    column: 'rows',
    value: 300,
    better: null,
    baseline: null,
  })
  const rivals = names.slice(0, count).map((rival, index) =>
    value({
      evaluation: 'trivial_test',
      column: 'trivial_correct',
      value: 100 + index,
      better: null,
      baseline: null,
      rival: count > 1 ? rival : null,
      rival_index: index > 0 ? index + 1 : null,
    }),
  )
  return { values: [shared, ...rivals] }
}

describe('相手の数ごとの列', () => {
  it.each([1, 2, 3])('相手が %i 行でも全ての値を列にし, 相手の名前を見出しに添える', (count) => {
    const run = rivalRun(count)
    const columns = collectColumns([run])
    const keys = ['trivial_test:rows', 'trivial_test:trivial_correct']
    for (let index = 2; index <= count; index++) keys.push(`trivial_test:trivial_correct@${index}`)
    expect(columns.map((column) => column.key)).toEqual(keys)
    // 列の名前から各相手の値を引ける
    columns.slice(1).forEach((column, index) => {
      expect(findValue(run, column.key)?.value).toBe(100 + index)
      expect(column.rival).toBe(count > 1 ? RIVALS[index] : null)
    })
    // 名前の長い相手も見出しに出す
    if (count === 3) expect(columnText(columns[3]!)).toContain('openai/whisper-tiny')
    if (count === 1) expect(columnText(columns[1]!)).not.toContain('(')
  })

  it('実験で相手の名前が違う列は行の番号で呼ぶ', () => {
    const other = rivalRun(2, ['常に「関係する」を返すモデル', '今のやり方'])
    const columns = collectColumns([rivalRun(2), other])
    expect(columns.map((column) => column.rival)).toEqual([null, '相手 1', '今のやり方'])
  })
})

describe('chooseColumns', () => {
  const columns = collectColumns([first, second])
  it('選んだ列が無ければ先頭の列を上限まで', () => {
    expect(chooseColumns(columns, [], 2).map((column) => column.key)).toEqual([
      'guard_test:acc',
      'baseline_test:mae',
    ])
  })
  it('選んでいなければ, 守る指標の表を先にした並びのまま向きの分かる列を先に', () => {
    // 異常の検知の 1 行の表は行の数, 異常の行の数, K を先に持つ
    const anomaly = collectColumns([
      {
        values: [
          value({ evaluation: 'anomaly_test', column: 'rows', better: null }),
          value({ evaluation: 'anomaly_test', column: 'anomalies', better: null }),
          value({ evaluation: 'anomaly_test', column: 'k', better: null }),
          value({ evaluation: 'anomaly_test', column: 'precision_at_k', better: 'higher' }),
          value({ evaluation: 'anomaly_test', column: 'average_precision', better: 'higher' }),
          value({ evaluation: 'guard_test', column: 'n', better: null, guard: true }),
        ],
      },
    ])
    expect(chooseColumns(anomaly, [], 4).map((column) => column.key)).toEqual([
      'guard_test:n',
      'anomaly_test:precision_at_k',
      'anomaly_test:average_precision',
      'anomaly_test:rows',
    ])
    // 選んだ列は選んだ順のまま
    expect(chooseColumns(anomaly, ['anomaly_test:k'], 4).map((column) => column.key)).toEqual([
      'anomaly_test:k',
    ])
  })
  it('選んでいなければ, 問題の設定で選んだ指標の列を一番先に', () => {
    // 2 クラス分類の当たりと見逃しの表と, 単純な答えと比べた表 (accuracy は後ろの評価)
    const churn = collectColumns([
      {
        values: [
          value({ evaluation: 'outcomes_test', column: 'hit', better: 'higher' }),
          value({ evaluation: 'outcomes_test', column: 'miss', better: 'lower' }),
          value({ evaluation: 'trivial_test', column: 'accuracy', better: 'higher' }),
        ],
      },
    ])
    expect(chooseColumns(churn, [], 2, new Set(['accuracy'])).map((column) => column.key)).toEqual([
      'trivial_test:accuracy',
      'outcomes_test:hit',
    ])
    expect(chooseColumns(churn, [], 2).map((column) => column.key)).toEqual([
      'outcomes_test:hit',
      'outcomes_test:miss',
    ])
  })
  it('選んだ列のうち今ある列だけを, 重複を除いて選んだ順に', () => {
    const chosen = chooseColumns(columns, ['other:score', 'gone:x', 'other:score'], 3)
    expect(chosen.map((column) => column.key)).toEqual(['other:score'])
  })
  it('並べない目印だけなら並べず, 選んだ列が全て無くなったら先頭の列', () => {
    expect(chooseColumns(columns, [NO_COLUMNS], 3)).toEqual([])
    expect(chooseColumns(columns, ['gone:x'], 1).map((column) => column.key)).toEqual([
      'guard_test:acc',
    ])
  })
})

describe('problemMetrics', () => {
  it('判定が比べた指標を全ての実験から集める (判定の無い実験は飛ばす)', () => {
    const runs = [
      { verdict: { columns: [{ metric: 'accuracy' }] } },
      { verdict: null },
      { verdict: { columns: [{ metric: 'f1' }, { metric: 'accuracy' }] } },
    ] as unknown as Pick<RunSummary, 'verdict'>[]
    expect([...problemMetrics(runs)]).toEqual(['accuracy', 'f1'])
  })
})

describe('diffTone', () => {
  it('差の列を向きに合わせて良し悪しに分ける', () => {
    expect(diffTone(value({ diff: true, value: -0.1 }))).toBe('good')
    expect(diffTone(value({ diff: true, value: 0.1 }))).toBe('bad')
    expect(diffTone(value({ diff: true, value: 0.1, better: 'higher' }))).toBe('good')
    expect(diffTone(value({ diff: true, value: 0 }))).toBe('same')
  })
  it('計算の誤差の幅の差は同じとする', () => {
    expect(diffTone(value({ diff: true, value: 1e-17 }))).toBe('same')
    expect(diffTone(value({ diff: true, value: -1e-17 }))).toBe('same')
    expect(diffTone(value({ diff: true, value: 1e-6 }))).toBe('bad')
  })
  it('向きの分からない差, 差でない値, 値の無い差は色を付けない', () => {
    expect(diffTone(value({ diff: true, value: 0.1, better: null }))).toBeNull()
    expect(diffTone(value({ value: 0.1 }))).toBeNull()
    expect(diffTone(value({ diff: true, value: null }))).toBeNull()
  })
})

describe('initialDesc', () => {
  it('小さいほど良い列は小さい順, 他は大きい順から', () => {
    const columns = collectColumns([first])
    expect(initialDesc(columns[0])).toBe(false)
    expect(initialDesc(columns[2])).toBe(true)
  })
})

describe('parseValueFilters', () => {
  const columns = collectColumns([first, second])
  it('列と比べ方と数の語を値の絞り込みにし, 他は文字の語にする', () => {
    const { filters, words } = parseValueFilters('Adam mae<0.5 guard_test:ACC>=0.8 lr=0.1', columns)
    expect(filters).toEqual([
      { key: 'baseline_test:mae', op: '<', threshold: 0.5 },
      { key: 'guard_test:acc', op: '>=', threshold: 0.8 },
    ])
    expect(words).toEqual(['adam', 'lr=0.1'])
  })
  it('列に当たらない語は文字の語のまま', () => {
    const { filters, words, unresolved } = parseValueFilters('missing<1 mae<abc', columns)
    expect(filters).toEqual([])
    expect(words).toEqual(['missing<1', 'mae<abc'])
    expect(unresolved).toEqual(['missing<1'])
  })
  it('値で絞り込み, 値の無い実験は外す', () => {
    const { filters } = parseValueFilters('mae_diff<0', columns)
    expect(matchesValueFilters(first, filters)).toBe(true)
    expect(matchesValueFilters(second, filters)).toBe(false)
    expect(matchesValueFilters(undefined, filters)).toBe(false)
    expect(matchesValueFilters(undefined, [])).toBe(true)
  })
})

describe('readEvaluationSort と writeEvaluationSort', () => {
  it('評価の列の並べ替えを URL に書き, 他の値を残して読み戻す', () => {
    const params = new URLSearchParams('run=a&run=b&ev=x:acc')
    const desc = writeEvaluationSort(params, { key: 'x:acc', desc: true })
    expect(desc.toString()).toBe('run=a&run=b&ev=x%3Aacc&sort=ev%3Ax%3Aacc')
    expect(readEvaluationSort(desc)).toEqual({ key: 'x:acc', desc: true })
    const asc = writeEvaluationSort(desc, { key: 'x:loss', desc: false })
    expect(asc.get('desc')).toBe('0')
    expect(readEvaluationSort(asc)).toEqual({ key: 'x:loss', desc: false })
    // 元の URL は書き換えない
    expect(params.has('sort')).toBe(false)
  })
  it('評価の列でない並べ替えは読まない', () => {
    expect(readEvaluationSort(new URLSearchParams('sort=best'))).toBeNull()
    expect(readEvaluationSort(new URLSearchParams('sort=ev:'))).toBeNull()
    expect(readEvaluationSort(new URLSearchParams())).toBeNull()
  })
})
