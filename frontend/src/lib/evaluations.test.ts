import { describe, expect, it } from 'vitest'

import type { EvaluationValue, RunEvaluations, RunSummary } from '../api/client'
import {
  NO_COLUMNS,
  chooseColumns,
  collectColumns,
  columnText,
  diffTone,
  findColumn,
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

// 判定の表の相手 (バックエンドが相手の種類から決めた目印と見出しの呼び方, 実験の相手の名前)
const CONSTANT = {
  rival_key: 'constant-常に「…」を返すモデル',
  rival: '常に「…」を返すモデル',
  rival_name: '常に「関係しない」を返すモデル',
}
const CURRENT = { rival_key: 'current', rival: '今のやり方', rival_name: '今のやり方' }
const HEAD = {
  rival_key: 'head',
  rival: '学習済みの特徴の上に頭だけ学習したモデル',
  rival_name: '学習済みの特徴の上に頭だけ学習したモデル (backbone: openai/whisper-tiny)',
}
type Rival = typeof CURRENT

function rivalRun(rivals: Rival[], start = 100): RunEvaluations {
  const shared = value({
    evaluation: 'trivial_test',
    column: 'rows',
    value: 300,
    better: null,
    baseline: null,
  })
  const own = rivals.map((rival, index) =>
    value({
      evaluation: 'trivial_test',
      column: 'trivial_correct',
      value: start + index,
      better: null,
      baseline: null,
      ...rival,
    }),
  )
  return { values: [shared, ...own] }
}

describe('相手の数ごとの列', () => {
  it.each([1, 2, 3])('相手が %i 行でも全ての値を列にし, 相手の種類を見出しに添える', (count) => {
    const rivals = [CONSTANT, CURRENT, HEAD].slice(0, count)
    const run = rivalRun(rivals)
    const columns = collectColumns([run])
    expect(columns.map((column) => column.key)).toEqual([
      'trivial_test:rows',
      ...rivals.map((rival) => `trivial_test:trivial_correct@${rival.rival_key}`),
    ])
    // 列の名前から各相手の値を引ける
    columns.slice(1).forEach((column, index) => {
      expect(findValue(run, column.key)?.value).toBe(100 + index)
      expect(columnText(column)).toContain(`(${rivals[index]!.rival})`)
    })
    expect(columns[0]!.rival).toBeNull()
  })

  it('相手の数や順が違う実験どうしでも, 同じ相手は同じ列にする', () => {
    // 実験 A は常に同じ答えと頭だけ, 実験 B は今のやり方も持つ
    const a = rivalRun([CONSTANT, HEAD], 10)
    const b = rivalRun([CONSTANT, CURRENT, HEAD], 20)
    const columns = collectColumns([a, b])
    const head = columns.find((column) => column.rival === HEAD.rival)!
    expect(findValue(a, head.key)?.value).toBe(11)
    expect(findValue(b, head.key)?.value).toBe(22)
    const current = columns.find((column) => column.rival === CURRENT.rival)!
    expect(findValue(a, current.key)).toBeUndefined()
    // 相手が 1 行の古い実験の常に同じ答えの値も, 新しい実験と同じ列
    const old = rivalRun([{ ...CONSTANT, rival_name: '常に「7」を返すモデル' }], 5)
    expect(
      collectColumns([old, b]).filter((column) => column.rival === CONSTANT.rival),
    ).toHaveLength(1)
  })

  it('@ の付かない古い列の名前は, その列の最初の相手の列に読み替える', () => {
    const columns = collectColumns([rivalRun([CONSTANT, HEAD])])
    expect(findColumn(columns, 'trivial_test:trivial_correct')?.key).toBe(
      `trivial_test:trivial_correct@${CONSTANT.rival_key}`,
    )
    expect(chooseColumns(columns, ['trivial_test:trivial_correct'], 3)[0]?.rival).toBe(
      CONSTANT.rival,
    )
    expect(findColumn(columns, 'trivial_test:trivial_correct@before')).toBeUndefined()
  })

  it('絞り込みでも, 古い列の名前と列の名前だけの語を最初の相手の列に読み替える', () => {
    const run = rivalRun([CONSTANT, CURRENT, HEAD])
    const columns = collectColumns([run])
    const constant = `trivial_test:trivial_correct@${CONSTANT.rival_key}`
    for (const word of ['trivial_test:trivial_correct>5', 'TRIVIAL_CORRECT>5']) {
      const { filters, unresolved } = parseValueFilters(word, columns)
      expect(unresolved).toEqual([])
      expect(filters).toEqual([{ key: constant, op: '>', threshold: 5 }])
      expect(matchesValueFilters(run, filters)).toBe(true)
    }
    // 目印まで書いた語はその相手の列
    const { filters } = parseValueFilters('trivial_test:trivial_correct@head<=101', columns)
    expect(filters).toEqual([
      { key: 'trivial_test:trivial_correct@head', op: '<=', threshold: 101 },
    ])
    expect(matchesValueFilters(run, filters)).toBe(false)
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
