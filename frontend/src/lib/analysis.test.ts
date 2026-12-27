import { describe, expect, it } from 'vitest'

import type { RunParams } from '../api/client'
import {
  groupByParam,
  metricDirection,
  metricOptions,
  metricValue,
  sensitivity,
  sharedErrors,
  unitGroups,
  varyingParams,
} from './analysis'

function run(id: string, params: RunParams['params'], best: number | null): RunParams {
  return {
    id,
    name: 'demo',
    started_at: '2026-11-13T01:00:00',
    status: 'completed',
    best: best === null ? null : { monitor: 'valid/acc', mode: 'max', epoch: 1, value: best },
    final_metrics: { 'valid/loss': best === null ? null : 1 - best },
    params,
    evaluations: [],
  }
}

const runs = [
  run('a', { lr: 0.1, opt: 'Adam', seed: 1 }, 0.8),
  run('b', { lr: 0.01, opt: 'Adam', seed: 1 }, 0.9),
  run('c', { lr: 0.01, opt: 'SGD', seed: 1, extra: true }, 0.85),
  run('d', { lr: 0.001, opt: 'SGD', seed: 1 }, null),
]

describe('analysis', () => {
  it('値が違う項目を, 全ての実験にある項目から返す', () => {
    expect(varyingParams(runs)).toEqual([
      { key: 'lr', numeric: true, values: 3, complete: true, noise: false },
      { key: 'opt', numeric: false, values: 2, complete: true, noise: false },
      { key: 'extra', numeric: false, values: 2, complete: false, noise: false },
    ])
  })

  it('結果の選択肢から学習率 (lr と lr_<名前>) を除く', () => {
    const named = {
      ...runs[0]!,
      final_metrics: { 'valid/loss': 0.2, lr: 0.1, lr_generator: 0.1, lr_discriminator: 0.1 },
    }
    expect(metricOptions([named]).map((option) => option.id)).toEqual(['best', 'final:valid/loss'])
  })

  it('ベストと最後の指標の選択肢は, 指標の名前で出す', () => {
    expect(metricOptions(runs.slice(0, 1))).toEqual([
      { id: 'best', label: 'ベスト (検証用の accuracy)' },
      { id: 'final:valid/loss', label: '最終 検証用の loss' },
    ])
  })

  it('ベストと最後の指標を取り出す', () => {
    expect(metricValue(runs[0]!, 'best')).toBe(0.8)
    expect(metricValue(runs[0]!, 'final:valid/loss')).toBeCloseTo(0.2)
    expect(metricValue(runs[3]!, 'best')).toBeNull()
  })

  it('指標の向きは監視する指標と名前から決める', () => {
    expect(metricDirection(runs, 'best')).toBe('max')
    expect(metricDirection(runs, 'final:valid/acc')).toBe('max')
    expect(metricDirection(runs, 'final:valid/loss')).toBe('min')
    expect(metricDirection(runs, 'final:valid/auc')).toBe('max')
    // 名前からの推測は学習曲線と同じ表 (fid は語として現れる場合だけ小さいほど良い)
    expect(metricDirection(runs, 'final:valid/fid')).toBe('min')
    expect(metricDirection(runs, 'final:valid/fidelity_acc')).toBe('max')
    // 並べる課題の指標は大きいほど良い
    expect(metricDirection(runs, 'final:valid/ndcg')).toBe('max')
    expect(metricDirection(runs, 'final:valid/recall_at_k')).toBe('max')
  })

  it('値ごとの最良値と平均を, 良い順に並べる', () => {
    const rows = groupByParam(runs, 'opt', 'best', 'max')
    expect(rows.map((row) => [row.value, row.count, row.best])).toEqual([
      ['Adam', 2, 0.9],
      ['SGD', 1, 0.85],
    ])
    expect(rows[0]?.mean).toBeCloseTo(0.85)

    // 小さいほど良い指標では最小値が最良
    const loss = groupByParam(runs, 'opt', 'final:valid/loss', 'min')
    expect(loss.map((row) => [row.value, row.best])).toEqual([
      ['Adam', expect.closeTo(0.1)],
      ['SGD', expect.closeTo(0.15)],
    ])
  })

  it('項目が無い実験と null と文字列の "null" を分ける', () => {
    const mixed = [
      run('x', { v: null }, 0.5),
      run('y', { v: 'null' }, 0.6),
      run('z', {}, 0.7),
      run('w', { v: 1 }, 0.8),
      run('u', { v: '1' }, 0.9),
    ]
    // 見た目は同じでも型が違う値は別のまとまり (良い順)
    expect(groupByParam(mixed, 'v', 'best', 'max').map((row) => row.value)).toEqual([
      '"1"',
      '1',
      '-',
      '"null"',
      'null',
    ])
    expect(groupByParam(mixed, 'v', 'best', 'max')).toHaveLength(5)
  })

  it('結果の動きが大きい項目から並べ, 一部の実験にしか無い項目は後ろにする', () => {
    const result = sensitivity(runs, varyingParams(runs), 'best', 'max')
    expect(result.map((item) => item.keys)).toEqual([['lr'], ['opt'], ['extra']])
    expect(result[0]?.spread).toBeCloseTo(0.1)
  })

  it('いつも同時に変えた項目と, 記録の設定をまとめて扱う', () => {
    const together = [
      run('a', { lr: 0.1, wd: 0, 'experiment.device': 'cpu' }, 0.8),
      run('b', { lr: 0.01, wd: 0.1, 'experiment.device': 'auto' }, 0.9),
    ]
    const params = varyingParams(together)
    expect(params.map((item) => [item.key, item.noise])).toEqual([
      ['lr', false],
      ['wd', false],
      ['experiment.device', true],
    ])
    // device も同じ分け方なので, 記録の設定と一緒にまとめる
    expect(sensitivity(together, params, 'best', 'max').map((item) => item.keys)).toEqual([
      ['lr', 'wd', 'experiment.device'],
    ])
  })

  it('一覧と比較の評価の値を結果として選べ, 評価の向きで並べる', () => {
    // 群の数を変えた群分けの実験 (全ての行の群の安定性. 大きいほど良い)
    const value = (ari: number | null) => ({
      evaluation: 'group_stability',
      column: 'ari',
      value: ari,
      guard: false,
      diff: false,
      better: 'higher' as const,
      baseline: null,
    })
    const grouped = [
      { ...run('k2', { 'group.k': 2 }, null), evaluations: [value(0.6)] },
      { ...run('k3', { 'group.k': 3 }, null), evaluations: [value(0.9)] },
      { ...run('k4', { 'group.k': 4 }, null), evaluations: [value(null)] },
      run('none', { 'group.k': 5 }, null),
    ]
    const options = metricOptions(grouped)
    expect(options).toContainEqual({
      id: 'eval:group_stability:ari',
      label: '評価 group_stability:ari (調整ランド指数 (ARI) の平均)',
    })
    expect(metricValue(grouped[1]!, 'eval:group_stability:ari')).toBe(0.9)
    expect(metricValue(grouped[2]!, 'eval:group_stability:ari')).toBeNull()
    expect(metricValue(grouped[3]!, 'eval:group_stability:ari')).toBeNull()
    expect(metricDirection(grouped, 'eval:group_stability:ari')).toBe('max')
    const rows = groupByParam(grouped, 'group.k', 'eval:group_stability:ari', 'max')
    expect(rows.map((row) => row.value)).toEqual(['3', '2'])
  })
})

describe('結果の値の単位', () => {
  const LOG = { name: '対数変換をかけた後の単位', key: 'log', scales: [] }
  const RAW = { name: '元の単位', key: '元の単位', scales: [] }
  const scaled = (scale: number) => ({
    name: '標準化をかけた後の単位',
    key: 'standardize',
    scales: [scale],
    scale_name: '標準偏差',
  })
  const counted = (
    id: string,
    target_unit: RunParams['target_unit'],
    best: number | null = 1,
    value_unit: RunParams['value_unit'] = RAW,
    monitor = 'valid/mae',
  ): RunParams => ({
    ...run(id, {}, best),
    best: best === null ? null : { monitor, mode: 'min', epoch: 1, value: best },
    target_unit,
    value_unit,
    evaluations: [
      { evaluation: 'target_errors_test', column: 'mae', value: 1, guard: false, diff: false },
    ],
  })
  /** 組の目印の代わりに, 名前と実験を並べる */
  const groups = (runs: RunParams[], metric: string) =>
    unitGroups(runs, metric).map(({ label, runs: same }) => [label, same.map((item) => item.id)])

  it('検証用の値の単位が違えば, 実験の多い単位から順に組を返し, 分からない実験は最後にする', () => {
    const mixed = [
      counted('a', LOG),
      counted('b', RAW),
      counted('c', RAW),
      counted('d', null),
      counted('e', LOG, null),
      counted('f', null),
      counted('g', null),
    ]
    // 結果の無い実験 (e) は件数に入れず, 単位の同じ組に入れる
    expect(groups(mixed, 'best')).toEqual([
      ['元の単位 (2 件)', ['b', 'c']],
      ['対数変換をかけた後の単位 (1 件)', ['a', 'e']],
      ['単位が分からない実験 (3 件)', ['d', 'f', 'g']],
    ])
    expect(unitGroups(mixed, 'best').map(({ unknown }) => unknown)).toEqual([false, false, true])
    // テスト用のずれは, どの実験も元の単位で数えている
    expect(groups(mixed, 'eval:target_errors_test:mae')).toEqual([])
  })

  it('標準偏差の違う標準化は分け, ほとんど同じか, 単位の分からない実験だけなら分けない', () => {
    expect(groups([counted('a', scaled(100)), counted('b', scaled(200))], 'best')).toEqual([
      ['標準化をかけた後の単位 (標準偏差 約 100) (1 件)', ['a']],
      ['標準化をかけた後の単位 (標準偏差 約 200) (1 件)', ['b']],
    ])
    expect(groups([counted('a', scaled(100)), counted('b', scaled(101))], 'best')).toEqual([])
    expect(groups([counted('a', null), counted('b', null)], 'best')).toEqual([])
  })

  it('クラスを当てる実験と, 正解率のように単位の無い指標では分けない', () => {
    const mixed = [counted('a', RAW), counted('b', LOG), counted('c', null)]
    expect(groups(mixed, 'best')).toHaveLength(3)
    expect(groups(mixed, 'final:valid/loss')).toHaveLength(3)
    expect(
      groups(
        mixed.map((item) => ({ ...item, final_metrics: { 'valid/accuracy': 0.9 } })),
        'final:valid/accuracy',
      ),
    ).toEqual([])
    const accuracy = ['a', 'b'].map((id) =>
      counted(id, id === 'a' ? RAW : null, 1, RAW, 'valid/f1'),
    )
    expect(groups(accuracy, 'best')).toEqual([])
    const known: RunParams = { ...counted('d', null), target_kind: 'class' }
    expect(groups([...mixed, known], 'best')).toEqual([])
    expect(groups([...mixed, known], 'final:valid/loss')).toEqual([])
    // テスト用のずれは, クラスを当てるとみなした実験でも単位で分ける
    const errors = [counted('a', RAW), counted('b', RAW, 1, LOG), known]
    expect(groups(errors, 'eval:target_errors_test:mae')).toHaveLength(2)
  })

  it('分けずに比べられるテスト用のずれは, 2 つ以上の実験の単位が全て分かってそろうときだけ返す', () => {
    const shared = (...runs: RunParams[]) => sharedErrors(runs, metricOptions(runs))?.id
    const mae = 'eval:target_errors_test:mae'
    expect(shared(counted('a', LOG), counted('b', RAW))).toBe(mae)
    expect(shared(counted('a', LOG))).toBeUndefined()
    expect(shared(counted('a', LOG), counted('b', RAW), counted('c', LOG, 1, LOG))).toBeUndefined()
    expect(shared(counted('a', LOG), counted('b', RAW), counted('c', LOG, 1, null))).toBeUndefined()
  })
})
