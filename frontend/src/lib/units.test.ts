import { describe, expect, it } from 'vitest'

import type { BestValue, RunSummary, ValueUnit } from '../api/client'
import type { NamedRun } from './evaluations'
import { changedUnit, chooseBest, groupByUnit, mixedUnits, targetNote, unitLabels } from './units'

const RAW: ValueUnit = { name: '元の単位', key: '元の単位', scales: [] }
const LOG: ValueUnit = { name: '対数変換をかけた後の単位', key: 'log', scales: [] }
const REBUILT: ValueUnit = { name: '前処理で作り直した値の単位', key: 'made', scales: [] }

/** 標準化をかけた後の単位 (scales は標準偏差) */
function scaled(...scales: number[]): ValueUnit {
  return { name: '標準化をかけた後の単位', key: 'standardize', scales, scale_name: '標準偏差' }
}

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

/** 検証用の値とテスト用のずれの単位を持つ実験 (test が undefined ならテスト用のずれが無い) */
function trained(target: ValueUnit | null, test?: ValueUnit | null): NamedRun {
  const values = [{ evaluation: 'target_errors_test', column: 'mae', value: 1 }]
  return {
    name: 'demo',
    best: { monitor: 'valid/mae', mode: 'min', epoch: 1, value: 1 },
    target_unit: target,
    evaluations: test === undefined ? null : { values: values as never, value_unit: test },
  }
}

describe('groupByUnit', () => {
  const sizes = (units: (ValueUnit | null)[]) =>
    groupByUnit(units, (unit) => unit).map(({ label, runs }) => [label, runs.length])

  it('手順が違えば分け, 単位の分からない実験は入れない', () => {
    expect(sizes([RAW, LOG, null, RAW])).toEqual([
      ['元の単位', 2],
      ['対数変換をかけた後の単位', 1],
    ])
  })

  it('標準偏差の違いが 2% 以内なら同じ単位とし, それより違えば標準偏差を添えて分ける', () => {
    expect(sizes([scaled(2012), scaled(2050), scaled(2031)])).toEqual([
      ['標準化をかけた後の単位', 3],
    ])
    expect(sizes([scaled(2012), scaled(2060)])).toEqual([
      ['標準化をかけた後の単位 (標準偏差 約 2010)', 1],
      ['標準化をかけた後の単位 (標準偏差 約 2060)', 1],
    ])
  })

  it('少しずつ違う標準偏差がつながっていても, 両端が 2% より違えば分ける', () => {
    const units = [scaled(103), scaled(100), scaled(101.5)]
    expect(sizes(units).map(([, count]) => count)).toEqual([2, 1])
    expect(sizes([...units].reverse())).toEqual(sizes(units))
  })

  it('正解の列が複数なら, どの列の標準偏差も近いときだけ同じ単位にする', () => {
    expect(sizes([scaled(10, 200), scaled(10.1, 201)])).toHaveLength(1)
    expect(sizes([scaled(10, 200), scaled(10.1, 300)])).toEqual([
      ['標準化をかけた後の単位 その 1', 1],
      ['標準化をかけた後の単位 その 2', 1],
    ])
  })

  it('名前が同じで作り直し方の違う単位は, 割る数が同じでも番号で見分ける', () => {
    for (const scales of [[], [200]]) {
      const units = ['one', 'other'].map((key) => ({ ...REBUILT, key, scales }))
      const groups = groupByUnit(units, (unit) => unit)
      expect(groups.map((group) => group.label)).toEqual([
        '前処理で作り直した値の単位 その 1',
        '前処理で作り直した値の単位 その 2',
      ])
      expect(new Set(groups.map((group) => group.id)).size).toBe(2)
    }
  })
})

describe('mixedUnits', () => {
  it('違う単位か, 単位の分からない実験が混ざる名前だけを返す', () => {
    const other = { ...trained(LOG), name: 'other' }
    expect(mixedUnits([trained(RAW), trained(RAW), other], 'target').size).toBe(0)
    expect([...mixedUnits([trained(RAW), trained(LOG), other], 'target').keys()]).toEqual(['demo'])
    expect([...mixedUnits([trained(RAW), trained(null), other], 'target').keys()]).toEqual(['demo'])
    // どの実験の単位も分からなければ, 知らせない
    expect(mixedUnits([trained(null), trained(null)], 'target').size).toBe(0)
  })

  it('検証用の値もテスト用の値も無い実験は, 単位が分からなくても数えない', () => {
    const empty: NamedRun = { name: 'demo', best: null, evaluations: { values: [] } }
    expect(mixedUnits([trained(RAW, RAW), empty], 'target').size).toBe(0)
    expect(mixedUnits([trained(RAW, RAW), empty], 'test').size).toBe(0)
    expect(mixedUnits([trained(RAW, RAW), trained(RAW, null)], 'test').size).toBe(1)
  })

  it('混ざっている実験だけに名前を付け, 分からなければ null にする', () => {
    const runs = [trained(RAW), trained(LOG), trained(null), { ...trained(RAW), name: 'other' }]
    const labels = unitLabels(mixedUnits(runs, 'target'))
    expect(runs.map((item) => labels.get(item))).toEqual([
      '元の単位',
      '対数変換をかけた後の単位',
      null,
      undefined,
    ])
  })
})

describe('chooseBest', () => {
  it('単位が同じか, どの実験の単位も分からなければ, 一番良い実験を選ぶ', () => {
    for (const unit of [RAW, LOG, null]) {
      const runs = [run('a', 3, unit), run('b', 2, unit), run('c', null, unit)]
      expect(chooseBest(runs, runs[0])).toEqual({
        name: 'demo',
        run: runs[1],
        mixed: false,
        unknown: 0,
      })
    }
  })

  it('正解率のように単位の無い指標では, 単位が違うか分からなくても, 大きい実験を選ぶ', () => {
    const high = (id: string, value: number, unit: ValueUnit | null) =>
      run(id, null, unit, { best: { monitor: 'valid/accuracy', mode: 'max', epoch: 1, value } })
    for (const unit of [null, RAW, REBUILT]) {
      const runs = [high('a', 0.8, RAW), high('b', 0.9, unit)]
      expect(chooseBest(runs, runs[0]).run?.id).toBe('b')
      expect(mixedUnits(runs, 'target').size).toBe(0)
    }
  })

  it('単位が違えば選ばず, 名前か指標の違う実験の単位は見ない', () => {
    const runs = [run('a', 500, RAW), run('b', 0.2, LOG)]
    expect(chooseBest(runs, runs[0])).toEqual({ name: 'demo', mixed: true, unknown: 0 })
    const other = run('b', 0.2, LOG, { name: 'other' })
    expect(chooseBest([runs[0]!, other], runs[0]).run?.id).toBe('a')
    const loss = run('b', 0.2, LOG, {
      best: { monitor: 'valid/loss', mode: 'min', epoch: 1, value: 0.2 },
    })
    expect(chooseBest([runs[0]!, loss], runs[0]).run?.id).toBe('a')
  })

  it('標準偏差が 2% 以内の違いなら選び, それより違えば選ばない', () => {
    const near = [run('a', 0.8, scaled(2012)), run('b', 0.7, scaled(2019))]
    expect(chooseBest(near, near[0]).run?.id).toBe('b')
    const far = [run('a', 0.8, scaled(2012)), run('b', 0.7, scaled(2300))]
    expect(chooseBest(far, far[0]).mixed).toBe(true)
  })

  it('単位の分からない実験は, 値が一番小さくても選ばずに数える', () => {
    const runs = [run('a', 500, RAW), run('b', 0.2), run('c', 480, RAW)]
    expect(chooseBest(runs, runs[0])).toEqual({
      name: 'demo',
      run: runs[2],
      mixed: false,
      unknown: 1,
    })
  })

  it('途中で止めた分類の実験だけに単位が付いていても, 値の良い実験を選ぶ', () => {
    // 0 と 1 の数の目的変数では, 終えた実験だけが問題の設定から分類だと分かる
    for (const [monitor, mode] of [
      ['valid/loss', 'min'],
      ['valid/accuracy', 'max'],
    ] as const) {
      const [good, bad] = mode === 'min' ? [0.2, 0.9] : [0.9, 0.2]
      const at = (id: string, value: number, extra: Partial<RunSummary>) =>
        run(id, null, null, { best: { monitor, mode, epoch: 1, value }, ...extra })
      const done = at('done', good, { target_kind: 'class' })
      const stopped = at('stopped', bad, { target_unit: RAW })
      for (const runs of [
        [done, stopped],
        [stopped, done],
      ]) {
        expect(chooseBest(runs, runs[0])).toEqual({
          name: 'demo',
          run: done,
          mixed: false,
          unknown: 0,
        })
        expect(mixedUnits(runs, 'target').size).toBe(0)
      }
    }
  })

  it('クラスを当てる実験かは, 指標の違う実験や一覧に並べていない実験からも見る', () => {
    const accuracy = { monitor: 'valid/accuracy', mode: 'max', epoch: 1, value: 0.9 } as const
    const done = run('done', null, null, { target_kind: 'class', best: accuracy })
    const runs = [run('a', 0.3, RAW), run('b', 0.2)]
    expect(chooseBest(runs, runs[0]).run?.id).toBe('a')
    expect(chooseBest([...runs, done], runs[0]).run?.id).toBe('b')
    expect(mixedUnits(runs, 'target').size).toBe(1)
    expect(mixedUnits(runs, 'target', [...runs, done]).size).toBe(0)
    // 名前の違う実験は, 別の問題なので見ない
    const other = { ...done, name: 'other' }
    expect(chooseBest([...runs, other], runs[0]).run?.id).toBe('a')
    expect(mixedUnits(runs, 'target', [...runs, other]).size).toBe(1)
  })

  it('番号に変えた目的変数でも, 数を当てると分かる実験があれば単位を見る', () => {
    const guessed = run('a', 0.2, REBUILT, { target_kind: 'class' })
    const other = run('b', 0.3, LOG)
    expect(chooseBest([guessed, other], guessed).mixed).toBe(false)
    const known = run('b', 0.3, LOG, { target_kind: 'value' })
    expect(chooseBest([guessed, known], guessed).mixed).toBe(true)
  })

  it('クラスを当てるとみなした実験でも, テスト用のずれがあればその単位は見る', () => {
    const runs = [trained(REBUILT, REBUILT), trained(RAW, RAW)].map((item): NamedRun => ({
      ...item,
      target_kind: 'class',
    }))
    expect(mixedUnits(runs, 'target').size).toBe(0)
    expect(mixedUnits(runs, 'test').size).toBe(1)
  })

  it('実験が無ければ何も選ばない', () => {
    const none = { name: undefined, run: undefined, mixed: false, unknown: 0 }
    expect(chooseBest([], undefined)).toEqual(none)
  })
})

describe('targetNote', () => {
  const STEPS = '目的変数にかけた前処理 (対数変換など) が違う実験が混ざっています。'
  const SCALES = '目的変数の前処理に使った標準偏差が違う実験が混ざっています。'
  const UNKNOWN = '検証用の値の単位が分からない実験が混ざっています。'
  const SHARED =
    'テスト用のずれは元の単位でそろっているので、どの実験が良いかはテスト用の値で比べてください。'
  const BADGE = '「テスト用のずれは〜」のバッジが同じ実験どうしを、テスト用の値で比べてください。'
  const MIXED = `テスト用のずれも実験によって単位が違うので、${BADGE}`
  const PARTLY = `テスト用のずれも単位の分からない実験があるので、${BADGE}`
  const NO_PAIR = 'テスト用のずれも、単位が同じと分かる実験はまだありません。'
  const AGAIN =
    '前のバージョンで書き出した学習のプロジェクトなら、問題の設定の段階で書き出し直してから学習し直すと、テスト用のずれが元の単位でそろいます。部品を組み合わせて作ったプロジェクトでは元の単位に戻らないので、比べたい実験の目的変数の前処理をそろえて学習し直してください。'
  const LOST =
    '「テスト用のずれの単位は不明」の実験どうしは、単位が同じとは限らないので比べられません。'
  const VALID = '検証用の値は、単位が同じ実験どうしで比べてください。'
  const ORDER = '大小を比べられません。'

  /** 理由の 1 文目と, 比べ方の文 */
  function note(...runs: NamedRun[]) {
    const mix = mixedUnits(runs, 'target').get('demo')
    const text = mix ? targetNote(mix, runs) : ''
    const end = text.lastIndexOf(ORDER) + ORDER.length
    return [text.slice(0, text.indexOf('。') + 1), text.slice(end)]
  }

  it('テスト用のずれの単位がそろっていれば, テスト用の値で比べるように案内する', () => {
    expect(note(trained(RAW, RAW), trained(LOG, RAW))).toEqual([STEPS, SHARED])
    expect(note(trained(RAW, RAW), trained(LOG, RAW), trained(LOG))).toEqual([STEPS, SHARED])
  })

  it('前と今の学習のスクリプトの実験が混ざるときは, バッジの単位で比べるように案内する', () => {
    const runs = [trained(RAW, RAW), trained(LOG, RAW), trained(RAW, RAW), trained(LOG, LOG)]
    expect(note(...runs)).toEqual([STEPS, MIXED])
  })

  it('テスト用のずれの単位が分からない実験があれば, そろっているとは言わない', () => {
    const runs = [trained(RAW, RAW), trained(LOG, RAW), trained(null, null)]
    expect(note(...runs)).toEqual([STEPS, PARTLY])
    // 不明の実験が 2 つ以上あれば, バッジが同じでも比べられないと伝える
    expect(note(...runs, trained(null, null))).toEqual([STEPS, `${PARTLY}${LOST}`])
  })

  it('テスト用のずれで比べられる組が無ければ, 学習し直すとそろう場合だけ, そう伝える', () => {
    expect(note(trained(RAW, RAW), trained(LOG, LOG))).toEqual([STEPS, `${NO_PAIR}${AGAIN}`])
    // 作り直した値は, 学習し直しても元の単位に戻らない
    expect(note(trained(RAW, RAW), trained(REBUILT, REBUILT))).toEqual([STEPS, NO_PAIR])
    expect(note(trained(RAW, RAW), trained(LOG, null))).toEqual([STEPS, NO_PAIR])
  })

  it('テスト用のずれが 1 件までなら, 検証用の値の比べ方だけを伝える', () => {
    expect(note(trained(RAW), trained(LOG))).toEqual([STEPS, VALID])
    expect(note(trained(RAW, RAW), trained(LOG))).toEqual([STEPS, VALID])
  })

  it('標準偏差だけが違うときは, 前処理が違うとは言わない', () => {
    const rows = 'テスト用の行が違う実験どうしでは、行の違いによる差も入ります。'
    const scales = [trained(scaled(10), RAW), trained(scaled(20), RAW)]
    expect(note(...scales)).toEqual([SCALES, `${SHARED}${rows}`])
    expect(note(...scales, trained(scaled(10), scaled(10)))).toEqual([SCALES, `${MIXED}${rows}`])
    expect(note(...scales, trained(RAW, RAW))).toEqual([STEPS, SHARED])
  })

  it('単位の分からない実験だけが混ざるときは, その実験だけが比べられないと伝える', () => {
    expect(note(trained(RAW, RAW), trained(RAW, RAW), trained(null))).toEqual([UNKNOWN, ''])
    expect(note(trained(RAW), trained(null))).toEqual([UNKNOWN, ''])
    expect(note(trained(RAW, RAW), trained(null, RAW))).toEqual([
      UNKNOWN,
      'テスト用のずれは元の単位でそろっているので、テスト用の値なら比べられます。',
    ])
    expect(note(trained(RAW, RAW), trained(RAW, RAW), trained(null, null))).toEqual([
      UNKNOWN,
      PARTLY,
    ])
  })

  it('ベストを選ぶ画面では, 選ばなかったか, 除いて選んだことも伝える', () => {
    const texts = [
      [run('a', 500, RAW), run('b', 0.2, LOG)],
      [run('a', 500, RAW), run('b', 0.2)],
    ].map((runs) =>
      targetNote(mixedUnits(runs, 'target').get('demo')!, runs, chooseBest(runs, runs[0])),
    )
    expect(texts[0]).toContain('そのため、ベストは選んでいません。')
    expect(texts[1]).toContain('ベストは、単位の分かる実験から選んでいます。')
  })
})

describe('changedUnit', () => {
  it('検証用の値が元の単位と違うときだけ名前を返す', () => {
    expect(changedUnit(trained(LOG))).toBe('対数変換をかけた後の単位')
    expect(changedUnit(trained(RAW))).toBeNull()
    expect(changedUnit(trained(null))).toBeNull()
    expect(changedUnit({ ...trained(LOG), best: null })).toBeNull()
  })

  it('クラスを当てる実験と, 正解率のように単位の無い指標では返さない', () => {
    expect(changedUnit({ ...trained(REBUILT), target_kind: 'class' })).toBeNull()
    const best: BestValue = { monitor: 'valid/accuracy', mode: 'max', epoch: 1, value: 0.9 }
    expect(changedUnit({ ...trained(REBUILT), best })).toBeNull()
  })
})
