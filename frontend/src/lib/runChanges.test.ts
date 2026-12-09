import { describe, expect, it } from 'vitest'

import type { RunSummary } from '../api/client'
import {
  changesBetween,
  derivedText,
  runTitle,
  stepText,
  suggestedTitle,
  TITLE_LIMIT,
} from './runChanges'

/** 傘の段の実験 (入力の列, モデルの定義の sha256, config の差分を変えられる) */
function run(
  id: string,
  started: string,
  features: string[] | null,
  sha = 'a'.repeat(64),
  diff: Record<string, unknown> = {},
  status = 'completed',
): RunSummary {
  return {
    id,
    name: 'umbrella_classification',
    status,
    started_at: started,
    diff,
    model: { name: 'model', path: 'models/model.yaml', sha256: sha, origin_known: true },
    inputs: features && {
      features,
      steps: [
        {
          op: 'drop_columns',
          columns: ['date', 'cloud'].filter((name) => !features.includes(name)),
        },
        { op: 'standardize', columns: [] },
      ],
    },
  } as unknown as RunSummary
}

const FIRST = run('u/2026-12-08/21-51-11', '2026-12-08T21:51:11', ['temp_mean', 'humidity'])
const RAIN = run(
  'u/2026-12-08/22-02-03',
  '2026-12-08T22:02:03',
  ['temp_mean', 'rain', 'humidity'],
  'b'.repeat(64),
)

describe('実験の違いと名前の案', () => {
  it('入れた列を言葉にし, 列に合わせて変わったモデルの定義は名前の案に入れない', () => {
    expect(changesBetween(FIRST, RAIN).map((change) => change.text)).toEqual([
      'rain の列を足した',
      'モデルの定義を変えた',
    ])
    expect(suggestedTitle(RAIN, [FIRST, RAIN])).toBe('rain の列を足した')
    // 最初の実験は比べる前の実験が無い
    expect(suggestedTitle(FIRST, [FIRST, RAIN])).toBeNull()
  })

  it('列が同じなら, config の差分とモデルの定義の違いを名前の案にする', () => {
    const lr = run(
      'u/2026-12-08/23-00-00',
      '2026-12-08T23:00:00',
      RAIN.inputs!.features!,
      'c'.repeat(64),
      {
        'optimizer.params.lr': 0.01,
      },
    )
    expect(suggestedTitle(lr, [FIRST, RAIN, lr])).toBe(
      'モデルの定義を変えた、optimizer.params.lr を 0.01 にした',
    )
  })

  it('付けた名前を名前の案より先に使う', () => {
    const note = { title: '雨の量を足した', note: '', tags: [], starred: false }
    expect(runTitle(RAIN, [FIRST, RAIN], note)).toEqual({
      text: '雨の量を足した',
      suggested: false,
    })
    expect(runTitle(RAIN, [FIRST, RAIN], undefined)).toEqual({
      text: 'rain の列を足した',
      suggested: true,
    })
  })

  it('外した列と default に戻した項目を言葉にする', () => {
    const back = run(
      'u/2026-12-09/01-00-00',
      '2026-12-09T01:00:00',
      ['temp_mean', 'humidity'],
      'a'.repeat(64),
    )
    const lr = { ...RAIN, diff: { 'optimizer.params.lr': 0.01 } } as RunSummary
    expect(changesBetween(lr, back).map((change) => change.text)).toEqual([
      'rain の列を外した',
      'モデルの定義を変えた',
      'optimizer.params.lr を default に戻した',
    ])
  })

  it('失敗した実験は前の実験にしない', () => {
    const failed = run(
      'u/2026-12-08/22-00-00',
      '2026-12-08T22:00:00',
      null,
      'a'.repeat(64),
      {},
      'failed',
    )
    expect(suggestedTitle(RAIN, [FIRST, failed, RAIN])).toBe('rain の列を足した')
  })

  it('名前の案を名前の上限に収める', () => {
    const many = Array.from({ length: 20 }, (_, index) => `column_${index}`)
    const wide = run('u/2026-12-09/02-00-00', '2026-12-09T02:00:00', [
      ...FIRST.inputs!.features!,
      ...many,
    ])
    const title = suggestedTitle(wide, [FIRST, wide])!
    expect(title.length).toBe(TITLE_LIMIT)
    expect(title.endsWith('…')).toBe(true)
    const long = run(
      'u/2026-12-09/03-00-00',
      '2026-12-09T03:00:00',
      RAIN.inputs!.features!,
      'c'.repeat(64),
      {
        'data.columns': 'x'.repeat(50),
      },
    )
    // 2 つ目の違いが入らなければ落とす
    expect(suggestedTitle(long, [FIRST, RAIN, long])).toBe('モデルの定義を変えた')
  })

  it('入力の分からない実験は列と手順を比べない', () => {
    const unknown = run('u/2026-12-09/00-00-00', '2026-12-09T00:00:00', null, 'b'.repeat(64))
    expect(changesBetween(RAIN, unknown)).toEqual([])
  })

  it('手順を日本語の名前と列で書く', () => {
    expect(stepText({ op: 'drop_columns', columns: ['date', 'cloud'] })).toBe(
      '列の削除 (date、cloud)',
    )
    expect(stepText({ op: 'lead', columns: [] })).toBe('lead')
  })
})

type Reading = NonNullable<NonNullable<RunSummary['inputs']>['reading']>

/** 傘の段の読み方 (傘を持っていくのは rain が value 以上の日) */
function reading(value: unknown, options: Record<string, unknown> = {}): Reading {
  return {
    loader: 'csv',
    options: {
      data_start: 6,
      derive: [{ name: 'umbrella', column: 'rain', compare: '>=', value }],
      time_column: 'date',
      ...options,
    },
  }
}

/** 読み方と削除する列を変えた実験 */
function withReading(
  id: string,
  started: string,
  read: Reading | null,
  dropped = ['temp_max', 'rain', 'cloud'],
): RunSummary {
  const base = run(id, started, ['temp_mean', 'humidity'])
  return {
    ...base,
    inputs: {
      features: ['temp_mean', 'humidity'],
      steps: [
        { op: 'drop_columns', columns: dropped },
        { op: 'standardize', columns: [] },
      ],
      reading: read,
    },
  } as RunSummary
}

const ONE_MM = withReading('u/2026-12-09/08-33-47', '2026-12-09T08:33:47', reading('1'))
const FIVE_MM = withReading('u/2026-12-09/08-40-42', '2026-12-09T08:40:42', reading('5'), [
  'temp_max',
  'cloud',
  'rain',
])

describe('データの読み方の違い', () => {
  it('目的変数の作り方の違いを条件の言葉で書き, 列の削除の並び順だけの違いは数えない', () => {
    expect(changesBetween(ONE_MM, FIVE_MM)).toEqual([
      { kind: 'reading', text: 'umbrella の作り方を、rain が 1 以上から 5 以上に変えた' },
    ])
    expect(suggestedTitle(FIVE_MM, [ONE_MM, FIVE_MM])).toBe(
      'umbrella の作り方を、rain が 1 以上から 5 以上に変えた',
    )
  })

  it('元の列も変えたときは, 両方の条件を書く', () => {
    const sunny = withReading('u/2026-12-09/09-00-00', '2026-12-09T09:00:00', {
      loader: 'csv',
      options: {
        ...reading('1').options,
        derive: [{ name: 'umbrella', column: 'sunshine', compare: '<', value: 2 }],
      },
    })
    expect(changesBetween(ONE_MM, sunny).map((change) => change.text)).toEqual([
      'umbrella の作り方を、rain が 1 以上から sunshine が 2 未満に変えた',
    ])
  })

  it('作る列の他の設定の違いは, データの読み方を変えたとまとめる', () => {
    const shifted = withReading(
      'u/2026-12-09/09-00-00',
      '2026-12-09T09:00:00',
      reading('1', { data_start: 7 }),
    )
    expect(changesBetween(ONE_MM, shifted).map((change) => change.text)).toEqual([
      'データの読み方を変えた',
    ])
    // 作る列を外したときも同じ
    const plain = withReading('u/2026-12-09/09-10-00', '2026-12-09T09:10:00', {
      loader: 'csv',
      options: { data_start: 6, time_column: 'date' },
    })
    expect(changesBetween(ONE_MM, plain).map((change) => change.text)).toEqual([
      'データの読み方を変えた',
    ])
  })

  it('設定の書いた順が違うだけなら違いにしない', () => {
    const { derive, ...rest } = reading('1').options
    const reordered = withReading('u/2026-12-09/09-00-00', '2026-12-09T09:00:00', {
      loader: 'csv',
      options: {
        derive: [{ value: '1', compare: '>=', column: 'rain', name: 'umbrella' }],
        ...rest,
      },
    })
    expect(derive).toHaveLength(1)
    expect(changesBetween(ONE_MM, reordered)).toEqual([])
  })

  it('読み方を記録していない前の実験とは, 読み方を比べない', () => {
    const old = withReading('u/2026-12-09/08-00-00', '2026-12-09T08:00:00', null)
    expect(changesBetween(old, FIVE_MM)).toEqual([])
    expect(changesBetween(FIVE_MM, old)).toEqual([])
  })

  it('条件から作った列を 1 行で書く', () => {
    expect(derivedText(reading('1'))).toBe('umbrella (rain が 1 以上)')
    expect(
      derivedText({
        loader: 'csv',
        options: { derive: { name: 'dry', column: 'rain', compare: 'isna' } },
      }),
    ).toBe('dry (rain が欠損)')
    expect(derivedText({ loader: 'csv', options: {} })).toBe('なし')
  })
})
