import { describe, expect, it } from 'vitest'

import type { RunSummary } from '../api/client'
import {
  changesBetween,
  cutTitle,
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
        'optimizer.params.lr': { default: 0.001, experiment: 0.01 },
      },
    )
    expect(suggestedTitle(lr, [FIRST, RAIN, lr])).toBe('モデルの定義を変えた、学習率を 0.01 にした')
  })

  it('変えた設定を言う文でも, 数と同じ見た目の文字列は引用符で囲む', () => {
    const before = run('u/2026-12-09/01-00-00', '2026-12-09T01:00:00', null)
    const after = run('u/2026-12-09/02-00-00', '2026-12-09T02:00:00', null, undefined, {
      'optimizer.params.lr': { default: 0.001, experiment: '1' },
    })
    expect(changesBetween(before, after).map((change) => change.text)).toEqual([
      '学習率を "1" にした',
    ])
  })

  it('config の差分は diff.yaml の実験の値で比べ, 項目の名前で書く', () => {
    const adam = run('u/2026-12-09/03-00-00', '2026-12-09T03:00:00', null, undefined, {
      'experiment.name': { default: 'u', experiment: 'u_adam' },
    })
    const sgd = run('u/2026-12-09/04-00-00', '2026-12-09T04:00:00', null, undefined, {
      'experiment.name': { default: 'u', experiment: 'u_sgd' },
      'optimizer.name': { default: 'Adam', experiment: 'SGD' },
      'optimizer.params.momentum': { default: '<未定義>', experiment: 0.9 },
      'model.depth': { default: 2, experiment: 4 },
      'trainer.eval_train': { default: false, experiment: true },
    })
    // 実験の名前は比べず, 名前の無い項目はキーのまま書く. 真偽値は「する」「しない」
    expect(changesBetween(adam, sgd).map((change) => change.text)).toEqual([
      'model.depth を 4 にした',
      'Optimizer の種類を SGD にした',
      'モメンタムの係数を 0.9 にした',
      '学習後の学習データの再評価を「する」にした',
    ])
    // 差分に無い項目は既定の値に戻したと 1 つの文にまとめ (3 つ以上は最初の項目と数), default にしか無い項目
    // (<未定義>) は指定をやめたと書く
    const back = run('u/2026-12-09/05-00-00', '2026-12-09T05:00:00', null, undefined, {
      'optimizer.params.momentum': { default: 0.9, experiment: '<未定義>' },
      'data.source': { default: 'raw.csv', experiment: '' },
    })
    expect(changesBetween(sgd, back).map((change) => change.text)).toEqual([
      'data.source を "" にした',
      'model.depth など 3 項目を既定の値に戻した',
      'モメンタムの係数の指定をやめた',
    ])
  })

  describe('式を組み立てた課題の数', () => {
    /** 学習の設定の差分だけが違う, 2 つの実験の違い */
    const texts = (before: Record<string, unknown>, after: Record<string, unknown>) =>
      changesBetween(
        run('u/2026-12-09/01-00-00', '2026-12-09T01:00:00', null, undefined, before),
        run('u/2026-12-09/02-00-00', '2026-12-09T02:00:00', null, undefined, after),
      ).map((change) => change.text)
    const price = { default: [2, 3, 5, 4, 6], experiment: [2, 3, 5, 8, 6] }
    const demand = { default: 'sum(出力) / 150 == 1', experiment: 'sum(出力) / 180 == 1' }

    it('どの数をいくつからいくつにしたかで言い, 一緒に外れた既知の値は言わない', () => {
      const diff = {
        'compose.constants.単価': price,
        'compose.terms.需要.formula': demand,
        'compose.measures.費用の合計.known': { default: 13, experiment: null },
      }
      expect(texts({}, diff)).toEqual([
        '単価 の 4 番目: 4 → 8',
        '需要 の式の 1 つ目の数: 150 → 180',
      ])
      // 元の数に戻したときも, 既定の値に戻したでなく数で言う
      expect(texts(diff, {})).toEqual([
        '単価 の 4 番目: 8 → 4',
        '需要 の式の 1 つ目の数: 180 → 150',
      ])
      // 続けて同じ数を変えたら, 前の実験の数から
      const more = { ...price, experiment: [2, 3, 5, 10, 6] }
      expect(
        texts({ 'compose.constants.単価': price }, { 'compose.constants.単価': more }),
      ).toEqual(['単価 の 4 番目: 8 → 10'])
    })

    it('範囲, 繰り返しの中の式, 点を含む名前も読む', () => {
      expect(
        texts(
          {},
          {
            'compose.loops.50 回.state.pos.next': {
              default: 'pos + 0.1 * vel',
              experiment: 'pos + 0.2 * vel',
            },
            'compose.places.x': { default: [0, 1], experiment: [0, 2] },
            'compose.places.t.high': { default: 1, experiment: 3 },
            'compose.unknowns.no.1.low': { default: -3, experiment: -5 },
          },
        ),
      ).toEqual([
        'pos の次の値 の式の数: 0.1 → 0.2',
        't の上限: 1 → 3',
        'x の範囲 の上限: 1 → 2',
        'no.1 の下限: -3 → -5',
      ])
    })

    it('多くの数を変えたら個数を, 式や表の形を変えたらそのことを言う', () => {
      const changed = (before: unknown, after: unknown) =>
        texts({}, { 'compose.constants.D': { default: before, experiment: after } })
      expect(changed([1, 2, 3], [2, 4, 6])).toEqual(['D の 3 個の数を変えた'])
      expect(changed([1, 2, 3], [1, 2])).toEqual(['D の値を変えた'])
      expect(changed('2 * a', '2 * a + b')).toEqual(['D の式を変えた'])
      expect(changed('sum(a)', 'mean(a)')).toEqual(['D の式を変えた'])
      expect(changed('<未定義>', 3)).toEqual(['D を足した'])
      expect(changed(3, '<未定義>')).toEqual(['D を外した'])
    })

    it('重みと, 既知の値だけの違いも言葉にする', () => {
      expect(texts({}, { 'compose.terms.間隔.weight': { default: 1, experiment: 10 } })).toEqual([
        '間隔 の重みを 10 にした',
      ])
      const known = (value: unknown) =>
        texts({}, { 'compose.measures.費用.known': { default: 13, experiment: value } })
      expect(known(null)).toEqual(['費用 の既知の値を外した'])
      expect(known(12.5)).toEqual(['費用 の既知の値を 12.5 にした'])
      // 数を書く所でない項目は, 項目の名前のまま
      expect(texts({}, { 'compose.steps': { default: 20, experiment: 40 } })).toEqual([
        'compose.steps を 40 にした',
      ])
    })
  })

  it('英字で終わる名前の後ろに空白を入れる', () => {
    const off = run('u/2026-12-09/06-00-00', '2026-12-09T06:00:00', null, undefined, {})
    const on = run('u/2026-12-09/07-00-00', '2026-12-09T07:00:00', null, undefined, {
      'trainer.early_stopping.use': { default: false, experiment: true },
      'optimizer.params.amsgrad': { default: '<未定義>', experiment: true },
    })
    expect(changesBetween(off, on).map((change) => change.text)).toEqual([
      'AMSGrad を「する」にした',
      'Early Stopping を「する」にした',
    ])
    expect(changesBetween(on, off).map((change) => change.text)).toEqual([
      'AMSGrad、Early Stopping を既定の値に戻した',
    ])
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

  it('外した列と既定の値に戻した項目を言葉にする', () => {
    const back = run(
      'u/2026-12-09/01-00-00',
      '2026-12-09T01:00:00',
      ['temp_mean', 'humidity'],
      'a'.repeat(64),
    )
    const lr = {
      ...RAIN,
      diff: { 'optimizer.params.lr': { default: 0.001, experiment: 0.01 } },
    } as RunSummary
    expect(changesBetween(lr, back).map((change) => change.text)).toEqual([
      'rain の列を外した',
      'モデルの定義を変えた',
      '学習率を既定の値に戻した',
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
    // 名前は ML-EDA の STEP_NAMES (/api/names の steps) から引く. 表に無い手順は op のまま
    expect(stepText({ op: 'lead', columns: [] })).toBe('目的変数を先へずらす')
    expect(stepText({ op: 'unknown_step', columns: [] })).toBe('unknown_step')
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
      {
        kind: 'reading',
        text: 'umbrella の作り方を、rain が 1 以上から 5 以上に変えた',
      },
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
    expect(
      derivedText({
        loader: 'csv',
        options: { derive: [{ name: 'wet', column: 'weather', compare: 'in', value: '雨, 雪' }] },
      }),
    ).toBe('wet (weather が雨、雪のどれか)')
  })
})

/** 作る列の設定だけを変えた傘の段の実験 */
function deriving(id: string, derive: unknown, options: Record<string, unknown> = {}): RunSummary {
  return withReading(id, '2026-12-09T09:00:00', {
    loader: 'csv',
    options: { ...reading('1').options, derive, ...options },
  })
}

/** 違いの文だけを並べる */
function texts(before: RunSummary, after: RunSummary): string[] {
  return changesBetween(before, after).map((change) => change.text)
}

describe('作る列の条件の言葉', () => {
  it('形容詞や否定で終わる条件には「という条件」を付ける', () => {
    const more = (value: number) => [{ name: 'umbrella', column: 'rain', compare: '>', value }]
    expect(texts(deriving('a', more(1)), deriving('b', more(5)))).toEqual([
      'umbrella の作り方を、rain が 1 より大きいという条件から 5 より大きいという条件に変えた',
    ])
    const equal = [{ name: 'umbrella', column: 'weather', compare: '==', value: '雨' }]
    const known = [{ name: 'umbrella', column: 'rain', compare: 'notna' }]
    expect(texts(deriving('a', equal), deriving('b', known))).toEqual([
      'umbrella の作り方を、weather が雨と同じという条件から rain が欠損でないという条件に変えた',
    ])
    const missing = [{ name: 'umbrella', column: 'rain', compare: 'isna' }]
    expect(
      texts(deriving('a', missing), deriving('b', ONE_MM.inputs!.reading!.options.derive)),
    ).toEqual(['umbrella の作り方を、rain が欠損から 1 以上に変えた'])
  })

  it('名前の案も「という条件」を省かず, 上限に入らなければ切る', () => {
    const more = (name: string, column: string, value: string) => [
      { name, column, compare: '>', value },
    ]
    const pair = (name: string, column: string) => {
      const before = withReading('u/1', '2026-12-09T09:00:00', {
        loader: 'csv',
        options: { derive: more(name, column, '1') },
      })
      const after = withReading('u/2', '2026-12-09T09:10:00', {
        loader: 'csv',
        options: { derive: more(name, column, '5') },
      })
      return suggestedTitle(after, [before, after])
    }
    // 上限に入る
    expect(pair('umbrella', 'rain')).toBe(
      'umbrella の作り方を、rain が 1 より大きいという条件から 5 より大きいという条件に変えた',
    )
    // 上限に入らなければ, 省かずに切る
    const long =
      'umbrella_tomorrow の作り方を、precipitation_total が 1 より大きいという条件から 5 より大きいという条件に変えた'
    expect(pair('umbrella_tomorrow', 'precipitation_total')).toBe(
      `${long.slice(0, TITLE_LIMIT - 1).trimEnd()}…`,
    )
  })

  it('大小を比べる値は, 数として同じなら書き方が違っても違いにしない', () => {
    const at = (value: unknown) => [{ name: 'umbrella', column: 'rain', compare: '>=', value }]
    expect(changesBetween(deriving('a', at('1')), deriving('b', at(1)))).toEqual([])
    expect(changesBetween(deriving('a', at(' 1.0 ')), deriving('b', at('１')))).toEqual([])
    expect(changesBetween(deriving('a', at('1,000')), deriving('b', at(1000)))).toEqual([])
    expect(derivedText({ loader: 'csv', options: { derive: at('1,000') } })).toBe(
      'umbrella (rain が 1000 以上)',
    )
  })

  it('大小を比べない値は, 書いた値のまま比べ, 数に読める文字列は「」で囲む', () => {
    const equal = (value: unknown) => [{ name: 'umbrella', column: 'code', compare: '==', value }]
    expect(texts(deriving('a', equal('1')), deriving('b', equal(1)))).toEqual([
      'umbrella の作り方を、code が「1」と同じという条件から 1 と同じという条件に変えた',
    ])
    expect(changesBetween(deriving('a', equal('1')), deriving('b', equal('1')))).toEqual([])
  })

  it('以外, 未満, 以下, のどれか の条件を書く', () => {
    const spec = (compare: string, value: unknown) => [
      { name: 'umbrella', column: 'rain', compare, value },
    ]
    expect(texts(deriving('a', spec('!=', '晴れ')), deriving('b', spec('!=', '曇り')))).toEqual([
      'umbrella の作り方を、rain が晴れ以外から曇り以外に変えた',
    ])
    expect(texts(deriving('a', spec('<', '1')), deriving('b', spec('<=', '5')))).toEqual([
      'umbrella の作り方を、rain が 1 未満から 5 以下に変えた',
    ])
    expect(texts(deriving('a', spec('in', '雨, 雪')), deriving('b', spec('in', ['雨'])))).toEqual([
      'umbrella の作り方を、rain が雨、雪のどれかから雨のどれかに変えた',
    ])
    // リストでも文字列でもない値は 1 つの値
    expect(derivedText({ loader: 'csv', options: { derive: spec('in', 3) } })).toBe(
      'umbrella (rain が 3 のどれか)',
    )
  })

  it('入れる値を null と書いたときは, 書いていないときと違う', () => {
    const plain = [{ name: 'umbrella', column: 'rain', compare: '>=', value: '1' }]
    const empty = [{ ...plain[0], positive: null }]
    expect(texts(deriving('a', plain), deriving('b', empty))).toEqual([
      'umbrella の列に入れる値を変えた',
    ])
    expect(derivedText({ loader: 'csv', options: { derive: empty } })).toBe(
      'umbrella (rain が 1 以上、合うとき欠損、合わないとき 0)',
    )
  })

  it('入れる値だけが違えば, その違いを書く', () => {
    const plain = [{ name: 'umbrella', column: 'rain', compare: '>=', value: '1' }]
    const named = [{ ...plain[0], positive: 'yes', negative: 'no' }]
    expect(texts(deriving('a', plain), deriving('b', named))).toEqual([
      'umbrella の列に入れる値を変えた',
    ])
    expect(derivedText({ loader: 'csv', options: { derive: named } })).toBe(
      'umbrella (rain が 1 以上、合うとき yes、合わないとき no)',
    )
  })

  it('作る列が複数あれば, 条件の変わった列だけを書き, 書いた順は問わない', () => {
    const umbrella = (value: string) => ({ name: 'umbrella', column: 'rain', compare: '>=', value })
    const hot = { name: 'hot', column: 'temp_max', compare: '>=', value: '30' }
    expect(texts(deriving('a', [umbrella('1'), hot]), deriving('b', [hot, umbrella('5')]))).toEqual(
      ['umbrella の作り方を、rain が 1 以上から 5 以上に変えた'],
    )
    expect(
      changesBetween(deriving('a', [umbrella('1'), hot]), deriving('b', [hot, umbrella('1')])),
    ).toEqual([])
  })

  it('数の名前は文字列にして読む', () => {
    const numbered = (value: string) => [{ name: 7, column: 'rain', compare: '>=', value }]
    expect(texts(deriving('a', numbered('1')), deriving('b', numbered('5')))).toEqual([
      '7 の作り方を、rain が 1 以上から 5 以上に変えた',
    ])
  })
})

/** 列は同じで, 前処理の手順だけを変えた実験 */
function withSteps(id: string, started: string, steps: { op: string; columns: string[] }[]) {
  const base = run(id, started, ['temp_mean', 'humidity'])
  return {
    ...base,
    inputs: { features: ['temp_mean', 'humidity'], steps, reading: reading('1') },
  } as RunSummary
}

describe('前処理の手順の違い', () => {
  const DROP = { op: 'drop_columns', columns: ['rain', 'cloud'] }
  const STANDARD = { op: 'standardize', columns: [] }
  const BEFORE = withSteps('u/2026-12-12/03-28-05', '2026-12-12T03:28:05', [DROP, STANDARD])

  it('足した手順を名前で書く (傘の課題で欠損のある行の削除を足した場合)', () => {
    const after = withSteps('u/2026-12-13/22-54-27', '2026-12-13T22:54:27', [
      DROP,
      STANDARD,
      { op: 'drop_missing', columns: [] },
    ])
    expect(changesBetween(BEFORE, after)).toEqual([
      { kind: 'steps', text: '前処理に「欠損のある行の削除」を足した' },
    ])
    expect(suggestedTitle(after, [BEFORE, after])).toBe('前処理に「欠損のある行の削除」を足した')
  })

  it('外した手順は列とともに書き, 複数なら「と」でつなぐ', () => {
    const after = withSteps('u/2026-12-13/22-54-27', '2026-12-13T22:54:27', [])
    expect(changesBetween(BEFORE, after).map((change) => change.text)).toEqual([
      '前処理から「列の削除 (cloud、rain)」と「標準化」を外した',
    ])
  })

  it('同じ手順の列だけが変われば, 列の違いを書く', () => {
    const after = withSteps('u/2026-12-13/22-54-27', '2026-12-13T22:54:27', [
      DROP,
      { op: 'standardize', columns: ['temp_mean'] },
    ])
    expect(changesBetween(BEFORE, after).map((change) => change.text)).toEqual([
      '前処理の「標準化」の列を自動から temp_mean にした',
    ])
  })

  it('列の並びだけが違う手順は違いにしない', () => {
    const before = withSteps('u/2026-12-12/03-28-05', '2026-12-12T03:28:05', [
      DROP,
      { op: 'standardize', columns: ['temp_mean', 'humidity'] },
    ])
    const after = withSteps('u/2026-12-13/22-54-27', '2026-12-13T22:54:27', [
      { op: 'drop_columns', columns: ['cloud', 'rain'] },
      { op: 'standardize', columns: ['humidity', 'temp_mean'] },
    ])
    expect(changesBetween(before, after)).toEqual([])
  })

  it('列の並びを変えて列も足したときは, 列を名前の順で書く', () => {
    const before = withSteps('u/2026-12-12/03-28-05', '2026-12-12T03:28:05', [
      { op: 'standardize', columns: ['temp_mean', 'humidity'] },
    ])
    const after = withSteps('u/2026-12-13/22-54-27', '2026-12-13T22:54:27', [
      { op: 'standardize', columns: ['pressure', 'temp_mean', 'humidity'] },
    ])
    expect(changesBetween(before, after).map((change) => change.text)).toEqual([
      '前処理の「標準化」の列を humidity、temp_mean から humidity、pressure、temp_mean にした',
    ])
  })

  it('列が減って自動に戻れば「自動」と書く', () => {
    const before = withSteps('u/2026-12-12/03-28-05', '2026-12-12T03:28:05', [
      { op: 'standardize', columns: ['temp_mean'] },
    ])
    const after = withSteps('u/2026-12-13/22-54-27', '2026-12-13T22:54:27', [STANDARD])
    expect(changesBetween(before, after).map((change) => change.text)).toEqual([
      '前処理の「標準化」の列を temp_mean から自動にした',
    ])
  })

  it('列の削除は列だけを言い, 空になるか空から増えたときは足した・外したと言う', () => {
    const one = withSteps('u/2026-12-12/03-28-05', '2026-12-12T03:28:05', [
      { op: 'drop_columns', columns: ['cloud'] },
    ])
    const two = withSteps('u/2026-12-13/22-54-27', '2026-12-13T22:54:27', [
      { op: 'drop_columns', columns: ['rain', 'cloud'] },
    ])
    const none = withSteps('u/2026-12-13/23-00-00', '2026-12-13T23:00:00', [
      { op: 'drop_columns', columns: [] },
    ])
    expect(changesBetween(one, two).map((change) => change.text)).toEqual([
      '前処理の「列の削除」の列を cloud から cloud、rain にした',
    ])
    // 列の無い列の削除は無いのと同じなので, 足したことだけを言う
    expect(changesBetween(none, one).map((change) => change.text)).toEqual([
      '前処理に「列の削除 (cloud)」を足した',
    ])
    expect(changesBetween(one, none).map((change) => change.text)).toEqual([
      '前処理から「列の削除 (cloud)」を外した',
    ])
  })

  it('同じ名前の手順が複数あるときは, 数え合わせて増えた分だけを書く', () => {
    const before = withSteps('u/2026-12-12/03-28-05', '2026-12-12T03:28:05', [
      { op: 'impute', columns: ['rain'] },
    ])
    const after = withSteps('u/2026-12-13/22-54-27', '2026-12-13T22:54:27', [
      { op: 'impute', columns: ['rain'] },
      { op: 'impute', columns: ['wind'] },
    ])
    expect(changesBetween(before, after).map((change) => change.text)).toEqual([
      '前処理に「欠損の補完 (wind)」を足した',
    ])
  })

  it('足した手順と外した手順を両方書く', () => {
    const after = withSteps('u/2026-12-13/22-54-27', '2026-12-13T22:54:27', [
      DROP,
      { op: 'minmax', columns: [] },
    ])
    expect(changesBetween(BEFORE, after).map((change) => change.text)).toEqual([
      '前処理に「最小最大正規化」を足した',
      '前処理から「標準化」を外した',
    ])
  })

  it('同じ名前の手順が 2 つずつ減って増えたときは, 列の違いにせず足した・外したと書く', () => {
    const before = withSteps('u/2026-12-12/03-28-05', '2026-12-12T03:28:05', [
      { op: 'impute', columns: ['rain'] },
      { op: 'impute', columns: ['wind'] },
    ])
    const after = withSteps('u/2026-12-13/22-54-27', '2026-12-13T22:54:27', [
      { op: 'impute', columns: ['cloud'] },
      { op: 'impute', columns: ['sunshine'] },
    ])
    expect(changesBetween(before, after).map((change) => change.text)).toEqual([
      '前処理に「欠損の補完 (cloud)」と「欠損の補完 (sunshine)」を足した',
      '前処理から「欠損の補完 (rain)」と「欠損の補完 (wind)」を外した',
    ])
  })

  it('名前の表に無い手順は op のまま書く', () => {
    const after = withSteps('u/2026-12-13/22-54-27', '2026-12-13T22:54:27', [
      DROP,
      STANDARD,
      { op: 'unknown_step', columns: [] },
    ])
    expect(changesBetween(BEFORE, after).map((change) => change.text)).toEqual([
      '前処理に「unknown_step」を足した',
    ])
  })

  it('使った列が変わったときは, 列の削除の違いを手順の違いに数えない', () => {
    const after = {
      ...withSteps('u/2026-12-13/22-54-27', '2026-12-13T22:54:27', [
        { op: 'drop_columns', columns: ['cloud'] },
        STANDARD,
        { op: 'drop_missing', columns: [] },
      ]),
    } as RunSummary
    after.inputs = { ...after.inputs!, features: ['temp_mean', 'humidity', 'rain'] }
    expect(changesBetween(BEFORE, after).map((change) => change.text)).toEqual([
      'rain の列を足した',
      '前処理に「欠損のある行の削除」を足した',
    ])
  })

  it('60 文字を超える案は「」の区切りまで戻して切る', () => {
    const many = ['temp_max', 'temp_min', 'sunshine', 'pressure_sea'].map((column) => ({
      op: 'impute',
      columns: [column],
    }))
    const after = withSteps('u/2026-12-13/22-54-27', '2026-12-13T22:54:27', [
      DROP,
      STANDARD,
      ...many,
    ])
    const title = suggestedTitle(after, [BEFORE, after])!
    expect(title.length).toBeLessThanOrEqual(TITLE_LIMIT)
    expect(title).toBe('前処理に「欠損の補完 (temp_max)」と「欠損の補完 (temp_min)」…')
    // 1 つ目の「」の中で切れるときは, 中を切って閉じる
    const long = withSteps('u/2026-12-13/22-54-27', '2026-12-13T22:54:27', [
      DROP,
      STANDARD,
      { op: 'impute', columns: ['a'.repeat(30), 'b'.repeat(30)] },
    ])
    const cut = suggestedTitle(long, [BEFORE, long])!
    expect(cut).toHaveLength(TITLE_LIMIT)
    expect(cut.endsWith('…」')).toBe(true)
  })

  it('切る範囲の末尾に「があり, その前に」が無いときは「の前で切る', () => {
    const title = `${'あ'.repeat(TITLE_LIMIT - 2)}「欠損のある行の削除」を足した`
    expect(title.indexOf('「')).toBe(TITLE_LIMIT - 2)
    const cut = cutTitle(title)
    expect(cut).toBe(`${'あ'.repeat(TITLE_LIMIT - 2)}…`)
    expect(cut.length).toBeLessThanOrEqual(TITLE_LIMIT)
    expect(cut).not.toContain('」')
    // 「の中に 1 文字も残らないときも, 空の「」にせず「の前で切る
    const empty = `${'あ'.repeat(TITLE_LIMIT - 3)}「欠損のある行の削除」を足した`
    expect(cutTitle(empty)).toBe(`${'あ'.repeat(TITLE_LIMIT - 3)}…`)
  })

  it('並びだけが違えば, 並びを変えたと書く', () => {
    const after = withSteps('u/2026-12-13/22-54-27', '2026-12-13T22:54:27', [STANDARD, DROP])
    expect(changesBetween(BEFORE, after).map((change) => change.text)).toEqual([
      '前処理の手順の並びを変えた',
    ])
  })
})
