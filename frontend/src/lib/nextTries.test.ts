import { describe, expect, it } from 'vitest'
import type { BestValue, History, Verdict } from '../api/client'
import { nextTries, overfitOf, type Overfit, type Unfinished } from './nextTries'

/** 監視する指標 valid/loss の推移 (エポック 1 から) */
function historyOf(values: (number | null)[]): History {
  return {
    columns: ['epoch', 'valid/loss'],
    rows: values.map((value, index) => ({ epoch: index + 1, 'valid/loss': value })),
    lr_steps: [],
    named_lr_steps: {},
    x_columns: ['epoch'],
  }
}

const BEST: BestValue = { monitor: 'valid/loss', mode: 'min', epoch: 2, value: 0.5 }

function verdictOf(level: Verdict['level'], rows: number | null = 12, unit = '行'): Verdict {
  return { level, title: '判定', rows, columns: [], recorded: true, measure: 'metric', unit }
}

const OVERFIT: Overfit = { bestEpoch: 2, lastEpoch: 10, stopped: false }

describe('overfitOf', () => {
  it('ベストが早く, 最後の値がはっきり悪ければ覚えすぎの兆しとする', () => {
    const history = historyOf([0.8, 0.5, 0.55, 0.6, 0.62, 0.65, 0.7, 0.72, 0.75, 0.8])
    expect(overfitOf(history, BEST, null)).toEqual({ bestEpoch: 2, lastEpoch: 10, stopped: false })
    // Early Stopping で止まったかを添える
    expect(overfitOf(history, BEST, 10)?.stopped).toBe(true)
  })

  it('大きいほど良い指標では, 値が下がったときに兆しとする', () => {
    const history = historyOf([0.6, 0.9, 0.85, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8])
    const best: BestValue = { ...BEST, mode: 'max', value: 0.9 }
    expect(overfitOf(history, best, null)?.bestEpoch).toBe(2)
  })

  it('点が少ない, ベストが遅い, 悪くなり方が小さいときは兆しとしない', () => {
    expect(overfitOf(historyOf([0.8, 0.5, 0.6, 0.7]), BEST, null)).toBeNull()
    const late = historyOf([0.8, 0.7, 0.6, 0.55, 0.5, 0.6, 0.62, 0.64, 0.66, 0.7])
    expect(overfitOf(late, { ...BEST, epoch: 8 }, null)).toBeNull()
    const flat = historyOf([0.8, 0.5, 0.51, 0.51, 0.51, 0.51, 0.51, 0.51, 0.51, 0.51])
    expect(overfitOf(flat, BEST, null)).toBeNull()
  })

  it('推移かベストが無い, 値が数でない行は飛ばす', () => {
    expect(overfitOf(null, BEST, null)).toBeNull()
    expect(overfitOf(historyOf([0.8, 0.5, 0.6, 0.7, 0.8]), null, null)).toBeNull()
    const gaps = historyOf([0.8, 0.5, null, 0.6, null, 0.7, null, 0.8])
    expect(overfitOf(gaps, BEST, null)).toEqual({ bestEpoch: 2, lastEpoch: 8, stopped: false })
  })
})

describe('nextTries', () => {
  const kinds = (verdict: Verdict, overfit: Overfit | null) =>
    nextTries(verdict, overfit).map((item) => item.kind)

  it('緑は推論へ進むを先に勧める', () => {
    expect(kinds(verdictOf('good'), null)).toEqual(['infer', 'model'])
    expect(kinds(verdictOf('good'), OVERFIT)).toEqual(['infer', 'overfit', 'model'])
  })

  it('黄と赤は変えるべき所を先に勧め, 覚えすぎの兆しがあれば一番上にする', () => {
    expect(kinds(verdictOf('unclear'), null)).toEqual(['model', 'data', 'settings'])
    expect(kinds(verdictOf('unclear'), OVERFIT)).toEqual(['overfit', 'model', 'data'])
    expect(kinds(verdictOf('bad'), null)).toEqual(['data', 'model', 'settings'])
    expect(kinds(verdictOf('bad'), OVERFIT)).toEqual(['overfit', 'data', 'model'])
  })

  it('式を組み立てて学習した実験では, 列や別のテンプレートの候補を出さず, 設定を変えることだけを勧める', () => {
    const tries = nextTries(verdictOf('unclear', null), null, null, true)
    expect(tries.map((item) => item.kind)).toEqual(['settings'])
    // 何を変えるかは課題で違うので, 判定の文に任せる
    expect(tries[0]!.reason).toContain('変える所は、上の判定の文にあります')
    expect(tries[0]!.reason).not.toMatch(/重み|学習率|エポック/)
    // 注意する所の無い実験には, 勧めることが無い
    expect(nextTries(verdictOf('unknown', null), null, null, true)).toEqual([])
    // データを覚えすぎた兆しがあれば, その直し方も出す
    const kinds = (level: Verdict['level']) =>
      nextTries(verdictOf(level, null), OVERFIT, null, true).map((item) => item.kind)
    expect(kinds('unclear')).toEqual(['settings', 'overfit'])
    expect(kinds('unknown')).toEqual(['overfit'])
    // 学習の後の評価がそろっていなければ, 先に比べ終えることを勧める
    expect(nextTries(verdictOf('unclear', null), null, 'evaluations', true)[0]!.title).toBe(
      '評価のエラーを確認する',
    )
  })

  it('比べ終えていなければ, モデルやデータの見直しではなく, 比べ終えることを勧める', () => {
    const left = (unfinished: Unfinished, verdict: Verdict, overfit: Overfit | null = null) =>
      nextTries(verdict, overfit, unfinished).map((item) => item.title)
    expect(left('evaluations', verdictOf('unclear'))).toEqual(['評価のエラーを確認する'])
    expect(left('payoff', verdictOf('unclear'))).toEqual(['損得で比べられるようにする'])
    expect(left('no_prediction', verdictOf('unclear'))).toEqual([
      '予測を使わずに決める場合と比べられるようにする',
    ])
    expect(left('current', verdictOf('unclear'))).toEqual(['今のやり方と比べられるようにする'])
    expect(left('payoff', verdictOf('unclear'), OVERFIT)).toEqual([
      '損得で比べられるようにする',
      '覚えすぎを抑えて学び直す',
    ])
    // 比べた分だけで負けたと分かっていれば, 直し方の候補を変えない
    expect(left('evaluations', verdictOf('bad'))).toEqual([
      'データを見直す',
      '別のモデルを試す',
      '設定を変えて学び直す',
    ])
  })

  it('推論へ進むの理由は, 何を上回ったかを言い切らない (判定のカードの見出しに任せる)', () => {
    const [infer] = nextTries(verdictOf('good'), null)
    expect(infer?.kind).toBe('infer')
    expect(infer?.reason).toBe('この実験を推論の段階で使い、新しいデータの答えを出します。')
    expect(infer?.reason).not.toContain('上回りました')
  })

  it('判定できなければ覚えすぎの兆しだけを出す', () => {
    expect(kinds(verdictOf('unknown'), null)).toEqual([])
    expect(kinds(verdictOf('unknown'), OVERFIT)).toEqual(['overfit'])
  })

  it('理由に評価の行の数と, 覚えすぎの見え方を書く', () => {
    // 行が少ないときだけ, 行の数と行を足すことを書く
    const [few] = nextTries(verdictOf('bad', 120), null)
    expect(few?.reason).toMatch(/^評価に使った行は 120 行しかありません。/)
    const [many] = nextTries(verdictOf('bad', 5000), null)
    expect(many?.reason).not.toMatch(/行が少ない|行を足/)
    const [noRows] = nextTries(verdictOf('bad', null), null)
    expect(noRows?.reason).not.toMatch(/評価に使った行/)
    const [fix] = nextTries(verdictOf('bad'), { ...OVERFIT, stopped: true })
    expect(fix?.reason).toMatch(/エポック 2 が一番良く、その後は悪くなり、エポック 10 では/)
    expect(fix?.reason).toMatch(/学習の設定で Dropout/)
  })

  it('ファイルのデータの実験は, 件で数え, 列でなく正解の付け方と前処理の確認を勧める', () => {
    const [few] = nextTries(verdictOf('bad', 120, '件'), null)
    expect(few?.reason).toMatch(/^評価に使ったデータは 120 件しかありません。件が少ないと/)
    expect(few?.reason).toMatch(/正解の付け方と、長さや大きさをそろえる前処理が合っているか/)
    expect(few?.reason).not.toMatch(/行|列/)
    const [many] = nextTries(verdictOf('bad', 5000, '件'), null)
    expect(many?.reason).toMatch(/^正解の付け方と、長さや大きさをそろえる前処理が合っているか/)
    expect(many?.reason).not.toMatch(/件が少ない|行|列/)
  })
})

describe('nextTries と段をつないだ判定', () => {
  it('段をつないだ判定のコピーがあれば, 見出しになるその色で候補を決める', () => {
    const chain = {
      level: 'unclear' as const,
      label: '差がはっきりしない',
      heading: '差がはっきりしない理由',
      reason: '理由。',
      note: null,
      stale_note: null,
    }
    const kinds = nextTries({ ...verdictOf('good'), chain }, null).map((item) => item.kind)
    expect(kinds).toEqual(['model', 'data', 'settings'])
  })

  it('コピーが無く案内の文だけなら, この段だけの判定の色で決める', () => {
    const chain = {
      level: null,
      label: null,
      heading: null,
      reason: null,
      note: '段をつないだ判定は、推論の段階で段を順に推論すると出ます。',
      stale_note: null,
    }
    expect(nextTries({ ...verdictOf('good'), chain }, null)[0]?.kind).toBe('infer')
  })
})
