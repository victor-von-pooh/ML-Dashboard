import type { History, RunDetail, RunResults, Verdict } from '../api/client'
import { ITEM_UNIT, ROW_UNIT } from './countUnit'
import { STAGE_NAMES } from './stage'
import { headingLevel } from './verdicts'

// 実験の詳細の「次に試すこと」の候補を決める

/** 候補の種類 (行き先の違い) */
export type TryKind = 'log' | 'finish' | 'infer' | 'overfit' | 'settings' | 'model' | 'data'

/** 次に試すことの 1 つ */
export interface TryItem {
  kind: TryKind
  /** 見出し */
  title: string
  /** 理由の 1 文 (画面の文) */
  reason: string
}

/** 比べる相手を上回ったと言うのに, 比べ終えていないもの (緑でない理由がこれでなければ null) */
export type Unfinished = NonNullable<RunResults['unfinished']>

/** 覚えすぎの兆し (ベストのエポックと最後のエポック, Early Stopping で止まったか) */
export interface Overfit {
  bestEpoch: number
  lastEpoch: number
  stopped: boolean
}

/** 兆しを見るのに要る値の数 */
const MIN_POINTS = 5
/** ベストのエポックが, 最後のエポックのこの割合以下なら早いとみなす */
const EARLY_SHARE = 0.7
/** 最後の値がベストよりこの割合以上悪ければ, 悪くなったとみなす */
const WORSE_SHARE = 0.05

/**
 * 監視する指標の推移から, 覚えすぎの兆しを探す
 *
 * @param history - 指標の推移 (無ければ null)
 * @param best - ベストの値 (監視する指標, 向き, エポック, 値. 無ければ null)
 * @param stoppedEpoch - Early Stopping で止まったエポック (止まっていなければ null)
 * @returns 兆し (無いか, 決められなければ null)
 */
export function overfitOf(
  history: History | null | undefined,
  best: RunDetail['best'] | undefined,
  stoppedEpoch: number | null | undefined,
): Overfit | null {
  if (!history || !best || best.value === 0) return null
  const points = history.rows.flatMap((row) => {
    const value = row[best.monitor]
    const epoch = row.epoch
    return typeof value === 'number' && Number.isFinite(value) && typeof epoch === 'number'
      ? [{ epoch, value }]
      : []
  })
  if (points.length < MIN_POINTS) return null
  const last = points[points.length - 1]!
  if (best.epoch >= last.epoch || best.epoch > last.epoch * EARLY_SHARE) return null
  const worse =
    best.mode === 'min'
      ? (last.value - best.value) / Math.abs(best.value)
      : (best.value - last.value) / Math.abs(best.value)
  if (worse < WORSE_SHARE) return null
  return { bestEpoch: best.epoch, lastEpoch: last.epoch, stopped: stoppedEpoch != null }
}

/** 評価の行がこれより少なければ, 行を足すことも勧める (差を見分けるのに数百行が要るため) */
export const FEW_ROWS = 500

function overfitItem(overfit: Overfit): TryItem {
  const seen = `検証用の値はエポック ${overfit.bestEpoch} が一番良く、その後は悪くなり、エポック ${overfit.lastEpoch} ではベストより悪い値になっています。学習用のデータを覚えすぎている (過学習の) 可能性があります。`
  return {
    kind: 'overfit',
    title: '覚えすぎを抑えて学び直す',
    reason: overfit.stopped
      ? `${seen}Early Stopping で止まっています。それでも悪くなっているので、学習の設定で Dropout や重みの減衰 (weight_decay) を強めて学び直します。`
      : `${seen}エポック数を減らすか、Early Stopping を使って学び直します。`,
  }
}

const SETTINGS: TryItem = {
  kind: 'settings',
  title: '設定を変えて学び直す',
  reason:
    '結果が悪いのは、学習が足りないか、設定が合っていないためかもしれません。学習率を下げるか、エポック数を増やして、同じデータで学び直します。',
}

// 式を組み立てて学習した実験. 比べる相手との差を見分ける行の数や, 答えの手がかりになる列は無いことが
// あるので, データや別のテンプレートの候補は出さない. 何を変えるか (学習の回数, 重み, 試す回数など) は課題で
// 違い, 判定の文 (ML-Quest) がその課題に合わせて書くので, 別のことを勧めないようにここでは繰り返さない
const COMPOSED: TryItem = {
  kind: 'settings',
  title: '設定を変えてやり直す',
  reason: '変える所は、上の判定の文にあります。変えてから、もう一度実行します。',
}

// 理由に何を上回ったかは書かない. 判定のカードの見出し (ML-Quest の判定の文) が, 問題の設定で答えた
// 比べる相手と比べたかで言い方を変えるので, ここで「比べる相手を上回りました」と言い切ると, 比べていない
// 相手に勝ったと読まれるため
const INFER: TryItem = {
  kind: 'infer',
  title: `${STAGE_NAMES.infer}へ進む`,
  reason: `この実験を${STAGE_NAMES.infer}の段階で使い、新しいデータの答えを出します。`,
}

// 比べ終えていない実験. 緑でない理由がモデルやデータの良し悪しではないので, 先に比べ終えることを勧める.
// 何が残っているかと直し方は判定のカードに出るので, ここでは繰り返さない
const FINISH: Record<Unfinished, TryItem> = {
  evaluations: {
    kind: 'log',
    title: '評価のエラーを確認する',
    reason:
      '学習の後の評価がそろっていないので、比べる相手を上回ったかはまだ分かりません。エラーの内容をログで確認し、直してから学習し直してください。',
  },
  payoff: {
    kind: 'finish',
    title: '損得で比べられるようにする',
    reason:
      '問題の設定で答えた損得では、まだ数えていません。理由と直し方は、上の判定の文にあります。直してから学習し直してください。',
  },
  no_prediction: {
    kind: 'finish',
    title: '予測を使わずに決める場合と比べられるようにする',
    reason:
      '予測を使わずに決める場合とは、まだ比べていません。理由は、上の判定の文にあります。学習のプロジェクトを書き出し直してから、学習し直してください。',
  },
  current: {
    kind: 'finish',
    title: '今のやり方と比べられるようにする',
    reason:
      '問題の設定で答えた今のやり方とは、まだ比べていません。理由と直し方は、上の判定の文にあります。直してから学習し直してください。',
  },
}

function modelItem(level: Verdict['level']): TryItem {
  const how = `${STAGE_NAMES.model}の段階で別のテンプレートを選んで学び直し、結果を比べます。`
  const reason =
    level === 'good'
      ? `もっと良いモデルがあるか知りたいときは、${how}`
      : level === 'unclear'
        ? `比べる相手と差が出ないのは、モデルがデータの手がかりを使えていないことが原因の場合があります。${how}`
        : `今のモデルがこのデータに合っていないのかもしれません。${how}`
  return { kind: 'model', title: '別のモデルを試す', reason }
}

// ファイルのデータ (判定を件で数えた実験) で確認すること. 列を選ぶ表のデータと違い, 正解の付け方と,
// 長さや大きさをそろえる前処理が結果を左右するため
const ITEM_CHECK = '正解の付け方と、長さや大きさをそろえる前処理が合っているか'

function dataItem(rows: number | null, unit: string): TryItem {
  const few = rows != null && rows < FEW_ROWS
  const count = few ? rows.toLocaleString() : ''
  const reason =
    unit === ITEM_UNIT
      ? few
        ? `評価に使ったデータは ${count} 件しかありません。件が少ないと、比べる相手との差がはっきりしません。${STAGE_NAMES.data}の段階で、データを足せないかを見て、${ITEM_CHECK}を確認します。`
        : `${ITEM_CHECK}を、${STAGE_NAMES.data}の段階で確認します。`
      : few
        ? `評価に使った行は ${count} 行しかありません。行が少ないと、比べる相手との差がはっきりしません。${STAGE_NAMES.data}の段階で、行を足せないかを見て、答えの手がかりになる列を学習に使っているかを確認します。`
        : `答えの手がかりになる列を学習に使っているかを、${STAGE_NAMES.data}の段階で確認します。`
  return { kind: 'data', title: 'データを見直す', reason }
}

/**
 * 判定と覚えすぎの兆しから, 次に試すことを先に勧めるものから並べる (多くて 3 個)
 *
 * @param verdict - 結果の良し悪しの判定
 * @param overfit - 覚えすぎの兆し (無いか, 覚えすぎの起こらない実験なら null)
 * @param unfinished - 比べ終えていないもの (無ければ null)
 * @param composed - 式を組み立てて学習した実験か
 * @returns 候補 (無ければ空)
 */
export function nextTries(
  verdict: Verdict,
  overfit: Overfit | null,
  unfinished: Unfinished | null = null,
  composed = false,
): TryItem[] {
  // 判定のカードの見出しの色 (段をつないだ判定のコピーがあればその色) で決める
  const level = headingLevel(verdict)
  const rows = verdict.rows ?? null
  const unit = verdict.unit ?? ROW_UNIT
  const fix = overfit ? overfitItem(overfit) : null
  let items: (TryItem | null)[]
  // 赤は, 比べた分だけで負けたと分かっているので, 直し方の候補をそのまま並べる
  if (unfinished && level !== 'good' && level !== 'bad') items = [FINISH[unfinished], fix]
  else if (composed) items = level === 'unclear' ? [COMPOSED, fix] : [fix]
  else if (level === 'good') items = [INFER, fix, modelItem(level)]
  else if (level === 'unclear')
    items = fix
      ? [fix, modelItem(level), dataItem(rows, unit)]
      : [modelItem(level), dataItem(rows, unit), SETTINGS]
  else if (level === 'bad')
    items = fix
      ? [fix, dataItem(rows, unit), modelItem(level)]
      : [dataItem(rows, unit), modelItem(level), SETTINGS]
  else items = [fix]
  return items.filter((item): item is TryItem => item !== null).slice(0, 3)
}
