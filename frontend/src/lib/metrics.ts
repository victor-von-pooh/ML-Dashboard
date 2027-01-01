import type { BestValue, History } from '../api/client'
import { configLabel, configValueText } from './configNames'
import compareWords from './compare-words.json'
import evaluationKinds from './evaluation-kinds.json'
import { evaluationColumnName, evaluationKindTitle, getNames, metricName, splitName } from './names'

/** 比べられる実験の数の上限 (グラフの系列の色の数) */
export const MAX_COMPARE = 8

/** 1 つのグラフにまとめる指標 (例: train/loss, train_eval/loss, valid/loss を loss に) */
export interface MetricGroup {
  name: string
  keys: string[]
}

// train_eval は, 学習用データを推論モードで評価し直した値 (ML-Found の trainer.eval_train)
const PHASES = ['train', 'train_eval', 'valid']

/** 学習用データの指標 (学習中の値と, 推論モードで評価し直した値) の接頭辞 */
export const TRAIN_PREFIXES = ['train/', 'train_eval/']

/** history.csv の列を, 学習用と検証用を重ねる指標ごとにまとめる */
export function groupMetrics(columns: string[]): MetricGroup[] {
  const groups = new Map<string, string[]>()
  for (const column of columns) {
    if (column === 'epoch') continue
    const [phase, ...rest] = column.split('/')
    const name = phase && PHASES.includes(phase) && rest.length > 0 ? rest.join('/') : column
    groups.set(name, [...(groups.get(name) ?? []), column])
  }

  // loss を先頭に, 学習率などの学習用と検証用に分かれない値を末尾に
  const entries = [...groups.entries()].map(([name, keys]) => ({ name, keys }))
  const rank = (group: MetricGroup) => {
    if (group.name === 'loss') return 0
    if (group.keys.every((key) => !key.includes('/'))) return 2
    return 1
  }
  return entries.sort((a, b) => rank(a) - rank(b))
}

/** 入れ子の config を「trainer.epochs」の形の平らな辞書にする */
export function flattenConfig(value: unknown, prefix = ''): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    return prefix ? { [prefix]: value } : {}
  }
  const entries = Object.entries(value as Record<string, unknown>)
  if (entries.length === 0) return prefix ? { [prefix]: {} } : {}
  return Object.assign(
    {},
    ...entries.map(([key, child]) => flattenConfig(child, prefix ? `${prefix}.${key}` : key)),
  ) as Record<string, unknown>
}

/** 複数の config で値が違う項目を取り出す */
export function diffConfigs(configs: Record<string, unknown>[]): string[] {
  const flat = configs.map((config) => flattenConfig(config))
  const keys = new Set(flat.flatMap((item) => Object.keys(item)))
  return [...keys]
    .filter((key) => {
      const values = flat.map((item) => JSON.stringify(item[key] ?? null))
      return new Set(values).size > 1
    })
    .sort()
}

/** 実験の config の差分の 1 項目 */
export interface DiffItem {
  /** config のキー (trainer.epochs など) */
  key: string
  /** 画面に出す「<項目の名前>: <値>」(名前の無い項目はキー. 真偽値は「する」「しない」) */
  text: string
  /** キーの形の「<キー>=<値>」(検索と, キーを探すときの補足に使う) */
  raw: string
}

/**
 * 実験の config の差分を, 項目ごとの短い文字列の一覧にする
 *
 * 画面には項目の名前で出す (config を書いていない人にはキーでは何の条件か分からないため).
 * キーの形も残し, 前と同じ「lr=0.001」の検索が効くようにする
 */
export function summarizeDiff(diff: Record<string, unknown>): DiffItem[] {
  return Object.entries(diff).map(([key, value]) => {
    const experiment =
      value && typeof value === 'object' && 'experiment' in value
        ? (value as { experiment: unknown }).experiment
        : value
    // undefined は JSON にならないので, text と同じく null と出す
    const shown = typeof experiment === 'string' ? experiment : JSON.stringify(experiment ?? null)
    return {
      key,
      text: `${configLabel(key)}: ${configValueText(experiment)}`,
      raw: `${key}=${shown}`,
    }
  })
}

/** 学習曲線の既定の横軸 (history.csv の epoch. 無い記録では行の番号) */
export const EPOCH_AXIS = 'epoch'

/**
 * 列の値を横軸の値との組にする. 横軸は既定でエポック, 他の列 (環境のステップ数など)
 * を選んだ場合は, その列の値の無い行を除く
 */
export function toPoints(
  history: History,
  key: string,
  x: string = EPOCH_AXIS,
): [number, number | null][] {
  if (x === EPOCH_AXIS) {
    return history.rows.map((row, index) => [row.epoch ?? index + 1, row[key] ?? null])
  }
  return history.rows.flatMap<[number, number | null]>((row) => {
    const position = row[x]
    return position == null ? [] : [[position, row[key] ?? null]]
  })
}

/**
 * 実験が横軸に使える列か. エポックは全ての実験で使え, 他の列はバックエンドが
 * 横軸の候補 (エポックごとに増え続ける列) とした場合だけ
 */
export function hasAxis(history: History, x: string): boolean {
  return x === EPOCH_AXIS || (history.x_columns ?? []).includes(x)
}

/** 実験の横軸の候補を, エポックを先頭に重ねずに並べる */
export function axisOptions(histories: History[]): string[] {
  const options = histories.flatMap((history) => history.x_columns ?? [])
  return [...new Set([EPOCH_AXIS, ...options])]
}

/** エポックの位置を, 選んだ横軸の上の位置にする (目印のため). 無ければ null */
export function axisAt(history: History, x: string, epoch: number): number | null {
  if (x === EPOCH_AXIS) return epoch
  // 再開で同じエポックの行が重なる場合は, 最後の (使われた) 行
  const row = history.rows.findLast((item) => item.epoch === epoch)
  return row?.[x] ?? null
}

/** 横軸の選択肢の表示名 (エポックは日本語, 他の列は列の名前のまま) */
export function axisLabel(x: string): string {
  return x === EPOCH_AXIS ? 'エポック' : x
}

/**
 * 横軸の左端. エポック以外の列 (環境のステップ数など) は, 値が全て 0 以上なら 0 から描く
 * (学習を始めた時点からの進み具合として読むため). それ以外は undefined (最初の値)
 */
export function axisStart(histories: History[], x: string): number | undefined {
  if (x === EPOCH_AXIS) return undefined
  const nonNegative = histories.every((history) =>
    history.rows.every((row) => row[x] == null || row[x] >= 0),
  )
  return nonNegative ? 0 : undefined
}

/** 横軸の値が全て整数か (目盛りを整数に限るため) */
export function integerAxis(histories: History[], x: string): boolean {
  if (x === EPOCH_AXIS) return true
  return histories.every((history) =>
    history.rows.every((row) => row[x] == null || Number.isInteger(row[x])),
  )
}

/** 2 つの系列の全ての点 (エポックと値) が同じかどうか */
function samePoints(a: [number, number | null][], b: [number, number | null][]): boolean {
  if (a.length !== b.length) return false
  return a.every(([x, y], index) => x === b[index]![0] && y === b[index]![1])
}

/**
 * 全ての点が同じ値の系列 (グラフで線が完全に重なり, 下の線が見えないもの) を,
 * 名前の組にまとめて返す. 値の無い点だけの系列は対象外
 */
export function identicalSeries(
  series: { name: string; points: [number, number | null][] }[],
): string[][] {
  const groups: { points: [number, number | null][]; names: string[] }[] = []
  for (const item of series) {
    if (!item.points.some(([, value]) => value != null)) continue
    const group = groups.find((candidate) => samePoints(candidate.points, item.points))
    if (group) group.names.push(item.name)
    else groups.push({ points: item.points, names: [item.name] })
  }
  return groups.filter((group) => group.names.length > 1).map((group) => group.names)
}

/** 系列の点の描き方 (孤立した点の記号と, 値の無い点を飛ばしてつなぐか) */
export interface PointStyle {
  /** 前後の点がどちらも値を持たない, 値のある点 (線を引けないので記号で描く) の位置 */
  isolated: Set<number>
  /** 値のある点が 2 つ以上で全て孤立した系列 (何エポックかおきに記録する指標) */
  sparse: boolean
}

/** 値の無い点で途切れる線では見えない点を探し, 系列の描き方を決める */
export function pointStyle(points: [number, number | null][]): PointStyle {
  const has = (index: number) => points[index] !== undefined && points[index]![1] != null
  const isolated = new Set<number>()
  let valued = 0
  points.forEach((_, index) => {
    if (!has(index)) return
    valued += 1
    if (!has(index - 1) && !has(index + 1)) isolated.add(index)
  })
  return { isolated, sparse: valued >= 2 && isolated.size === valued }
}

/** config の ML-Found の検証の間隔 (trainer.valid_every_n_epochs. 無いか読めなければ 1) */
export function validInterval(config: Record<string, unknown> | null | undefined): number {
  const trainer = config?.trainer
  const value =
    trainer && typeof trainer === 'object'
      ? (trainer as Record<string, unknown>).valid_every_n_epochs
      : undefined
  return typeof value === 'number' && Number.isInteger(value) && value > 1 ? value : 1
}

/**
 * 検証の間隔を空けた実験で, 検証したエポックだけに値のある指標か (valid/ と train_eval/).
 * 値の無いエポックを飛ばしてつなぎ, 記録した点に記号を付ける
 */
export function judgedOnly(key: string, interval: number): boolean {
  return interval > 1 && (key.startsWith('valid/') || key.startsWith('train_eval/'))
}

/** 指標の良い向き (大きいほど良いか, 小さいほど良いか) */
export type Direction = 'max' | 'min'

// ML-Quest の metric_better で向きの決まらない指標の, 名前から向きを推測する語 (小さいほど良いものを先に判定)
const LOWER_IS_BETTER = /loss|err|mae|mse|rmse|nelbo|kl|recon|residual|boundary|perplexity|time/i
// 語として現れる場合だけ小さいほど良い指標. 部分一致では confidence や fidelity まで
// 小さいほど良いと取り違えるため. fid は生成の画像の FID. chamfer は点群の Chamfer 距離.
// distance は距離
const LOWER_WORDS = /(^|[/_.-])(fid|chamfer|distance)($|[/_.-])/i
// ndcg と mrr は並べる課題の指標 (recall_at_k は recall で大きいほど良い). silhouette
// は群分けのシルエット係数. qini は効果の見積もりの Qini 係数
const HIGHER_IS_BETTER =
  /acc|auc|^ap$|\/ap$|f1|precision|recall|r2|score|iou|psnr|ssim|ndcg|mrr|silhouette|qini/i
// 語として現れる場合だけ大きいほど良い指標. ari は群分けの調整ランド指数 (部分一致では
// variance まで含むため)
const HIGHER_WORDS = /(^|[/_.-])ari($|[/_.-])/i

// 目的変数の単位が何でも大きさの変わらない指標 (当たった割合や順番の良さ). 語として現れる場合だけ
// 数える. 損失や, 外れた値を割合にする指標 (MAPE や R² など) は, 目的変数の前処理で変わるので入れない
const UNITLESS_WORDS =
  /(^|[/_.-])(accuracy|acc|auc|auroc|auprc|ap|map|f1|precision|recall|iou|miou|dice|ndcg|mrr|kappa|mcc)($|[/_.-])/i

/** 正解率のように単位の無い指標か. 名前から分からない指標は false */
export function isUnitless(name: string): boolean {
  return UNITLESS_WORDS.test(name)
}

/** 指標の名前の語から良い向きを推測する. 分からなければ null */
export function wordDirection(name: string): Direction | null {
  if (LOWER_IS_BETTER.test(name) || LOWER_WORDS.test(name)) return 'min'
  if (HIGHER_IS_BETTER.test(name) || HIGHER_WORDS.test(name)) return 'max'
  return null
}

/**
 * 指標の表 (ML-Quest の metric_better. /api/names の metric_better) の向き. 名前は最後の / の
 * 後 (valid/reward は reward) で引く. 表に無い指標は null
 */
function tableDirection(name: string): Direction | null {
  const metric = name.slice(name.lastIndexOf('/') + 1)
  const better = getNames().metric_better
  if (!Object.hasOwn(better, metric)) return null
  if (better[metric] === 'higher') return 'max'
  return better[metric] === 'lower' ? 'min' : null
}

/**
 * 列の良い向きと, どこから決めたか. monitor は学習の設定の監視する指標の向き (trainer.mode),
 * table は指標の表の向き (問題の設定で指標を選ぶときと同じ), name は名前の語から推測した向き
 */
export interface ColumnDirection {
  direction: Direction
  source: 'monitor' | 'table' | 'name'
}

/** 指標の名前の良い向き. 指標の表にあれば表の向き, 無ければ名前の語から推測. 分からなければ null */
export function nameDirection(name: string): ColumnDirection | null {
  const table = tableDirection(name)
  if (table) return { direction: table, source: 'table' }
  const guessed = wordDirection(name)
  return guessed ? { direction: guessed, source: 'name' } : null
}

/** nameDirection の向きだけを返す. 分からなければ null */
export function directionOf(name: string): Direction | null {
  return nameDirection(name)?.direction ?? null
}

/**
 * history.csv の列の良い向き. 監視する指標は ML-Found の向き (trainer.mode. 比べる
 * 実験で向きが食い違う場合は名前から決める), その他は指標の表, 表に無ければ名前の語から
 * 推測する. 学習率の列と, 向きの分からない列は null
 */
export function columnDirection(
  key: string,
  bests: (Pick<BestValue, 'monitor' | 'mode'> | null | undefined)[] = [],
): ColumnDirection | null {
  const modes = new Set(bests.filter((best) => best?.monitor === key).map((best) => best!.mode))
  const [mode] = modes
  if (modes.size === 1 && mode) return { direction: mode, source: 'monitor' }
  if (key === 'lr' || key.startsWith('lr_')) return null
  return nameDirection(key)
}

/** 良い向きの表示 */
export function directionLabel(direction: Direction): string {
  return direction === 'max' ? '大きいほど良い' : '小さいほど良い'
}

/** 指標の名前から意味の文への表 (実験の役割に合う文は /results の metric_notes) */
export type MetricNotes = Record<string, string>

/**
 * 指標 (最後の / の後) の意味の文. ML-Quest の表の文 (METRICS の note と METRIC_EXTRA_NOTES) を,
 * 実験にコピーした問題の設定に合う文 (notes) を先に, 無ければ /api/names の共通の文から引く. 画面に写さない.
 * 表に無い指標は undefined
 */
function noteOf(metric: string, notes: MetricNotes = {}): string | undefined {
  if (Object.hasOwn(notes, metric)) return notes[metric]
  const common = getNames().metric_notes
  return Object.hasOwn(common, metric) ? common[metric] : undefined
}

// 指標の意味の文のうち, 値の単位を言う所 (ML-Quest の METRICS の note)
const VALUE_UNIT = '予測する値と同じ単位。'
const CURVE_UNIT = '学習に使った値の単位 (目的変数に対数変換などをかけたときは、かけた後の単位)。'

/**
 * 学習曲線に添える指標の意味の文. 学習曲線は前処理の後の値で数えるので, 元のデータの単位と読める
 * 言い方を直す
 */
export function curveNote(note: string): string {
  return note.replace(VALUE_UNIT, CURVE_UNIT)
}

// 比べる相手の列の終わりと, 日本語の名前に添える言葉. ML-Quest の COMPARE_WORDS と同じ言葉で,
// 同じかはバックエンドのテストが確認
const COMPARE_SUFFIXES: [string, string][] = Object.entries(compareWords)
// 名前の終わりに分割 (_test など. 分割の名前は _ を含まない) の付く評価の種類と, 名前のままの評価の
// 種類 (群の安定性と要約, 今のやり方と比べなかった理由). ML-Quest の SPLIT_EVALUATIONS などのコピーで,
// 同じかはバックエンドのテストが確かめる. 名前の表を読めなくても評価のカードを選べるように,
// /api/names から読まずに持つ. anomaly_scores_test を anomaly_<分割> と取り違えないように, 終わりの
// _ の前の全てを種類として引く
const SPLIT_EVALUATIONS = new Set(evaluationKinds.split)
const WHOLE_EVALUATIONS = new Set(evaluationKinds.whole)

/**
 * 評価の名前から評価の種類を返す (ML-Quest の evaluation_kind と同じ引き方). 分割の付く評価は
 * 終わりの分割を除いた名前. 知らない評価は null
 */
export function evaluationKind(name: string): string | null {
  if (WHOLE_EVALUATIONS.has(name)) return name
  const cut = name.lastIndexOf('_')
  if (cut <= 0 || cut === name.length - 1) return null
  const head = name.slice(0, cut)
  return SPLIT_EVALUATIONS.has(head) ? head : null
}

// 異常スコアの列の説明 (分布と上位の行の要約で同じ)
const ANOMALY_SCORE_NOTE = '大きいほど学習用の正常の行から外れています'

// 評価の種類ごとの, 列に添える説明 (null は説明なし). 列の名前は ML-Quest の EVALUATION_COLUMN_NAMES
// をバックエンドから読んだ表から引く (names.ts). 説明は画面の文なので, ここに置く.
// 言い方は実験の詳細の要点と, 推論の段階の答え合わせ (当たり, 見逃し, 空振り) とそろえる
const EVALUATION_NOTES: Record<string, Record<string, string | null | (() => string)>> = {
  group_stability: {
    k: null,
    method: 'seed は種を変え、sample は標本を変えます',
    repeats: null,
  },
  group_summary: {
    group: 'グループの番号。「全体」は全ての行。',
    rows: null,
    share: '全ての行に対する行の割合',
    stability: '作り直したグループのうち、最も重なるグループとの Jaccard 係数の平均',
  },
  // 異常の検知 (ML-Quest の異常の検知の骨組み)
  anomaly_scores: {
    quantile: '0 から 1。0.95 は異常スコアの低い方から 95 % の位置。',
    score: ANOMALY_SCORE_NOTE,
  },
  anomaly_top: {
    rank: '異常スコアの高い順',
    score: ANOMALY_SCORE_NOTE,
    column: '異常スコアのうち最も大きい分の列',
    column_share: '異常スコアのうち最も外れた列が占める割合。0 から 1。',
  },
  anomaly: {
    rows: null,
    anomalies: '正解で異常の行',
    k: () => `${metricName('precision_at_k')} の K`,
    precision_at_k: '異常スコアの高い K 行のうち異常の行の割合。異常の割合が小さいと低く出ます。',
    average_precision:
      '異常スコアの順に並べた precision と recall の曲線の下の面積。異常の行を上位に並べられているほど 1 に近く、ランダムな順では異常の割合。',
  },
  // 効果を見積もる (ML-Quest の効果の見積もりの骨組み)
  qini_curve: {
    rows: '効果の見積もりが高い順に並べたときの、上位の行の数',
    fraction: '0 から 1。0.3 は上位 30 %。',
    qini: '上位の行で処置によって増えた結果 (対照群の行の数を処置群に合わせたうえでの、結果の和の差)',
    random: '効果の見積もりを使わず、ランダムに割り当てた場合の直線',
  },
  uplift: {
    rows: null,
    treated: '処置した (クーポンを配った) 行',
    control: '処置しなかった行',
    k: '0 から 1。0.3 は上位 30 %。',
    qini: '効果の見積もりが高い順に並べたときの並びの良さ。1 は理想の並び、0 はランダムに割り当てた場合と同じ。負はランダムより悪いことを表します。',
    uplift_at_k:
      '効果の見積もりの高い順の上位 K 割の行での、処置群と対照群の結果の平均の差。上位に処置群か対照群の行が無ければ「-」。',
    effect: '分割の全ての行での、処置群と対照群の結果の平均の差 (ランダムに割り当てた場合の効果)',
    estimated: '分割の全ての行での、効果の見積もりの平均',
  },
  // 価格の最適化 (ML-Quest の価格の最適化の骨組み)
  price: {
    rows: null,
    products: '値段を選ぶ商品の数。商品の id の列が無ければ行の数。',
    mae: '記録の値段で予測した販売数と、記録の販売数の差の絶対値の平均 (単位は販売数)',
    rmse: '記録の値段で予測した販売数と、記録の販売数の差の二乗平均の平方根。大きく外れた予測を重く数えます。',
    elasticity:
      '今の値段を 1 % 上げたときに予測した数が何 % 変わるかの商品の平均。-2 は 2 % 減ります。良し悪しの向きはありません。',
    elasticity_counted: '今の値段での予測した数が 0 の商品は数えません',
    profit: '商品ごとの 1 行あたりの見込みの利益 ((値段 − 原価) × 予測した数) の和',
    current_profit: '今の値段での、商品ごとの 1 行あたりの見込みの利益の和',
    profit_gain: '選んだ値段での見込みの利益から、今の値段での見込みの利益を引いた値。0 以上。',
    profit_ratio:
      '選んだ値段での見込みの利益を、今の値段での見込みの利益で割った値。100 % は変化なし。今の利益が 0 以下なら「-」。',
    changed: '選んだ変える割合が 0 % でない商品の数',
    max_change: '値段を変える割合の絶対値の上限 (ガードレール指標)。超える候補は選びません。',
  },
  // 需要の予測と発注 (ML-Quest の需要の予測と発注の骨組み)
  demand_levels: {
    level: '学んだ分位点の水準。0.9 は需要がこの数を超えない見込みが 90 %。',
    loss: 'この水準の分位点の予測と予測期間の需要から求めた pinball loss の、行の平均',
  },
  demand: {
    rows: '発注を決める日の行 (商品と日) の数',
    products: null,
    mae: '0.5 の分位点の予測と、予測期間の需要の差の絶対値の平均 (単位は需要の単位)',
    pinball_loss: '学んだ全ての水準の pinball loss の平均。水準ごとの値は demand_levels の表。',
    order_cost:
      '水準 τ の分位点から在庫を引いた発注の数での、実際の需要での損の和 (品切れの損 × 足りない数 + 売れ残りの損 × 余った数)',
    order_cost_baseline:
      '前の期間の需要と同じ数 (在庫を引いた数) を発注したときの、実際の需要での損の和',
    order_cost_ratio:
      '選んだ発注の数での損を、前の期間と同じ数を発注した場合の損で割った値。100 % は変化なし。前の期間の損が 0 なら「-」。',
    order_cost_diff:
      '選んだ発注の数での損から、前の期間と同じ数を発注した場合の損を引いた値。負なら比べる相手より損が小さくなります。',
    capped: '発注の数の上限 (ガードレール指標) を超えたため、上限で切った行の数',
    level: '品切れの損 / (品切れの損 + 売れ残りの損)',
    max_order: '1 回の発注の数の上限 (ガードレール指標)',
  },
  // 結果の良し悪しの判定と, 問題の言葉の要点 (ML-Quest のテンプレートが書く評価)
  trivial: {
    rows: null,
    correct: null,
    accuracy: 'モデルが当てた数を比べた行の数で割った値。学習に使っていない分割の行で測った。',
    // 相手は行ごとに違う (いつも同じ答えを返すモデル, 今のやり方, 頭だけ学習したモデルなど)
    // ので, どこを見れば相手が分かるかを言う文にする
    trivial_correct: '一覧と比較では見出しに、評価のタブでは同じ行に出る相手が当てた数',
    trivial_answer: null,
    trivial_name: null,
    trivial_rate: '問題の設定に書いた、今のやり方の accuracy',
    better_rows: null,
    worse_rows: null,
    error: null,
    trivial_error: '問題の設定に書いた、今のやり方のずれ',
    error_name: null,
    // 問題の設定で選んだ指標で, 予測する列ごとに比べた行の列 (判定には使わない).
    // 指標の名前は ML-Quest が書いた英字のまま出す (MAE, RMSE, cross-entropy loss, accuracy)
    metric: '問題の設定で選んだ指標で、予測する列ごとに比べた行です。判定には使いません。',
    metric_name: null,
    column: null,
    value: '比べた指標でのモデルの値',
    trivial_value: '比べた指標での比べる相手の値',
    diff_mean:
      'モデル − 相手の差です。良いのは、accuracy では大きいほう、MAE、RMSE、cross-entropy loss では小さいほうです。RMSE の行は、二乗誤差の差の平均です。',
    diff_sd: '行ごとの差 (モデル − 相手) の標準偏差。1 行なら「-」。',
  },
  outcomes: {
    rows: null,
    hit: '行動が要る行に、行動すると答えた数',
    miss: '行動が要る行に、行動しないと答えた数',
    false_alarm: '行動が要らない行に、行動すると答えた数',
    pass: '行動が要らない行に、行動しないと答えた数',
    positive: null,
  },
  target_errors: {
    column: null,
    mae: '予測と正解の差の絶対値の平均',
    trivial_mae: '学習用の行の平均をいつも答えたときのずれ',
    rows: null,
    value_unit:
      '「前処理で作り直した値の単位」は、条件で作った値や番号に変えた値のまま数えたことを表し、データの列の値とは比べられません。この列が無い表は、データセットを書き出したときの単位で数えています。目的変数に対数などをかけていれば、元の単位とは違います。',
  },
  // 今のやり方と比べなかったときに ML-Quest のテンプレートが書く 1 行の表. 判定の文にも同じことが出る
  current_untested: {
    name: null,
    question: 'この問いに答えて学習し直すと、問題の設定で答えた比べる相手とも比べます。',
    reason: null,
  },
}

/** 需要の予測と発注の評価の名前か (demand_<分割>, demand_levels_<分割>) */
export function isDemandEvaluation(evaluation: string): boolean {
  const kind = evaluationKind(evaluation)
  return kind === 'demand' || kind === 'demand_levels'
}

/** 価格の最適化の評価の名前か (price_<分割>) */
export function isPriceEvaluation(evaluation: string): boolean {
  return evaluationKind(evaluation) === 'price'
}

/** 効果の見積もりの評価の名前か (uplift_<分割>, qini_curve_<分割>) */
export function isUpliftEvaluation(evaluation: string): boolean {
  const kind = evaluationKind(evaluation)
  return kind === 'uplift' || kind === 'qini_curve'
}

/** 曲線に描く列 (名前の分かる評価で, 横軸と目盛りの違う列を除くもの). 知らない評価は null */
export function curveColumns(evaluation: string): string[] | null {
  return evaluationKind(evaluation) === 'qini_curve' ? ['qini', 'random'] : null
}

/** 異常の検知の評価の名前か (anomaly_<分割>, anomaly_scores_<分割>, anomaly_top_<分割>) */
export function isAnomalyEvaluation(evaluation: string): boolean {
  const kind = evaluationKind(evaluation)
  return kind === 'anomaly' || kind === 'anomaly_scores' || kind === 'anomaly_top'
}

/**
 * 名前の分かる評価の日本語の名前 (ML-Quest の EVALUATION_TITLES をバックエンドから読んだ表から
 * 引く). 知らない評価と, 名前の表に無い評価は null
 */
export function evaluationTitle(evaluation: string): string | null {
  const kind = evaluationKind(evaluation)
  return kind === null ? null : evaluationKindTitle(kind)
}

/**
 * 評価に固有の列の日本語の名前と説明. 名前は ML-Quest の表から引き, 名前の表を読めなかった
 * ときは列の名前のまま出す. 判定を件で数えた実験 (unit が件) は件で数える列の名前を引く.
 * 評価に固有でない列は undefined
 */
function evaluationLabel(
  evaluation: string,
  column: string,
  notes?: MetricNotes,
  unit?: string,
): MetricLabel | undefined {
  const kind = evaluationKind(evaluation)
  if (kind === null) return undefined
  const name = evaluationColumnName(kind, column, unit)
  const own = Object.hasOwn(EVALUATION_NOTES, kind) ? EVALUATION_NOTES[kind] : undefined
  const noted = own !== undefined && Object.hasOwn(own, column)
  if (name === null && !noted) return undefined
  // 評価の説明が無い指標の列に添える, 指標の意味の文
  const note = noted ? own[column] : (noteOf(column, notes) ?? null)
  return {
    label: name ?? column,
    note: typeof note === 'function' ? note() : (note ?? null),
  }
}

/** 指標か評価の列の日本語の名前と, 添える説明 (無ければ null) */
export interface MetricLabel {
  label: string
  note: string | null
}

/**
 * 指標か評価の列の名前の日本語の名前. 評価の名前を渡すと, その評価に固有の列も引く (unit は
 * 実験の判定で数えた単位. 件なら件で数える列の名前). <指標>_baseline と <指標>_diff は指標の
 * 名前に「比べる相手の値」などを添える. 意味の文は notes (実験にコピーした問題の設定に合う文)
 * を先に引く. 知らない名前は null
 */
export function metricLabel(
  name: string,
  evaluation?: string,
  notes?: MetricNotes,
  unit?: string,
): MetricLabel | null {
  const metric = name.slice(name.lastIndexOf('/') + 1)
  const own = evaluation ? evaluationLabel(evaluation, metric, notes, unit) : undefined
  if (own) return own
  const note = noteOf(metric, notes)
  if (note !== undefined) return { label: metricName(metric), note }
  for (const [suffix, word] of COMPARE_SUFFIXES) {
    const base = metric.slice(0, -suffix.length)
    if (metric.endsWith(suffix) && noteOf(base, notes) !== undefined) {
      return { label: `${metricName(base)} (${word})`, note: null }
    }
  }
  return null
}

/**
 * 列の名前の段階 (train/ など) の名前. train, valid, test は /api/names の splits (ML-Inference の
 * SPLIT_NAMES) の名前をそのまま使う. train_eval (学習を終えた重みで学習用の分割を評価し直した値) は
 * このアプリが決める値なので, 名前はここに 1 つだけ置く. 分割の名前の表に無い段階は null
 */
export function phaseName(phase: string): string | null {
  const key = phase === 'train_eval' ? 'train' : phase
  if (!Object.hasOwn(getNames().splits, key)) return null
  const split = splitName(key)
  return phase === 'train_eval' ? `評価し直した${split}` : split
}

/** 学習の記録の列の名前の頭に付く段階 (名前は phaseName で引く) */
const NAMED_PHASES = new Set(['train', 'train_eval', 'valid', 'test'])

/**
 * 列の名前の段階を, 指標の名前の前に添える語にする (例: valid/loss は「検証用の」). 比較の画面で
 * 同じ指標の段階を見分けるために添える. 名前の表を読めなかったときは段階の値で書く (「valid の」).
 * 段階の無い名前と, 知らない段階は空文字
 */
export function phaseWord(name: string): string {
  const slash = name.indexOf('/')
  if (slash < 0) return ''
  const phase = name.slice(0, slash)
  if (!NAMED_PHASES.has(phase)) return ''
  const label = phaseName(phase) ?? phase
  return `${label}${/[A-Za-z]$/.test(label) ? ' ' : ''}の`
}

/**
 * 指標の列の名前 (valid/qini など) を画面の名前にする (「検証用の Qini 係数」). 段階 (valid/ など) は
 * 「検証用の」などにして前に添え, 英字の名前 (loss など) との間には空白を置く. 説明の無い指標 (MAE など)
 * も名前の表にあれば名前で出す. 名前の分からない指標は null
 */
export function knownMetricText(name: string): string | null {
  const metric = name.slice(name.lastIndexOf('/') + 1)
  const label =
    metricLabel(name)?.label ??
    (Object.hasOwn(getNames().metrics, metric) ? metricName(metric) : null)
  if (label === null) return null
  const phase = phaseWord(name)
  const gap = phase && /^[A-Za-z]/.test(label) ? ' ' : ''
  return `${phase}${gap}${label}`
}

/** 指標の列の名前を画面の名前にする (knownMetricText). 名前の分からない指標は記録の名前のまま */
export function metricText(name: string): string {
  return knownMetricText(name) ?? name
}

/** 日本語の名前と説明を 1 つの文にする (グラフの見出しに添える). 知らない名前は null */
export function metricNote(name: string, evaluation?: string, notes?: MetricNotes): string | null {
  const found = metricLabel(name, evaluation, notes)
  if (!found) return null
  return found.note ? `${found.label} (${found.note.replace(/。$/, '')})` : found.label
}
