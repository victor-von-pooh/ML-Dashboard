import { ITEM_UNIT, ROW_UNIT } from './countUnit'

/**
 * 画面に出す名前の表 (バックエンドの `/api/names` が返す表)
 *
 * 名前は値を決めているライブラリが持つ. 指標 (名前, 向き, 意味の文), 役割, 出力の形, 作り方, 評価の種類と列, 意思決定の欄, 判定のバッジの語は ML-Quest,
 * 前処理の手順, 正解の出どころ, 終わり方は ML-EDA, 分割と異常の度合いの決め方は ML-Inference, モデルの定義を
 * コピーしなかった理由と Optimizer, Scheduler の引数の名前は ML-Found, ジョブと実験の状態は
 * このアプリのバックエンドが持つ. 画面は名前の表を持たず, 起動のときに 1 回読んだ表から引く.
 * 読み込む前と, 表に無いキーは, キーをそのまま出す
 */
export interface Names {
  /** 指標の名前 (キーは学習の記録と評価の列の名前) */
  metrics: Record<string, string>
  /** 前処理の手順の名前 (キーは ML-EDA の手順の名前 op) */
  steps: Record<string, string>
  /** 役割の名前 (キーは task.yaml の role) */
  roles: Record<string, string>
  /** 出力の形の名前 (キーは task.yaml の output) */
  outputs: Record<string, string>
  /** 正解の出どころの名前 (キーは task.yaml の target.origin.type) */
  origins: Record<string, string>
  /** エピソードの終わり方の名前 (キーは安全上の制約付きの評価の end) */
  ends: Record<string, string>
  /** 分割の名前 (キーは評価の split と, 学習の記録の列の頭の train, valid) */
  splits: Record<string, string>
  /** 異常の度合いの決め方の名前 (キーは config の anomaly.score) */
  scores: Record<string, string>
  /** モデルの定義をコピーしなかった理由の文 (キーは source.yaml の model_spec の status) */
  skips: Record<string, string>
  /** ジョブと実験の状態の名前 (キーはジョブの state と実験の status) */
  states: Record<string, string>
  /** Optimizer の引数の名前 (キーは config の optimizer.params の引数) */
  optimizer_params: Record<string, string>
  /** Scheduler の引数の名前 (キーは config の scheduler.params の引数) */
  scheduler_params: Record<string, string>
  /** 作り方の名前 (キーは task.yaml の method) */
  methods: Record<string, string>
  /** 評価の種類の名前 (キーは評価の種類. 分割の付く評価は分割を除いた名前) */
  evaluation_titles: Record<string, string>
  /** 評価の種類ごとの列の名前 (評価の種類から, 列と名前の表への表) */
  evaluation_columns: Record<string, Record<string, string>>
  /**
   * 判定の文を件で数える実験 (音声や画像などのファイル) で, evaluation_columns の代わりに使う列の
   * 名前 (ML-Quest の ITEM_COLUMN_NAMES. 無い列は evaluation_columns の名前)
   */
  item_columns: Record<string, Record<string, string>>
  /**
   * 名前がデータで決まる列 (数値の配列の 1 件ごとの誤差の rmse:<チャンネル> など) の, 評価の種類ごとの
   * 名前の始まりと画面の名前 (ML-Quest の COLUMN_PREFIX_NAMES. {name} に始まりの後ろの名前を入れる)
   */
  column_prefixes: Record<string, Record<string, string>>
  /** 判定の表の unit の列の値 (item) から, 数える単位の名前 (件) への表 (ML-Quest の判定の ITEM_ROWS と ITEM_UNIT) */
  row_units: Record<string, string>
  /** 意思決定の欄の名前 (キーは problem.yaml の decision の項目) */
  decision_fields: Record<string, string>
  /** 意思決定の型ごとに名前の変わる欄 (型から, 欄と名前の表への表) */
  decision_type_fields: Record<string, Record<string, string>>
  /** 判定のバッジの語 (キーは ML-Quest の判定の level. good, unclear, bad, unknown) */
  level_badges: Record<string, string>
  /**
   * 指標の向き (ML-Quest の metric_better. キーは METRICS の値, 別名, METRIC_EXTRA_BETTER の指標.
   * 値は higher か lower)
   */
  metric_better: Record<string, string>
  /** 指標の共通の意味の文 (ML-Quest の metric_note. キーは指標の名前) */
  metric_notes: Record<string, string>
}

/** 読み込む前の空の表 */
const EMPTY: Names = {
  metrics: {},
  steps: {},
  roles: {},
  outputs: {},
  origins: {},
  ends: {},
  splits: {},
  scores: {},
  skips: {},
  states: {},
  optimizer_params: {},
  scheduler_params: {},
  methods: {},
  evaluation_titles: {},
  evaluation_columns: {},
  item_columns: {},
  column_prefixes: {},
  row_units: {},
  decision_fields: {},
  decision_type_fields: {},
  level_badges: {},
  metric_better: {},
  metric_notes: {},
}

let current: Names = EMPTY
const listeners = new Set<() => void>()

/** 読んだ名前の表を置き, 描き直すように通知する (欠けた表は空のまま) */
export function setNames(next: Partial<Names>): void {
  current = { ...EMPTY, ...next }
  for (const listener of listeners) listener()
}

/** 今の名前の表 (useSyncExternalStore で描き直すため, 置き直すまで同じもの) */
export function getNames(): Names {
  return current
}

/** 名前の表が置き直されたときに呼ぶ関数を足す (戻り値の関数を呼ぶと外れる) */
export function subscribeNames(listener: () => void): () => void {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}

/** 指標の名前 (表に無いキーはそのまま) */
export function metricName(metric: string): string {
  return Object.hasOwn(current.metrics, metric) ? current.metrics[metric]! : metric
}

/** 前処理の手順の名前 (表に無い手順は op のまま) */
export function stepName(op: string): string {
  return Object.hasOwn(current.steps, op) ? current.steps[op]! : op
}

/** エピソードの終わり方の名前 (表に無い値はそのまま) */
export function endName(value: string): string {
  return Object.hasOwn(current.ends, value) ? current.ends[value]! : value
}

/** 分割の名前 (表に無い値はそのまま) */
export function splitName(value: string): string {
  return Object.hasOwn(current.splits, value) ? current.splits[value]! : value
}

/** 異常の度合いの決め方の名前 (表に無い値はそのまま) */
export function scoreName(value: string): string {
  return Object.hasOwn(current.scores, value) ? current.scores[value]! : value
}

/** モデルの定義をコピーしなかった理由の文 (表に無い値は null) */
export function skipReason(status: string): string | null {
  return Object.hasOwn(current.skips, status) ? current.skips[status]! : null
}

/** ジョブと実験の状態の名前 (表に無い値はそのまま) */
export function stateName(value: string): string {
  return Object.hasOwn(current.states, value) ? current.states[value]! : value
}

/** 判定のバッジの語 (キーは ML-Quest の判定の level. 表に無い値はそのまま) */
export function levelBadge(level: string): string {
  return Object.hasOwn(current.level_badges, level) ? current.level_badges[level]! : level
}

/** 評価の種類の名前 (表に無い種類は null. 呼ぶ側は評価の名前のまま出す) */
export function evaluationKindTitle(kind: string): string | null {
  const titles = current.evaluation_titles
  return Object.hasOwn(titles, kind) ? titles[kind]! : null
}

/**
 * 評価の種類の列の名前 (表に無い列は null). 判定を件で数えた実験 (unit が件) は, 件で数える
 * 列の名前 (「比べた件の数」など) を先に引く. 名前がデータで決まる列は名前の始まりから引く
 */
export function evaluationColumnName(
  kind: string,
  column: string,
  unit: string = ROW_UNIT,
): string | null {
  const items = Object.hasOwn(current.item_columns, kind) ? current.item_columns[kind] : undefined
  if (unit === ITEM_UNIT && items && Object.hasOwn(items, column)) return items[column]!
  const columns = Object.hasOwn(current.evaluation_columns, kind)
    ? current.evaluation_columns[kind]
    : undefined
  if (columns && Object.hasOwn(columns, column)) return columns[column]!
  // 名前がデータで決まる列 (rmse:<チャンネル> など) は, 名前の始まりから引く
  const heads = Object.hasOwn(current.column_prefixes, kind)
    ? current.column_prefixes[kind]
    : undefined
  for (const [head, text] of Object.entries(heads ?? {})) {
    if (column.startsWith(head) && column.length > head.length) {
      // 値をそのまま渡すと, 名前の中の $ が置き換えの記号に読まれるので関数で渡す
      return text.replace('{name}', () => column.slice(head.length))
    }
  }
  return null
}

/** 判定の表の unit の列の値 (item) を数える単位の名前 (件) にする. 表に無い値はそのまま */
export function rowUnitName(value: string): string {
  return Object.hasOwn(current.row_units, value) ? current.row_units[value]! : value
}

/**
 * 意思決定の欄の名前 (ML-Quest の decision_field_name と同じ引き方. 型で名前の変わる欄は型の
 * 名前を先に引く). 表に無い欄は null
 */
export function decisionFieldName(type: string, field: string): string | null {
  const typed = Object.hasOwn(current.decision_type_fields, type)
    ? current.decision_type_fields[type]
    : undefined
  if (typed && Object.hasOwn(typed, field)) return typed[field]!
  return Object.hasOwn(current.decision_fields, field) ? current.decision_fields[field]! : null
}
