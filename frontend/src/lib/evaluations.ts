import type {
  Evaluation,
  EvaluationValue,
  GuardCheck,
  RunEvaluations,
  RunSummary,
  ValueUnit,
} from '../api/client'
import { metricLabel } from './metrics'

// 一覧と比較に並べる評価の列の上限 (表の幅を保つため)
export const MAX_LIST_COLUMNS = 3
export const MAX_COMPARE_COLUMNS = 6

// 評価の列で並べ替えるときの並べ替えの名前の頭
export const EVALUATION_SORT_PREFIX = 'ev:'

// 評価の列を 1 つも並べないことを URL に残す目印 (ev= の空の値)
export const NO_COLUMNS = ''

/** テスト用の評価の 1 つの列 (全ての実験を合わせたもの) */
export interface EvaluationColumn {
  /** <評価の名前>:<列> (判定の表と損の差の表の相手ごとの列は後ろに @<相手の目印>) */
  key: string
  evaluation: string
  column: string
  guard: boolean
  diff: boolean
  /** 指標の向き (実験で違う場合や分からない場合は null) */
  better: EvaluationValue['better']
  baseline: string | null
  /**
   * 判定の表と損の差の表の相手ごとの列の, 相手の種類の呼び方 (見出しに添える. 実験ごとの
   * 相手の名前は値の側に出す). 相手ごとの列でなければ null
   */
  rival: string | null
}

/**
 * 評価の値の列の名前 (評価の名前に : は入らない). 判定の表と損の差の表の相手ごとの値は,
 * 相手の種類から決めた目印を @ の後に付ける (実験どうしで相手の数や順が違っても,
 * 同じ相手を同じ列にするため)
 */
export function valueKey(
  value: Pick<EvaluationValue, 'evaluation' | 'column' | 'rival_key'>,
): string {
  const rival = value.rival_key ? `@${value.rival_key}` : ''
  return `${value.evaluation}:${value.column}${rival}`
}

/**
 * 列の名前に当たる列. 無ければ, @ の付かない古い名前として, その名前に @ を付けた
 * 最初の列 (相手ごとの列に目印を付ける前の URL の列と並べ替えを残すため. 前は相手が
 * 1 行の表だけを列にしていて, その行は ML-Quest がいつも最初に置く行だった)
 */
export function findColumn<T extends EvaluationColumn>(columns: T[], key: string): T | undefined {
  return (
    columns.find((column) => column.key === key) ??
    (key.includes('@') ? undefined : columns.find((column) => column.key.startsWith(`${key}@`)))
  )
}

/** 評価の列の見出しの名前 (日本語の名前か列の名前に, 相手ごとの列は相手の名前を添える) */
export function columnText(column: EvaluationColumn): string {
  const label = metricLabel(column.column, column.evaluation)?.label ?? column.column
  return column.rival ? `${label} (${column.rival})` : label
}

/** 実験の評価の値を列の名前で引く */
export function findValue(
  evaluations: RunEvaluations | null | undefined,
  key: string,
): EvaluationValue | undefined {
  return evaluations?.values.find((value) => valueKey(value) === key)
}

/**
 * 当たりとして数えたクラスの違う実験が混ざっている, 実験の名前. 損と見逃しの数は当たりのクラスで
 * 変わるので, 混ざっていれば数だけでは比べられない. 比べる相手は「最も良い実験」と同じく名前が同じ
 * 実験で, 別の問題の実験とは比べない. クラスの分からない実験は数えない (間違った知らせを出さないため)
 */
export function mixedPositives(runs: NamedRun[]): Set<string> {
  return mixedNames(runs, (run) => run.evaluations?.positive)
}

/**
 * テスト用のずれを数えた値の単位が違う実験が混ざっている, 実験の名前. 目的変数に対数などを
 * かけたデータでは, 前の学習のスクリプトはかけた後の値で, 今のスクリプトは元の単位で数えるので,
 * 混ざっていれば数だけでは比べられない. 比べる相手と, 分からない実験の扱いは mixedPositives と同じ
 */
export function mixedUnits(runs: NamedRun[]): Set<string> {
  return mixedNames(runs, (run) => run.evaluations?.value_unit?.key)
}

/** 見分けるのに使う実験の値 (target_unit は検証用の値と学習曲線の単位) */
export type NamedRun = {
  name: string
  evaluations?: Pick<RunEvaluations, 'positive' | 'value_unit'> | null
  target_unit?: ValueUnit | null
}

/** 数え方 (read の値) の違う実験が混ざっている, 実験の名前. 値の無い実験は数えない */
export function mixedNames(
  runs: NamedRun[],
  read: (run: NamedRun) => string | null | undefined,
): Set<string> {
  const ways = new Map<string, Set<string>>()
  for (const run of runs) {
    const way = read(run)
    if (way == null) continue
    ways.set(run.name, (ways.get(run.name) ?? new Set()).add(way))
  }
  return new Set([...ways].filter(([, found]) => found.size > 1).map(([name]) => name))
}

/**
 * 全ての実験の評価の列を集める. 守る指標の表を先に, 次に評価の名前,
 * 表の列の順 (初めに出てきた順)
 */
export function collectColumns(list: (RunEvaluations | null | undefined)[]): EvaluationColumn[] {
  const columns = new Map<string, EvaluationColumn>()
  // 評価の中の列の順 (初めに出てきた位置)
  const orders = new Map<string, number>()
  for (const evaluations of list) {
    evaluations?.values.forEach((value, index) => {
      const key = valueKey(value)
      const known = columns.get(key)
      if (!known) {
        orders.set(key, index)
        columns.set(key, {
          key,
          evaluation: value.evaluation,
          column: value.column,
          guard: value.guard,
          diff: value.diff,
          better: value.better ?? null,
          baseline: value.baseline ?? null,
          rival: value.rival ?? null,
        })
        return
      }
      // 実験で向きが違えば分からないとする
      if (known.better !== (value.better ?? null)) known.better = null
      known.guard ||= value.guard
    })
  }
  return [...columns.values()].sort(
    (a, b) =>
      Number(b.guard) - Number(a.guard) ||
      (a.evaluation < b.evaluation ? -1 : a.evaluation > b.evaluation ? 1 : 0) ||
      (orders.get(a.key) ?? 0) - (orders.get(b.key) ?? 0),
  )
}

/**
 * 問題の設定で選んだ指標の名前. 実験の判定 (単純な答えと比べた表) が比べた指標を, 全ての実験から
 * 集める (判定は問題の設定で選んだ指標で比べるため)
 */
export function problemMetrics(runs: Pick<RunSummary, 'verdict'>[]): Set<string> {
  const metrics = new Set<string>()
  for (const run of runs) {
    for (const column of run.verdict?.columns ?? []) metrics.add(column.metric)
  }
  return metrics
}

/**
 * 並べる列. 選んだ列 (今ある列だけ) か, 選んでいないか選んだ列が全て無くなった
 * 場合は先頭の列. 先頭の列は, 問題の設定で選んだ指標 (preferred) の列, 守る指標の表,
 * 向きの分かる列の順にする (使う人が先に見たいのは問題で選んだ指標で, 行の数や K の
 * ような向きの無い列で幅を埋めないため). 列を並べない目印 (NO_COLUMNS) だけなら並べない
 */
export function chooseColumns(
  columns: EvaluationColumn[],
  requested: string[],
  limit: number,
  preferred: Set<string> = new Set(),
): EvaluationColumn[] {
  if (requested.length > 0 && requested.every((key) => key === NO_COLUMNS)) return []
  const chosen = requested
    .map((key) => findColumn(columns, key))
    .filter((column): column is EvaluationColumn => column !== undefined)
  const unique = [...new Map(chosen.map((column) => [column.key, column])).values()]
  if (unique.length > 0) return unique.slice(0, limit)
  const leading = [...columns].sort(
    (a, b) =>
      Number(preferred.has(b.column)) - Number(preferred.has(a.column)) ||
      Number(b.guard) - Number(a.guard) ||
      Number(b.better != null) - Number(a.better != null),
  )
  return leading.slice(0, limit)
}

/** 差を 0 とみなす幅 (計算の誤差で悪いとしないため) */
export const DIFF_TOLERANCE = 1e-12

/** 差の値の良し悪し. 向きが分からない値と差でない値は null */
export function diffTone(value: EvaluationValue | undefined): 'good' | 'bad' | 'same' | null {
  if (!value?.diff || value.value == null || !value.better) return null
  // 計算の誤差の幅は同じとする (バックエンドの DIFF_TOLERANCE と同じ)
  if (Math.abs(value.value) <= DIFF_TOLERANCE) return 'same'
  const better = value.better === 'lower' ? value.value < 0 : value.value > 0
  return better ? 'good' : 'bad'
}

/** 評価の列で初めに並べ替えるときの向き (良い順. 向きが分からなければ大きい順) */
export function initialDesc(column: EvaluationColumn | undefined): boolean {
  return column?.better !== 'lower'
}

/** 評価の列での並べ替え (key は <評価の名前>:<列>) */
export interface EvaluationSort {
  key: string
  desc: boolean
}

/** URL の並べ替え (sort=ev:<列>. desc=0 なら小さい順) を読む. 評価の列でなければ null */
export function readEvaluationSort(params: URLSearchParams): EvaluationSort | null {
  const value = params.get('sort') ?? ''
  if (!value.startsWith(EVALUATION_SORT_PREFIX) || value === EVALUATION_SORT_PREFIX) return null
  return { key: value.slice(EVALUATION_SORT_PREFIX.length), desc: params.get('desc') !== '0' }
}

/** 並べ替えを URL に書いたコピーを返す (他の値は残す) */
export function writeEvaluationSort(
  params: URLSearchParams,
  sort: EvaluationSort,
): URLSearchParams {
  const next = new URLSearchParams(params)
  next.set('sort', `${EVALUATION_SORT_PREFIX}${sort.key}`)
  if (sort.desc) next.delete('desc')
  else next.set('desc', '0')
  return next
}

/** 評価の値による絞り込みの 1 つ (<列><比べ方><数>) */
export interface ValueFilter {
  key: string
  op: '<' | '<=' | '>' | '>='
  threshold: number
}

const FILTER_PATTERN = /^([^<>=\s]+?)(<=|>=|<|>)(-?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?)$/i

/**
 * 検索の語を, 評価の値による絞り込みと残りの語に分ける. 列は <評価の名前>:<列> か,
 * 1 つの評価だけにある列の名前. 列に当たらない語は文字の語のまま
 */
export function parseValueFilters(
  query: string,
  columns: EvaluationColumn[],
): { filters: ValueFilter[]; words: string[]; unresolved: string[] } {
  const filters: ValueFilter[] = []
  const words: string[] = []
  // 比べ方の形なのに列に当たらなかった語 (ユーザーに知らせる)
  const unresolved: string[] = []
  for (const word of query.split(/\s+/).filter(Boolean)) {
    const match = FILTER_PATTERN.exec(word)
    const key = match ? resolveColumn(match[1]!, columns) : undefined
    if (match && key) {
      filters.push({ key, op: match[2] as ValueFilter['op'], threshold: Number(match[3]) })
    } else {
      if (match && columns.length > 0) unresolved.push(word)
      words.push(word.toLowerCase())
    }
  }
  return { filters, words, unresolved }
}

/**
 * 絞り込みの列の名前を, 列の名前 (<評価の名前>:<列>) にする (大文字と小文字は区別しない).
 * @ の付かない古い列の名前と, 相手ごとに何列もある列の名前だけの語は, findColumn と同じく
 * その名前に @ を付けた最初の列に読み替える
 */
function resolveColumn(name: string, columns: EvaluationColumn[]): string | undefined {
  const lower = name.toLowerCase()
  const lowered = columns.map((column) => ({
    ...column,
    key: column.key.toLowerCase(),
    original: column.key,
  }))
  const found = findColumn(lowered, lower)
  if (found) return found.original
  // 列の名前だけの語は, 1 つの評価の列 (相手ごとの列を含む) だけに当たれば, その列
  const same = columns.filter((column) => column.column.toLowerCase() === lower)
  const bases = new Set(same.map((column) => `${column.evaluation}:${column.column}`))
  return bases.size === 1 ? findColumn(columns, [...bases][0]!)?.key : undefined
}

/** 実験の評価の値が絞り込みに合うか. その値の無い実験は合わない */
export function matchesValueFilters(
  evaluations: RunEvaluations | null | undefined,
  filters: ValueFilter[],
): boolean {
  return filters.every(({ key, op, threshold }) => {
    const value = findValue(evaluations, key)?.value
    if (value == null) return false
    switch (op) {
      case '<':
        return value < threshold
      case '<=':
        return value <= threshold
      case '>':
        return value > threshold
      case '>=':
        return value >= threshold
    }
  })
}

// 守る指標の判定の画面の言葉
export const GUARD_LABELS: Record<GuardCheck['state'], string> = {
  dropped: '低下',
  kept: '維持',
  unknown: '判断不可',
}

/** 守る指標の判定の説明 (落ちた指標と判断できなかった理由) */
export function guardDetail(guard: GuardCheck): string {
  const lines = [
    ...guard.dropped.map((item) => `低下: ${item}`),
    ...guard.unknown.map((item) => `判断不可: ${item}`),
  ]
  return lines.length > 0
    ? lines.join('\n')
    : 'テストデータでのガードレール指標はどれも比べる相手より悪化していません'
}

// 比べる相手との表の形の差の列の終わり (ML-Found の docs/FORMAT.md)
const DIFF_SUFFIX = '_diff'

/**
 * 比べる相手との差の列 (<指標>_diff で, <指標> の列も表にあるもの) の値を,
 * 一覧の評価の値と同じ形にする. 差の列でない, 数でない, 向き (better) の無い値は null
 */
export function diffValue(
  evaluation: Evaluation,
  column: string,
  value: unknown,
): EvaluationValue | null {
  const metric = column.slice(0, -DIFF_SUFFIX.length)
  const better = evaluation.better[column]
  if (
    !column.endsWith(DIFF_SUFFIX) ||
    metric === '' ||
    !evaluation.columns.includes(metric) ||
    typeof value !== 'number' ||
    !Number.isFinite(value) ||
    !better
  ) {
    return null
  }
  return {
    evaluation: evaluation.name,
    column,
    value,
    guard: evaluation.guard,
    diff: true,
    better,
    baseline: evaluation.baseline,
  }
}

/** 日本語の名前が他の列と同じ列のキー (見出しに評価の名前を添えて見分ける) */
export function sameLabelKeys(columns: EvaluationColumn[]): Set<string> {
  const text = (column: EvaluationColumn) =>
    column.rival || metricLabel(column.column, column.evaluation) ? columnText(column) : column.key
  const counts = new Map<string, number>()
  for (const column of columns) counts.set(text(column), (counts.get(text(column)) ?? 0) + 1)
  return new Set(
    columns.filter((column) => (counts.get(text(column)) ?? 0) > 1).map((column) => column.key),
  )
}
