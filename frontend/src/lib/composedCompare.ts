// 式を組み立てて学習した実験どうしを比べるための, 変えた数, 結果の値, 求めた値の並べ方
import type { Evaluation, RunResults } from '../api/client'
import { numberOutline, numberEntries, sameNumber, spotLabel } from './composeNumbers'
import type { NumberEntry } from './composeNumbers'
import { SOLUTION_TABLE, type ComposedGroup } from './composedOutputs'
import type { CsvTable } from './csv'
import { formatMetric } from './format'
import { metricLabel } from './metrics'

type Settings = Record<string, unknown>

function dictOf(value: unknown): Settings {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? (value as Settings)
    : {}
}

/** 項目の辞書から, 式の形に関わらない設定を除く */
function without(items: unknown, key: string): Settings {
  return Object.fromEntries(
    Object.entries(dictOf(items)).map(([name, item]) => {
      const { [key]: _, ...rest } = dictOf(item)
      return [name, rest]
    }),
  )
}

/** その場所の値を置き換える (途中の辞書は写しを作る) */
function replaced(settings: Settings, path: string[], value: unknown): Settings {
  const [name, ...rest] = path
  return {
    ...settings,
    [name!]: rest.length === 0 ? value : replaced(dictOf(settings[name!]), rest, value),
  }
}

/**
 * 数を除いた式の形. 同じなら, 数だけが違う同じ課題.
 *
 * 学び方の設定 (重み, 更新の回数, 点の数) と, 比べる既知の値と, 学習の後に出すものは, 課題を
 * 変えないので除く
 */
export function formulaShape(config: unknown): string | null {
  const compose = dictOf(config).compose
  if (compose === undefined || compose === null) return null
  const { steps: _steps, points: _points, uses: _uses, ...body } = dictOf(compose)
  let shape: Settings = {
    compose: {
      ...body,
      terms: without(body.terms, 'weight'),
      measures: without(body.measures, 'known'),
    },
  }
  for (const entry of numberEntries(shape))
    shape = replaced(shape, entry.path, numberOutline(entry))
  return JSON.stringify(shape)
}

/** 実験ごとの値を持つ, 比べる表の 1 行 */
export interface CompareRow {
  name: string
  /** 名前に添える説明 */
  note?: string
  /** 実験の順の値. その実験に無ければ null */
  values: (number | string | null)[]
  /** 差を割合でも言えるか (0 に近い値や, 破った量では言わない) */
  relative?: boolean
  /**
   * 値が, 書いたままの字か (number は 1 つの数, text は式か表). 使う人の書いた数は, 桁の多い所
   * だけを変えることもあるので丸めない
   */
  written?: 'number' | 'text'
}

function sameValues(values: (number | string | null)[]): boolean {
  return values.every(
    (value) =>
      value === values[0] || (value !== null && sameNumber(String(value), String(values[0]))),
  )
}

/**
 * 実験の設定の, 式の中の数の違い. 違う数だけを返す.
 * 式の形か表の大きさが違う所は, 数を 1 つずつ対応させられないので, 書いたままの字で並べる
 */
export function changedNumbers(configs: unknown[]): CompareRow[] {
  const maps = configs.map(
    (config) => new Map(numberEntries(config).map((entry) => [JSON.stringify(entry.path), entry])),
  )
  const keys = [...new Set(maps.flatMap((map) => [...map.keys()]))]
  return keys.flatMap((key): CompareRow[] => {
    const entries = maps.map((map) => map.get(key))
    const first = entries.find((entry): entry is NumberEntry => entry !== undefined)!
    const aligned = entries.every(
      (entry) => entry !== undefined && numberOutline(entry) === numberOutline(first),
    )
    const rows: CompareRow[] = aligned
      ? first.spots.map((spot, index) => ({
          name: spotLabel(first, spot),
          written: 'number',
          values: entries.map((entry) => entry!.spots[index]!.text),
        }))
      : [
          {
            name: first.name,
            written: 'text',
            values: entries.map((entry) => {
              if (!entry) return null
              return typeof entry.value === 'string' ? entry.value : JSON.stringify(entry.value)
            }),
          },
        ]
    return rows.filter((row) => !sameValues(row.values))
  })
}

const numberOrNull = (value: unknown) =>
  typeof value === 'number' && Number.isFinite(value) ? value : null

/** 実験ごとの行を, 名前でまとめて並べる (初めに出た順) */
function gather(
  tables: { name: string; note?: string; relative?: boolean; value: number | null }[][],
): CompareRow[] {
  const rows = new Map<string, CompareRow>()
  for (const [index, table] of tables.entries())
    for (const { name, note, relative, value } of table) {
      const key = JSON.stringify([name, note])
      const row = rows.get(key) ?? {
        name,
        note,
        relative,
        values: tables.map((): number | null => null),
      }
      row.values[index] = value
      rows.set(key, row)
    }
  return [...rows.values()]
}

const evaluationOf = (results: RunResults | undefined, name: string): Evaluation | undefined =>
  results?.evaluations.find((evaluation) => evaluation.name === name)

/**
 * 式ごとの結果の値. 小さくする式は値, 守る式は最も大きく破った量を, 確認に使う値の前に並べる.
 * 比べる相手の値は「テスト用の評価」の表にあるので入れない
 */
export function resultRows(results: (RunResults | undefined)[]): CompareRow[] {
  const terms = results.map((result) =>
    (evaluationOf(result, 'terms')?.rows ?? []).map((row) => {
      const kept = row.kind === '満たす'
      return {
        name: String(row.name),
        note: kept ? '守る式を最も大きく破った量' : '小さくする式の値',
        relative: !kept,
        value: numberOrNull(kept ? row.worst : row.value),
      }
    }),
  )
  const measures = results.map((result) => {
    const evaluation = evaluationOf(result, 'measures')
    return (evaluation?.columns ?? [])
      .filter((column) => !/_(baseline|known)$/.test(column))
      .map((column) => ({
        name: column,
        note: '確認に使う値',
        relative: true,
        value: numberOrNull(evaluation!.rows[0]?.[column]),
      }))
  })
  return [...gather(terms), ...gather(measures)]
}

/** 順番か割り当てを番号で答える, 求める値の名前 */
function numberedUnknowns(configs: unknown[]): string[] {
  return configs.flatMap((config) =>
    Object.entries(dictOf(dictOf(dictOf(config).compose).unknowns)).flatMap(([name, item]) => {
      const { order, choice } = dictOf(item)
      return order != null || choice != null ? [name] : []
    }),
  )
}

/**
 * 求めた値の表の列が, 順番か割り当ての番号かを返す関数を作る. 番号の大小には意味が無いので,
 * 差を出さない. 使う値の表は, 何の番号かが列の名前から分からないので見ない.
 *
 * 求めた値をまとめた表の列の見出しは, 求める値の名前か, 名前の後に列の番号か行の名前を足した
 * もの (担当, 担当_0, 担当 東)
 */
export function numberingIn(
  group: Pick<ComposedGroup, 'key' | 'unknown'>,
  configs: unknown[],
): (column: string) => boolean {
  const names = numberedUnknowns(configs)
  if (group.unknown !== null) {
    const numbered = names.includes(group.unknown)
    return () => numbered
  }
  if (group.key !== SOLUTION_TABLE) return () => false
  return (column) =>
    names.some(
      (name) => column.startsWith(name) && /^(?:_\d+| .+)?$/.test(column.slice(name.length)),
    )
}

type Cell = number | string | null

/** 見出しと行だけの表 */
export interface PlainTable {
  columns: string[]
  rows: Cell[][]
}

/**
 * 評価の表を, 見出しと行だけにする. 0 から数えた番号の列は, ほかの表と同じく 1 からにする.
 * 名前の分かる列 (書かせた文など) は, 実験の画面と同じ日本語の名前で出す
 */
export function evaluationCells(evaluation: Evaluation): PlainTable {
  return {
    columns: evaluation.columns.map((column) =>
      column === 'index' ? '番号' : (metricLabel(column, evaluation.name)?.label ?? column),
    ),
    rows: evaluation.rows.map((row) =>
      evaluation.columns.map((column): Cell => {
        const value = row[column]
        if (column === 'index' && typeof value === 'number') return value + 1
        return typeof value === 'number' || typeof value === 'string' ? value : null
      }),
    ),
  }
}

/** CSV の表を, 見出しと行だけにする */
export function csvCells(table: CsvTable): PlainTable {
  return {
    columns: table.columns,
    rows: table.rows.map((row) =>
      row.map((text, index): Cell => {
        if (text.trim() === '') return null
        return table.numeric.has(table.columns[index]!) ? Number(text) : text
      }),
    ),
  }
}

/** 並べた表の 1 列 */
export interface AlignedColumn {
  name: string
  /** 数の列か */
  numeric: boolean
  /** 順番か割り当ての番号の列か (差に意味が無い) */
  numbering: boolean
  /** どの実験でも同じ値か (同じなら 1 回だけ出す) */
  shared: boolean
  /** 実験の順の, 行ごとの値 */
  cells: Cell[][]
  /** 実験の順の, 行ごとに, 1 つ目の実験の値と違うか */
  differs: boolean[][]
}

/** 計算の誤差とみなす, 列の一番大きい値に対する割合 (解き直すと, 同じ答えでも末尾の桁は変わる) */
const SAME_RATIO = 1e-4

/**
 * 実験ごとの同じ表を, 行をそろえて並べる. 列の名前か行の数が違えば, そろえられないので null.
 * numbered は, 列の値が順番か割り当ての番号かを返す
 */
export function alignTables(
  tables: PlainTable[],
  numbered: (column: string) => boolean = () => false,
): AlignedColumn[] | null {
  const [first] = tables
  if (!first || first.rows.length === 0) return null
  const same = tables.every(
    (table) =>
      table.rows.length === first.rows.length &&
      JSON.stringify(table.columns) === JSON.stringify(first.columns),
  )
  if (!same) return null
  return first.columns.map((name, column) => {
    const cells = tables.map((table) => table.rows.map((row) => row[column] ?? null))
    const values = cells.flat().filter((value): value is number => typeof value === 'number')
    // 番号は, 大きくても 1 つの違いが別の物を指す
    const numbering = numbered(name)
    const limit = numbering ? 0 : Math.max(0, ...values.map(Math.abs)) * SAME_RATIO
    const differs = cells.map((rows) =>
      rows.map((value, row) => {
        const base = cells[0]![row]!
        return typeof value === 'number' && typeof base === 'number'
          ? Math.abs(value - base) > limit
          : value !== base
      }),
    )
    return {
      name,
      numeric: cells.flat().every((value) => value === null || typeof value === 'number'),
      numbering,
      shared: !differs.some((rows) => rows.includes(true)),
      cells,
      differs,
    }
  })
}

/** 数の字の, 小数点より下の桁の数 (1e-5 は 5) */
function decimals(text: string): number {
  const [mantissa, exponent = '0'] = text.toLowerCase().split('e')
  return Math.max(0, (mantissa!.split('.')[1]?.length ?? 0) - Number(exponent))
}

/**
 * 書いた 2 つの数の差の字. 丸めずに, 書いた桁で出す (0.1 と 0.3 の差は 0.2). 差を言えなければ null
 */
export function writtenDifference(before: string, after: string): string | null {
  const difference = Number(after) - Number(before)
  if (!Number.isFinite(difference)) return null
  // toFixed に渡せる桁は 100 まで
  const digits = Math.min(100, Math.max(decimals(before), decimals(after)))
  const text = Math.abs(difference).toFixed(digits)
  return `${difference > 0 ? '+' : '-'}${digits > 0 ? text.replace(/\.?0+$/, '') : text}`
}

/** 2 つの値の差の字 (例: +228 (+41.8 %)). 差を言えなければ null */
export function differenceText(before: Cell, after: Cell, relative = false): string | null {
  if (typeof before !== 'number' || typeof after !== 'number') return null
  const difference = after - before
  // 計算の誤差だけの違いは 0 とする
  if (Math.abs(difference) <= Math.max(Math.abs(before), Math.abs(after)) * SAME_RATIO) return '0'
  const sign = difference > 0 ? '+' : '-'
  const text = `${sign}${formatMetric(Math.abs(difference))}`
  const ratio = Math.abs(difference / before) * 100
  return relative && Number.isFinite(ratio) && ratio < 1000
    ? `${text} (${sign}${ratio.toFixed(1)} %)`
    : text
}
