import type { Evaluation, Sample } from '../api/client'

/** 値の名前を「画面の言葉 (名前)」にする. 知らない名前はそのまま, 無ければ null */
export function labelOf(labels: Record<string, string>, value: string | null | undefined) {
  if (value == null) return null
  const label = Object.hasOwn(labels, value) ? labels[value] : undefined
  return label ? `${label} (${value})` : value
}

/** 見本のエポックの表示 (null は学習の後) */
export function sampleEpochLabel(epoch: number | null | undefined): string {
  return epoch == null ? '学習の後' : `エポック ${epoch}`
}

/** 1 つの名前の見本. エポックの順で, 学習の後 (null) は最後 */
export interface SampleGroup {
  name: string
  entries: Sample[]
}

/** 見本を名前ごとにまとめる. 名前は最初に書いた順, 中はエポックの順 */
export function groupSamples(samples: Sample[]): SampleGroup[] {
  const groups = new Map<string, Sample[]>()
  for (const sample of samples) {
    const entries = groups.get(sample.name) ?? []
    // 同じ名前とエポックが 2 つある場合 (一覧の書き換えの途中など) は後の項目
    const same = entries.findIndex((item) => (item.epoch ?? null) === (sample.epoch ?? null))
    if (same >= 0) entries.splice(same, 1)
    entries.push(sample)
    groups.set(sample.name, entries)
  }
  return [...groups.entries()].map(([name, entries]) => ({
    name,
    entries: entries.sort(
      (a, b) => (a.epoch ?? Number.POSITIVE_INFINITY) - (b.epoch ?? Number.POSITIVE_INFINITY),
    ),
  }))
}

/** 曲線の縦軸の系列. 数の値を持つ列 (x の列を除く) だけ */
export interface CurveSeries {
  column: string
  points: [number, number | null][]
}

/** 評価の曲線を, x の列を横軸にした系列にする. x が数でない行は除き, x の順に並べる */
export function curveSeries(evaluation: Evaluation): CurveSeries[] {
  const x = evaluation.x
  if (evaluation.kind !== 'curve' || !x) return []
  const rows = evaluation.rows
    .filter((row) => typeof row[x] === 'number')
    .sort((a, b) => (a[x] as number) - (b[x] as number))
  return evaluation.columns
    .filter((column) => column !== x && rows.some((row) => typeof row[column] === 'number'))
    .map((column) => ({
      column,
      points: rows.map((row): [number, number | null] => {
        const value = row[column]
        return [row[x] as number, typeof value === 'number' ? value : null]
      }),
    }))
}

// 線で結ばない点の直径と, 重なる系列どうしの直径の差 (px). 点が MANY_DOTS より多ければ, 隣の
// 点と重ならないように小さくする
const DOT = { size: 8, ring: 4 }
const SMALL_DOT = { size: 5, ring: 3 }
const MANY_DOTS = 150
// 直径に差を付ける系列の数の上限
const RINGED_SERIES = 3

/**
 * 点を線で結ばずに描く系列の, 点の直径. 答えと予測のように少ない系列を重ねるときは, 値が同じで
 * も両方が見えるように, 先に描く系列ほど大きくして縁を残す
 */
export function dotSizes(series: CurveSeries[]): number[] {
  const count = Math.max(0, ...series.map((item) => item.points.length))
  const { size, ring } = count > MANY_DOTS ? SMALL_DOT : DOT
  return series.map((_, index) =>
    series.length <= RINGED_SERIES ? size + ring * (series.length - 1 - index) : size,
  )
}

/** 値が全て数 (null を除く. 1 つ以上) の列. 表で右に寄せる */
export function numericColumns(evaluation: Evaluation): Set<string> {
  return new Set(
    evaluation.columns.filter((column) => {
      const values = evaluation.rows.map((row) => row[column]).filter((value) => value != null)
      return values.length > 0 && values.every((value) => typeof value === 'number')
    }),
  )
}

/**
 * 割合を % の文字にする (0.3 は 30 %. 既定は小数第 1 位まで). signed では 0 より大きい
 * 値に + を付ける (値段を変える割合の候補の +5 % など)
 */
export function formatPercent(
  value: number,
  { digits = 1, signed = false }: { digits?: number; signed?: boolean } = {},
): string {
  // -0 を 0 にする (丸めた後の -0.0 を「-0 %」と書かないため)
  const rounded = Number((value * 100).toFixed(digits)) || 0
  return `${signed && rounded > 0 ? '+' : ''}${rounded} %`
}

/** 評価の表の値の表示 */
export function formatCell(value: unknown): string {
  if (value == null) return '-'
  if (typeof value === 'number') {
    if (Number.isInteger(value)) return String(value)
    const abs = Math.abs(value)
    return abs !== 0 && (abs < 1e-3 || abs >= 1e6) ? value.toExponential(3) : value.toPrecision(4)
  }
  if (typeof value === 'boolean') return value ? 'true' : 'false'
  return String(value)
}

/** 点群の点 (x, y, z) */
export type Point3 = [number, number, number]

/** 領域の見本の凡例の名前 (名前の無い番号は「-」) */
export function className(name: string | null | undefined): string {
  return name ?? '-'
}

/** 点群の図の軸の名前 (単位があれば添える) */
export function axisLabel(axis: string, units: string | null | undefined): string {
  return units ? `${axis} (${units})` : axis
}

/** 実験の 1 件ごとの誤差の表のファイル (evaluations/items_<分割>.csv. 数値の配列の実験が書く) か */
export function isItemErrorsFile(file: { path: string }): boolean {
  return /^evaluations\/items_[^_/]+\.csv$/.test(file.path)
}
