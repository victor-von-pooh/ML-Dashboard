// 式を組み立てて学習する課題 (学習の設定の compose) の, 式を書き直さずに変えられる数

/** 数の表 (入れ子の配列) */
export type Table = (number | Table)[]

/** 数を持つ値. 数か, 数の表か, 式の文字 */
export type NumberValue = number | Table | string

/** 数を書いた所の種類. 画面ではこの順に並べる */
export type NumberPart = 'constants' | 'formulas' | 'ranges'

/** 1 つの数 */
export interface NumberSpot {
  /** 同じ値の中での場所 (表なら行と列, 式なら何番目の数か. 1 つの数なら空) */
  at: number[]
  /** 今書いてある字 (式の中では 1e-3 などの書き方を残す) */
  text: string
  /** 式の中で字のある範囲 (式だけ) */
  start: number
  end: number
  /** 負の数にできないか (2^x の 2 は, 負にすると -(2^x) と読まれる) */
  positive: boolean
}

/** 学習の設定の 1 か所と, その中の変えられる数 */
export interface NumberEntry {
  /** 学習の設定での場所 (名前に点を含んでもよいように, 並びで持つ) */
  path: string[]
  part: NumberPart
  /** 画面に出す名前 */
  name: string
  value: NumberValue
  spots: NumberSpot[]
  /** 番号か大きさに使う値か (小数にすると, 学習の前に止まる) */
  whole: boolean
}

type Settings = Record<string, unknown>

/** 欄に出す表の値の数の上限 (これより大きい表は, 欄が多すぎて直せない) */
export const MAX_CELLS = 200

/** 名前に使える字 (この直後の数字は名前の一部. 例: x1) */
const WORD = /[\p{L}\p{N}_]/u
const NUMBER = /(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?/y
const NAME = /[\p{L}_][\p{L}\p{N}_]*/uy

/** 並べて書く引数が, 数でなく形や個数や番号の関数 (値は, 対象にする引数の番号. null は全て) */
const SHAPE_ARGUMENTS: Readonly<Record<string, number[] | null>> = {
  arange: null,
  eye: null,
  linspace: [2],
  max_at: [2],
  min_at: [2],
  normal: null,
  one_hot: [1],
  ones: null,
  put: [1],
  randint: null,
  reshape: [1, 2, 3, 4, 5, 6, 7],
  roll: [1],
  stft: [1, 2],
  sum_at: [2],
  uniform: null,
  zeros: null,
}
/** 名前を付けて書く引数のうち, 形を決めるもの */
const SHAPE_NAMES = ['dim', 'pad', 'stride']
/** 番号の並びを受け取る関数と, その引数の番号 */
const INDEX_ARGUMENTS: Readonly<Record<string, number>> = {
  ce: 1,
  logp: 1,
  max_at: 1,
  min_at: 1,
  one_hot: 0,
  put: 1,
  sum_at: 1,
}
/** 小数を整数にする関数 (中の値は, 番号に使っても小数でよい) */
const ROUNDING = ['ceil', 'floor', 'int', 'round']

/** 読んでいる括弧 1 つ分 */
interface Bracket {
  /** 括弧の前の関数の名前 (無ければ空) */
  name: string
  /** 何番目の引数か */
  index: number
  /** 中の数を全て除くか (番号の [ ] や, べき乗の指数) */
  skipped: boolean
  /** 中の名前を番号に使うか */
  indexing: boolean
  /** 名前を付けて書いた引数の途中なら, その名前 */
  keyword: string
}

/** 今の引数が, 数でなく形や個数や番号か */
function shapes(bracket: Bracket): boolean {
  if (SHAPE_NAMES.includes(bracket.keyword)) return true
  if (!Object.hasOwn(SHAPE_ARGUMENTS, bracket.name) || bracket.keyword !== '') return false
  const indexes = SHAPE_ARGUMENTS[bracket.name]
  return indexes === null || indexes!.includes(bracket.index)
}

function skips(bracket: Bracket): boolean {
  return bracket.skipped || shapes(bracket)
}

/** 式から読み取ったもの */
interface FormulaReading {
  /** 変えても式の形が変わらない数 */
  spots: NumberSpot[]
  /** 使っている名前 */
  names: Set<string>
  /** そのうち, 番号か大きさに使っている名前 */
  indexes: Set<string>
}

/**
 * 式の中の, 変えても式の形が変わらない数と, 使っている名前を読む.
 *
 * べき乗の指数, [ ] の中の番号, dim などの軸, zeros(3, 2) などの大きさは, 変えると別の式に
 * なるので除く
 */
function readFormula(formula: string): FormulaReading {
  const spots: NumberSpot[] = []
  const names = new Set<string>()
  const indexes = new Set<string>()
  const stack: Bracket[] = [{ name: '', index: 0, skipped: false, indexing: false, keyword: '' }]
  // 直前の字の並び (空白は除く). 名前か数か閉じ括弧の後の - は引き算, それ以外は負の符号
  let before = ''
  let sign = -1
  let place = 0
  while (place < formula.length) {
    const letter = formula[place]!
    const top = stack[stack.length - 1]!
    if (/\s/.test(letter)) {
      place += 1
      continue
    }
    if (letter === "'" || letter === '"') {
      const close = formula.indexOf(letter, place + 1)
      place = close < 0 ? formula.length : close + 1
      before = 'x'
      continue
    }
    NAME.lastIndex = place
    const name = NAME.exec(formula)?.[0]
    if (name) {
      names.add(name)
      if (top.indexing || shapes(top) || INDEX_ARGUMENTS[top.name] === top.index) indexes.add(name)
      place += name.length
      before = name
      sign = -1
      continue
    }
    NUMBER.lastIndex = place
    const number = NUMBER.exec(formula)?.[0]
    if (number) {
      const end = place + number.length
      const power = /^\s*(?:\^|\*\*|[²³])/.test(formula.slice(end))
      if (!before.endsWith('^') && !skips(top)) {
        // べき乗の元の数の前の - は, べき乗の後にかかるので数に含めない
        const start = sign >= 0 && !power ? sign : place
        spots.push({
          at: [spots.length],
          text: formula.slice(start, end).replaceAll(/\s/g, ''),
          start,
          end,
          positive: power,
        })
      }
      place = end
      before = '1'
      sign = -1
      continue
    }
    if (letter === '(' || letter === '[') {
      const skipped = letter === '[' || before.endsWith('^') || skips(top)
      const called = letter === '(' && WORD.test(before.slice(-1)) && before !== '1'
      stack.push({
        name: called ? before : '',
        index: 0,
        skipped,
        indexing: letter === '[' || (top.indexing && !(called && ROUNDING.includes(before))),
        keyword: '',
      })
      before = letter
    } else if (letter === ')' || letter === ']') {
      if (stack.length > 1) stack.pop()
      before = ')'
    } else if (letter === ',') {
      top.index += 1
      top.keyword = ''
      before = letter
    } else if (letter === '^' || formula.startsWith('**', place)) {
      place += letter === '^' ? 0 : 1
      before = '^'
    } else if (letter === '-') {
      // 指数の負の符号 (x^-2) の後の数も指数
      const unary = before === '' || /[([,=<>+\-*/@%^:]$/.test(before)
      sign = unary ? place : -1
      before = before.endsWith('^') ? '^' : '-'
      place += 1
      continue
    } else if (letter === '=' && top.name !== '' && WORD.test(before.slice(-1))) {
      // 関数の括弧の中の = は, 引数の名前に付けるもの (満たす式の == は除く)
      if (formula[place + 1] !== '=') top.keyword = before
      before = letter
    } else {
      before = letter
    }
    sign = -1
    place += 1
  }
  return { spots, names, indexes }
}

/** 式の中の, 変えても式の形が変わらない数 */
export function formulaSpots(formula: string): NumberSpot[] {
  return readFormula(formula).spots
}

function cells(table: Table, at: number[] = []): NumberSpot[] {
  return table.flatMap((item, index) =>
    Array.isArray(item)
      ? cells(item, [...at, index])
      : [{ at: [...at, index], text: String(item), start: 0, end: 0, positive: false }],
  )
}

function isTable(value: unknown): value is Table {
  return (
    Array.isArray(value) &&
    value.length > 0 &&
    value.every((item) => (typeof item === 'number' ? Number.isFinite(item) : isTable(item)))
  )
}

/** 設定の値の中の数. 数を持たない値なら空 */
function spotsOf(value: unknown): NumberSpot[] {
  if (typeof value === 'number')
    return [{ at: [], text: String(value), start: 0, end: 0, positive: false }]
  if (typeof value === 'string') return formulaSpots(value)
  return isTable(value) ? cells(value) : []
}

function dictOf(value: unknown): Settings {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? (value as Settings)
    : {}
}

/** 設定の中の, 式の文字を全て返す */
function formulasIn(value: unknown): string[] {
  if (typeof value === 'string') return [value]
  if (value === null || typeof value !== 'object') return []
  return Object.values(value).flatMap(formulasIn)
}

/**
 * 番号か大きさに使う名前. 途中の計算の名前を番号に使うなら (i = 組[:, 0] と x[i]), その式の中の名前も
 * 番号に使うとみなす
 */
function indexNames(compose: Settings): Set<string> {
  const found = new Set(formulasIn(compose).flatMap((text) => [...readFormula(text).indexes]))
  const values = dictOf(compose.values)
  // 足した名前も続けて見る (Set は, 読んでいる間に足した値も後で読む)
  for (const name of found) {
    const formula = values[name]
    if (typeof formula === 'string' && !/\b(?:ceil|floor|int|round)\(/.test(formula))
      for (const inner of readFormula(formula).names) found.add(inner)
  }
  return found
}

/**
 * 学習の設定 (default と合わせたもの) から, 変えられる数を持つ所を集める.
 * 式を組み立てる課題でなければ空
 */
export function numberEntries(config: unknown): NumberEntry[] {
  const compose = dictOf(dictOf(config).compose)
  const entries: NumberEntry[] = []
  const indexes = indexNames(compose)
  const add = (part: NumberPart, name: string, path: string[], value: unknown) => {
    const spots = spotsOf(value)
    if (spots.length > 0)
      entries.push({
        part,
        name,
        path: ['compose', ...path],
        value: value as NumberValue,
        spots,
        whole: part === 'constants' && indexes.has(name),
      })
  }
  for (const [name, value] of Object.entries(dictOf(compose.constants)))
    add(typeof value === 'string' ? 'formulas' : 'constants', name, ['constants', name], value)
  for (const [name, value] of Object.entries(dictOf(compose.values)))
    if (typeof value === 'string') add('formulas', name, ['values', name], value)
  for (const [loop, item] of Object.entries(dictOf(compose.loops)))
    for (const [name, state] of Object.entries(dictOf(dictOf(item).state)))
      for (const [key, label] of [
        ['start', '始めの値'],
        ['next', '次の値'],
      ] as const)
        add(
          'formulas',
          `${name} の${label}`,
          ['loops', loop, 'state', name, key],
          dictOf(state)[key],
        )
  for (const part of ['terms', 'measures', 'uses'])
    for (const [name, item] of Object.entries(dictOf(compose[part])))
      add('formulas', name, [part, name, 'formula'], dictOf(item).formula)
  for (const part of ['unknowns', 'places'])
    for (const [name, item] of Object.entries(dictOf(compose[part]))) {
      // 場所の範囲は [下限, 上限] とも書ける
      if (Array.isArray(item)) add('ranges', `${name} の範囲`, [part, name], item)
      else
        for (const [key, label] of [
          ['low', '下限'],
          ['high', '上限'],
        ] as const) {
          const value = dictOf(item)[key]
          if (typeof value === 'number')
            add('ranges', `${name} の${label}`, [part, name, key], value)
        }
    }
  return entries
}

/** 欄に出せない大きさの表か (値が多すぎるか, 3 次元以上) */
export function tooLarge(entry: NumberEntry): boolean {
  return (
    Array.isArray(entry.value) &&
    (entry.spots.length > MAX_CELLS || entry.spots.some((spot) => spot.at.length > 2))
  )
}

/** 欄に書いた字を数として読む (読めなければ null). 全角の数字と桁の区切りも読む */
export function readNumber(raw: string): { text: string; value: number } | null {
  const text = raw
    .normalize('NFKC')
    .replaceAll(/[−‐ー]/g, '-')
    .replaceAll(/[\s,_]/g, '')
    .replace(/^\+/, '')
  if (!/^-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?$/.test(text)) return null
  const value = Number(text)
  return Number.isFinite(value) ? { text, value } : null
}

function replaceCell(table: Table, at: number[], value: number): Table {
  const [first, ...rest] = at
  return table.map((item, index) => {
    if (index !== first) return item
    return Array.isArray(item) ? replaceCell(item, rest, value) : value
  })
}

/** 1 つの数を書き換えた値を返す */
export function replaceSpot(value: NumberValue, spot: NumberSpot, raw: string): NumberValue {
  const number = readNumber(raw)
  if (number === null) return value
  if (typeof value === 'number') return number.value
  if (typeof value === 'string')
    return value.slice(0, spot.start) + number.text + value.slice(spot.end)
  return replaceCell(value, spot.at, number.value)
}

/** 小数の計算で出る端数 (150 × 1.1 = 165.00000000000003) を除く */
const tidy = (value: number) => Number(value.toPrecision(12))

/** 表の全ての値に同じ数を掛ける */
export function scaleTable(table: Table, factor: number): Table {
  return table.map((item) => (Array.isArray(item) ? scaleTable(item, factor) : tidy(item * factor)))
}

/** 2 つの数の字が同じ値か (0.30 と 0.3 は同じ) */
export function sameNumber(a: string, b: string): boolean {
  return a === b || Number(a) === Number(b)
}

/** 数を持つ値が同じか */
export function sameValue(a: unknown, b: unknown): boolean {
  return JSON.stringify(a) === JSON.stringify(b)
}

/** 数で書いた既知の値 (数を変えると合わなくなるもの). 式で書いたものは数と一緒に変わるので除く */
export function knownNumbers(config: unknown): { name: string; path: string[]; value: number }[] {
  const measures = dictOf(dictOf(dictOf(config).compose).measures)
  return Object.entries(measures).flatMap(([name, item]) => {
    const value = dictOf(item).known
    return typeof value === 'number'
      ? [{ name, path: ['compose', 'measures', name, 'known'], value }]
      : []
  })
}

/** 学習するモデルのある課題か (数を変えると, 学習を初めからやり直すもの) */
export function hasModels(config: unknown): boolean {
  return Object.keys(dictOf(dictOf(dictOf(config).compose).models)).length > 0
}

/** [下限, 上限] と書いた範囲での, 数の呼び方. ほかの値なら null */
export function limitLabel(entry: NumberEntry, spot: NumberSpot): string | null {
  if (entry.part !== 'ranges' || spot.at.length !== 1 || entry.spots.length !== 2) return null
  return spot.at[0] === 0 ? '下限' : '上限'
}

/** 数の場所の呼び方. 番号は, 求めた値の表と同じく 1 から数える */
export function spotLabel(entry: NumberEntry, spot: NumberSpot): string {
  if (typeof entry.value === 'string')
    return entry.spots.length === 1
      ? `${entry.name} の式の数`
      : `${entry.name} の式の ${spot.at[0]! + 1} つ目の数`
  if (spot.at.length === 0) return entry.name
  const limit = limitLabel(entry, spot)
  if (limit) return `${entry.name} の${limit}`
  if (spot.at.length === 1) return `${entry.name} の ${spot.at[0]! + 1} 番目`
  return `${entry.name} の ${spot.at[0]! + 1} 行 ${spot.at[1]! + 1} 列`
}
