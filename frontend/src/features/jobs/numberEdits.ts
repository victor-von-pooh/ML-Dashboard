// 式の中の数を変えた値を, 実験用の学習の設定の中身に書く部分
import { parse } from 'yaml'

import {
  knownNumbers,
  numberEntries,
  sameValue,
  type NumberEntry,
  type NumberValue,
} from '../../lib/composeNumbers'
import { deleteYamlValue, getYamlValue, setYamlValue } from '../../lib/yamlEdit'

type Settings = Record<string, unknown>

function isDict(value: unknown): value is Settings {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

/** 辞書は項目ごとに重ね, ほかの値は置き換える (ML-Found が default に実験の設定を重ねるのと同じ) */
function merged(base: unknown, over: unknown): unknown {
  if (!isDict(base) || !isDict(over)) return over
  const result: Settings = { ...base }
  for (const [key, value] of Object.entries(over)) result[key] = merged(base[key], value)
  return result
}

/**
 * 画面の中身での, 式の課題の設定. 書きかけで読めなければ null
 *
 * @param problem - 問題から書き出したままの設定 (default)
 * @param text - 実験用の学習の設定の中身
 */
export function currentConfig(problem: Settings, text: string): Settings | null {
  try {
    const written: unknown = parse(text)
    const compose = isDict(written) ? written.compose : undefined
    return { compose: compose === undefined ? problem.compose : merged(problem.compose, compose) }
  } catch {
    return null
  }
}

const keyOf = (path: string[]) => JSON.stringify(path)

/** 問題に書いた数と違う所. 今の値と, 問題での値を返す (問題に無い所は null) */
export function changedEntries(
  problem: Settings,
  now: Settings,
): { entry: NumberEntry; before: NumberEntry | null }[] {
  const originals = new Map(numberEntries(problem).map((entry) => [keyOf(entry.path), entry]))
  return numberEntries(now)
    .map((entry) => ({ entry, before: originals.get(keyOf(entry.path)) ?? null }))
    .filter(({ entry, before }) => !sameValue(entry.value, before?.value))
}

/** 1 か所を書く. 問題と同じ値なら, 書き足した項目を残さない */
function put(text: string, path: string[], value: unknown, same: boolean): string {
  if (!same) return setYamlValue(text, path, value)
  return getYamlValue(text, path) === undefined ? text : deleteYamlValue(text, path)
}

/**
 * 数を変えた値を書いた中身を返す.
 *
 * 数で書いた既知の値は問題に書いた数での値なので, 1 つでも変えたら外す (null). 残すと, 新しい答えを
 * 前の課題の値と比べて良し悪しを決めてしまうため. 全て問題に書いた数に戻したら戻す
 */
export function writeNumbers(
  text: string,
  problem: Settings,
  changes: { path: string[]; value: NumberValue }[],
): string {
  const originals = new Map(numberEntries(problem).map((entry) => [keyOf(entry.path), entry.value]))
  let next = text
  for (const { path, value } of changes)
    next = put(next, path, value, sameValue(originals.get(keyOf(path)), value))
  const now = currentConfig(problem, next)
  const changed = now !== null && changedEntries(problem, now).length > 0
  for (const known of knownNumbers(problem)) next = put(next, known.path, null, !changed)
  return next
}
