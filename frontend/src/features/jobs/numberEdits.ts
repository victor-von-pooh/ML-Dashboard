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

/** 数を変える前の設定 */
export interface NumberBase {
  /** 実験用の学習の設定の中身 */
  text: string
  /** default と合わせた設定 */
  config: Settings
}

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

/** 画面の中身での, 式の課題の設定. 書きかけで読めなければ null */
export function currentConfig(base: NumberBase, text: string): Settings | null {
  try {
    const written: unknown = parse(text)
    const compose = isDict(written) ? written.compose : undefined
    return {
      compose: compose === undefined ? base.config.compose : merged(base.config.compose, compose),
    }
  } catch {
    return null
  }
}

const keyOf = (path: string[]) => JSON.stringify(path)

/** 変える前と値の違う所. 今の値と, 変える前の値を返す (変える前に無い所は null) */
export function changedEntries(
  base: NumberBase,
  now: Settings,
): { entry: NumberEntry; before: NumberEntry | null }[] {
  const originals = new Map(numberEntries(base.config).map((entry) => [keyOf(entry.path), entry]))
  return numberEntries(now)
    .map((entry) => ({ entry, before: originals.get(keyOf(entry.path)) ?? null }))
    .filter(({ entry, before }) => !sameValue(entry.value, before?.value))
}

/** 1 か所を書く. 変える前と同じ値なら, 書き足した項目を残さない */
function put(text: string, base: NumberBase, path: string[], value: unknown, same: boolean) {
  if (!same) return setYamlValue(text, path, value)
  const own = getYamlValue(base.text, path)
  if (own !== undefined) return setYamlValue(text, path, value)
  return getYamlValue(text, path) === undefined ? text : deleteYamlValue(text, path)
}

/**
 * 数を変えた値を書いた中身を返す.
 *
 * 数で書いた既知の値は変える前の課題の値なので, 1 つでも変えたら外す (null). 残すと,
 * 新しい答えを前の課題の値と比べて良し悪しを決めてしまうため. 全て元に戻したら戻す
 */
export function writeNumbers(
  text: string,
  base: NumberBase,
  changes: { path: string[]; value: NumberValue }[],
): string {
  const originals = new Map(
    numberEntries(base.config).map((entry) => [keyOf(entry.path), entry.value]),
  )
  let next = text
  for (const { path, value } of changes)
    next = put(next, base, path, value, sameValue(originals.get(keyOf(path)), value))
  const now = currentConfig(base, next)
  const changed = now !== null && changedEntries(base, now).length > 0
  for (const known of knownNumbers(base.config))
    next = put(next, base, known.path, changed ? null : known.value, !changed)
  return next
}
