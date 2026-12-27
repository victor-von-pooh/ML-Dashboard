// 前の問題から引き継いだ学習の設定を, 画面の設定の中身に書き込む

import { parse } from 'yaml'

import type { StartEntry } from '../../api/client'
import { changedYamlKeys, deleteYamlValue, getYamlValue, setYamlValue } from '../../lib/yamlEdit'

/** 点区切りの項目の値を, 配列や辞書もそのままの値で読む (無ければ undefined) */
export function valueIn(config: unknown, key: string): unknown {
  let value = config
  for (const name of key.split('.')) {
    if (value === null || typeof value !== 'object') return undefined
    value = (value as Record<string, unknown>)[name]
  }
  return value
}

/** 前の問題の設定を, ファイルの中身に書き込む (コメントは残す). 読めない YAML はそのまま返す */
export function writeCarried(text: string, entries: StartEntry[]): string {
  try {
    let next = text
    for (const { key, value } of entries) {
      // 種類を替えると, ファイルに書いてある引数は前の種類のものなので消す
      const params = key.endsWith('.name') ? key.replace(/name$/, 'params') : null
      if (params !== null && getYamlValue(next, params) !== undefined) {
        next = deleteYamlValue(next, params)
      }
      next = setYamlValue(next, key, value)
    }
    return next
  } catch {
    return text
  }
}

/**
 * ユーザーが書き換えた項目だけを残して, 元の中身を取り替える. 書き換えた中身を読めなければ null
 *
 * @param text - 書き換えた中身
 * @param before - 書き換える前の中身
 * @param after - 取り替えた後の元の中身
 */
export function moveEdits(text: string, before: string, after: string): string | null {
  if (text === before) return after
  const keys = changedYamlKeys(before, text)
  if (keys === null) return null
  const config: unknown = parse(text)
  let next = after
  for (const key of keys) {
    const value = valueIn(config, key)
    next = value === undefined ? deleteYamlValue(next, key) : setYamlValue(next, key, value)
  }
  return next
}
