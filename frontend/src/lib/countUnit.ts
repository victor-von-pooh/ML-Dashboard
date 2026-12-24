import { createContext, useContext } from 'react'

/** 判定の文で数える単位のうち, 音声や画像などのファイルを 1 件と数える単位 (ML-Quest の ITEM_UNIT) */
export const ITEM_UNIT = '件'

/** 表のデータを 1 行と数える単位 (ML-Quest の ROW_UNIT. 判定に単位の無い古い応答もこれ) */
export const ROW_UNIT = '行'

/**
 * 実験の判定で数えた単位 (/results の verdict.unit). 実験の詳細の画面が置き, 評価の表が列の名前を
 * 言い分けるのに引く. 置いていない画面 (比較など) は行
 */
export const CountUnitContext = createContext<string>(ROW_UNIT)

/** 実験の判定で数えた単位 (置いていなければ行) */
export function useCountUnit(): string {
  return useContext(CountUnitContext)
}
