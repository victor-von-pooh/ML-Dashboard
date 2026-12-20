import { createContext, useContext } from 'react'
import type { MetricNotes } from './metrics'

/**
 * 指標の意味の文のうち, 実験にコピーした問題の設定に合う文 (/results の metric_notes). 実験の詳細の画面が置き,
 * グラフの見出しと評価の表が引く. 置いていない画面 (比較など) は空で, 共通の文を使う
 */
export const MetricNotesContext = createContext<MetricNotes>({})

/** 実験にコピーした問題の設定に合う, 指標の意味の文 (置いていなければ空) */
export function useMetricNotes(): MetricNotes {
  return useContext(MetricNotesContext)
}
