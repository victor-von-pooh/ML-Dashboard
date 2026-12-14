import { useQuery } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'

import { useApi } from '../../api/client'
import { useProblemTrainings } from '../../api/hooks'
import { problemIdOf, useStage } from '../../lib/stage'
import { deleteYamlValue, getYamlValue, setYamlValue } from '../../lib/yamlEdit'

type Config = Record<string, unknown>
type Mode = 'min' | 'max'

export /** 問題の設定から自動で入れた監視する指標 */
interface AutoFilledMonitor {
  monitor: string
  /** 値を入れた問題の名前 */
  problem: string
  /** 値を入れた問題の設定 (problem.yaml の場所) */
  problemPath?: string
}

/**
 * 末尾の区切りを除いた場所 (問題の設定の記録とプロジェクトの場所を比べるため).
 * どちらもバックエンドがホームを展開してリンクを辿った場所
 */
export function samePath(left: string | null | undefined, right: string): boolean {
  if (!left) return false
  const trim = (path: string) => path.replace(/\/+$/, '')
  return trim(left) === trim(right)
}

/** 監視する指標と向きを config に書く (空の指標は消して ML-Found の既定に戻す) */
export function writeMonitor(text: string, monitor: string | null, mode: Mode | null): string {
  let next = monitor
    ? setYamlValue(text, 'trainer.monitor', monitor)
    : deleteYamlValue(text, 'trainer.monitor')
  if (mode) next = setYamlValue(next, 'trainer.mode', mode)
  return next
}

/**
 * このプロジェクトを記録した問題の設定の監視する指標と向きを, 開いたときに 1 回だけ config に
 * 入れる (MonitorSection の autoFill と同じ決まり). 学習の起動の画面が, 欄をたたんだままでも
 * 入れるために使う. `resetKey` が替わると (スクリプトか config を選び直したとき) 入れ直す
 */
export function useMonitorAutoFill({
  projectId,
  projectPath,
  script,
  text,
  enabled,
  resetKey,
  onFill,
}: {
  projectId: string
  projectPath: string
  script: string
  text: string
  /** 入れてよいか (config を読み終え, 実験の設定でもう一度起動するのでもなく, 指標を空にしていない) */
  enabled: boolean
  resetKey: string
  /** 入れた指標と, 今の config の中身に指標を書き込む関数を受け取る */
  onFill: (fill: AutoFilledMonitor, write: (current: string) => string) => void
}) {
  const api = useApi()
  const [debounced, setDebounced] = useState(text)
  useEffect(() => {
    const timer = window.setTimeout(() => setDebounced(text), 400)
    return () => window.clearTimeout(timer)
  }, [text])
  // フォームの欄と同じ問い合わせ (default と合わせた config) を使い, 結果を分け合う
  const resolved = useQuery({
    queryKey: ['projects', projectId, 'resolve', script, debounced],
    queryFn: () => api.validateConfig(projectId, debounced, script),
    placeholderData: (previous) => previous,
    enabled,
  })
  // 今の中身の結果を読むまで決めない (開いた直後の空の中身や, 選び直す前の config の結果で
  // 入れると, config が自分で書いた指標を上書きするため)
  const current = enabled && debounced === text && resolved.isSuccess && !resolved.isPlaceholderData
  const offer = current && resolved.data?.monitor_in_default === false
  const trainings = useProblemTrainings(offer)
  const { project: chosenProblem } = useStage()
  const recordedBy = (trainings.data?.problems ?? []).filter(
    (item) => item.monitor && item.mode && samePath(item.project_path, projectPath),
  )
  const recorded =
    recordedBy.find(
      (item) => chosenProblem !== null && problemIdOf(item.problem_path) === chosenProblem,
    ) ?? recordedBy[0]
  const trainer = (resolved.data?.config?.trainer ?? {}) as Config
  const monitor = typeof trainer.monitor === 'string' ? trainer.monitor : null
  const modeWritten =
    resolved.data?.mode_in_default === true || getYamlValue(text, 'trainer.mode') !== undefined
  const filled = useRef<string | null>(null)
  const onFillRef = useRef(onFill)
  useEffect(() => {
    onFillRef.current = onFill
  })
  useEffect(() => {
    if (filled.current === resetKey || !offer || !recorded?.monitor || monitor !== null) return
    filled.current = resetKey
    const chosenMode = modeWritten ? null : (recorded.mode ?? null)
    // 書いてある向きはユーザーか default が決めたものなので, 書き換えない
    onFillRef.current(
      {
        monitor: recorded.monitor,
        problem: recorded.problem,
        problemPath: recorded.problem_path,
      },
      (current) => writeMonitor(current, recorded.monitor ?? null, chosenMode),
    )
  }, [offer, recorded, monitor, modeWritten, resetKey])
}
