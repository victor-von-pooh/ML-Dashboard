import { useEffect, useState } from 'react'

/**
 * 今の時刻 (ミリ秒). active の間だけ interval ごとに進める (待った時間を描画し直すため.
 * 描画の中で Date.now を呼ぶと, 描画のたびに値が揺れるため)
 *
 * @param active - 時刻を進めるか
 * @param interval - 進める間隔 (ミリ秒)
 * @returns 今の時刻
 */
export function useNow(active: boolean, interval = 1000): number {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!active) return
    // 進め始めた時刻に合わせてから, interval ごとに進める
    const first = window.setTimeout(() => setNow(Date.now()), 0)
    const timer = window.setInterval(() => setNow(Date.now()), interval)
    return () => {
      window.clearTimeout(first)
      window.clearInterval(timer)
    }
  }, [active, interval])
  return now
}
