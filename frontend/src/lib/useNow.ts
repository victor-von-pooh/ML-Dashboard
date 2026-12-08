import { useEffect, useState } from 'react'

/**
 * 今の時刻 (ミリ秒). active の間だけ interval ごとに進める (待った時間を描き直すため.
 * 描画の中で Date.now を呼ぶと, 描き直しのたびに値が揺れるため)
 *
 * @param active - 時刻を進めるか
 * @param interval - 進める間隔 (ミリ秒)
 * @returns 今の時刻
 */
export function useNow(active: boolean, interval = 1000): number {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!active) return
    const timer = window.setInterval(() => setNow(Date.now()), interval)
    return () => window.clearInterval(timer)
  }, [active, interval])
  return now
}
