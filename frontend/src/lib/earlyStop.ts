import type { EarlyStop } from '../api/client'
import { metricText } from './metrics'

/**
 * Early Stopping で止めた理由の 1 文 (完了なのに予定のエポックより少ないときに, なぜかが分かるように).
 * 待つ回数は検証の回数で数えるので, 検証の間隔が 2 以上なら「<回数> 回続けて」と書き, 検証の間隔を添える.
 * 監視する指標か待つ回数が分からなければ, 止めたエポックだけを書く. 止めていなければ null
 *
 * @param stop - 実験の要約の early_stop
 */
export function earlyStopText(stop: EarlyStop | null | undefined): string | null {
  if (!stop) return null
  const { epoch, monitor, patience, interval } = stop
  if (!monitor || patience == null) return `Early Stopping により ${epoch} エポックで止めました。`
  const stopped = `${epoch} エポックで止めました。`
  if (interval != null && interval > 1) {
    return `${metricText(monitor)} が ${patience} 回続けて良くならなかったので、${stopped}検証は ${interval} エポックごとです。`
  }
  return `${metricText(monitor)} が ${patience} エポック続けて良くならなかったので、${stopped}`
}
