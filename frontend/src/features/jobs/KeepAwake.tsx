import { useQuery } from '@tanstack/react-query'
import { Info, TriangleAlert } from 'lucide-react'

import { type JobInfo, type JobPlace, useApi } from '../../api/client'

/** スリープを止められないときにユーザーがすること */
const SET_BY_OS = '離れる間は、OS の設定でスリープしないようにしてください。'

/** 仕組みの無い PC の文 (起動の画面とジョブの詳細で同じ言い方にする) */
const UNSUPPORTED = `この PC では、学習の間にスリープを止められません。${SET_BY_OS}`

/**
 * Colab の学習と, この PC のスリープの関係 (起動の画面とジョブの詳細で同じ文にする. 計算機は
 * 終わってから 1 時間, 結果が受け取られるのを待つ)
 */
const COLAB_SLEEP =
  '学習が始まって進み具合が出るまでは、PC をスリープさせず、ノート PC の蓋も閉じないでください。その後は、スリープしても蓋を閉じても、学習は Colab で続きます。学習が終わってから 1 時間以内に PC のスリープを解除すると、結果を受け取れます。それより遅れると、受け取っていない結果は消えます。PC の電源を切ったり再起動したりすると、結果を受け取れなくなります。'

/**
 * この PC で学習の間のスリープを止められるか (`/api/info` の `keep_awake`. ホームと同じ
 * 問い合わせなので 1 回だけ読む. 受け取るまでと受け取れないときは undefined)
 */
function useKeepAwakeAvailable(): boolean | undefined {
  const api = useApi()
  const info = useQuery({ queryKey: ['info'], queryFn: api.info, staleTime: Infinity })
  return info.data?.keep_awake
}

/**
 * 起動の画面で, 学習の間のスリープと蓋, スマホの通知の遅れを伝える文
 *
 * 学習を始める前に知れば, 蓋を開けたまま離れられ, 通知が遅れても学習が止まったと取り違えない
 */
export function SleepNotice({ place }: { place: JobPlace }) {
  const available = useKeepAwakeAvailable()
  if (place === 'colab') {
    return (
      <p className="flex items-start gap-1.5 text-xs text-ink-3">
        <Info className="mt-0.5 size-3.5 shrink-0" aria-hidden />
        <span>{COLAB_SLEEP}</span>
      </p>
    )
  }
  // 受け取るまでは, 止められると言い切らずに何も出さない
  if (available === undefined) return null
  return (
    <p className="flex items-start gap-1.5 text-xs text-ink-3">
      <Info className="mt-0.5 size-3.5 shrink-0" aria-hidden />
      <span>
        {available
          ? '学習の間は、このアプリが PC のスリープを止めます。ノート PC の蓋を閉じると学習が止まるので、開けたままにしてください。'
          : `${UNSUPPORTED}ノート PC の蓋を閉じると学習が止まります。`}
        スマホの画面を消して置いていると、学習の終わりの通知が数分から十数分遅れることがあります。
      </span>
    </p>
  )
}

/** ジョブの詳細で, 動いている学習が PC のスリープを止めているかを伝える文 */
export function KeepAwakeNote({ state, place }: { state: JobInfo['keep_awake']; place: JobPlace }) {
  if (place === 'colab') {
    return (
      <p className="flex items-start gap-1.5 text-xs text-ink-2">
        <Info className="mt-0.5 size-3.5 shrink-0" aria-hidden />
        {COLAB_SLEEP}
      </p>
    )
  }
  if (state === 'on') {
    return (
      <p className="flex items-start gap-1.5 text-xs text-ink-2">
        <Info className="mt-0.5 size-3.5 shrink-0" aria-hidden />
        学習が終わるまで、この PC はスリープしません。ノート PC の蓋を閉じると学習が止まります。
      </p>
    )
  }
  if (state === 'off' || state === 'unsupported') {
    return (
      <p className="flex items-start gap-1.5 text-xs text-warning-text">
        <TriangleAlert className="mt-0.5 size-3.5 shrink-0" aria-hidden />
        {state === 'off' ? `この PC のスリープを止められませんでした。${SET_BY_OS}` : UNSUPPORTED}
      </p>
    )
  }
  return null
}
