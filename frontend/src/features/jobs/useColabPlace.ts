import { useState } from 'react'

import type { ColabGpu, JobPlace } from '../../api/client'
import { useColab, useColabPlan } from '../../api/hooks'

/** 「学習を開始」を押せない理由 (押せれば null) */
function waitReasonOf({
  loggedIn,
  checking,
  planning,
  planFailed,
  sendOk,
}: {
  loggedIn: boolean | null
  checking: boolean
  planning: boolean
  planFailed: boolean
  sendOk: boolean
}): string | null {
  if (checking) return 'Colab を使えるかを確認しています。終わると押せます。'
  if (loggedIn === null)
    return 'Colab を使えるかを確認できませんでした。上の「学習する場所」に出ている理由を確認してください。'
  if (!loggedIn) return '上の「学習する場所」で Google アカウントにログインすると押せます。'
  if (planning) return '送るファイルを確認しています。終わると押せます。'
  if (planFailed)
    return '送るファイルを決められませんでした。上の「学習する場所」に出ている理由を確認してください。'
  if (!sendOk) return '上の「学習する場所」で、送るものを確認してチェックを入れると押せます。'
  return null
}

/**
 * 学習する場所の選択と, Colab で始めるのに要るもの (ログイン, 送るもの, 送ってよいかの確認)
 *
 * 既定は「この PC」. Colab を選ぶまでは, Google に何も問い合わせない
 */
export function useColabPlace({
  projectId,
  text,
  script,
  defaultConfig,
  loading,
}: {
  projectId: string
  text: string
  script: string
  defaultConfig: string | undefined
  /** 学習の設定を読み込んでいる途中か */
  loading: boolean
}) {
  const [place, setPlace] = useState<JobPlace>('local')
  const [gpu, setGpu] = useState<ColabGpu>('T4')
  const onColab = place === 'colab'
  const colab = useColab(onColab)
  const loggedIn = colab.data?.logged_in ?? null
  const plan = useColabPlan(
    projectId,
    text,
    script,
    defaultConfig,
    onColab && loggedIn === true && !loading,
  )

  // 送ってよいと確認した内容. プロジェクトの外から送る場所が変わったら, 確認し直してもらう
  const [agreed, setAgreed] = useState<string | null>(null)
  const sending = plan.data ? JSON.stringify(plan.data.outside) : null
  const sendOk = sending !== null && agreed === sending
  const waitReason = onColab
    ? waitReasonOf({
        loggedIn,
        checking: colab.isPending,
        planning: plan.pending,
        planFailed: plan.error !== null,
        sendOk,
      })
    : null
  return {
    place,
    setPlace,
    onColab,
    gpu,
    setGpu,
    colab,
    plan,
    sendOk,
    setSendOk: (ok: boolean) => setAgreed(ok ? sending : null),
    waitReason,
    /** 待てば押せるようになる確認の途中か (ユーザーがすることは無い) */
    checking: onColab && (colab.isPending || plan.pending),
  }
}

export type ColabPlaceState = ReturnType<typeof useColabPlace>
