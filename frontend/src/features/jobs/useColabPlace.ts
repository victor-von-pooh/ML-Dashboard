import { useState } from 'react'

import type { ColabGpu, JobPlace } from '../../api/client'
import { useColab, useColabPlan, useFinishColabLogin, useStartColabLogin } from '../../api/hooks'
import { clearDraft, readDraft, writeDraft } from '../../lib/draft'

/** 段階を移って戻ったときに戻す, 選んだ場所と GPU */
interface PlaceDraft {
  place: JobPlace
  gpu: ColabGpu
}

/** 既定の選択 (Colab は残高が減り, データを Google に送るので, ユーザーが選んだときだけ使う) */
const DEFAULT_PLACE: PlaceDraft = { place: 'local', gpu: 'T4' }

/** 下書きの中身の形を確認する */
function isPlaceDraft(value: unknown): value is PlaceDraft {
  if (!value || typeof value !== 'object') return false
  const item = value as Partial<PlaceDraft>
  return (item.place === 'local' || item.place === 'colab') && typeof item.gpu === 'string'
}

/** 「学習を開始」を押せない理由 (押せれば null) */
function waitReasonOf({
  loggedIn,
  checking,
  unreadable,
  planning,
  planFailed,
  sendOk,
}: {
  loggedIn: boolean | null
  checking: boolean
  unreadable: boolean
  planning: boolean
  planFailed: boolean
  sendOk: boolean
}): string | null {
  if (checking) return 'Colab を使えるかを確認しています。終わると押せます。'
  if (loggedIn === null)
    return 'Colab を使えるかを確認できませんでした。上の「学習する場所」に出ている理由を確認してください。'
  if (!loggedIn) return '上の「学習する場所」で Google アカウントにログインすると押せます。'
  if (unreadable)
    return '学習の設定を読めないので、送るファイルを決められません。下の「調整する」で、別の学習の設定を選んでください。'
  if (planning) return '送るファイルを確認しています。終わると押せます。'
  if (planFailed)
    return '送るファイルを決められませんでした。上の「学習する場所」に出ている理由を確認してください。'
  if (!sendOk) return '上の「学習する場所」で、送るものを確認してチェックを入れると押せます。'
  return null
}

/**
 * 学習する場所の選択と, Colab で始めるのに必要なもの (ログイン, 送るもの, 送ってよいかの確認)
 *
 * 既定は「この PC」. Colab を選ぶまでは, Google に何も問い合わせない
 */
export function useColabPlace({
  projectId,
  text,
  script,
  defaultConfig,
  loading,
  unreadable,
}: {
  projectId: string
  text: string
  script: string
  defaultConfig: string | undefined
  /** 学習の設定を読み込んでいる途中か */
  loading: boolean
  /** 学習の設定を読めなかったか */
  unreadable: boolean
}) {
  // 学習を始めるまでは, 段階を移って戻っても選び直さずに済むように下書きに残す
  const draftKey = `launch-place:${projectId}`
  const [choice, setChoice] = useState(
    () => readDraft(draftKey, isPlaceDraft)?.value ?? DEFAULT_PLACE,
  )
  const choose = (next: PlaceDraft) => {
    setChoice(next)
    if (next.place === 'local') clearDraft(draftKey)
    else writeDraft(draftKey, next)
  }
  const { place, gpu } = choice
  const onColab = place === 'colab'
  const colab = useColab(onColab)
  const loggedIn = colab.data?.logged_in ?? null
  const plan = useColabPlan(
    projectId,
    text,
    script,
    defaultConfig,
    onColab && loggedIn === true && !loading && !unreadable,
  )

  // ログインの途中で場所を選び直しても, 開いた Google のページのコードを使えるように,
  // カードの外で持つ
  const [code, setCode] = useState('')
  const login = { start: useStartColabLogin(), finish: useFinishColabLogin(), code, setCode }

  // 送ってよいと確認した場所. プロジェクトの外の場所か送る実験が変わったら, 確認し直してもらう
  const [agreed, setAgreed] = useState<string | null>(null)
  const places = plan.data ? [...plan.data.outside, ...plan.data.runs] : null
  const sending = places && JSON.stringify(places)
  const sendOk = sending !== null && agreed === sending && !plan.pending
  const waitReason = onColab
    ? waitReasonOf({
        loggedIn,
        checking: colab.isPending,
        unreadable,
        planning: plan.pending,
        planFailed: plan.error !== null,
        sendOk,
      })
    : null
  return {
    place,
    setPlace: (next: JobPlace) => choose({ ...choice, place: next }),
    onColab,
    gpu,
    setGpu: (next: ColabGpu) => choose({ ...choice, gpu: next }),
    colab,
    plan,
    unreadable,
    login,
    sendOk,
    setSendOk: (ok: boolean) => setAgreed(ok ? sending : null),
    /** 送ってよいと確認した場所 (起動の API に渡す. 確認していなければ undefined) */
    confirmedPlaces: onColab && sendOk && places ? places : undefined,
    waitReason,
    /** 待てば押せるようになる確認の途中か (ユーザーがすることは無い) */
    checking: onColab && (colab.isPending || plan.pending),
    /** 学習を始めた後に, 選んだ場所の下書きを消す (次の学習は既定の場所に戻す) */
    forget: () => clearDraft(draftKey),
  }
}

export type ColabPlaceState = ReturnType<typeof useColabPlace>
