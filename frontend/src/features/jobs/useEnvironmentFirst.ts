import { useEffect, useRef, useState } from 'react'

import type { EnvironmentJob, EnvironmentThen, ProjectReadiness } from '../../api/client'
import {
  launchPending,
  useEnvironmentJob,
  useReadiness,
  useRecheckReadiness,
  useStartEnvironmentJob,
} from '../../api/hooks'
import { canStartAsIs, createsEnvironment } from '../../lib/readiness'

/** 環境のジョブが失敗で終わったとき (起動し直しで途切れたものを含む) の文 (原因を出力から決められなければこのまま出す) */
export const ENVIRONMENT_FAILED = '環境を作れませんでした。下の出力で原因を確認してください。'
export const INSTALL_FAILED =
  '学習に使うライブラリを入れられませんでした。下の出力で原因を確認してください。'

/** 学習の前に環境を作る流れの様子 */
export type EnvironmentFirstState = {
  /** 学習の準備 (読む前は null) */
  readiness: ProjectReadiness | null
  /** 開始の前に環境を作るか, 足りないものか違うバージョンのものを入れるか */
  needed: boolean
  /** 環境を作るか (false なら, できている環境に入れるだけ. 動いているジョブがあれば, そのジョブのこと) */
  creates: boolean
  /** 入れられなくても, 今の環境のまま学習を始められるか (足りないものは無く, 違うバージョンのライブラリを入れ直すだけのとき) */
  skippable: boolean
  /** この画面の「学習を開始」から環境を作っているか */
  ours: boolean
  /** 最後の環境のジョブが, 終わった後に学習を始めるものか (画面を離れて戻ったときも分かる) */
  launches: boolean
  /** 環境ができて, サーバーが学習を始めている途中か */
  pending: boolean
  /** 環境のジョブ (無ければ null) */
  job: EnvironmentJob | null
  /** 失敗の理由 (失敗していなければ null) */
  failure: string | null
}

/**
 * 「学習を開始」の前に, プロジェクトの .venv を作るか足りないものを入れる流れ
 *
 * 入れる先がプロジェクトの .venv (ダッシュボードが作って管理する環境) のときだけ, 押した
 * 学習の開始の前に環境のジョブを挟む. 挟むかはサーバーが決める (準備の prepares). ユーザーが
 * 選んだ他の環境は書き換えない (足りないものは, 学習の準備のカードで確かめてから入れる).
 * 何を入れるかは, 押す前に開始のボタンの下の「詳しく見る」で確かめられる.
 * 押した時点の起動の中身は環境のジョブと一緒に
 * サーバーに預け, ジョブが終わるとサーバーが準備を確かめ直して起動する (画面を離れても
 * 学習が始まるように). 画面にいれば起動した ID を返す. 起動できなかった理由は環境のジョブの
 * 記録に残るので, 戻ったときも出す. もう一度押すとやり直す
 */
export function useEnvironmentFirst(projectId: string) {
  const readiness = useReadiness(projectId)
  const job = useEnvironmentJob(projectId)
  const start = useStartEnvironmentJob(projectId)
  const recheck = useRecheckReadiness(projectId)
  // この画面から始めたジョブの開始の時刻 (始める応答の前は空の文字. 始めていなければ null)
  const [startedAt, setStartedAt] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  // 押し直したので出さない, 前の環境のジョブの起動できなかった理由 (そのジョブの開始の時刻)
  const [cleared, setCleared] = useState<string | null>(null)
  // 起動した ID を待っている, 押した処理の受け口
  const waiting = useRef<{ resolve: (id: string) => void; reject: (error: Error) => void } | null>(
    null,
  )

  const data = readiness.data
  const needed = data?.prepares === true
  // 準備の結果のジョブは, ジョブを読み込む前だけ使う (学習の準備のカードと同じ)
  const current = job.isPending ? (data?.job ?? null) : (job.data ?? null)
  // 始めたジョブの終わりだけを見る (始める応答の前に残る前のジョブの結果で進まないため)
  const ours = startedAt !== null && (startedAt === '' || current?.started_at === startedAt)
  const status = ours && startedAt !== '' ? current?.status : undefined
  // 動いているジョブの種類は, 準備より確かなコマンドから決める (始める前の確認の間は空)
  const commands = current?.status === 'running' ? current.commands : []
  const creates =
    commands.length > 0
      ? commands.some((command) => command.includes('venv'))
      : data !== undefined && createsEnvironment(data)
  const thenError =
    current?.then_error && current.started_at !== cleared ? current.then_error : null
  const failure =
    error ??
    (status === 'failed' || status === 'interrupted'
      ? creates
        ? ENVIRONMENT_FAILED
        : INSTALL_FAILED
      : thenError !== null
        ? `環境はできましたが、学習を始められませんでした: ${thenError}`
        : null)
  const launchedId = ours && startedAt !== '' ? (current?.then_id ?? null) : null

  // 始めたジョブの結果 (起動した ID か失敗) を, 押した処理に返す
  useEffect(() => {
    const pending = waiting.current
    if (pending === null || !ours || startedAt === '') return
    if (launchedId !== null) {
      waiting.current = null
      pending.resolve(launchedId)
    } else if (failure !== null) {
      waiting.current = null
      pending.reject(new Error(failure))
    }
  }, [ours, startedAt, launchedId, failure])

  /**
   * 押した「学習を開始」を進める. 環境が要らなければ `direct` (起動して ID を返す) をすぐに呼ぶ.
   * 要れば `then` を預けて環境のジョブを始め, サーバーが起動した ID を返す. `asIs` は,
   * 入れられなかった後に, 今の環境のまま始めるとき
   */
  const launch = (direct: () => Promise<string>, then: EnvironmentThen, asIs = false) => {
    // 前の環境のジョブの起動できなかった理由は, 押し直したら出さない
    if (current) setCleared(current.started_at)
    if (!needed || data === undefined || asIs) {
      setStartedAt(null)
      setError(null)
      return direct()
    }
    return new Promise<string>((resolve, reject) => {
      waiting.current = { resolve, reject }
      setError(null)
      setStartedAt('')
      start.mutate(
        { commands: data.commands, then },
        {
          onSuccess: (created) => setStartedAt(created.started_at),
          onError: (caught) => {
            // 確かめた後に変わった場合は, 確かめ直して, 次に押したときに新しいコマンドで始める
            waiting.current = null
            setStartedAt(null)
            setError(caught.message)
            recheck.mutate()
            // ほかの画面で押したジョブが動いていれば, エラーでなくその進み具合を出す
            void job.refetch().then((found) => {
              if (found.data?.status === 'running') setError(null)
            })
            reject(caught)
          },
        },
      )
    })
  }

  // 始める応答の前は, 前に入れたときのジョブを出さない (終わったジョブの記録で, 押した後も
  // 始まっていないように見えるため)
  const shown = startedAt === '' && current?.status !== 'running' ? null : current
  const pending = shown !== null && launchPending(shown)
  const running = current?.status === 'running' || (startedAt === '' && error === null)
  const state: EnvironmentFirstState = {
    readiness: data ?? null,
    needed,
    creates,
    skippable: needed && data !== undefined && canStartAsIs(data),
    ours: startedAt !== null && failure === null,
    launches: (current?.then_kind ?? null) !== null,
    pending,
    job: shown,
    failure,
  }
  return {
    state,
    /** 環境のジョブが動いているか始めている途中か, 学習を始めている途中 (開始のボタンを止める) */
    busy: running || pending || start.isPending || recheck.isPending,
    /** 準備をまだ読んでいない (環境が必要かが分からないので, 開始を待つ) */
    loading: readiness.isPending,
    launch,
  }
}
