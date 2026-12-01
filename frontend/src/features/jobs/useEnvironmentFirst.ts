import { useEffect, useRef, useState } from 'react'

import type { EnvironmentJob, ProjectReadiness } from '../../api/client'
import {
  useEnvironmentJob,
  useReadiness,
  useRecheckReadiness,
  useStartEnvironmentJob,
} from '../../api/hooks'
import { environmentAction } from '../../lib/readiness'

/** 学習の前に環境を作る流れの様子 */
export type EnvironmentFirstState = {
  /** 開始の前に環境を作るか */
  needed: boolean
  /** 入れるものが無く, 学習に使う Python の付け替えだけか */
  switchOnly: boolean
  /** この画面の「学習を開始」から環境を作っているか */
  ours: boolean
  /** 環境のジョブ (無ければ null) */
  job: EnvironmentJob | null
  /** 失敗の理由 (失敗していなければ null) */
  failure: string | null
}

/**
 * 学習の前に環境を作るか. 入れる先がプロジェクトの .venv で, まだ無いか, ML-Found が入って
 * いないか, 学習に使う Python をその .venv に付け替えていないとき. 既にある環境に足りない
 * 機能だけを入れる場合は, 今まで通り追加の依存の知らせと学習の準備のカードで入れる (環境は
 * できていて, 何を入れるかを利用者が確かめられるため)
 */
export function needsEnvironment(readiness: ProjectReadiness): boolean {
  if (!readiness.managed || environmentAction(readiness) === null) return false
  return !readiness.environment_exists || readiness.ml_found === false || readiness.switch_python
}

/**
 * 「学習を開始」の前に, プロジェクトの .venv を作るか足りないものを入れる流れ
 *
 * 入れる先がプロジェクトの .venv (ダッシュボードが作って管理する環境) のときだけ, 押した
 * 学習の開始の前に環境のジョブを挟む. 利用者が選んだ他の環境は書き換えない (今まで通り,
 * 学習の準備のカードで確かめてから入れる). 環境のジョブが終わったら準備を確かめ直し,
 * そろっていれば預かった開始の処理を呼ぶ. 失敗したら理由を返し, もう一度押すとやり直す
 */
export function useEnvironmentFirst(projectId: string) {
  const readiness = useReadiness(projectId)
  const job = useEnvironmentJob(projectId)
  const start = useStartEnvironmentJob(projectId)
  const recheck = useRecheckReadiness(projectId)
  // この画面から始めたジョブの開始の時刻 (始める応答の前は空の文字. 始めていなければ null)
  const [startedAt, setStartedAt] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  // 環境ができた後に呼ぶ開始の処理 (押した時点の中身で起動するため, その時の処理を預かる)
  const then = useRef<(() => void) | null>(null)
  // 確かめ直しを始めたジョブ (同じジョブで 2 度始めないため)
  const handled = useRef<string | null>(null)

  const data = readiness.data
  const needed = data !== undefined && needsEnvironment(data)
  // 準備の結果のジョブは, ジョブを読み込む前だけ使う (学習の準備のカードと同じ)
  const current = job.isPending ? (data?.job ?? null) : (job.data ?? null)
  // 始めたジョブの終わりだけを見る (始める応答の前に残る前のジョブの結果で進まないため)
  const ours = startedAt !== null && (startedAt === '' || current?.started_at === startedAt)
  const status = ours && startedAt !== '' ? current?.status : undefined
  const failure =
    error ??
    (status === 'failed' || status === 'interrupted'
      ? '環境を作れませんでした. 下の出力で原因を確認してください'
      : null)

  const { mutate: recheckNow } = recheck
  useEffect(() => {
    if (status !== 'succeeded' || startedAt === null || handled.current === startedAt) return
    handled.current = startedAt
    // 終わったら, 覚えた結果を使わずに準備を確かめ直してから始める
    recheckNow(undefined, {
      onSuccess: (result) => {
        if (needsEnvironment(result)) {
          setError('環境のジョブは終わりましたが, まだ足りないものがあります')
          return
        }
        setStartedAt(null)
        const run = then.current
        then.current = null
        run?.()
      },
      onError: (caught) => setError(`学習の準備を確認できませんでした: ${caught.message}`),
    })
  }, [status, startedAt, recheckNow])

  /** 環境が必要なら作ってから, 不要ならすぐに `run` を呼ぶ */
  const withEnvironment = (run: () => void) => {
    if (!needed || data === undefined) {
      run()
      return
    }
    then.current = run
    setError(null)
    setStartedAt('')
    start.mutate(data.commands, {
      onSuccess: (created) => setStartedAt(created.started_at),
      onError: (caught) => {
        // 確かめた後に変わった場合は, 確かめ直して, 次に押したときに新しいコマンドで始める
        then.current = null
        setStartedAt(null)
        setError(caught.message)
        recheck.mutate()
      },
    })
  }

  const running = current?.status === 'running' || (startedAt === '' && error === null)
  const state: EnvironmentFirstState = {
    needed,
    switchOnly: needed && data !== undefined && data.commands.length === 0,
    ours: startedAt !== null && failure === null,
    job: current,
    failure,
  }
  return {
    state,
    /** 環境のジョブが動いているか始めている途中か, 確かめ直している (開始のボタンを止める) */
    busy: running || start.isPending || recheck.isPending,
    /** 準備をまだ読んでいない (環境が必要かが分からないので, 開始を待つ) */
    loading: readiness.isPending,
    withEnvironment,
  }
}
