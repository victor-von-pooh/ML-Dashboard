import type { JobInfo, Progress, RunStatus } from '../api/client'

/**
 * エポックの中の進み具合 (0 から 1). 検証中と, 学習用データの評価し直し
 * (train_eval) の間は, 学習を終えたものとして扱う
 */
export function progressRatio(progress: Progress): number {
  if (progress.phase !== 'train') return 1
  if (!progress.total_batches) return 0
  return Math.min(1, progress.batch / progress.total_batches)
}

/** 進み具合のフェーズの表示名 (エポックの終わりの処理の間は, その旨も) */
export function phaseLabel(phase: string, stage?: string | null): string {
  const name = phase === 'valid' ? '検証' : phase === 'train_eval' ? '学習用データの評価' : '学習'
  return stage === 'epoch_end' ? `${name}の終わりの評価中` : name
}

/**
 * ジョブの状態の表示. 実験の状態に, 学習を終えてスクリプトが終了処理
 * (評価や推論パッケージの書き出しなど) をしている間の「終了処理中」を足したもの
 */
export type JobStatus = RunStatus | 'finishing'

/**
 * ジョブの状態. プロセスの生死と実験の状態を合わせた規則はバックエンドが
 * 持ち (ジョブの `state`), 画面は決めない
 */
export function jobStatus(job: JobInfo): JobStatus {
  return job.state
}
