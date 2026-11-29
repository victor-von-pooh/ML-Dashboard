import { describe, expect, it } from 'vitest'

import type { JobInfo, Progress } from '../api/client'
import { jobStatus, phaseLabel, progressRatio } from './progress'

const base: Progress = {
  phase: 'train',
  epoch: 3,
  total_epochs: 10,
  batch: 5,
  total_batches: 10,
  stage: 'batches',
  elapsed_sec: 25,
  updated_at: '2026-11-13T01:00:00+09:00',
  start_epoch: 1,
}

describe('progress', () => {
  it('エポックの中の割合は, 検証中は 1 とする', () => {
    expect(progressRatio(base)).toBe(0.5)
    expect(progressRatio({ ...base, phase: 'valid', batch: 1 })).toBe(1)
    expect(progressRatio({ ...base, total_batches: null })).toBe(0)
  })

  it('学習用データの評価し直しの間は学習を終えたものとし, 表示名を分ける', () => {
    expect(progressRatio({ ...base, phase: 'train_eval', batch: 1 })).toBe(1)
    expect(progressRatio({ ...base, phase: 'train_eval', total_batches: null })).toBe(1)
    expect(phaseLabel('train')).toBe('学習')
    expect(phaseLabel('train_eval')).toBe('学習用データの評価')
    expect(phaseLabel('valid')).toBe('検証')
    expect(phaseLabel('valid', 'epoch_end')).toBe('検証の終わりの評価中')
    expect(phaseLabel('train', 'batches')).toBe('学習')
  })

  it('ジョブの状態はバックエンドが決めた値をそのまま使う', () => {
    // 規則と残りの秒の見積もりはバックエンドのテストで確かめる
    const job = { state: 'finishing', status: 'finished', return_code: 1 } as unknown as JobInfo
    expect(jobStatus(job)).toBe('finishing')
    expect(jobStatus({ ...job, state: 'stopped' })).toBe('stopped')
  })
})
