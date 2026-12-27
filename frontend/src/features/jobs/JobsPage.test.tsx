import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { describe, expect, it } from 'vitest'

import { ApiContext, type Api, type JobInfo } from '../../api/client'
import { JobsPage } from './JobsPage'

/** 状態と終わった時刻だけを替えたジョブ */
function job(
  id: string,
  state: 'running' | 'completed' | 'failed',
  finishedAt: string | null,
  runId: string | null = `outputs/demo/${id}`,
): JobInfo {
  return {
    id,
    project_id: 'p1',
    project_name: '会員の解約',
    script: 'train.py',
    config: 'configs/experiment/train.yaml',
    created_at: '2026-12-16T16:33:00+09:00',
    status: state === 'running' ? 'running' : 'finished',
    state,
    return_code: state === 'failed' ? 1 : state === 'running' ? null : 0,
    run_id: runId,
    finished_at: finishedAt,
    stop_requested: false,
    force_count: 0,
    attached: true,
    run: null,
    progress: null,
    config_text: null,
  } as unknown as JobInfo
}

function show(jobs: JobInfo[]) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const api = { listJobs: async () => jobs, listBatches: async () => [] }
  return render(
    <QueryClientProvider client={client}>
      <ApiContext.Provider value={api as unknown as Api}>
        <MemoryRouter>
          <JobsPage />
        </MemoryRouter>
      </ApiContext.Provider>
    </QueryClientProvider>,
  )
}

describe('ジョブの画面の最後の学習の結果', () => {
  it('最後に終わった学習が完了していれば, その実験へ移る「結果を見る」を出す', async () => {
    show([
      job('old', 'failed', '2026-12-16T16:00:00+09:00'),
      job('new', 'completed', '2026-12-16T16:33:12+09:00'),
    ])
    expect(await screen.findByRole('heading', { name: '最後の学習が終わりました' })).toBeTruthy()
    expect(screen.getByRole('link', { name: '結果を見る' }).getAttribute('href')).toBe(
      '/projects/p1/runs/outputs/demo/new',
    )
  })

  it('評価だけが欠けた学習は失敗と書かず, できていない評価があることを添えて結果へ案内する', async () => {
    show([
      {
        ...job('new', 'completed', '2026-12-16T16:33:12+09:00'),
        return_code: 1,
        missing_evaluations: ['今のやり方との比較'],
      },
    ])
    expect(await screen.findByRole('link', { name: '結果を見る' })).toBeTruthy()
    expect(screen.getByText(/学習の後の評価にできていないものがあります/)).toBeTruthy()
    expect(screen.queryByText('最後に終わった学習は失敗しました。')).toBeNull()
  })

  it('最後に終わった学習が失敗したときと, 学習が動いているときは出さない', async () => {
    const failed = show([
      job('old', 'completed', '2026-12-16T16:00:00+09:00'),
      job('new', 'failed', '2026-12-16T16:33:12+09:00'),
    ])
    expect(await screen.findByText('最後に終わった学習は失敗しました。')).toBeTruthy()
    expect(screen.queryByRole('link', { name: '結果を見る' })).toBeNull()
    failed.unmount()

    show([job('done', 'completed', '2026-12-16T16:00:00+09:00'), job('now', 'running', null)])
    expect(await screen.findByRole('heading', { name: /実行中/ })).toBeTruthy()
    expect(screen.queryByRole('link', { name: '結果を見る' })).toBeNull()
  })
})
