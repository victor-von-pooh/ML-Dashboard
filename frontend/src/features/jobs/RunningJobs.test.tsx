import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { describe, expect, it } from 'vitest'

import { ApiContext, type Api, type JobInfo } from '../../api/client'
import { RunningJobs } from './RunningJobs'

/** 状態とプロジェクトだけを替えたジョブ */
function job(id: string, projectId: string, status: 'running' | 'finished'): JobInfo {
  return {
    id,
    project_id: projectId,
    project_name: projectId,
    script: 'train.py',
    config: 'configs/experiment/train.yaml',
    created_at: '2026-12-16T16:33:00+09:00',
    status,
    state: status === 'running' ? 'running' : 'completed',
    return_code: status === 'running' ? null : 0,
    run_id: null,
    finished_at: null,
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
          <RunningJobs projectId="p1" />
        </MemoryRouter>
      </ApiContext.Provider>
    </QueryClientProvider>,
  )
}

describe('RunningJobs', () => {
  it('このプロジェクトの動いている学習だけを, ジョブの画面へのリンクと出す', async () => {
    show([job('a', 'p1', 'running'), job('b', 'p2', 'running'), job('c', 'p1', 'finished')])
    expect(await screen.findByRole('heading', { name: '学習が動いています (1)' })).toBeTruthy()
    expect(screen.getByRole('link', { name: 'p1 / train.py' }).getAttribute('href')).toBe('/jobs/a')
    expect(screen.queryByRole('link', { name: 'p2 / train.py' })).toBeNull()
  })

  it('動いている学習が無ければ何も出さない', async () => {
    const { container } = show([job('c', 'p1', 'finished')])
    // 一覧を読み終えるのを待つ
    await new Promise((resolve) => setTimeout(resolve, 50))
    expect(container.textContent).toBe('')
  })
})
