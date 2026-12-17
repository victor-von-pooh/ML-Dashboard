import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { ApiContext, type Api, type JobInfo, type RunDetail } from '../../api/client'
import { FailureCard } from './FailureCard'

afterEach(cleanup)

/** メモリ不足で失敗したジョブ (実験のエラーに CUDA のメモリ不足の文がある) */
function failedJob(): JobInfo {
  return {
    id: '0123456789ab',
    project_id: 'p1',
    script: 'train.py',
    config: 'configs/experiment/train.yaml',
    created_at: '2026-11-28T10:00:00+09:00',
    status: 'finished',
    return_code: 1,
    run_id: 'outputs/demo/2026-11-28/10-00-00',
    finished_at: '2026-11-28T10:01:00+09:00',
    stop_requested: false,
    state: 'failed',
    run: {
      status: 'failed',
      error: 'OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB',
    },
  } as unknown as JobInfo
}

/** 実験の詳細の答えを約束 run で返す API */
function renderCard(run: Promise<RunDetail>) {
  const getRun = vi.fn(() => run)
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <ApiContext.Provider value={{ getRun } as unknown as Api}>
        <MemoryRouter>
          <FailureCard job={failedJob()} output="" loading={false} outputError={false} />
        </MemoryRouter>
      </ApiContext.Provider>
    </QueryClientProvider>,
  )
  return getRun
}

it('メモリ不足のジョブは, 実験の config を読み終えてから, バッチサイズを下げる値を出す', async () => {
  let resolve: (run: RunDetail) => void = () => {}
  const getRun = renderCard(
    new Promise((done) => {
      resolve = done
    }),
  )
  // 読み終えるまでは値の無い文を出さない (直し方の値が後から変わらないため)
  expect(screen.getByText('原因を調べています。')).toBeInTheDocument()
  expect(getRun).toHaveBeenCalledWith('p1', 'outputs/demo/2026-11-28/10-00-00')
  resolve({ config: { data: { batch_size: 32 } } } as unknown as RunDetail)
  expect(await screen.findByText('メモリが足りなくなって止まりました。')).toBeInTheDocument()
  expect(
    screen.getByText(
      /「調整する」で「バッチサイズ」を 32 から 16 に下げて、「学習を開始」を押してください。/,
    ),
  ).toBeInTheDocument()
})

it('実験の詳細を読めなければ, 値を書かずにバッチサイズを小さくする文にする', async () => {
  renderCard(Promise.reject(new Error('not found')))
  expect(
    await screen.findByText(/「バッチサイズ」を小さく \(半分が目安\) して/),
  ).toBeInTheDocument()
})
