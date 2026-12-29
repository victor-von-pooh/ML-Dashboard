import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import {
  ApiContext,
  type Api,
  type JobInfo,
  type ProjectReadiness,
  type RunDetail,
} from '../../api/client'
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

/** 実験の詳細を run で, 学習の準備を ready で答える API (ready が無ければ読めない) */
function renderCard(
  run: () => Promise<RunDetail>,
  job = failedJob(),
  ready: () => Promise<ProjectReadiness> = notFound,
) {
  const getRun = vi.fn(run)
  const getReadiness = vi.fn(ready)
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <ApiContext.Provider value={{ getRun, getReadiness } as unknown as Api}>
        <MemoryRouter>
          <FailureCard job={job} output="" loading={false} outputError={false} />
        </MemoryRouter>
      </ApiContext.Provider>
    </QueryClientProvider>,
  )
  return { getRun, getReadiness }
}

/** 読めない答え */
function notFound(): Promise<never> {
  return Promise.reject(new Error('not found'))
}

/** 学習のスクリプトが, 環境に入っているバージョンの知らない項目で止まったジョブ */
function unknownJob(patch: Partial<JobInfo> = {}): JobInfo {
  const job = failedJob()
  return {
    ...job,
    run: { ...job.run, error: "TypeError: got an unexpected keyword argument 'names'" },
    ...patch,
  } as unknown as JobInfo
}

it('メモリ不足のジョブは, 実験の config を読み終えてから, バッチサイズを下げる値を出す', async () => {
  let resolve: (run: RunDetail) => void = () => {}
  const { getRun, getReadiness } = renderCard(
    () =>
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
  expect(getReadiness).not.toHaveBeenCalled()
})

it('実験の詳細を読めなければ, 値を書かずにバッチサイズを小さくする文にする', async () => {
  renderCard(notFound)
  expect(
    await screen.findByText(/「バッチサイズ」を小さく \(半分が目安\) して/),
  ).toBeInTheDocument()
})

it('原因が分からず, 環境に入れるものがあれば, 入れてから始める起動の画面に案内する', async () => {
  renderCard(notFound, unknownJob(), () =>
    Promise.resolve({ prepares: true } as unknown as ProjectReadiness),
  )
  expect(screen.getByText('原因を調べています。')).toBeInTheDocument()
  expect(
    await screen.findByText(/このアプリと違うバージョンのライブラリがあります。/),
  ).toBeInTheDocument()
  expect(screen.getByRole('button', { name: '学習を起動する画面を開く' })).toBeInTheDocument()
})

it('環境に入れるものが無いか確かめられないとき, エラーの文を読んで直す案内のままにする', async () => {
  for (const ready of [
    () => Promise.resolve({ prepares: false } as unknown as ProjectReadiness),
    notFound,
  ]) {
    renderCard(notFound, unknownJob(), ready)
    expect(await screen.findByText(/に原因の手がかりがあります。/)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: '学習を起動する画面を開く' })).toBeNull()
    cleanup()
  }
})

it('Colab で失敗したジョブでは, この PC の環境を調べない', async () => {
  const { getReadiness } = renderCard(notFound, unknownJob({ place: 'colab' }))
  expect(await screen.findByText(/に原因の手がかりがあります。/)).toBeInTheDocument()
  expect(getReadiness).not.toHaveBeenCalled()
})
