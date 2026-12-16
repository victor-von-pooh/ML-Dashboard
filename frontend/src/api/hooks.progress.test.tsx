import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { describe, expect, it, vi } from 'vitest'

import { StageContext } from '../lib/stage'
import { ApiContext, type Api, type JobInfo } from './client'
import {
  useAddProject,
  useCreateBatch,
  useCreateJob,
  useEnvironmentJob,
  useMoveProject,
  useNotifyJobEnd,
  useRemoveProject,
  useRerunJob,
  useStartEnvironmentJob,
} from './hooks'

/** 渡した API の一部と ML-Studio とのやり取りで包む */
function setup(api: Partial<Record<keyof Api, unknown>>) {
  const onProgressChange = vi.fn()
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={client}>
      <ApiContext.Provider value={api as unknown as Api}>
        <StageContext.Provider
          value={{
            project: null,
            onProjectChange: () => {},
            embedded: true,
            onProgressChange,
          }}
        >
          {children}
        </StageContext.Provider>
      </ApiContext.Provider>
    </QueryClientProvider>
  )
  return { wrapper, onProgressChange, client }
}

const ok = () => vi.fn(async () => ({}))
const ng = () => vi.fn(async () => Promise.reject(new Error('失敗')))

describe('成功したときだけ onProgressChange を 1 度呼ぶ', () => {
  const cases = [
    {
      name: 'プロジェクトを登録する',
      key: 'addProject',
      use: () => useAddProject(),
      run: (m: ReturnType<typeof useAddProject>) => m.mutateAsync({ path: '/w/a' }),
    },
    {
      name: 'プロジェクトを外す',
      key: 'removeProject',
      use: () => useRemoveProject(),
      run: (m: ReturnType<typeof useRemoveProject>) => m.mutateAsync('p1'),
    },
    {
      name: 'プロジェクトの場所を替える',
      key: 'moveProject',
      use: () => useMoveProject(),
      run: (m: ReturnType<typeof useMoveProject>) => m.mutateAsync({ id: 'p1', path: '/w/b' }),
    },
    {
      name: '学習を起動する',
      key: 'createJob',
      use: () => useCreateJob('p1'),
      run: (m: ReturnType<typeof useCreateJob>) =>
        m.mutateAsync({ script: 'train.py' } as Parameters<typeof m.mutateAsync>[0]),
    },
    {
      name: 'ジョブを再実行する',
      key: 'rerunJob',
      use: () => useRerunJob(),
      run: (m: ReturnType<typeof useRerunJob>) => m.mutateAsync('j1'),
    },
    {
      name: '候補を順に起動する',
      key: 'createBatch',
      use: () => useCreateBatch('p1'),
      run: (m: ReturnType<typeof useCreateBatch>) =>
        m.mutateAsync({ script: 'train.py' } as Parameters<typeof m.mutateAsync>[0]),
    },
    {
      name: '環境のジョブを始める',
      key: 'startEnvironmentJob',
      use: () => useStartEnvironmentJob('p1'),
      run: (m: ReturnType<typeof useStartEnvironmentJob>) => m.mutateAsync([['uv', 'sync']]),
    },
  ] as const

  it.each(cases)('$name', async ({ key, use, run }) => {
    const good = setup({ [key]: ok() })
    const first = renderHook(() => use(), { wrapper: good.wrapper })
    // 型は組ごとに違うので, 呼び出しの形だけを確かめる
    await act(async () => {
      await (run as (m: unknown) => Promise<unknown>)(first.result.current)
    })
    expect(good.onProgressChange).toHaveBeenCalledTimes(1)

    const bad = setup({ [key]: ng() })
    const second = renderHook(() => use(), { wrapper: bad.wrapper })
    await act(async () => {
      await (run as (m: unknown) => Promise<unknown>)(second.result.current).catch(() => {})
    })
    expect(bad.onProgressChange).not.toHaveBeenCalled()
  })
})

/** 状態だけのジョブ */
const job = (id: string, status: 'running' | 'finished'): JobInfo =>
  ({ id, project_id: 'p1', status, run_id: null }) as unknown as JobInfo

describe('useNotifyJobEnd', () => {
  /** ジョブの一覧を差し替えながら, 一覧を読み直させる */
  async function run(lists: JobInfo[][]) {
    let index = 0
    const { wrapper, onProgressChange, client } = setup({
      listJobs: async () => lists[Math.min(index, lists.length - 1)],
      listBatches: async () => [],
    })
    renderHook(() => useNotifyJobEnd(), { wrapper })
    await waitFor(() => expect(client.getQueryData(['jobs'])).toBeDefined())
    // 最初の読み込みを記録する効果が走り終わるまで待つ
    await act(async () => {})
    const next = async () => {
      index += 1
      await act(async () => {
        await client.invalidateQueries({ queryKey: ['jobs'], exact: true })
      })
    }
    return { onProgressChange, next }
  }

  it('同時に終わった複数のジョブで 1 度だけ呼ぶ', async () => {
    const { onProgressChange, next } = await run([
      [job('a', 'running'), job('b', 'running')],
      [job('a', 'finished'), job('b', 'finished')],
    ])
    expect(onProgressChange).not.toHaveBeenCalled()
    await next()
    await waitFor(() => expect(onProgressChange).toHaveBeenCalledTimes(1))
  })

  it('読み直しの間に起動から終わりまで進んだジョブも知らせる', async () => {
    const { onProgressChange, next } = await run([[], [job('new', 'finished')]])
    await next()
    await waitFor(() => expect(onProgressChange).toHaveBeenCalledTimes(1))
  })

  it('最初から終わっているジョブと, 動き続けるジョブでは呼ばない', async () => {
    const { onProgressChange, next } = await run([
      [job('old', 'finished'), job('a', 'running')],
      [job('old', 'finished'), job('a', 'running')],
    ])
    await next()
    expect(onProgressChange).not.toHaveBeenCalled()
  })
})

describe('useEnvironmentJob', () => {
  /** 環境のジョブの状態を差し替えながら, 読み直させる */
  async function run(states: ('running' | 'succeeded' | 'failed' | null)[]) {
    let index = 0
    const { wrapper, onProgressChange, client } = setup({
      getEnvironmentJob: async () => {
        const status = states[Math.min(index, states.length - 1)]
        return status === null ? null : { status }
      },
    })
    renderHook(() => useEnvironmentJob('p1'), { wrapper })
    await waitFor(() =>
      expect(client.getQueryData(['projects', 'p1', 'environment'])).toBeDefined(),
    )
    await act(async () => {})
    const next = async () => {
      index += 1
      await act(async () => {
        await client.invalidateQueries({ queryKey: ['projects', 'p1', 'environment'] })
      })
    }
    return { onProgressChange, next }
  }

  it('動いていたジョブが終わったときに 1 度だけ呼ぶ', async () => {
    const { onProgressChange, next } = await run(['running', 'failed', 'failed'])
    expect(onProgressChange).not.toHaveBeenCalled()
    await next()
    await waitFor(() => expect(onProgressChange).toHaveBeenCalledTimes(1))
    await next()
    expect(onProgressChange).toHaveBeenCalledTimes(1)
  })

  it('環境ができた後にサーバーが学習を起動したときにも呼ぶ', async () => {
    let index = 0
    const jobs = [
      { status: 'running', then_kind: 'job', then_id: null },
      { status: 'succeeded', then_kind: 'job', then_id: null },
      { status: 'succeeded', then_kind: 'job', then_id: 'j1' },
    ]
    const { wrapper, onProgressChange, client } = setup({
      getEnvironmentJob: async () => jobs[Math.min(index, jobs.length - 1)],
    })
    renderHook(() => useEnvironmentJob('p1'), { wrapper })
    await waitFor(() =>
      expect(client.getQueryData(['projects', 'p1', 'environment'])).toBeDefined(),
    )
    await act(async () => {})
    const next = async () => {
      index += 1
      await act(async () => {
        await client.invalidateQueries({ queryKey: ['projects', 'p1', 'environment'] })
      })
    }
    // 環境のジョブが終わったときに 1 度, 学習を起動したときに 1 度
    await next()
    await waitFor(() => expect(onProgressChange).toHaveBeenCalledTimes(1))
    await next()
    await waitFor(() => expect(onProgressChange).toHaveBeenCalledTimes(2))
    await next()
    expect(onProgressChange).toHaveBeenCalledTimes(2)
  })

  it('開いたときに前の起動が済んでいるだけでは呼ばない', async () => {
    const { wrapper, onProgressChange, client } = setup({
      getEnvironmentJob: async () => ({ status: 'succeeded', then_kind: 'job', then_id: 'old' }),
    })
    renderHook(() => useEnvironmentJob('p1'), { wrapper })
    await waitFor(() =>
      expect(client.getQueryData(['projects', 'p1', 'environment'])).toBeDefined(),
    )
    await act(async () => {
      await client.invalidateQueries({ queryKey: ['projects', 'p1', 'environment'] })
    })
    expect(onProgressChange).not.toHaveBeenCalled()
  })

  it('終わった状態が届かず, 記録が無くなっただけでは呼ばない', async () => {
    const { onProgressChange, next } = await run(['running', null])
    await next()
    expect(onProgressChange).not.toHaveBeenCalled()
  })

  it('最初から終わっているジョブでは呼ばない', async () => {
    const { onProgressChange, next } = await run(['succeeded', 'succeeded'])
    await next()
    expect(onProgressChange).not.toHaveBeenCalled()
  })
})
