import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { ApiContext, type Api, type ColabPlan, type JobInfo } from '../../api/client'
import { LaunchPage } from './LaunchPage'

const PROJECT = {
  id: 'demo',
  name: 'demo',
  path: '/p',
  python: '/p/.venv/bin/python',
  created_at: '2026-12-01T10:00:00+09:00',
  run_count: 0,
  latest_run: null,
  output_dirs: ['/p/outputs'],
  scripts: ['train.py'],
  experiment_configs: ['configs/experiment/train.yaml'],
}
// 環境がまだ無いプロジェクト (この PC で始めると, 先に環境を作る)
const READINESS = {
  dataset: { value: 'outputs/dataset', path: '/p/outputs/dataset', exists: true },
  python: '/p/.venv/bin/python',
  target_python: '/p/.venv/bin/python',
  managed: true,
  environment_exists: false,
  ml_found: null,
  installer: 'uv',
  commands: ['uv venv'],
  switch_python: false,
  ready: false,
  job: null,
}
const PLAN: ColabPlan = {
  files: 14,
  size: 1000,
  seconds: 0.1,
  outside: ['/data/rain.csv'],
  runs: [],
  warnings: [],
}

function show(extra: Partial<Record<keyof Api, unknown>> = {}) {
  const given: Partial<Record<keyof Api, unknown>> = {
    getProject: async () => PROJECT,
    getConfig: async (_id: string, path: string) => ({ path, text: 'trainer:\n  epochs: 3\n' }),
    getReadiness: async () => READINESS,
    getEnvironmentJob: async () => null,
    getRequiresStatus: async () => ({ requires: [], missing: [], unknown: [], error: null }),
    listJobs: async () => [],
    listBatches: async () => [],
    getColab: async () => ({
      logged_in: true,
      balance: 80,
      rate: 0,
      error: null,
      gpus: [
        { name: 'T4', memory_gb: 16 },
        { name: 'L4', memory_gb: 24 },
      ],
    }),
    planColab: async () => PLAN,
    ...extra,
  }
  // 使わない API は, 応答を待っている途中のままにする
  const api = new Proxy(given, {
    get: (target, name: keyof Api) => target[name] ?? (() => new Promise(() => {})),
  })
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <ApiContext.Provider value={api as unknown as Api}>
        <MemoryRouter initialEntries={['/projects/demo/launch']}>
          <Routes>
            <Route path="/projects/:projectId/launch" element={<LaunchPage />} />
            <Route path="/jobs/:jobId" element={<h1>ジョブの画面</h1>} />
          </Routes>
        </MemoryRouter>
      </ApiContext.Provider>
    </QueryClientProvider>,
  )
}

const startButton = () => screen.getByRole('button', { name: /^(学習を開始|起動しています)$/ })
const chooseColab = async () =>
  fireEvent.click(await screen.findByRole('radio', { name: 'Google Colab の GPU' }))

beforeEach(() => window.localStorage.clear())

describe('LaunchPage の学習する場所', () => {
  it('Colab では、確認した場所を渡して始め、この PC の環境を作らない', async () => {
    let finish: (job: Partial<JobInfo>) => void = () => {}
    const createJob = vi.fn(() => new Promise((resolve) => (finish = resolve)))
    const startEnvironmentJob = vi.fn()
    show({ createJob, startEnvironmentJob })
    await chooseColab()
    const check = await screen.findByRole('checkbox', { name: /送るものを確認しました/ })
    expect(startButton()).toBeDisabled()
    expect(startButton()).toHaveAccessibleDescription(/チェックを入れると押せます。/)

    fireEvent.change(screen.getByRole('combobox', { name: 'GPU' }), { target: { value: 'L4' } })
    fireEvent.click(check)
    fireEvent.click(startButton())
    await waitFor(() => expect(createJob).toHaveBeenCalledTimes(1))
    expect(createJob).toHaveBeenCalledWith('demo', {
      script: 'train.py',
      config_path: 'configs/experiment/train.yaml',
      default_config: undefined,
      place: 'colab',
      gpu: 'L4',
      confirmed_places: ['/data/rain.csv'],
    })

    // 始めている途中は, 選び直しも二重の起動もできない
    expect(startButton()).toBeDisabled()
    expect(screen.getByRole('radio', { name: 'この PC' })).toBeDisabled()
    expect(screen.getByRole('combobox', { name: 'GPU' })).toBeDisabled()
    expect(check).toBeDisabled()

    await act(async () => finish({ id: 'job1' }))
    expect(await screen.findByText('ジョブの画面')).toBeInTheDocument()
    expect(startEnvironmentJob).not.toHaveBeenCalled()
  })

  it('この PC では、これまでどおり環境を作ってから始める', async () => {
    const createJob = vi.fn()
    const getColab = vi.fn()
    const startEnvironmentJob = vi.fn(
      (_project: string, _commands: string[], _then: unknown) => new Promise(() => {}),
    )
    show({ createJob, startEnvironmentJob, getColab })
    await waitFor(() => expect(startButton()).toBeEnabled())
    fireEvent.click(startButton())
    await waitFor(() => expect(startEnvironmentJob).toHaveBeenCalledTimes(1))
    expect(startEnvironmentJob.mock.calls[0]?.[2]).toMatchObject({
      then_job: { script: 'train.py', place: 'local' },
    })
    expect(createJob).not.toHaveBeenCalled()
    expect(getColab).not.toHaveBeenCalled()
  })

  it('学習の設定を書き換えて送る場所が増えたら、確認し直すまで始めない', async () => {
    const createJob = vi.fn()
    show({
      createJob,
      planColab: async (_id: string, text: string) =>
        text.includes('private') ? { ...PLAN, outside: ['/data/private'] } : PLAN,
    })
    await chooseColab()
    fireEvent.click(await screen.findByRole('checkbox', { name: /送るものを確認しました/ }))
    await waitFor(() => expect(startButton()).toBeEnabled())

    fireEvent.click(screen.getByRole('button', { name: /調整する/ }))
    fireEvent.change(screen.getByRole('textbox', { name: '学習の設定の中身' }), {
      target: { value: 'data:\n  dir: /data/private\n' },
    })
    expect(startButton()).toBeDisabled()
    expect(await screen.findByText('/data/private')).toBeInTheDocument()
    expect(startButton()).toBeDisabled()
    expect(createJob).not.toHaveBeenCalled()
  })

  it('この PC の環境を作っている間は、Colab でも理由を出して待つ', async () => {
    show({
      getEnvironmentJob: async () => ({
        project_id: 'demo',
        status: 'running',
        started_at: '2026-12-01T10:00:00+09:00',
        finished_at: null,
        return_code: null,
        commands: [],
        output: '',
      }),
    })
    await chooseColab()
    fireEvent.click(await screen.findByRole('checkbox', { name: /送るものを確認しました/ }))
    expect(startButton()).toBeDisabled()
    expect(startButton()).toHaveAccessibleDescription(/環境を作っています。/)
  })

  it('Colab では、候補をまとめて学習するボタンを出さずに理由を出す', async () => {
    const spec = (name: string) => ({
      path: `models/${name}.yaml`,
      name,
      sha256: name,
      selectable: true,
      reason: null,
    })
    show({
      getModelSpecs: async () => ({
        default_spec: 'models/a.yaml',
        specs: [spec('a'), spec('b')],
        reason: null,
      }),
    })
    fireEvent.click(await screen.findByRole('button', { name: /調整する/ }))
    for (const name of ['a', 'b']) {
      fireEvent.click(await screen.findByRole('checkbox', { name: new RegExp(`models/${name}`) }))
    }
    expect(screen.getByRole('button', { name: '2 個の候補を順に学習する' })).toBeInTheDocument()

    await chooseColab()
    expect(screen.queryByRole('button', { name: /候補を順に学習する/ })).not.toBeInTheDocument()
    expect(screen.getByText(/候補をまとめて学習できません。/)).toBeInTheDocument()
  })
})
