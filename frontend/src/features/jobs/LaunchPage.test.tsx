import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { parse } from 'yaml'

import {
  ApiContext,
  type Api,
  type ColabPlan,
  type JobInfo,
  type StartSettings,
} from '../../api/client'
import { FailureCard } from './FailureCard'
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
  commands: [['uv', 'venv', '.venv']],
  switch_python: false,
  prepares: true,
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

// GPU を確保できず, 実験ができる前に失敗したジョブ
const FAILED = {
  id: 'job1',
  project_id: 'demo',
  place: 'colab',
  gpu: 'L4',
  run_id: null,
  run: null,
  return_code: 1,
} as unknown as JobInfo

function show(extra: Partial<Record<keyof Api, unknown>> = {}, path = '/projects/demo/launch') {
  const given: Partial<Record<keyof Api, unknown>> = {
    getProject: async () => PROJECT,
    getConfig: async (_id: string, path: string) => ({ path, text: 'trainer:\n  epochs: 3\n' }),
    getCarried: async () => null,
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
        <MemoryRouter initialEntries={[path]}>
          <Routes>
            <Route path="/projects/:projectId/launch" element={<LaunchPage />} />
            <Route
              path="/jobs/job1"
              element={
                <>
                  <h1>ジョブの画面</h1>
                  <FailureCard
                    job={FAILED}
                    output="[Colab] 失敗: Colab で GPU を確保できませんでした。"
                    loading={false}
                    outputError={false}
                  />
                </>
              }
            />
            <Route path="/jobs/job2" element={<h1>やり直したジョブの画面</h1>} />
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

describe('LaunchPage の公開のモデル', () => {
  it('ダウンロードと容量を伝えても開始を止めず、外したチェックを渡して始める', async () => {
    const getPublicModels = vi.fn(async () => ({
      models: [{ name: 'owner/small', kept: false, size_bytes: null, error: 'x', gated: false }],
      bundle: { wanted: true, size_bytes: 100 },
    }))
    const createJob = vi.fn(() => new Promise(() => {}))
    show({
      createJob,
      getPublicModels,
      getReadiness: async () => ({
        ...READINESS,
        environment_exists: true,
        commands: [],
        prepares: false,
      }),
    })
    fireEvent.click(await screen.findByRole('checkbox', { name: /推論パッケージを作る/ }))
    expect(screen.getByRole('region', { name: '公開のモデル' })).toHaveTextContent('owner/small')
    await waitFor(() => expect(startButton()).toBeEnabled())
    fireEvent.click(startButton())
    await waitFor(() => expect(createJob).toHaveBeenCalledTimes(1))
    const [, body] = createJob.mock.calls[0] as unknown as [string, { config_text: string }]
    expect(parse(body.config_text)).toMatchObject({ language: { inference: false } })
    // 書き換えた中身で, もう一度調べる
    await waitFor(() =>
      expect(getPublicModels).toHaveBeenLastCalledWith(
        'demo',
        expect.stringContaining('inference: false'),
        'train.py',
        undefined,
      ),
    )
  })
})

describe('LaunchPage の環境に入れるもの', () => {
  const found = {
    name: 'ML-Found',
    installed: '2e7c0a21e0df6e71604f73cad1e01d0160b1b080',
    wanted: '01b4a91b2ee635e67f95d0368e6dc33c101270c9',
    action: 'replace',
  }
  // 環境はできているが, ML-Found が前に入れたバージョンのまま
  const OLD = {
    ...READINESS,
    environment_exists: true,
    ml_found: true,
    requires: [] as string[],
    missing: [] as string[],
    outdated: [],
    libraries: [found],
    commands: [['uv', 'pip', 'install', '--reinstall-package', 'ml-found', 'ml-found @ git+x']],
  }
  const inference = {
    name: 'inference',
    description: '推論パッケージ',
    checks: [],
    match: 'all',
    available: false,
    install: { kind: 'pip', packages: ['ml-inference'], command: 'pip install ml-inference' },
    note: null,
  }
  const waiting = () =>
    vi.fn((_project: string, _commands: string[][], _then: unknown) => new Promise(() => {}))

  it('違うバージョンのライブラリは、何を入れるかを見せてから、入れ直して始める', async () => {
    const createJob = vi.fn()
    const startEnvironmentJob = waiting()
    // 前に入れたときのジョブが, 終わったまま残っている
    const getEnvironmentJob = async () => ({
      project_id: 'demo',
      status: 'succeeded',
      started_at: '2026-12-01T10:00:00+09:00',
      return_code: 0,
      commands: [['uv', 'pip', 'install']],
      output: '前に入れたときの出力',
      then_kind: 'job',
      then_id: 'job0',
      then_error: null,
    })
    show({ createJob, startEnvironmentJob, getReadiness: async () => OLD, getEnvironmentJob })
    expect(
      await screen.findByText(
        /学習に使うライブラリ \(ML-Found\) が前に入れたバージョンのままで、このアプリのバージョンと違います。/,
      ),
    ).toBeVisible()
    expect(screen.getByRole('list', { name: '入れ直すライブラリ' })).toHaveTextContent(
      'ML-Found: 入っているのは 2e7c0a2、このアプリは 01b4a91',
    )
    expect(screen.getByText(/uv pip install --reinstall-package ml-found/)).toBeInTheDocument()

    await waitFor(() => expect(startButton()).toBeEnabled())
    fireEvent.click(startButton())
    await waitFor(() => expect(startEnvironmentJob).toHaveBeenCalledTimes(1))
    expect(startEnvironmentJob.mock.calls[0]?.[1]).toEqual(OLD.commands)
    expect(startEnvironmentJob.mock.calls[0]?.[2]).toMatchObject({
      then_job: { script: 'train.py' },
    })
    expect(await screen.findByText(/学習に使うライブラリを入れています。/)).toBeVisible()
    expect(createJob).not.toHaveBeenCalled()
  })

  it('足りない機能も入れてから始めるので、開始を止めない', async () => {
    let checked: (readiness: unknown) => void = () => {}
    show({
      getReadiness: () => new Promise((resolve) => (checked = resolve)),
      getRequiresStatus: async () => ({
        requires: ['inference'],
        missing: [inference],
        unknown: [],
        error: null,
      }),
    })
    // 環境を確認している間は、開始できないと決めつけずに待つ
    expect(await screen.findByText(/環境を確認しています/)).toBeVisible()
    await waitFor(() => expect(startButton()).toBeDisabled())
    expect(screen.queryByText(/足りない追加の依存があるので開始できません/)).toBeNull()

    await act(async () => checked({ ...OLD, requires: ['inference'], missing: ['inference'] }))
    expect(
      await screen.findByText(/足りない機能 \(inference\) があり、ライブラリ \(ML-Found\) も/),
    ).toBeVisible()
    await waitFor(() => expect(startButton()).toBeEnabled())
    expect(screen.queryByText(/足りない追加の依存があるので開始できません/)).toBeNull()
  })

  it('書き換えた設定だけにある機能が足りなければ、入れるものに無いので止める', async () => {
    show({
      getReadiness: async () => OLD,
      getRequiresStatus: async () => ({
        requires: ['inference'],
        missing: [inference],
        unknown: [],
        error: null,
      }),
    })
    expect(
      await screen.findByRole('region', { name: '開始を止めた追加の依存' }),
    ).toBeInTheDocument()
    expect(startButton()).toBeDisabled()
  })

  it('入れ直せなかったら、もう一度押すか、入れ直さずに始められる', async () => {
    const createJob = vi.fn(async () => ({ id: 'job2' }))
    let job: Record<string, unknown> | null = null
    const startEnvironmentJob = vi.fn(async () => {
      job = {
        project_id: 'demo',
        status: 'failed',
        started_at: '2026-12-30T10:00:00+09:00',
        return_code: 1,
        commands: OLD.commands,
        output: 'error: Failed to fetch: Could not resolve host: github.com',
        then_kind: 'job',
        then_id: null,
        then_error: null,
      }
      return { ...job, status: 'running', output: '' }
    })
    show({
      createJob,
      startEnvironmentJob,
      getReadiness: async () => OLD,
      getEnvironmentJob: async () => job,
    })
    await screen.findByText(/前に入れたバージョンのまま/)
    await waitFor(() => expect(startButton()).toBeEnabled())
    fireEvent.click(startButton())
    const asIs = await screen.findByRole(
      'button',
      { name: '入れ直さずに学習を開始' },
      { timeout: 5000 },
    )
    expect(screen.getByText(/ネットワークにつながら/)).toBeInTheDocument()
    expect(startButton()).toBeEnabled()
    expect(createJob).not.toHaveBeenCalled()

    fireEvent.click(asIs)
    expect(await screen.findByText('やり直したジョブの画面')).toBeInTheDocument()
    expect(createJob).toHaveBeenCalledTimes(1)
    expect(startEnvironmentJob).toHaveBeenCalledTimes(1)
  })

  it('ほかの画面で先に押していたら、エラーでなくその進み具合を出す', async () => {
    let pressed = false
    const startEnvironmentJob = vi.fn(async () => {
      pressed = true
      throw new Error('環境のジョブが動いています。')
    })
    show({
      startEnvironmentJob,
      getReadiness: async () => OLD,
      getEnvironmentJob: async () =>
        pressed
          ? {
              project_id: 'demo',
              status: 'running',
              started_at: '2026-12-30T10:00:00+09:00',
              commands: OLD.commands,
              output: '',
              then_kind: 'job',
              then_id: null,
              then_error: null,
            }
          : null,
    })
    await screen.findByText(/前に入れたバージョンのまま/)
    await waitFor(() => expect(startButton()).toBeEnabled())
    fireEvent.click(startButton())
    expect(
      await screen.findByText(/学習に使うライブラリを入れています。終わると学習を始めます。/),
    ).toBeVisible()
    expect(screen.queryByText('環境のジョブが動いています。')).toBeNull()
    expect(startButton()).toBeDisabled()
  })

  it('自分で選んだ Python に足りない機能は、アプリから入れないので、入れ方を見せて止める', async () => {
    const startEnvironmentJob = vi.fn()
    show({
      startEnvironmentJob,
      getReadiness: async () => ({
        ...OLD,
        managed: false,
        requires: ['inference'],
        missing: ['inference'],
        libraries: [],
        prepares: false,
      }),
      getRequiresStatus: async () => ({
        requires: ['inference'],
        missing: [inference],
        unknown: [],
        error: null,
      }),
    })
    const stopped = await screen.findByRole('region', { name: '開始を止めた追加の依存' })
    expect(stopped).toHaveTextContent('足りない追加の依存があるので開始できません')
    expect(stopped).toHaveTextContent('pip install ml-inference')
    expect(startButton()).toBeDisabled()
    expect(screen.queryByText(/「学習を開始」を押すと/)).toBeNull()
  })

  it('自分で選んだ Python では、違うことだけを伝えて、そのまま始める', async () => {
    const createJob = vi.fn(async () => ({ id: 'job2' }))
    const startEnvironmentJob = vi.fn()
    show({
      createJob,
      startEnvironmentJob,
      getReadiness: async () => ({
        ...OLD,
        managed: false,
        libraries: [{ ...found, action: 'keep' }],
        commands: [],
        prepares: false,
      }),
    })
    expect(
      await screen.findByText(/自分で選んだ Python の環境なので、アプリからは入れ直しません。/),
    ).toBeVisible()
    await waitFor(() => expect(startButton()).toBeEnabled())
    fireEvent.click(startButton())
    expect(await screen.findByText('やり直したジョブの画面')).toBeInTheDocument()
    expect(startEnvironmentJob).not.toHaveBeenCalled()
  })
})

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
    // 環境ができるとこの PC で始まるので, 待つ間は選び直せない
    expect(screen.getByRole('radio', { name: 'Google Colab の GPU' })).toBeDisabled()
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

  it('確認した後に送る場所が増えて断られたら、一覧を読み直して確認し直してもらう', async () => {
    let outside = PLAN.outside
    const createJob = vi.fn(async () => {
      outside = [...outside, '/data/new.csv']
      throw new Error('確認した後で、Colab に送る場所が増えています: /data/new.csv')
    })
    show({ createJob, planColab: async () => ({ ...PLAN, outside }) })
    await chooseColab()
    fireEvent.click(await screen.findByRole('checkbox', { name: /送るものを確認しました/ }))
    fireEvent.click(startButton())
    expect(await screen.findByText('/data/new.csv')).toBeInTheDocument()
    expect(screen.getByRole('checkbox', { name: /送るものを確認しました/ })).not.toBeChecked()
    expect(startButton()).toBeDisabled()
    expect(createJob).toHaveBeenCalledTimes(1)
  })

  it('GPU を確保できずに失敗しても、書き換えた設定と場所を起動の画面に戻す', async () => {
    const createJob = vi.fn(async () => ({ id: 'job1' }))
    show({ createJob, rerunJob: async () => ({ id: 'job2' }) })
    await chooseColab()
    await screen.findByRole('checkbox', { name: /送るものを確認しました/ })
    fireEvent.click(screen.getByRole('button', { name: /調整する/ }))
    fireEvent.change(screen.getByRole('textbox', { name: '学習の設定の中身' }), {
      target: { value: 'trainer:\n  epochs: 7\n' },
    })
    fireEvent.change(screen.getByRole('combobox', { name: 'GPU' }), { target: { value: 'L4' } })
    await waitFor(() =>
      expect(startButton()).toHaveAccessibleDescription(/チェックを入れると押せます。/),
    )
    fireEvent.click(screen.getByRole('checkbox', { name: /送るものを確認しました/ }))
    fireEvent.click(startButton())

    fireEvent.click(await screen.findByRole('button', { name: '学習を起動する画面を開く' }))
    expect(await screen.findByRole('radio', { name: 'Google Colab の GPU' })).toBeChecked()
    expect(await screen.findByRole('combobox', { name: 'GPU' })).toHaveValue('L4')
    expect(screen.getByText(/保存していない書き換えを下書きから戻しました/)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /調整する/ }))
    expect(screen.getByRole('textbox', { name: '学習の設定の中身' })).toHaveValue(
      'trainer:\n  epochs: 7\n',
    )
    // 送ってよいかは, もう一度確認してもらう
    expect(startButton()).toBeDisabled()
  })

  // 監視する指標は, 問題の設定から画面が自動で入れることがある
  it.each([
    { name: '書き換えずに', filled: false },
    { name: '監視する指標が自動で入っただけで', filled: true },
  ])('設定を $name 始めて失敗したら、今のファイルの中身で開き直す', async ({ filled }) => {
    let epochs = 3
    vi.spyOn(window, 'confirm').mockReturnValue(true)
    const createJob = vi.fn(async (_id: string, _body: unknown) => ({ id: 'job1' }))
    show({
      createJob,
      getProject: async () => ({
        ...PROJECT,
        experiment_configs: [...PROJECT.experiment_configs, 'configs/experiment/other.yaml'],
      }),
      getConfig: async (_id: string, path: string) => ({
        path,
        text: `trainer:\n  epochs: ${epochs}\n`,
      }),
      validateConfig: async () => ({
        ok: true,
        error: null,
        diff: {},
        config: { trainer: {} },
        monitor_in_default: !filled,
        mode_in_default: !filled,
      }),
      problemTrainings: async () => ({
        root: '/problems',
        error: null,
        problems: [
          {
            problem: '傘',
            problem_path: '/problems/umbrella/problem.yaml',
            project_path: PROJECT.path,
            monitor: 'valid/f1',
            mode: 'max',
          },
        ],
      }),
    })
    const body = () =>
      screen.getByRole<HTMLTextAreaElement>('textbox', { name: '学習の設定の中身' })
    const openAdjust = async () =>
      fireEvent.click(await screen.findByRole('button', { name: /調整する/ }))
    const waitBody = async () => {
      await waitFor(() => expect(body().value).toContain(`epochs: ${epochs}\n`))
      if (filled) await waitFor(() => expect(body().value).toContain('monitor: valid/f1'))
    }
    const start = async () => {
      await waitFor(() =>
        expect(startButton()).toHaveAccessibleDescription(/チェックを入れると押せます。/),
      )
      fireEvent.click(screen.getByRole('checkbox', { name: /送るものを確認しました/ }))
      fireEvent.click(startButton())
      return screen.findByRole('button', { name: '学習を起動する画面を開く' })
    }
    await chooseColab()
    await openAdjust()
    fireEvent.change(await screen.findByRole('combobox', { name: '実験用の学習の設定' }), {
      target: { value: 'configs/experiment/other.yaml' },
    })
    await waitBody()
    const reopen = await start()
    // 失敗した後に, ファイルが変わる
    epochs = 100
    fireEvent.click(reopen)

    expect(await screen.findByRole('radio', { name: 'Google Colab の GPU' })).toBeChecked()
    await openAdjust()
    await waitBody()
    expect(screen.queryByText(/下書きから戻しました/)).not.toBeInTheDocument()
    await start()
    const sent = createJob.mock.calls[1]?.[1]
    if (filled) expect(sent).toMatchObject({ config_text: expect.stringContaining('epochs: 100') })
    else expect(sent).toMatchObject({ config_path: 'configs/experiment/other.yaml' })
  })

  it.each([
    { name: '実験の設定のまま', reverted: false },
    { name: '今のファイルの中身に戻して', reverted: true },
  ])('実験から開いて $name 始めて失敗したら、同じ中身で開き直す', async ({ reverted }) => {
    const createJob = vi.fn(async (_id: string, _body: unknown) => ({ id: 'job1' }))
    show(
      {
        createJob,
        getRelaunch: async () => ({
          reason: null,
          script: 'train.py',
          default_config: null,
          config_path: 'configs/experiment/train.yaml',
          config_text: 'trainer:\n  epochs: 50\n',
          notes: [],
        }),
      },
      `/projects/demo/launch?${new URLSearchParams({ run: 'demo/2026-12-01/10-00-00' })}`,
    )
    const openBody = async () => {
      fireEvent.click(await screen.findByRole('button', { name: /調整する/ }))
      return screen.findByRole('textbox', { name: '学習の設定の中身' })
    }
    const start = async () => {
      await waitFor(() =>
        expect(startButton()).toHaveAccessibleDescription(/チェックを入れると押せます。/),
      )
      fireEvent.click(screen.getByRole('checkbox', { name: /送るものを確認しました/ }))
      fireEvent.click(startButton())
      return screen.findByRole('button', { name: '学習を起動する画面を開く' })
    }
    await chooseColab()
    expect(await openBody()).toHaveValue('trainer:\n  epochs: 50\n')
    if (reverted) fireEvent.click(await screen.findByRole('button', { name: '元に戻す' }))
    fireEvent.click(await start())

    const text = `trainer:\n  epochs: ${reverted ? 3 : 50}\n`
    const body = await openBody()
    await waitFor(() => expect(body).toHaveValue(text))
    expect(screen.queryByText(/下書きから戻しました/)).not.toBeInTheDocument()
    await start()
    expect(createJob).toHaveBeenCalledTimes(2)
    // 失敗したジョブの GPU (L4) のほかは, 1 回目と同じものを渡す
    expect(createJob.mock.calls[1]?.[1]).toEqual({
      ...(createJob.mock.calls[0]?.[1] as object),
      gpu: 'L4',
    })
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

describe('LaunchPage の前の問題の設定', () => {
  const FILE = '# 普段使う差分\n{}\n'
  const CARRIED: StartSettings = {
    name: '解約の引き止め',
    reason: null,
    entries: [
      { key: 'trainer.epochs', value: 200, template: 50 },
      { key: 'optimizer.params.weight_decay', value: 0.1, template: null },
    ],
    skipped: [
      {
        key: 'trainer.monitor',
        value: 'valid/acc',
        template: 'valid/loss',
        reason: '問題の設定の答えに合わせて決まります',
      },
    ],
  }
  // 環境は出来ているので, 押すとすぐに学習を始める
  const READY = {
    ...READINESS,
    environment_exists: true,
    commands: [],
    prepares: false,
    ready: true,
  }
  const open = (extra: Partial<Record<keyof Api, unknown>> = {}, path?: string) => {
    const createJob = vi.fn(async (_id: string, _body: unknown) => ({ id: 'job2' }))
    show(
      {
        createJob,
        getConfig: async (_id: string, path: string) => ({ path, text: FILE }),
        getReadiness: async () => READY,
        getCarried: async () => CARRIED,
        ...extra,
      },
      path,
    )
    return createJob
  }
  const start = async () => {
    await waitFor(() => expect(startButton()).toBeEnabled())
    fireEvent.click(startButton())
    await screen.findByText('やり直したジョブの画面')
  }
  const sent = (createJob: ReturnType<typeof open>) =>
    createJob.mock.calls[0]?.[1] as { config_text?: string; config_path?: string }
  const editBody = async (change: (text: string) => string) => {
    fireEvent.click(await screen.findByRole('button', { name: /調整する/ }))
    const body = screen.getByRole<HTMLTextAreaElement>('textbox', { name: '学習の設定の中身' })
    fireEvent.change(body, { target: { value: change(body.value) } })
  }

  it('前の問題の設定を入れて始め、入れたものと引き継いでいないものを値と一緒に出す', async () => {
    const createJob = open()
    const list = await screen.findByRole('list', { name: '前の問題から入れた設定' })
    expect(list).toHaveTextContent('エポック数 (trainer.epochs): 200（テンプレートは 50）')
    expect(list).toHaveTextContent('0.1（テンプレートは指定なし）')
    expect(
      screen.getByRole('list', { name: '前の問題から引き継いでいない設定' }),
    ).toHaveTextContent(
      '前の問題は valid/acc、今は valid/loss です。問題の設定の答えに合わせて決まります。',
    )
    expect(
      screen.getByText(/のうち、2 個を入れました。次の 1 個は引き継いでいません。/),
    ).toBeVisible()
    expect(screen.getByText('前の問題の設定のまま')).toBeInTheDocument()

    await start()
    expect(sent(createJob).config_path).toBeUndefined()
    expect(sent(createJob).config_text).toContain('# 普段使う差分')
    expect(sent(createJob).config_text).toContain('epochs: 200')
    expect(sent(createJob).config_text).toContain('weight_decay: 0.1')
  })

  it('読み終えるまでは始めない', async () => {
    open({ getCarried: () => new Promise(() => {}) })
    await screen.findByRole('radio', { name: 'この PC' })
    expect(startButton()).toBeDisabled()
  })

  it('テンプレートの値に戻すとファイルのまま始め、開き直しても入れ直さない', async () => {
    const createJob = open()
    fireEvent.click(await screen.findByRole('button', { name: 'テンプレートの値に戻す' }))
    expect(
      screen.getByText(/テンプレートの値に戻しました。.*1 つも入れていません。/),
    ).toBeInTheDocument()
    expect(screen.queryByText('引き継いでいない設定')).not.toBeInTheDocument()
    await start()
    expect(sent(createJob)).toMatchObject({ config_path: 'configs/experiment/train.yaml' })
    cleanup()

    const again = open()
    fireEvent.click(await screen.findByRole('button', { name: '前の問題の設定を入れる' }))
    await start()
    expect(sent(again).config_text).toContain('epochs: 200')
  })

  it('自分で書き換えた設定は、テンプレートに戻しても残し、開き直すと下書きを優先する', async () => {
    const createJob = open()
    await screen.findByRole('list', { name: '前の問題から入れた設定' })
    await editBody((text) => text.replace('epochs: 200', 'epochs: 120'))
    expect(screen.getByRole('list', { name: '前の問題から入れた設定' })).toHaveTextContent(
      '画面で書き換えています（前の問題は 200）',
    )
    cleanup()

    open({ createJob })
    expect(await screen.findByText(/下書きから戻しました/)).toBeInTheDocument()
    fireEvent.click(await screen.findByRole('button', { name: 'テンプレートの値に戻す' }))
    await start()
    expect(sent(createJob).config_text).toContain('epochs: 120')
    expect(sent(createJob).config_text).not.toContain('weight_decay')
  })

  it.each([
    {
      name: '全て',
      settings: { ...CARRIED, entries: [], skipped: [], reason: '種類が違うためです。' },
    },
    { name: '入れられるものが無い', settings: { ...CARRIED, entries: [] } },
  ])('引き継がなかったときは、1 つも引き継いでいないと出す ($name)', async ({ settings }) => {
    const createJob = open({ getCarried: async () => settings })
    const text = `前の問題「解約の引き止め」で選んだモデルを学習したときの設定は、1 つも引き継いでいません。`
    expect(await screen.findByText(`${text}${settings.reason ?? ''}`)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /テンプレートの値に戻す/ })).not.toBeInTheDocument()
    await start()
    expect(sent(createJob)).toMatchObject({ config_path: 'configs/experiment/train.yaml' })
  })

  it('前の問題でもテンプレートのままなら、何も出さない', async () => {
    open({ getCarried: async () => ({ ...CARRIED, entries: [], skipped: [] }) })
    await waitFor(() => expect(startButton()).toBeEnabled())
    expect(screen.queryByText(/前の問題/)).not.toBeInTheDocument()
  })

  it('読めなかったときは、入れていないと知らせる', async () => {
    const createJob = open({
      getCarried: async () => {
        throw new Error('読めません。')
      },
    })
    expect(await screen.findByText(/前の問題の設定は入れていません。/)).toBeInTheDocument()
    await start()
    expect(sent(createJob)).toMatchObject({ config_path: 'configs/experiment/train.yaml' })
  })

  it('実験の設定でもう一度起動するときは入れない', async () => {
    const getCarried = vi.fn()
    const text = 'trainer:\n  epochs: 7\n'
    const createJob = open(
      {
        getCarried,
        getRelaunch: async () => ({
          reason: null,
          script: 'train.py',
          default_config: null,
          config_path: 'configs/experiment/train.yaml',
          config_text: text,
          notes: [],
        }),
      },
      `/projects/demo/launch?${new URLSearchParams({ run: 'demo/2026-12-01/10-00-00' })}`,
    )
    await start()
    expect(sent(createJob).config_text).toBe(text)
    expect(getCarried).not.toHaveBeenCalled()
  })
})

describe('LaunchPage の式の中の数', () => {
  const RUN = 'demo/2026-12-01/10-00-00'
  const TERM = 'sum(出力) / 150 == 1'
  const compose = {
    constants: { 単価: [2, 3], 予算: 100 },
    unknowns: { 出力: { shape: [2], low: 0, high: 60 } },
    terms: { 需給: { formula: TERM, weight: 5 } },
    measures: { 費用: { formula: 'sum(単価 * 出力)', known: 13 } },
  }
  const READY = {
    ...READINESS,
    environment_exists: true,
    commands: [],
    prepares: false,
    ready: true,
  }

  /** 画面を開く. config は問題から書き出した設定, text は実験用の学習の設定の中身 */
  const open = async (config: object = { compose }, text = '# 差分\n{}\n', path?: string) => {
    const createJob = vi.fn(async (_id: string, _body: unknown) => ({ id: 'job2' }))
    show(
      {
        createJob,
        getReadiness: async () => READY,
        getConfig: async (_id: string, path: string) => ({ path, text }),
        getRun: async () => ({ id: RUN, config, duration_sec: 12, status: 'completed' }),
        getRelaunch: async () => ({
          reason: null,
          script: 'train.py',
          default_config: null,
          config_path: null,
          config_text: text,
          notes: [],
        }),
        validateConfig: async () => ({ ok: true, error: null, diff: {}, config }),
      },
      path ?? `/projects/demo/launch?${new URLSearchParams({ run: RUN })}`,
    )
    return createJob
  }
  const field = (name: string | RegExp) => screen.findByRole<HTMLInputElement>('textbox', { name })
  const write = async (name: string | RegExp, value: string) => {
    const input = await field(name)
    fireEvent.change(input, { target: { value } })
    fireEvent.blur(input)
  }
  const start = async (createJob: ReturnType<typeof vi.fn>) => {
    await waitFor(() => expect(startButton()).toBeEnabled())
    fireEvent.click(startButton())
    await waitFor(() => expect(createJob).toHaveBeenCalledTimes(1))
    return parse((createJob.mock.calls[0]![1] as { config_text: string }).config_text) as object
  }

  it('表、1 つの数、式の中の数、範囲を変えて学習を始め、既知の値を外す', async () => {
    const createJob = await open()
    await write('単価 の 2 番目', '8')
    await write('予算', '１２０')
    await write('需給 の式の 1 つ目の数', '180')
    await write('出力 の上限', '80')
    expect(
      screen.getByText(
        '問題と違う数: 単価 の 2 番目: 3 → 8、予算: 100 → 120、需給 の式の 1 つ目の数: 150 → 180、出力 の上限: 60 → 80',
      ),
    ).toBeInTheDocument()
    expect(screen.getByRole('textbox', { name: '予算 (問題では 100)' })).toHaveValue('120')
    expect(
      screen.getByText(/既知の値 \(費用 13\) は問題に書いた数での値なので/),
    ).toBeInTheDocument()
    expect(await start(createJob)).toEqual({
      compose: {
        constants: { 単価: [2, 8], 予算: 120 },
        unknowns: { 出力: { high: 80 } },
        terms: { 需給: { formula: 'sum(出力) / 180 == 1' } },
        measures: { 費用: { known: null } },
      },
    })
  })

  it('表の全ての値に同じ数を掛けられ、問題に書いた数に戻すと何も書き足さない', async () => {
    const createJob = await open()
    await write('単価 の全ての値に掛ける数', '1.5')
    fireEvent.click(screen.getByRole('button', { name: '掛ける' }))
    expect(await field(/^単価 の 1 番目/)).toHaveValue('3')
    expect(await field(/^単価 の 2 番目/)).toHaveValue('4.5')
    // 整数だけの表が小数になったら, 番号や個数の表かもしれないと伝える
    expect(screen.getByText(/整数だけの表に小数が入りました。/)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: '問題に書いた数に戻す' }))
    expect(await field('単価 の 1 番目')).toHaveValue('2')
    expect(screen.getByText('問題に書いた数のままです。')).toBeInTheDocument()
    expect(screen.queryByText(/整数だけの表に小数が入りました。/)).not.toBeInTheDocument()
    expect(await start(createJob)).toEqual({})
  })

  it('数を変えた実験から開くと問題との違いを出し、戻すと既知の値も戻す', async () => {
    const createJob = await open(
      { compose },
      'compose:\n  constants:\n    予算: 120\n  measures:\n    費用:\n      known: null\n',
    )
    expect(await field('予算 (問題では 100)')).toHaveValue('120')
    expect(screen.getByText('問題と違う数: 予算: 100 → 120')).toBeInTheDocument()
    await write('予算 (問題では 100)', '100')
    expect(screen.getByText('問題に書いた数のままです。')).toBeInTheDocument()
    expect(await start(createJob)).toEqual({})
  })

  it('番号に使う表は、整数だけを受け付け、全ての値に掛ける欄を出さない', async () => {
    const createJob = await open({
      compose: {
        ...compose,
        constants: { 組: [0, 1] },
        terms: { 近さ: { formula: 'sum(出力[組])' } },
      },
    })
    await write('組 の 2 番目', '1.5')
    expect(
      screen.getByText('「組 の 2 番目」は番号か大きさに使うので、整数で書いてください。'),
    ).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: '掛ける' })).not.toBeInTheDocument()
    await waitFor(() => expect(startButton()).toBeEnabled())
    fireEvent.click(startButton())
    expect(await screen.findByText(/フォームにエラーのある欄があります/)).toBeInTheDocument()
    expect(createJob).not.toHaveBeenCalled()
  })

  it('数でない字のままでは始めず、理由を出す', async () => {
    const createJob = await open()
    await write('予算', '多め')
    expect(screen.getByText('「予算」は、数で書いてください。')).toBeInTheDocument()
    await waitFor(() => expect(startButton()).toBeEnabled())
    fireEvent.click(startButton())
    expect(await screen.findByText(/フォームにエラーのある欄があります/)).toBeInTheDocument()
    expect(createJob).not.toHaveBeenCalled()
  })

  it('モデルのある課題では、学習を初めからやり直すことを前の時間と一緒に出す', async () => {
    await open({ compose: { ...compose, models: { u: { inputs: ['x'] } } } })
    expect(
      await screen.findByText(/学習を初めからやり直します \(前の実験の学習時間は 12.0 秒\)。/),
    ).toBeInTheDocument()
  })

  it('式を組み立てていない実験では出さない', async () => {
    await open({ trainer: { epochs: 3 } })
    await waitFor(() => expect(startButton()).toBeEnabled())
    expect(screen.queryByText('数を変えて解き直す')).not.toBeInTheDocument()
  })

  it('実験から開かなければ、「調整する」の中に出す', async () => {
    await open({ compose }, '{}\n', '/projects/demo/launch')
    fireEvent.click(await screen.findByRole('button', { name: /調整する/ }))
    expect(await screen.findByRole('heading', { name: '式の中の数を変える' })).toBeInTheDocument()
    expect(await field('予算')).toHaveValue('100')
  })
})
