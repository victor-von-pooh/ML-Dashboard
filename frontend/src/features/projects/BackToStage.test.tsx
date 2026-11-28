import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ProblemProject, ProjectReadiness, StageProgress } from '../../api/client'
import { StageApp, type StageAppProps } from '../../StageApp'

const PROJECT = {
  id: 'p1',
  name: 'demo',
  path: '/work/demo',
  python: '/usr/bin/python3',
  created_at: '2026-01-01T00:00:00',
  run_count: 0,
  latest_run: null,
  output_dirs: [],
  scripts: ['train.py'],
  experiment_configs: [],
}

const PROBLEM: ProblemProject = {
  id: 'prob1',
  problem: 'demo の問題',
  problem_path: '/problems/prob1/problem.yaml',
  project_path: '/work/demo',
  project_id: 'p1',
}

/** データセットもモデルの定義も無い学習の準備 */
const READINESS = {
  dataset: { key: 'data.dataset', value: 'data', path: '/work/demo/data', exists: false },
  model_spec: { key: 'model.spec', value: 'm.yaml', path: '/work/demo/m.yaml', exists: false },
  model_placeholder: false,
  python: '/usr/bin/python3',
  target_python: '/work/demo/.venv/bin/python',
  managed: true,
  environment_exists: true,
  ml_found: true,
  requires: [],
  missing: [],
  old_versions: {},
  manual: [],
  unknown: [],
  outdated: [],
  installer: 'uv',
  commands: [],
  switch_python: false,
  ready: false,
} as unknown as ProjectReadiness

/** 進みの答え (数は 404 か 422 の状態) */
function stubApi(progress: StageProgress | number, problem: ProblemProject = PROBLEM) {
  const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input)
    const path = decodeURIComponent(url.split('?')[0]!.replace(/^\/api/, ''))
    if (path === '/progress')
      return typeof progress === 'number'
        ? Response.json({ detail: 'x' }, { status: progress })
        : Response.json(progress)
    if (path === '/problems/prob1/project') return Response.json(problem)
    if (path === '/projects/p1/readiness') return Response.json(READINESS)
    if (path === '/projects/p1/environment') return Response.json(null)
    if (path === '/projects/p1') return Response.json(PROJECT)
    if (path === '/projects') return Response.json([PROJECT])
    if (path === '/projects/p1/runs' || path === '/batches' || path === '/jobs')
      return Response.json([])
    return Response.json({ detail: 'not found' }, { status: 404 })
  })
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

function renderAt(path: string, extra: Partial<StageAppProps> = {}) {
  window.history.pushState({}, '', path)
  render(
    <StageApp
      basename=""
      apiBase="/api"
      project="prob1"
      onProjectChange={() => {}}
      onProjectsChange={() => {}}
      embedded={false}
      {...extra}
    />,
  )
}

const SLOW = { timeout: 5000 }
const blocked = (back: StageProgress['back']): StageProgress => ({
  state: 'blocked',
  summary: '足りません',
  back,
})

beforeEach(() => {
  Element.prototype.scrollIntoView ??= () => {}
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
    },
  )
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  window.history.pushState({}, '', '/')
})

describe('前提が足りないときに戻る段階へのボタン', () => {
  it('選んだ問題の欄: back が problem なら問題の設定の段階へ', async () => {
    stubApi(blocked('problem'))
    const onStageChange = vi.fn()
    renderAt('/', { onStageChange })
    fireEvent.click(await screen.findByRole('button', { name: '問題の設定の段階へ' }, SLOW))
    expect(onStageChange).toHaveBeenCalledExactlyOnceWith('problem')
    expect(screen.queryByRole('button', { name: 'データの分析の段階へ' })).toBeNull()
  })

  it('学習の準備の欄: back が data ならデータの分析の段階へ (モデルのボタンは出さない)', async () => {
    stubApi(blocked('data'))
    const onStageChange = vi.fn()
    renderAt('/projects/p1', { onStageChange })
    fireEvent.click(await screen.findByRole('button', { name: 'データの分析の段階へ' }, SLOW))
    expect(onStageChange).toHaveBeenCalledExactlyOnceWith('data')
    expect(screen.queryByRole('button', { name: 'モデルの作成・選定の段階へ' })).toBeNull()
  })

  it('学習の準備の欄: back が model ならモデルの作成・選定の段階へ', async () => {
    stubApi(blocked('model'))
    const onStageChange = vi.fn()
    renderAt('/projects/p1', { onStageChange })
    fireEvent.click(await screen.findByRole('button', { name: 'モデルの作成・選定の段階へ' }, SLOW))
    expect(onStageChange).toHaveBeenCalledExactlyOnceWith('model')
    expect(screen.queryByRole('button', { name: 'データの分析の段階へ' })).toBeNull()
  })

  it('単独 (onStageChange なし) ではボタンを出さず, 進みも読まない', async () => {
    const fetchMock = stubApi(blocked('problem'))
    renderAt('/')
    expect(await screen.findByText('demo の問題', {}, SLOW)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /の段階へ/ })).toBeNull()
    expect(fetchMock.mock.calls.some(([url]) => String(url).includes('/progress'))).toBe(false)
  })

  it.each([404, 422])('進みを読めない (%i) ときはボタンを出さない', async (status) => {
    const fetchMock = stubApi(status)
    renderAt('/', { onStageChange: vi.fn() })
    expect(await screen.findByText('demo の問題', {}, SLOW)).toBeInTheDocument()
    await vi.waitFor(() =>
      expect(fetchMock.mock.calls.some(([url]) => String(url).includes('/progress'))).toBe(true),
    )
    expect(screen.queryByRole('button', { name: /の段階へ/ })).toBeNull()
  })

  it('blocked でないときと, 知らない鍵のときはボタンを出さない', async () => {
    stubApi({ state: 'done', summary: 'ok', back: null })
    renderAt('/', { onStageChange: vi.fn() })
    expect(await screen.findByText('demo の問題', {}, SLOW)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /の段階へ/ })).toBeNull()
    cleanup()
    stubApi({ state: 'blocked', summary: 'x', back: 'other' as 'data' })
    renderAt('/', { onStageChange: vi.fn() })
    expect(await screen.findByText('demo の問題', {}, SLOW)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /の段階へ/ })).toBeNull()
  })

  it('殻で選んだ問題が別のプロジェクトを記録していれば, 学習の準備にボタンを出さない', async () => {
    stubApi(blocked('data'), { ...PROBLEM, project_id: 'other' })
    renderAt('/projects/p1', { onStageChange: vi.fn() })
    expect(await screen.findByRole('list', { name: '学習の準備の項目' }, SLOW)).toBeInTheDocument()
    await vi.waitFor(() => expect(screen.getByText('データセット')).toBeInTheDocument())
    expect(screen.queryByRole('button', { name: /の段階へ/ })).toBeNull()
  })
})
