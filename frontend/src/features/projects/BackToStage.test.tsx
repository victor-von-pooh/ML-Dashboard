import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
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

/** 学習のプロジェクトの記録が無い問題 (段階の頭の画面が欄を出したまま移らない) */
const NO_RECORD: ProblemProject = {
  ...PROBLEM,
  project_path: null,
  project_id: null,
  reason: 'プロジェクトの記録がありません',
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
function stubApi(
  progress: StageProgress | number | (() => StageProgress | number),
  problem: ProblemProject = PROBLEM,
  project: typeof PROJECT & { problem_id?: string | null; part?: string | null } = PROJECT,
) {
  const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input)
    const path = decodeURIComponent(url.split('?')[0]!.replace(/^\/api/, ''))
    if (path === '/progress') {
      const now = typeof progress === 'function' ? progress() : progress
      return typeof now === 'number'
        ? Response.json({ detail: 'x' }, { status: now })
        : Response.json(now)
    }
    if (path === '/problems/prob1/project') return Response.json(problem)
    if (path === '/problems/prob2/project') return Response.json({ ...PROBLEM, id: 'prob2' })
    if (path === '/projects/p1/readiness') return Response.json(READINESS)
    if (path === '/projects/p1/environment') return Response.json(null)
    if (path === '/projects/p1') return Response.json(project)
    if (path === '/projects') return Response.json([project])
    if (path === '/projects/p1/runs' || path === '/batches' || path === '/jobs')
      return Response.json([])
    return Response.json({ detail: 'not found' }, { status: 404 })
  })
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

function renderAt(path: string, extra: Partial<StageAppProps> = {}) {
  window.history.pushState({}, '', path)
  const element = (props: Partial<StageAppProps>) => (
    <StageApp
      basename=""
      apiBase="/api"
      project="prob1"
      onProjectChange={() => {}}
      onProjectsChange={() => {}}
      embedded={false}
      {...extra}
      {...props}
    />
  )
  const view = render(element({}))
  return { rerenderWith: (props: Partial<StageAppProps>) => view.rerender(element(props)) }
}

const SLOW = { timeout: 5000 }

/** 進みを読んだ回数 */
function progressCalls(fetchMock: ReturnType<typeof stubApi>): number {
  return fetchMock.mock.calls.filter(([url]) => String(url).includes('/progress')).length
}

/** 応答を処理し終わるまで待つ (否定の確認の前に) */
async function settle() {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 100))
  })
}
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
    stubApi(blocked('problem'), NO_RECORD)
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
    const fetchMock = stubApi(blocked('problem'), NO_RECORD)
    renderAt('/')
    expect(await screen.findByText('demo の問題', {}, SLOW)).toBeInTheDocument()
    await settle()
    expect(screen.queryByRole('button', { name: /の段階へ/ })).toBeNull()
    expect(progressCalls(fetchMock)).toBe(0)
  })

  it.each([404, 422])('進みを読めない (%i) ときはボタンを出さない', async (status) => {
    const fetchMock = stubApi(status, NO_RECORD)
    renderAt('/', { onStageChange: vi.fn() })
    expect(await screen.findByText('demo の問題', {}, SLOW)).toBeInTheDocument()
    await vi.waitFor(() => expect(progressCalls(fetchMock)).toBeGreaterThan(0))
    await settle()
    expect(screen.queryByRole('button', { name: /の段階へ/ })).toBeNull()
  })

  it.each([
    ['blocked でない', { state: 'done', summary: 'ok', back: null } as StageProgress],
    ['知らないキー', { state: 'blocked', summary: 'x', back: 'other' } as unknown as StageProgress],
  ])('進みが %s ときはボタンを出さない', async (_name, progress) => {
    const fetchMock = stubApi(progress, NO_RECORD)
    renderAt('/', { onStageChange: vi.fn() })
    expect(await screen.findByText('demo の問題', {}, SLOW)).toBeInTheDocument()
    await vi.waitFor(() => expect(progressCalls(fetchMock)).toBeGreaterThan(0))
    await settle()
    expect(screen.queryByRole('button', { name: /の段階へ/ })).toBeNull()
  })

  it('一度出たボタンは, 読み直しが失敗したら消える', async () => {
    let answer: StageProgress | number = blocked('data')
    stubApi(() => answer)
    renderAt('/projects/p1', { onStageChange: vi.fn() })
    await screen.findByRole('button', { name: 'データの分析の段階へ' }, SLOW)
    answer = 422
    fireEvent.click(screen.getByRole('button', { name: '再確認' }))
    await vi.waitFor(() => expect(screen.queryByRole('button', { name: /の段階へ/ })).toBeNull())
  })

  it('ML-Studio で選んだ問題が別のプロジェクトを記録していれば, 進みを読まずボタンを出さない', async () => {
    const fetchMock = stubApi(blocked('data'), { ...PROBLEM, project_id: 'other' })
    renderAt('/projects/p1', { onStageChange: vi.fn() })
    expect(await screen.findByRole('list', { name: '学習の準備の項目' }, SLOW)).toBeInTheDocument()
    await vi.waitFor(() => expect(screen.getByText('データセット')).toBeInTheDocument())
    await settle()
    expect(screen.queryByRole('button', { name: /の段階へ/ })).toBeNull()
    expect(progressCalls(fetchMock)).toBe(0)
  })

  describe('開いているプロジェクトと選んだ問題の食い違い', () => {
    const MISMATCH = '開いている学習のプロジェクトは選んだ問題のものではありません。'

    it('違う問題のプロジェクトの URL で文とボタンを出し, 押すと選んだ問題のプロジェクトの画面へ移る', async () => {
      stubApi(blocked('data'), { ...PROBLEM, project_id: 'other' })
      renderAt('/projects/p1')
      expect(await screen.findByText(MISMATCH, {}, SLOW)).toBeVisible()
      fireEvent.click(screen.getByRole('button', { name: 'プロジェクトの画面へ' }))
      // 段階の頭を経て, 選んだ問題が記録したプロジェクトの画面に着く
      await vi.waitFor(() => expect(window.location.pathname).toBe('/projects/other'))
    })

    const OTHER_PART =
      '開いている学習のプロジェクトは、選んだ問題の別の段「引き止め方」のものです。'

    it('同じ問題の別の段のプロジェクトでは, 段の名前を書いた文を出す', async () => {
      stubApi(
        blocked('data'),
        { ...PROBLEM, project_id: 'other' },
        { ...PROJECT, problem_id: 'prob1', part: '引き止め方' },
      )
      renderAt('/projects/p1', { part: '解約の見込み' })
      expect(await screen.findByText(OTHER_PART, {}, SLOW)).toBeVisible()
      expect(screen.queryByText(MISMATCH)).toBeNull()
      expect(screen.getByRole('button', { name: 'プロジェクトの画面へ' })).toBeVisible()
    })

    it.each([
      ['別の問題の段のプロジェクト', { problem_id: 'prob9', part: '引き止め方' }, '解約の見込み'],
      [
        '同じ問題で part が null のプロジェクト',
        { problem_id: 'prob1', part: null },
        '解約の見込み',
      ],
      ['選んだ段と同じ段のプロジェクト', { problem_id: 'prob1', part: '引き止め方' }, '引き止め方'],
      ['段を選んでいないとき', { problem_id: 'prob1', part: '引き止め方' }, null],
    ])('%sでは, 段の名前を書かずに元の文を出す', async (_, row, part) => {
      stubApi(blocked('data'), { ...PROBLEM, project_id: 'other' }, { ...PROJECT, ...row })
      renderAt('/projects/p1', { part })
      expect(await screen.findByText(MISMATCH, {}, SLOW)).toBeVisible()
      // 一覧の応答が画面に届いた後も元の文のまま
      await settle()
      expect(screen.getByText(MISMATCH)).toBeVisible()
      expect(screen.queryByText(/選んだ問題の別の段/)).toBeNull()
    })

    it('同じ問題のプロジェクトでは出さない', async () => {
      stubApi(blocked('data'))
      renderAt('/projects/p1', { onStageChange: vi.fn() })
      // 問題の読み込みが画面に反映されたことを, 戻るボタンが出ることで確かめてから否定を見る
      await screen.findByRole('button', { name: 'データの分析の段階へ' }, SLOW)
      expect(screen.queryByText(MISMATCH)).toBeNull()
    })

    it('project が無いときは出さず, 問題も読まない', async () => {
      const fetchMock = stubApi(blocked('data'))
      renderAt('/projects/p1', { project: null })
      await screen.findByRole('list', { name: '学習の準備の項目' }, SLOW)
      expect(screen.queryByText(MISMATCH)).toBeNull()
      expect(fetchMock.mock.calls.some(([u]) => String(u).includes('/problems/prob1'))).toBe(false)
    })

    it('記録した学習のプロジェクトが無い問題でも出す', async () => {
      stubApi(blocked('problem'), { ...PROBLEM, project_id: null })
      renderAt('/projects/p1')
      expect(await screen.findByText(MISMATCH, {}, SLOW)).toBeVisible()
    })

    it('問題を替えたとき, 前の問題の文を出さない', async () => {
      stubApi(blocked('data'), { ...PROBLEM, project_id: 'other' })
      const view = renderAt('/projects/p1')
      expect(await screen.findByText(MISMATCH, {}, SLOW)).toBeVisible()
      view.rerenderWith({ project: 'prob2' })
      await vi.waitFor(() => expect(screen.queryByText(MISMATCH)).toBeNull())
      // ML-Studio での選択に合わせて画面が移るので, 新しい問題を読み終えた後も出ない
      await vi.waitFor(() => expect(window.location.pathname).toBe('/'))
      await settle()
      expect(screen.queryByText(MISMATCH)).toBeNull()
    })

    it('一度出た文は, 問題の読み直しが失敗したら (retry の後) 消える', async () => {
      const fetchMock = stubApi(blocked('data'), { ...PROBLEM, project_id: 'other' })
      const base = fetchMock.getMockImplementation()!
      let fail = false
      fetchMock.mockImplementation(async (input) =>
        fail && String(input).includes('/problems/prob1')
          ? Response.json({ detail: 'x' }, { status: 500 })
          : base(input),
      )
      const reads = () =>
        fetchMock.mock.calls.filter(([u]) => String(u).includes('/problems/prob1')).length
      renderAt('/projects/p1')
      expect(await screen.findByText(MISMATCH, {}, SLOW)).toBeVisible()
      const before = reads()
      // 古くなった (staleTime の後) 状態にして, 画面が見えるようになった合図で読み直させる
      vi.useFakeTimers({ toFake: ['Date'] })
      try {
        vi.setSystemTime(Date.now() + 60_000)
        fail = true
        window.dispatchEvent(new Event('visibilitychange'))
        // 500 は 1 回だけ読み直す (makeQueryClient の retry). 2 回失敗して isError になる
        await vi.waitFor(() => expect(reads()).toBe(before + 2), { timeout: 5000 })
        await vi.waitFor(() => expect(screen.queryByText(MISMATCH)).toBeNull(), SLOW)
      } finally {
        vi.useRealTimers()
      }
    }, 20_000)

    it('問題を読めないとき (最初から) は出さない', async () => {
      const fetchMock = stubApi(blocked('data'), { ...PROBLEM, project_id: 'other' })
      const base = fetchMock.getMockImplementation()!
      fetchMock.mockImplementation(async (input) =>
        String(input).includes('/problems/prob1')
          ? Response.json({ detail: 'x' }, { status: 500 })
          : base(input),
      )
      renderAt('/projects/p1')
      await screen.findByRole('list', { name: '学習の準備の項目' }, SLOW)
      // 失敗が反映されるまで待つ (retry の後に 2 回)
      await vi.waitFor(
        () =>
          expect(
            fetchMock.mock.calls.filter(([u]) => String(u).includes('/problems/prob1')).length,
          ).toBe(2),
        SLOW,
      )
      expect(screen.queryByText(MISMATCH)).toBeNull()
    })
  })
})
