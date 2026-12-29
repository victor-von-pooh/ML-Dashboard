import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { StrictMode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { ProblemProject, ProjectDetail, ProjectInfo, RecordedProjects } from './api/client'
import { GuardBadge } from './features/runs/EvaluationColumns'
import { ThemeProvider } from './lib/theme'
import names from './test/names.json'
import { useTheme } from './lib/themeContext'
import { NAMES_TIMEOUT_MS, StageApp, type StageAppProps } from './StageApp'

/** 登録したプロジェクト */
function projectOf(id: string, name: string): ProjectInfo {
  return {
    id,
    name,
    path: `/work/${name}`,
    python: '/usr/bin/python3',
    created_at: '2026-01-01T00:00:00',
    run_count: 0,
    latest_run: null,
  }
}

const PROJECTS = [projectOf('p1', 'sales'), projectOf('p2', 'churn')]

const DETAIL: ProjectDetail = {
  ...PROJECTS[0]!,
  output_dirs: [],
  scripts: ['train.py'],
  experiment_configs: ['configs/experiment/train.yaml'],
}

/** experiment の config の元の中身 */
const CONFIG_TEXT = 'trainer:\n  epochs: 3\n'

/** 問題の設定の対応 (識別子ごと. 無ければ 404) */
const PROBLEMS: Record<string, ProblemProject> = {
  sales: {
    id: 'sales',
    problem: '売上の予測',
    problem_path: '/home/user/.ml-pathfinder/problems/sales/problem.yaml',
    project_path: '/work/sales',
    project_id: 'p1',
    reason: null,
  },
  fresh: {
    id: 'fresh',
    problem: '新しい課題',
    problem_path: '/home/user/.ml-pathfinder/problems/fresh/problem.yaml',
    project_path: '/work/fresh',
    project_id: null,
    reason: null,
  },
  older: {
    id: 'older',
    problem: '同じプロジェクトの古い課題',
    problem_path: '/home/user/.ml-pathfinder/problems/older/problem.yaml',
    project_path: '/work/fresh',
    project_id: null,
    reason: null,
  },
  draft: {
    id: 'draft',
    problem: '書きかけの課題',
    problem_path: '/home/user/.ml-pathfinder/problems/draft/problem.yaml',
    project_path: null,
    project_id: null,
    reason: 'プロジェクトの記録がありません',
  },
}

/** 保存場所の問題の設定に記録された, 登録していないプロジェクト */
const RECORDED: RecordedProjects = {
  root: '/home/user/.ml-pathfinder/problems',
  projects: [
    {
      path: '/work/fresh',
      name: 'fresh',
      problem: '新しい課題',
      problem_path: PROBLEMS.fresh!.problem_path,
      updated_at: null,
    },
  ],
  skipped: [],
  error: null,
}

/** API の頭 `/api/train` の下だけに答える fetch (他の場所を呼べば 404) */
function stubApi(base = '/api/train', jobs?: () => Promise<Response>) {
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input)
    const method = init?.method ?? 'GET'
    if (!url.startsWith(`${base}/`)) return new Response(null, { status: 404 })
    const path = url.slice(base.length).split('?')[0]!
    if (path === '/projects' && method === 'POST') {
      const { path: place } = JSON.parse(String(init?.body)) as { path: string }
      return Response.json(projectOf('p3', place.split('/').pop() ?? ''), { status: 201 })
    }
    if (path === '/projects') return Response.json(PROJECTS)
    if (path === '/names') return Response.json(names)
    const owner = /^\/problems\/([^/]+)\/project$/.exec(path)
    if (owner && method === 'POST') {
      const place = PROBLEMS[decodeURIComponent(owner[1]!)]?.project_path
      return place
        ? Response.json(projectOf('p3', place.split('/').pop() ?? ''))
        : Response.json({ detail: '開けません' }, { status: 409 })
    }
    if (path === '/projects/p1') return Response.json(DETAIL)
    if (path === '/projects/p1/configs/configs/experiment/train.yaml')
      return Response.json({ path: 'configs/experiment/train.yaml', text: CONFIG_TEXT })
    if (path === '/projects/p1/requires')
      return Response.json({ requires: [], missing: [], unknown: [], unchecked: [] })
    if (path === '/projects/p1/validate')
      return Response.json({ ok: true, error: null, diff: {}, monitor_in_default: true })
    if (path === '/projects/p1/model-specs') return Response.json({ specs: [] })
    if (path === '/projects/p1/jobs' && method === 'POST' && jobs) return jobs()
    if (path === '/projects/p1/runs' || path === '/jobs' || path === '/batches')
      return Response.json([])
    if (path === '/registry') return Response.json({ optimizers: [], schedulers: [] })
    if (path === '/problems/projects') return Response.json(RECORDED)
    const problem = /^\/problems\/([^/]+)\/project$/.exec(path)
    if (problem) {
      const found = PROBLEMS[decodeURIComponent(problem[1]!)]
      return found
        ? Response.json(found)
        : Response.json(
            { detail: `問題 ${decodeURIComponent(problem[1]!)} が見つかりません` },
            { status: 404 },
          )
    }
    return Response.json({ detail: 'not found' }, { status: 404 })
  })
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

/** 学習の起動の画面の「調整する」のボタン (見出しの行) */
function adjustToggle() {
  return screen.findByRole('button', { name: /^調整する/ })
}

/** 学習の起動の画面の「調整する」を開き (開いていればそのまま), config の中身の欄を返す */
async function launchEditor() {
  const toggle = await adjustToggle()
  if (toggle.getAttribute('aria-expanded') === 'false') fireEvent.click(toggle)
  return screen.findByRole('textbox', { name: '学習の設定の中身' })
}

/** 選んだ問題の自動の登録だけを失敗させる fetch (登録のダイアログの呼び出しを確かめるため) */
function stubApiWithoutAutoRegister() {
  const inner = stubApi()
  vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) =>
    /^\/api\/train\/problems\/[^/]+\/project$/.test(String(input)) && init?.method === 'POST'
      ? Response.json({ detail: '登録できません' }, { status: 500 })
      : inner(input, init),
  )
}

/** ML-Studio に載せたときの形 (パスの頭 `/train`, API の頭 `/api/train`) で, パス `path` を開いて描く */
function renderStage(path = '/train', props: Partial<StageAppProps> = {}) {
  window.history.pushState({}, '', path)
  const onProjectChange = vi.fn()
  const onProjectsChange = vi.fn()
  const all: StageAppProps = {
    basename: '/train',
    apiBase: '/api/train',
    project: null,
    onProjectChange,
    onProjectsChange,
    embedded: true,
    ...props,
  }
  const view = render(<StageApp {...all} />)
  const rerender = (next: Partial<StageAppProps>) => view.rerender(<StageApp {...all} {...next} />)
  return { ...view, rerender, onProjectChange, onProjectsChange }
}

/** 呼んだ API の場所 */
function calledUrls(fetchMock: ReturnType<typeof stubApi>): string[] {
  return fetchMock.mock.calls.map(([input]) => String(input))
}

beforeEach(() => {
  // jsdom はダイアログを開けず, 大きさの変化も見られないので, 開いた目印と空の見張りを置く
  HTMLDialogElement.prototype.showModal ??= function (this: HTMLDialogElement) {
    this.open = true
  }
  HTMLDialogElement.prototype.close ??= function (this: HTMLDialogElement) {
    this.open = false
  }
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe() {}
      unobserve() {}
      disconnect() {}
    },
  )
  window.localStorage.clear()
  document.documentElement.classList.remove('dark')
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.unstubAllGlobals()
  window.history.pushState({}, '', '/')
})

describe('StageApp', () => {
  it('API を全て apiBase の下に呼び, 部品の中の移動を basename の下に留める', async () => {
    const fetchMock = stubApi()
    renderStage('/train')
    expect(await screen.findByRole('link', { name: 'sales' })).toHaveAttribute(
      'href',
      '/train/projects/p1',
    )
    // サイドバーのリンクも頭の下で, 押すと頭の下に移る
    const jobs = screen.getByRole('link', { name: /ジョブ/ })
    expect(jobs).toHaveAttribute('href', '/train/jobs')
    fireEvent.click(jobs)
    await waitFor(() => expect(window.location.pathname).toBe('/train/jobs'))
    await waitFor(() => expect(calledUrls(fetchMock)).toContain('/api/train/jobs'))
    // 指標の名前の表も apiBase の下から読む. 読めたら通知は出さない
    expect(calledUrls(fetchMock)).toContain('/api/train/names')
    expect(screen.queryByText(/名前の表を読めませんでした/)).not.toBeInTheDocument()
    expect(calledUrls(fetchMock).every((url) => url.startsWith('/api/train/'))).toBe(true)
  })

  it('名前の表を読めなくても, 画面の上に通知を 1 か所だけ出して画面を描き始める', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {})
    const inner = stubApi()
    vi.stubGlobal('fetch', (input: RequestInfo | URL, init?: RequestInit) =>
      String(input) === '/api/train/names'
        ? Promise.resolve(Response.json({ detail: 'not found' }, { status: 404 }))
        : inner(input, init),
    )
    renderStage('/train')
    expect(await screen.findByRole('link', { name: 'sales' })).toBeInTheDocument()
    expect(warn).toHaveBeenCalledTimes(1)
    // 画面の上に 1 か所だけ, 英字の名前で出していることを通知する
    expect(
      screen.getByText('名前の表を読めませんでした。英字の名前で出しています。'),
    ).toBeInTheDocument()
    expect(screen.getAllByText(/名前の表を読めませんでした/)).toHaveLength(1)
    warn.mockRestore()
  })

  it('指標の名前の表の返事が無くても, 待つ時間の上限を過ぎたら画面を描き始める', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true })
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {})
    const inner = stubApi()
    // /names だけは返事をせず, 打ち切られたら失敗する
    vi.stubGlobal('fetch', (input: RequestInfo | URL, init?: RequestInit) =>
      String(input) === '/api/train/names'
        ? new Promise<Response>((_, reject) => {
            init?.signal?.addEventListener('abort', () => reject(new Error('aborted')))
          })
        : inner(input, init),
    )
    renderStage('/train')
    await act(async () => {
      await vi.advanceTimersByTimeAsync(NAMES_TIMEOUT_MS - 100)
    })
    expect(screen.queryByRole('link', { name: 'sales' })).not.toBeInTheDocument()
    await act(async () => {
      await vi.advanceTimersByTimeAsync(200)
    })
    expect(await screen.findByRole('link', { name: 'sales' })).toBeInTheDocument()
    expect(warn).toHaveBeenCalledTimes(1)
    expect(screen.getAllByText(/名前の表を読めませんでした/)).toHaveLength(1)
    warn.mockRestore()
  })

  it('知らないパスの画面から戻る先も basename の下', async () => {
    stubApi()
    renderStage('/train/unknown')
    expect(await screen.findByRole('link', { name: 'プロジェクトの一覧へ戻る' })).toHaveAttribute(
      'href',
      '/train',
    )
  })

  it('embedded ではアプリの名前とライトモードとダークモードの切り替えを出さず, html のクラスを書かない', async () => {
    stubApi()
    window.localStorage.setItem('theme', 'dark')
    renderStage('/train')
    await screen.findByRole('link', { name: 'sales' })
    expect(screen.queryByText('ML-Dashboard')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /モードにする/ })).not.toBeInTheDocument()
    expect(document.documentElement).not.toHaveClass('dark')
  })

  it('単独では今まで通り名前とライトモードとダークモードの切り替えを出し, 切り替えると html に書く', async () => {
    stubApi('/api')
    render(
      <StageApp
        basename=""
        apiBase="/api"
        project={null}
        onProjectChange={() => {}}
        onProjectsChange={() => {}}
        embedded={false}
      />,
    )
    await screen.findByRole('link', { name: 'sales' })
    expect(screen.getAllByText('ML-Dashboard').length).toBeGreaterThan(0)
    fireEvent.click(screen.getAllByRole('button', { name: 'ダークモードにする' })[0]!)
    expect(document.documentElement).toHaveClass('dark')
    expect(window.localStorage.getItem('theme')).toBe('dark')
    // ML-Studio での選択を持たないので, 選んだ問題の欄も出さない
    expect(screen.queryByText('選んだ問題')).not.toBeInTheDocument()
  })

  it('読むだけの明暗は, ML-Studio が html のクラスを替えたら読み直す', async () => {
    function Probe() {
      const { theme, toggle } = useTheme()
      return (
        <button type="button" onClick={toggle}>
          {theme}
        </button>
      )
    }
    render(
      <ThemeProvider readOnly>
        <Probe />
      </ThemeProvider>,
    )
    const probe = screen.getByRole('button')
    expect(probe).toHaveTextContent('light')
    // 部品の中からは切り替えない
    fireEvent.click(probe)
    expect(probe).toHaveTextContent('light')
    expect(document.documentElement).not.toHaveClass('dark')
    // ML-Studio が切り替えると読み直す (グラフはこの値で描き直す)
    act(() => document.documentElement.classList.add('dark'))
    await waitFor(() => expect(probe).toHaveTextContent('dark'))
  })
})

/** window の popstate の見張りを付けた数と外した数を数える */
function watchPopstate() {
  const add = vi.spyOn(window, 'addEventListener')
  const remove = vi.spyOn(window, 'removeEventListener')
  const count = (spy: typeof add | typeof remove) =>
    spy.mock.calls.filter(([type]) => type === 'popstate').length
  return { added: () => count(add), removed: () => count(remove) }
}

/** ML-Studio に載せたときの形の StageApp (StrictMode の中に置くかを選ぶ) */
function renderRoot(strict: boolean) {
  window.history.pushState({}, '', '/train')
  const app = (
    <StageApp
      basename="/train"
      apiBase="/api/train"
      project={null}
      onProjectChange={() => {}}
      onProjectsChange={() => {}}
      embedded
    />
  )
  return render(strict ? <StrictMode>{app}</StrictMode> : app)
}

describe('ルーターの見張り', () => {
  afterEach(() => vi.restoreAllMocks())

  it('StrictMode で描いて外すと, 戻ると進むの見張りを残さない', async () => {
    stubApi()
    const popstate = watchPopstate()
    const view = renderRoot(true)
    expect(await screen.findByRole('link', { name: 'sales' })).toHaveAttribute(
      'href',
      '/train/projects/p1',
    )
    // 描いている間に生きている見張りは 1 つ
    expect(popstate.added() - popstate.removed()).toBe(1)
    view.unmount()
    expect(popstate.added()).toBeGreaterThan(0)
    expect(popstate.removed()).toBe(popstate.added())
  })

  it('StrictMode で付け直した後も, 戻ると進むで画面が移る', async () => {
    stubApi()
    renderRoot(true)
    await screen.findByRole('link', { name: 'sales' })
    fireEvent.click(screen.getByRole('link', { name: /ジョブ/ }))
    await waitFor(() => expect(window.location.pathname).toBe('/train/jobs'))
    expect(screen.queryByRole('link', { name: 'sales' })).not.toBeInTheDocument()
    act(() => window.history.back())
    expect(await screen.findByRole('link', { name: 'sales' })).toBeInTheDocument()
    expect(window.location.pathname).toBe('/train')
    act(() => window.history.forward())
    await waitFor(() => expect(window.location.pathname).toBe('/train/jobs'))
    await waitFor(() =>
      expect(screen.queryByRole('link', { name: 'sales' })).not.toBeInTheDocument(),
    )
  })

  it('StrictMode の外 (使うときの起動) ではルーターを 1 度だけ作り, 外すと捨てる', async () => {
    stubApi()
    const popstate = watchPopstate()
    const view = renderRoot(false)
    await screen.findByRole('link', { name: 'sales' })
    expect(popstate.added()).toBe(1)
    expect(popstate.removed()).toBe(0)
    view.unmount()
    expect(popstate.removed()).toBe(1)
  })
})

describe('ML-Studio で選んだ問題', () => {
  it('登録したプロジェクトを記録した問題なら, 段階の頭の画面からそのプロジェクトの画面へ移す', async () => {
    stubApi()
    const { onProjectChange } = renderStage('/train', { project: 'sales' })
    await waitFor(() => expect(window.location.pathname).toBe('/train/projects/p1'))
    // サイドバーの「プロジェクト」(段階の頭) を開いても, 同じプロジェクトの画面に着く
    fireEvent.click(screen.getAllByRole('link', { name: 'ジョブ' })[0]!)
    await waitFor(() => expect(window.location.pathname).toBe('/train/jobs'))
    fireEvent.click(screen.getAllByRole('link', { name: 'プロジェクト' })[0]!)
    await waitFor(() => expect(window.location.pathname).toBe('/train/projects/p1'))
    expect(onProjectChange).not.toHaveBeenCalled()
  })

  it('記録したプロジェクトを登録できなければ欄と一覧を出し, ML-Studio が選び直したら外した絞りをまた付ける', async () => {
    // 自動の登録を失敗させ, 欄に留める
    stubApiWithoutAutoRegister()
    const view = renderStage('/train', { project: 'fresh' })
    fireEvent.click(await screen.findByRole('button', { name: '全てのプロジェクトを出す' }))
    const main = screen.getByRole('main')
    expect(within(main).getByRole('link', { name: 'churn' })).toBeInTheDocument()
    view.rerender({ project: 'draft' })
    await screen.findByText('書きかけの課題')
    view.rerender({ project: 'fresh' })
    expect(
      await screen.findByRole('button', { name: '全てのプロジェクトを出す' }),
    ).toBeInTheDocument()
    expect(within(main).queryByRole('link', { name: 'churn' })).toBeNull()
  })

  /** 進捗の次にすることを `next` で答える fetch (`next` が undefined なら進捗を読めない) */
  function stubProgress(next?: { label: string; detail: string; path: string | null } | null) {
    const inner = stubApi()
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) =>
      String(input).startsWith('/api/train/progress?')
        ? next === undefined
          ? Response.json({ detail: '読めません' }, { status: 500 })
          : Response.json({
              state: 'none',
              summary: '完了した実験がまだありません',
              back: null,
              next,
            })
        : inner(input, init),
    )
    vi.stubGlobal('fetch', fetchMock)
    return fetchMock
  }
  const LAUNCH = { label: '学習を開始', detail: '', path: '/projects/p3/launch' }

  it('登録していなければ開いたときに 1 度だけ登録し, 次にすることの行き先へ移る (ML-Studio には知らせない)', async () => {
    const fetchMock = stubProgress(LAUNCH)
    const { onProjectChange } = renderStage('/train', { project: 'fresh' })
    await waitFor(() => expect(window.location.pathname).toBe('/train/projects/p3/launch'))
    const posted = fetchMock.mock.calls.filter(([, init]) => init?.method === 'POST')
    expect(posted.map(([input]) => String(input))).toEqual(['/api/train/problems/fresh/project'])
    expect(onProjectChange).not.toHaveBeenCalled()
  })

  /** 問題 fresh の進捗の応答を release まで待たせる fetch */
  function holdProgress() {
    const inner = stubProgress(LAUNCH)
    const state = { asked: false, release: () => {} }
    const held = new Promise<void>((resolve) => {
      state.release = resolve
    })
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input).startsWith('/api/train/progress?problem=fresh')) {
        state.asked = true
        await held
      }
      return inner(input, init)
    })
    return state
  }

  it('進捗の応答を待つ間に他の画面へ移ったら, 応答が届いても前の問題の行き先へ移らない', async () => {
    const progress = holdProgress()
    renderStage('/train', { project: 'fresh' })
    await waitFor(() => expect(progress.asked).toBe(true))
    fireEvent.click(screen.getAllByRole('link', { name: 'ジョブ' })[0]!)
    await waitFor(() => expect(window.location.pathname).toBe('/train/jobs'))
    progress.release()
    await new Promise((resolve) => setTimeout(resolve, 200))
    expect(window.location.pathname).toBe('/train/jobs')
  })

  it('進捗の応答を待つ間に ML-Studio が登録済みの問題を選び直したら, 前の問題の行き先へ移らない', async () => {
    const progress = holdProgress()
    const view = renderStage('/train', { project: 'fresh' })
    await waitFor(() => expect(progress.asked).toBe(true))
    view.rerender({ project: 'sales' })
    await waitFor(() => expect(window.location.pathname).toBe('/train/projects/p1'))
    progress.release()
    await new Promise((resolve) => setTimeout(resolve, 200))
    expect(window.location.pathname).toBe('/train/projects/p1')
  })

  it.each([
    { name: '次にすることに行き先が無い', next: { ...LAUNCH, path: null } },
    { name: '次にすることが無い', next: null },
    { name: '進捗を読めない', next: undefined },
  ])('登録した後に$nameときは, プロジェクトの画面へ移る', async ({ next }) => {
    stubProgress(next)
    renderStage('/train', { project: 'fresh' })
    await waitFor(() => expect(window.location.pathname).toBe('/train/projects/p3'))
  })

  it('単独 (ML-Studio の外) では進捗を読まず, 登録した後はプロジェクトの画面へ移る', async () => {
    const fetchMock = stubProgress(LAUNCH)
    renderStage('/train', { project: 'fresh', embedded: false })
    await waitFor(() => expect(window.location.pathname).toBe('/train/projects/p3'))
    expect(calledUrls(fetchMock).some((url) => url.includes('/progress?'))).toBe(false)
  })

  it('登録に失敗したら移らず, やり直して登録できたら次にすることの行き先へ移る', async () => {
    const inner = stubProgress(LAUNCH)
    let fail = true
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) =>
      fail && String(input) === '/api/train/problems/fresh/project' && init?.method === 'POST'
        ? Response.json({ detail: '登録できません' }, { status: 500 })
        : inner(input, init),
    )
    renderStage('/train', { project: 'fresh' })
    const card = await screen.findByRole('region', { name: '選んだ問題' })
    expect(await screen.findByText('登録できません')).toBeInTheDocument()
    expect(window.location.pathname).toBe('/train')
    fail = false
    fireEvent.click(within(card).getByRole('button', { name: '登録して開く' }))
    await waitFor(() => expect(window.location.pathname).toBe('/train/projects/p3/launch'))
  })

  it('開けない問題は理由を, 保存場所に無い識別子は無いことを出し, 一覧を絞らない', async () => {
    stubApi()
    const view = renderStage('/train', { project: 'draft' })
    expect(await screen.findByText('プロジェクトの記録がありません')).toBeInTheDocument()
    const main = screen.getByRole('main')
    expect(await within(main).findByRole('link', { name: 'churn' })).toBeInTheDocument()
    view.rerender({ project: 'missing' })
    expect(await screen.findByText('問題 missing が見つかりません')).toBeInTheDocument()
    expect(await within(main).findByRole('link', { name: 'churn' })).toBeInTheDocument()
  })

  it('書き出したプロジェクトを登録すると, その識別子を 1 度だけ ML-Studio に知らせる', async () => {
    stubApi()
    const { onProjectChange } = renderStage('/train', { project: 'draft' })
    fireEvent.click((await screen.findAllByRole('button', { name: 'プロジェクトを登録' }))[0]!)
    fireEvent.click(await screen.findByRole('button', { name: 'fresh を登録', hidden: true }))
    await waitFor(() => expect(onProjectChange).toHaveBeenCalledWith('fresh'))
    expect(onProjectChange).toHaveBeenCalledTimes(1)
  })

  it('ML-Studio と同じ問題のプロジェクトを登録したときは知らせない', async () => {
    stubApiWithoutAutoRegister()
    const { onProjectChange } = renderStage('/train', { project: 'fresh' })
    fireEvent.click((await screen.findAllByRole('button', { name: 'プロジェクトを登録' }))[0]!)
    fireEvent.click(await screen.findByRole('button', { name: 'fresh を登録', hidden: true }))
    await waitFor(() =>
      expect(screen.getByText(/を登録しました/, { selector: 'p' })).toBeInTheDocument(),
    )
    expect(onProjectChange).not.toHaveBeenCalled()
  })

  it('ML-Studio で選んだ問題も同じプロジェクトを記録していれば, ML-Studio の選びを移さない', async () => {
    stubApiWithoutAutoRegister()
    const { onProjectChange } = renderStage('/train', { project: 'older' })
    await screen.findByText('同じプロジェクトの古い課題')
    fireEvent.click((await screen.findAllByRole('button', { name: 'プロジェクトを登録' }))[0]!)
    fireEvent.click(await screen.findByRole('button', { name: 'fresh を登録', hidden: true }))
    await waitFor(() =>
      expect(screen.getByText(/を登録しました/, { selector: 'p' })).toBeInTheDocument(),
    )
    expect(onProjectChange).not.toHaveBeenCalled()
  })

  it('ML-Studio が選び直したらプロジェクトの画面に移し, 知らせた値が返ってきたときは移さない', async () => {
    stubApi()
    const view = renderStage('/train/jobs', { project: 'sales' })
    await screen.findByRole('heading', { name: 'ジョブ' })
    // 最初に受け取った値では移さない
    expect(window.location.pathname).toBe('/train/jobs')
    view.rerender({ project: 'draft' })
    await waitFor(() => expect(window.location.pathname).toBe('/train'))
    expect(await screen.findByText('書きかけの課題')).toBeInTheDocument()
  })

  it('名前の表を読み込む間に ML-Studio が選び直しても, 段階の最初の画面へ移す', async () => {
    const inner = stubApi()
    // /names は手で返すまで待たせる (読み込みの間に選び直すため)
    let release: () => void = () => {}
    const held = new Promise<void>((resolve) => {
      release = resolve
    })
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input) === '/api/train/names') await held
      return inner(input, init)
    })
    const view = renderStage('/train/jobs', { project: 'sales' })
    view.rerender({ project: 'draft' })
    await waitFor(() => expect(window.location.pathname).toBe('/train'))
    release()
    expect(await screen.findByText('書きかけの課題')).toBeInTheDocument()
    expect(window.location.pathname).toBe('/train')
  })
})

describe('部品の範囲の外のキー', () => {
  it('根の部品は範囲の目印を付ける', async () => {
    stubApi()
    renderStage('/train')
    await screen.findByRole('link', { name: 'sales' })
    expect(screen.getByRole('main').closest('[data-stage-root]')).not.toBeNull()
  })

  it('範囲の外 (ML-Studio の帯) で押した Esc では説明を閉じず, 中か body で押すと閉じる', () => {
    render(
      <>
        <header>
          <button type="button">ML-Studio の欄</button>
        </header>
        <div data-stage-root>
          <GuardBadge guard={{ state: 'dropped', dropped: ['a: acc (差 -0.1)'], unknown: [] }} />
        </div>
      </>,
    )
    const badge = screen.getByRole('button', { name: 'ガードレール指標: 低下' })
    fireEvent.click(badge)
    fireEvent.keyDown(screen.getByRole('button', { name: 'ML-Studio の欄' }), { key: 'Escape' })
    expect(badge).toHaveAttribute('aria-expanded', 'true')
    fireEvent.keyDown(document.body, { key: 'Escape' })
    expect(badge).toHaveAttribute('aria-expanded', 'false')
    fireEvent.click(badge)
    fireEvent.keyDown(badge, { key: 'Escape' })
    expect(badge).toHaveAttribute('aria-expanded', 'false')
  })
})

describe('外したときの下書き', () => {
  /** 学習の起動の画面を開き, config の中身を書き換える */
  async function editLaunch(props: Partial<StageAppProps> = {}, jobs?: () => Promise<Response>) {
    const fetchMock = stubApi('/api/train', jobs)
    const view = renderStage('/train/projects/p1/launch', props)
    const editor = await launchEditor()
    await waitFor(() => expect(editor).toHaveValue(CONFIG_TEXT))
    fireEvent.change(editor, { target: { value: 'trainer:\n  epochs: 9\n' } })
    // 起動の画面のフォーム (登録簿, config の解決) も apiBase の下に呼ぶ
    await waitFor(() => expect(calledUrls(fetchMock)).toContain('/api/train/registry'))
    expect(calledUrls(fetchMock).every((url) => url.startsWith('/api/train/'))).toBe(true)
    return view
  }

  /** 学習の起動の画面の下書き (無ければ undefined) */
  function launchDraft(): { value: { text: string } } | undefined {
    const drafts = JSON.parse(window.localStorage.getItem('ml-dashboard:drafts') ?? '{}') as Record<
      string,
      { value: { text: string } }
    >
    return drafts['launch:p1:']
  }

  it('書き換えてすぐ外すと待たずに下書きに書き, 次に開くと戻して捨てられる', async () => {
    const view = await editLaunch()
    // 待つ前は書いていない
    expect(launchDraft()).toBeUndefined()
    view.unmount()
    expect(launchDraft()?.value.text).toBe('trainer:\n  epochs: 9\n')

    renderStage('/train/projects/p1/launch')
    expect(await screen.findByText(/下書きから戻しました/)).toBeInTheDocument()
    const editor = await launchEditor()
    expect(editor).toHaveValue('trainer:\n  epochs: 9\n')
    fireEvent.click(screen.getByRole('button', { name: '下書きを捨てる' }))
    await waitFor(() => expect(editor).toHaveValue(CONFIG_TEXT))
    expect(launchDraft()).toBeUndefined()
  })

  it('消えた config を指す下書きは戻さず, 理由と捨てるボタンを出して捨てると消す', async () => {
    stubApi()
    const gone = { script: 'train.py', configPath: 'configs/experiment/gone.yaml', text: 'x: 1\n' }
    window.localStorage.setItem(
      'ml-dashboard:drafts',
      JSON.stringify({ 'launch:p1:': { value: gone, time: new Date().toISOString() } }),
    )
    renderStage('/train/projects/p1/launch')
    // 理由は場所と時刻を別の要素に分けて出すので, 通知の全体の文字で探す
    const notice = await screen.findByText(
      (_, element) =>
        element?.getAttribute('role') === 'status' &&
        /下書きの学習の設定 \(configs\/experiment\/gone\.yaml\) がありません/.test(
          element.textContent ?? '',
        ),
    )
    expect(notice).toBeInTheDocument()
    expect(screen.queryByText(/下書きから戻しました/)).not.toBeInTheDocument()
    // 画面はいつもの選び方で開き, 下書きの中身は戻さない
    const editor = await launchEditor()
    await waitFor(() => expect(editor).toHaveValue(CONFIG_TEXT))
    // 書き換えていないものとして黙って消さない
    await new Promise((resolve) => setTimeout(resolve, 1200))
    expect(launchDraft()?.value.text).toBe('x: 1\n')
    // 戻さない中身も読むだけの欄で見られる
    const kept = screen.getByRole('textbox', { name: '下書きの中身' })
    expect(kept).toHaveValue('x: 1\n')
    expect(kept).toHaveAttribute('readonly')
    fireEvent.click(screen.getByRole('button', { name: '下書きを捨てる' }))
    expect(launchDraft()).toBeUndefined()
    expect(notice).not.toBeInTheDocument()
  })

  it('消えた config を指す下書きは, 書き換えると新しい下書きに置き換わる', async () => {
    stubApi()
    const gone = { script: 'train.py', configPath: 'configs/experiment/gone.yaml', text: 'x: 1\n' }
    window.localStorage.setItem(
      'ml-dashboard:drafts',
      JSON.stringify({ 'launch:p1:': { value: gone, time: new Date().toISOString() } }),
    )
    renderStage('/train/projects/p1/launch')
    const editor = await launchEditor()
    await waitFor(() => expect(editor).toHaveValue(CONFIG_TEXT))
    expect(screen.getByRole('button', { name: '下書きを捨てる' })).toBeInTheDocument()
    fireEvent.change(editor, { target: { value: 'trainer:\n  epochs: 9\n' } })
    expect(screen.queryByRole('button', { name: '下書きを捨てる' })).not.toBeInTheDocument()
    await waitFor(() => expect(launchDraft()?.value.text).toBe('trainer:\n  epochs: 9\n'), {
      timeout: 3000,
    })
    // 元に戻すと, 戻さなかった下書きを書いた時刻のまま保存し直し, 通知も出し直す
    fireEvent.change(editor, { target: { value: CONFIG_TEXT } })
    expect(await screen.findByRole('button', { name: '下書きを捨てる' })).toBeInTheDocument()
    await waitFor(() => expect(launchDraft()?.value.text).toBe('x: 1\n'))
  })

  it('1 文字書き換えてすぐ戻しても, 戻さなかった下書きを消さない', async () => {
    stubApi()
    const gone = { script: 'train.py', configPath: 'configs/experiment/gone.yaml', text: 'x: 1\n' }
    window.localStorage.setItem(
      'ml-dashboard:drafts',
      JSON.stringify({ 'launch:p1:': { value: gone, time: '2026-01-02T03:04:05.000Z' } }),
    )
    const view = renderStage('/train/projects/p1/launch')
    const editor = await launchEditor()
    await waitFor(() => expect(editor).toHaveValue(CONFIG_TEXT))
    fireEvent.change(editor, { target: { value: `${CONFIG_TEXT}#` } })
    fireEvent.change(editor, { target: { value: CONFIG_TEXT } })
    view.unmount()
    const drafts = JSON.parse(window.localStorage.getItem('ml-dashboard:drafts') ?? '{}') as Record<
      string,
      { value: { text: string }; time: string }
    >
    expect(drafts['launch:p1:']).toEqual({ value: gone, time: '2026-01-02T03:04:05.000Z' })
  })

  it('実験の設定を読めないときは, 実験の中身を選んだ下書きを戻さず理由を出して残す', async () => {
    stubApi()
    const fromRun = { script: 'train.py', configPath: 'run:', text: 'y: 2\n' }
    window.localStorage.setItem(
      'ml-dashboard:drafts',
      JSON.stringify({ 'launch:p1:r1': { value: fromRun, time: new Date().toISOString() } }),
    )
    renderStage('/train/projects/p1/launch?run=r1')
    expect(
      await screen.findByText(/実験 r1 の設定を読めません。学習の設定を書き換えたか/),
    ).toBeInTheDocument()
    expect(screen.getByRole('textbox', { name: '下書きの中身' })).toHaveValue('y: 2\n')
    const drafts = () =>
      JSON.parse(window.localStorage.getItem('ml-dashboard:drafts') ?? '{}') as Record<
        string,
        unknown
      >
    await new Promise((resolve) => setTimeout(resolve, 1200))
    expect(drafts()['launch:p1:r1']).toBeDefined()
    fireEvent.click(screen.getByRole('button', { name: '下書きを捨てる' }))
    expect(drafts()['launch:p1:r1']).toBeUndefined()
  })

  it('ML-Studio が問題を替えたときも待たずに書く', async () => {
    const view = await editLaunch({ project: 'sales' })
    expect(launchDraft()).toBeUndefined()
    view.rerender({ project: 'fresh' })
    await waitFor(() => expect(launchDraft()?.value.text).toBe('trainer:\n  epochs: 9\n'))
  })

  it('書き換えを元に戻すと下書きを消す', async () => {
    await editLaunch()
    const editor = await launchEditor()
    await waitFor(() => expect(launchDraft()).toBeDefined(), { timeout: 3000 })
    fireEvent.change(editor, { target: { value: CONFIG_TEXT } })
    await waitFor(() => expect(launchDraft()).toBeUndefined())
  })

  it('起動を押した時点で下書きを除け, 応答の前に外されても書かない', async () => {
    const view = await editLaunch({}, () => new Promise<Response>(() => {}))
    await waitFor(() => expect(launchDraft()).toBeDefined(), { timeout: 3000 })
    const start = screen.getByRole('button', { name: '学習を開始' })
    await waitFor(() => expect(start).toBeEnabled())
    fireEvent.click(start)
    expect(launchDraft()).toBeUndefined()
    view.unmount()
    expect(launchDraft()).toBeUndefined()
  })

  it('起動を押してから画面が移るまで, ボタンを押せなくして「起動しています」を出す', async () => {
    await editLaunch({}, () => new Promise<Response>(() => {}))
    const start = screen.getByRole('button', { name: '学習を開始' })
    await waitFor(() => expect(start).toBeEnabled())
    fireEvent.click(start)
    const busy = await screen.findByRole('button', { name: '起動しています' })
    expect(busy).toBeDisabled()
    expect(screen.queryByRole('button', { name: '学習を開始' })).not.toBeInTheDocument()
  })

  it('起動できなかったら下書きを保存し直す', async () => {
    await editLaunch({}, async () => Response.json({ detail: '起動しません' }, { status: 400 }))
    const start = screen.getByRole('button', { name: '学習を開始' })
    await waitFor(() => expect(start).toBeEnabled())
    fireEvent.click(start)
    expect(await screen.findByText('起動しません')).toBeInTheDocument()
    expect(launchDraft()?.value.text).toBe('trainer:\n  epochs: 9\n')
    // 失敗した後は, 押し直せる状態に戻る
    expect(screen.getByRole('button', { name: '学習を開始' })).toBeEnabled()
  })
})

describe('学習を開始を押せない間の理由', () => {
  it('学習に使う環境を確認している間は, 押せない理由をボタンの下に出す', async () => {
    let answer: (() => void) | null = null
    const inner = stubApi()
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
      // 準備の確認 (サーバーが初めて ML-Found を読む間) を, 答えるまで待たせる
      if (String(input).startsWith('/api/train/projects/p1/readiness')) {
        await new Promise<void>((resolve) => (answer = resolve))
      }
      return inner(input, init)
    })
    renderStage('/train/projects/p1/launch')
    const start = await screen.findByRole('button', { name: '学習を開始' })
    expect(await screen.findByText(/^学習に使う環境を確認しています。/)).toBeInTheDocument()
    expect(start).toBeDisabled()
    expect(start).toHaveAccessibleDescription(/学習に使う環境を確認しています。/)
    await waitFor(() => expect(answer).not.toBeNull())
    act(() => answer!())
    await waitFor(() => expect(start).toBeEnabled())
    expect(screen.queryByText(/^学習に使う環境を確認しています。/)).not.toBeInTheDocument()
  })

  /** 学習のジョブの一覧の 1 件 (プロジェクトと状態だけを変える) */
  const jobOf = (projectId: string, status: string) => ({
    id: 'j1',
    project_id: projectId,
    project_name: 'sales',
    script: 'train.py',
    place: 'local',
    gpu: null,
    config: 'configs/experiment/train.yaml',
    created_at: '2026-12-16T16:33:00+09:00',
    status,
    state: status,
    return_code: status === 'running' ? null : 0,
    run_id: null,
    finished_at: status === 'running' ? null : '2026-12-16T16:40:00+09:00',
    stop_requested: false,
    force_count: 0,
    attached: status === 'running',
    run: null,
    progress: null,
    config_text: null,
  })

  it.each([
    ['別のプロジェクトの学習が動いている', 'p2', 'running'],
    ['同じプロジェクトの学習が終わった', 'p1', 'finished'],
  ])('%s ときは押せる', async (_label, projectId, status) => {
    const inner = stubApi()
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) =>
      String(input) === '/api/train/jobs'
        ? Response.json([jobOf(projectId, status)])
        : inner(input, init),
    )
    renderStage('/train/projects/p1/launch')
    const start = await screen.findByRole('button', { name: '学習を開始' })
    await waitFor(() => expect(start).toBeEnabled())
    expect(screen.queryByText(/^学習が動いています。/)).not.toBeInTheDocument()
  })

  it.each([
    ['別のプロジェクトの学習が動いている', 'p2', 'running', true],
    ['別のプロジェクトの学習が終わった', 'p2', 'finished', false],
    ['同じプロジェクトの学習が動いている', 'p1', 'running', false],
  ])('%s ときに, GPU とメモリを取り合う注意を出すか', async (_label, projectId, status, shown) => {
    const inner = stubApi()
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) =>
      String(input) === '/api/train/jobs'
        ? Response.json([jobOf(projectId, status)])
        : inner(input, init),
    )
    renderStage('/train/projects/p1/launch')
    const start = await screen.findByRole('button', { name: '学習を開始' })
    // ジョブの一覧を読み終えるまで待つ (同じプロジェクトでは開始を止める文が出る)
    if (projectId === 'p1') {
      expect(await screen.findByText(/^学習が動いています。/)).toBeInTheDocument()
    } else {
      await waitFor(() => expect(start).toBeEnabled())
    }
    const notice = /^ほかのプロジェクトの学習が動いています \(1 本\)。/
    if (shown) {
      expect(await screen.findByText(notice)).toBeInTheDocument()
      expect(start).toHaveAccessibleDescription(/GPU とメモリを取り合うので/)
    } else {
      expect(screen.queryByText(notice)).not.toBeInTheDocument()
    }
  })

  it('同じプロジェクトの学習が動いている間は押せず, その理由を出す', async () => {
    const inner = stubApi()
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) =>
      String(input) === '/api/train/jobs'
        ? Response.json([
            {
              id: 'j1',
              project_id: 'p1',
              project_name: 'sales',
              script: 'train.py',
              place: 'local',
              gpu: null,
              config: 'configs/experiment/train.yaml',
              created_at: '2026-12-16T16:33:00+09:00',
              status: 'running',
              state: 'running',
              return_code: null,
              run_id: null,
              finished_at: null,
              stop_requested: false,
              force_count: 0,
              attached: true,
              run: null,
              progress: null,
              config_text: null,
            },
          ])
        : inner(input, init),
    )
    renderStage('/train/projects/p1/launch')
    expect(await screen.findByText(/^学習が動いています。/)).toBeInTheDocument()
    const start = screen.getByRole('button', { name: '学習を開始' })
    expect(start).toBeDisabled()
    expect(start).toHaveAccessibleDescription(/終わるまで次の学習は始められません。/)
  })
})

describe('学習を開始の前に環境を作る', () => {
  /** .venv が無い準備の結果 (ready は作った後に真) */
  const readinessOf = (ready: boolean) => ({
    dataset: { key: 'data.dataset', value: null, path: null, exists: false },
    model_spec: null,
    model_placeholder: false,
    dataset_unused: false,
    python: '/usr/bin/python3',
    target_python: '/work/sales/.venv/bin/python',
    managed: true,
    environment_exists: ready,
    ml_found: ready ? true : null,
    requires: [],
    missing: [],
    old_versions: {},
    manual: [],
    unknown: [],
    outdated: [],
    installer: 'uv',
    commands: ready ? [] : [['uv', 'venv', '.venv']],
    switch_python: !ready,
    prepares: !ready,
    ready,
    job: null,
  })

  /**
   * 環境のジョブを `outcome` で終える API. 成功するとサーバーが預かった学習を起動したものとし
   * (起動した ID は j1), 呼んだ順を `calls` に, 預けた中身を `bodies` に残す. `last` は
   * 最初に読んだときの最後の環境のジョブ (画面を離れて戻った場合)
   */
  function stubEnvironment(
    outcome: () => 'succeeded' | 'failed',
    last: Record<string, unknown> | null = null,
  ) {
    const calls: string[] = []
    const bodies: Record<string, unknown>[] = []
    let made = false
    let polls = 0
    const inner = stubApi('/api/train', async () => {
      calls.push('launch')
      return Response.json({ id: 'j9', project_id: 'p1', status: 'running', run_id: null })
    })
    const job = (status: string) =>
      Response.json({
        project_id: 'p1',
        status,
        started_at: '2026-12-01T10:00:00',
        return_code: status === 'failed' ? 1 : status === 'succeeded' ? 0 : null,
        commands: [['uv', 'venv', '.venv']],
        output: status === 'failed' ? 'error: 取得できません' : '',
        then_kind: 'job',
        then_id: status === 'succeeded' ? 'j1' : null,
        then_error: null,
      })
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      if (url.startsWith('/api/train/projects/p1/readiness'))
        return Response.json(readinessOf(made))
      if (url === '/api/train/projects/p1/environment') {
        if (init?.method === 'POST') {
          calls.push('environment')
          bodies.push(JSON.parse(String(init.body)) as Record<string, unknown>)
          polls = 0
          return job('running')
        }
        if (polls === 0 && calls.includes('environment')) {
          polls += 1
          const result = outcome()
          if (result === 'succeeded') made = true
          return job(result)
        }
        return Response.json(last)
      }
      return inner(input, init)
    })
    return { calls, bodies }
  }

  it('環境が無ければ作ってから学習を始める (押すのは「学習を開始」の 1 回)', async () => {
    const { calls, bodies } = stubEnvironment(() => 'succeeded')
    renderStage('/train/projects/p1/launch')
    expect(
      await screen.findByText(/「学習を開始」を押すと、\s*環境を作ってから/),
    ).toBeInTheDocument()
    const start = screen.getByRole('button', { name: '学習を開始' })
    await waitFor(() => expect(start).toBeEnabled())
    fireEvent.click(start)
    await waitFor(() => expect(window.location.pathname).toBe('/train/jobs/j1'), {
      timeout: 5000,
    })
    // 学習はサーバーが環境のジョブの後に起動する (画面を離れても始まるように中身を預ける)
    expect(calls).toEqual(['environment'])
    expect(bodies[0]).toMatchObject({
      commands: [['uv', 'venv', '.venv']],
      then_job: { script: 'train.py' },
    })
  })

  it('環境を作れなければ理由と出力を出して始めず, もう一度押すとやり直す', async () => {
    let first = true
    const { calls } = stubEnvironment(() => {
      const result = first ? 'failed' : 'succeeded'
      first = false
      return result
    })
    renderStage('/train/projects/p1/launch')
    const start = await screen.findByRole('button', { name: '学習を開始' })
    await waitFor(() => expect(start).toBeEnabled())
    fireEvent.click(start)
    expect(
      await screen.findByText(
        '環境を作れませんでした。下の出力で原因を確認してください。',
        undefined,
        {
          timeout: 5000,
        },
      ),
    ).toBeInTheDocument()
    expect(screen.getByRole('log', { name: '環境のジョブの出力' })).toHaveTextContent(
      '取得できません',
    )
    expect(calls).toEqual(['environment'])
    await waitFor(() => expect(start).toBeEnabled())
    fireEvent.click(start)
    await waitFor(() => expect(window.location.pathname).toBe('/train/jobs/j1'), {
      timeout: 5000,
    })
    expect(calls).toEqual(['environment', 'environment'])
  })

  it('画面を離れている間に学習を始められなかったら, 戻ったときに理由を出す', async () => {
    stubEnvironment(() => 'succeeded', {
      project_id: 'p1',
      status: 'succeeded',
      started_at: '2026-12-01T09:00:00',
      return_code: 0,
      commands: [['uv', 'venv', '.venv']],
      output: '',
      then_kind: 'job',
      then_id: null,
      then_error: 'config にエラーがあります: trainer.epochs',
    })
    renderStage('/train/projects/p1/launch')
    expect(
      await screen.findByText(
        '環境はできましたが、学習を始められませんでした: config にエラーがあります: trainer.epochs',
      ),
    ).toBeInTheDocument()
  })

  it('画面を離れる前に始めた環境のジョブは, 終わると学習を始めることを出す', async () => {
    stubEnvironment(() => 'succeeded', {
      project_id: 'p1',
      status: 'running',
      started_at: '2026-12-01T09:00:00',
      return_code: null,
      commands: [['uv', 'venv', '.venv']],
      output: '',
      then_kind: 'job',
      then_id: null,
      then_error: null,
    })
    renderStage('/train/projects/p1/launch')
    expect(await screen.findByText(/終わると学習を始めます/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: '学習を開始' })).toBeDisabled()
  })
})

describe('モデルの定義の形がデータセットと合わない', () => {
  const FINDINGS = [
    '入力 x の形をデータセットの形 [バッチ, 6] にしてください (今は [8, 16])。',
    '出力 logits の最後の次元の大きさを クラスの数 2 にしてください (今は 3)。',
  ]

  /** 環境はそろい, 定義の形だけが合わない準備の結果を返す API */
  function stubShape(
    shape: { checked: boolean; findings: string[]; note: string | null } = {
      checked: true,
      findings: FINDINGS,
      note: null,
    },
  ) {
    const inner = stubApi()
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      if (url.startsWith('/api/train/projects/p1/readiness'))
        return Response.json({
          dataset: { key: 'data.dataset', value: 'd', path: '/work/sales/d', exists: true },
          model_spec: {
            key: 'model.spec',
            value: 'models/model.yaml',
            path: '/work/sales/models/model.yaml',
            exists: true,
          },
          model_placeholder: false,
          dataset_unused: false,
          model_shape: shape,
          python: '/work/sales/.venv/bin/python',
          target_python: '/work/sales/.venv/bin/python',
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
          job: null,
        })
      if (url === '/api/train/projects/p1/environment') return Response.json(null)
      return inner(input, init)
    })
  }

  it('起動の画面: 学習を開始の上に直す所を出し, 押すとモデルの作成・選定の段階へ', async () => {
    stubShape()
    const onStageChange = vi.fn()
    renderStage('/train/projects/p1/launch', { project: 'sales', onStageChange })
    const notice = await screen.findByRole('region', {
      name: 'モデルの定義の形がデータセットと合いません',
    })
    // 開始のボタンの説明に, 失敗することをつなぐ
    expect(screen.getByRole('button', { name: '学習を開始' })).toHaveAccessibleDescription(
      /モデルの定義の形がデータセットと合いません このまま学習を始めると失敗します/,
    )
    for (const finding of FINDINGS) expect(within(notice).getByText(finding)).toBeVisible()
    expect(within(notice).getByText('このまま学習を始めると失敗します。')).toBeVisible()
    // ML-Studio の下では, 段階の名前だけで次の一手を出す
    expect(
      within(notice).getByText(/^モデルの作成・選定の段階で「入力と出力を作る」を押し/),
    ).toBeVisible()
    fireEvent.click(
      await within(notice).findByRole('button', { name: 'モデルの作成・選定の段階へ' }),
    )
    expect(onStageChange).toHaveBeenCalledExactlyOnceWith('model')
  })

  it('起動の画面: config が別の定義を使うときは出さない', async () => {
    stubShape()
    renderStage('/train/projects/p1/launch', { project: 'sales', onStageChange: vi.fn() })
    const editor = await launchEditor()
    await screen.findByRole('region', { name: 'モデルの定義の形がデータセットと合いません' })
    fireEvent.change(editor, { target: { value: 'model:\n  spec: models/other.yaml\n' } })
    await waitFor(() =>
      expect(
        screen.queryByRole('region', { name: 'モデルの定義の形がデータセットと合いません' }),
      ).toBeNull(),
    )
  })

  it('学習の準備のカード: モデルの定義を不足とし, 直す所と段階へのボタンを出す', async () => {
    stubShape()
    const onStageChange = vi.fn()
    renderStage('/train/projects/p1', { project: 'sales', onStageChange })
    const list = await screen.findByRole('list', { name: 'モデルの定義の直す所' })
    for (const finding of FINDINGS) expect(within(list).getByText(finding)).toBeVisible()
    const items = screen.getByRole('list', { name: '学習の準備の項目' })
    expect(within(items).getByText(/形がデータセットと合いません/)).toBeVisible()
    expect(within(items).getByText('不足', { exact: true })).toBeVisible()
    expect(screen.queryByText('学習を始める準備ができています。')).toBeNull()
    fireEvent.click(
      await within(items).findByRole('button', { name: 'モデルの作成・選定の段階へ' }),
    )
    expect(onStageChange).toHaveBeenCalledExactlyOnceWith('model')
  })

  it('学習の準備のカード: 単独 (onStageChange なし) では直す所だけを出し, ボタンは出さない', async () => {
    stubShape()
    renderStage('/train/projects/p1', { project: 'sales' })
    await screen.findByRole('list', { name: 'モデルの定義の直す所' })
    expect(screen.queryByRole('button', { name: 'モデルの作成・選定の段階へ' })).toBeNull()
  })

  it('学習の準備のカード: 確認していない理由を小さく出し, そろっているとする', async () => {
    stubShape({ checked: false, findings: [], note: '形は確認していません (ML-EDA が無い)。' })
    renderStage('/train/projects/p1', { project: 'sales', onStageChange: vi.fn() })
    expect(await screen.findByText('形は確認していません (ML-EDA が無い)。')).toBeVisible()
    expect(screen.queryByRole('list', { name: 'モデルの定義の直す所' })).toBeNull()
    expect(screen.queryByRole('button', { name: 'モデルの作成・選定の段階へ' })).toBeNull()
  })
})

describe('進みが変わったときの onProgressChange', () => {
  it('学習を起動できたら 1 度呼び, 起動できなかったら呼ばない', async () => {
    const onProgressChange = vi.fn()
    let accept = false
    stubApi('/api/train', async () =>
      accept
        ? Response.json({ id: 'j1', project_id: 'p1', status: 'running', run_id: null })
        : Response.json({ detail: '起動しません' }, { status: 400 }),
    )
    renderStage('/train/projects/p1/launch', { onProgressChange })
    const editor = await launchEditor()
    await waitFor(() => expect(editor).toHaveValue(CONFIG_TEXT))
    const start = screen.getByRole('button', { name: '学習を開始' })
    await waitFor(() => expect(start).toBeEnabled())
    fireEvent.click(start)
    expect(await screen.findByText('起動しません')).toBeInTheDocument()
    expect(onProgressChange).not.toHaveBeenCalled()
    accept = true
    fireEvent.click(start)
    await waitFor(() => expect(onProgressChange).toHaveBeenCalledTimes(1))
  })

  it('自動の登録に失敗したら理由と「登録して開く」を出し, やり直して登録できたら呼ぶ', async () => {
    const onProgressChange = vi.fn()
    const inner = stubApi()
    let fail = true
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) =>
      fail && String(input) === '/api/train/problems/fresh/project' && init?.method === 'POST'
        ? Response.json({ detail: '登録できません' }, { status: 500 })
        : inner(input, init),
    )
    renderStage('/train', { project: 'fresh', onProgressChange })
    // ML-Studio の E2E テストと同じく, 欄を区域の名前で, 場所を「記録したプロジェクト」の名前で選ぶ
    const card = await screen.findByRole('region', { name: '選んだ問題' })
    expect(await screen.findByText('登録できません')).toBeInTheDocument()
    expect(within(card).getByRole('group', { name: '記録したプロジェクト' })).toHaveTextContent(
      /^記録したプロジェクト: \/work\/fresh$/,
    )
    expect(onProgressChange).not.toHaveBeenCalled()
    fail = false
    fireEvent.click(within(card).getByRole('button', { name: '登録して開く' }))
    await waitFor(() => expect(window.location.pathname).toBe('/train/projects/p3'))
    expect(onProgressChange).toHaveBeenCalledTimes(1)
  })

  it('登録のダイアログの 2 つの呼び出し (記録したプロジェクトと探した場所) でそれぞれ 1 度だけ呼ぶ', async () => {
    const onProgressChange = vi.fn()
    const inner = stubApi()
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) =>
      String(input) === '/api/train/projects/scan'
        ? Response.json([{ path: '/work/found', name: 'found', registered: false }])
        : inner(input, init),
    )
    renderStage('/train', { onProgressChange })
    fireEvent.click((await screen.findAllByRole('button', { name: 'プロジェクトを登録' }))[0]!)
    // 記録したプロジェクトから
    fireEvent.click(await screen.findByRole('button', { name: 'fresh を登録', hidden: true }))
    await waitFor(() => expect(onProgressChange).toHaveBeenCalledTimes(1))
    // 探した場所から
    fireEvent.change(screen.getByRole('textbox', { name: '探すフォルダのパス', hidden: true }), {
      target: { value: '/work' },
    })
    fireEvent.click(screen.getByRole('button', { name: '探す', hidden: true }))
    fireEvent.click(await screen.findByRole('button', { name: '1 件を登録', hidden: true }))
    await waitFor(() => expect(onProgressChange).toHaveBeenCalledTimes(2))
  })

  it('実行中だったジョブが終わったと知った時点で 1 度だけ呼ぶ', async () => {
    const onProgressChange = vi.fn()
    const inner = stubApi()
    let status = 'running'
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) =>
      String(input) === '/api/train/jobs'
        ? Response.json([{ id: 'j1', project_id: 'p1', status, run_id: null }])
        : inner(input, init),
    )
    renderStage('/train', { onProgressChange })
    await screen.findByRole('button', { name: /実行中/ })
    // 起動の直後や読み込みでは呼ばない
    expect(onProgressChange).not.toHaveBeenCalled()
    status = 'finished'
    await waitFor(() => expect(onProgressChange).toHaveBeenCalledTimes(1), { timeout: 5000 })
    await new Promise((resolve) => setTimeout(resolve, 2000))
    expect(onProgressChange).toHaveBeenCalledTimes(1)
  }, 15_000)
})

describe('ML-Studio の選びに合わせた移動', () => {
  it('履歴を増やさず置き換える', async () => {
    stubApi()
    const view = renderStage('/train/jobs', { project: 'sales' })
    await screen.findByRole('heading', { name: 'ジョブ' })
    const length = window.history.length
    view.rerender({ project: 'fresh' })
    await waitFor(() => expect(window.location.pathname).toBe('/train'))
    expect(window.history.length).toBe(length)
  })
})

describe('狭い画面の移動のメニュー', () => {
  // jsdom は CSS の幅の切り替え (md:hidden) を当てないので, メニューのボタンで選ぶ
  const openButton = () => screen.getByRole('button', { name: /移動のメニューを開く/ })

  it.each([
    {
      label: 'ML-Studio の下',
      path: '/train',
      base: '/train',
      apiBase: '/api/train',
      embedded: true,
    },
    { label: '単独', path: '/', base: '', apiBase: '/api', embedded: false },
  ])(
    '$label でもメニューを開いて、ジョブの一覧とプロジェクトへ移れる',
    async ({ path, base, apiBase, embedded }) => {
      stubApi(apiBase)
      renderStage(path, { basename: base, apiBase, embedded })
      await screen.findAllByRole('link', { name: /sales/ })
      const button = openButton()
      expect(button).toHaveAttribute('aria-expanded', 'false')
      fireEvent.click(button)
      expect(button).toHaveAttribute('aria-expanded', 'true')
      expect(button).toHaveAccessibleName('移動のメニューを閉じる')
      expect(button).not.toHaveAttribute('title')

      // 開いたメニューは名前付きの navigation で, 今の画面に aria-current を付ける
      const menu = document.getElementById(button.getAttribute('aria-controls')!)!
      expect(menu).toHaveAttribute('aria-label', '移動')
      expect(within(menu).getByRole('link', { name: 'プロジェクト' })).toHaveAttribute(
        'aria-current',
        'page',
      )
      // 開くと最初の項目へフォーカスが移る
      expect(within(menu).getByRole('link', { name: 'プロジェクト' })).toHaveFocus()
      const jobs = within(menu).getByRole('link', { name: 'ジョブ' })
      jobs.focus()
      fireEvent.click(jobs)
      await waitFor(() => expect(window.location.pathname).toBe(`${base}/jobs`))
      // 項目を選ぶと閉じて, フォーカスは本文へ移る (body に落とさない)
      expect(openButton()).toHaveAttribute('aria-expanded', 'false')
      expect(document.getElementById(menu.id)).toBeNull()
      await waitFor(() => expect(screen.getByRole('main')).toHaveFocus())

      fireEvent.click(openButton())
      const again = document.getElementById(button.getAttribute('aria-controls')!)!
      expect(within(again).getByRole('link', { name: 'ジョブ' })).toHaveAttribute(
        'aria-current',
        'page',
      )
      fireEvent.click(within(again).getByRole('link', { name: /sales/ }))
      await waitFor(() => expect(window.location.pathname).toBe(`${base}/projects/p1`))
    },
  )

  it('今の画面の項目を選んでも閉じて, 本文へフォーカスを移す', async () => {
    stubApi()
    renderStage('/train')
    await screen.findAllByRole('link', { name: /sales/ })
    fireEvent.click(openButton())
    const button = screen.getByRole('button', { name: '移動のメニューを閉じる' })
    const menu = document.getElementById(button.getAttribute('aria-controls')!)!
    const current = within(menu).getByRole('link', { name: 'プロジェクト' })
    expect(current).toHaveFocus()
    fireEvent.click(current)
    expect(button).toHaveAttribute('aria-expanded', 'false')
    await waitFor(() => expect(screen.getByRole('main')).toHaveFocus())
  })

  it('パスが替わったら閉じる (サイドバーでの移動, 戻る)', async () => {
    stubApi()
    renderStage('/train')
    await screen.findAllByRole('link', { name: /sales/ })
    fireEvent.click(openButton())
    const button = screen.getByRole('button', { name: '移動のメニューを閉じる' })
    // 幅が md をまたいだ後のサイドバーでの移動
    const aside = screen.getAllByRole('navigation', { name: '移動' })[0]!
    fireEvent.click(within(aside).getByRole('link', { name: 'ジョブ' }))
    await waitFor(() => expect(window.location.pathname).toBe('/train/jobs'))
    expect(button).toHaveAttribute('aria-expanded', 'false')

    // 戻る
    fireEvent.click(button)
    expect(button).toHaveAttribute('aria-expanded', 'true')
    act(() => window.history.back())
    await waitFor(() => expect(window.location.pathname).toBe('/train'))
    await waitFor(() => expect(button).toHaveAttribute('aria-expanded', 'false'))
  })

  it('ボタンを押してもフォーカスを動かさず, 項目にフォーカスがあるまま押すと閉じる', async () => {
    stubApi()
    renderStage('/train')
    await screen.findAllByRole('link', { name: /sales/ })
    const button = openButton()
    // pointerdown の既定の動き (フォーカスの移動) を止める
    expect(fireEvent.pointerDown(button)).toBe(false)
    fireEvent.click(button)
    expect(button).toHaveAttribute('aria-expanded', 'true')
    const menu = document.getElementById(button.getAttribute('aria-controls')!)!
    within(menu).getByRole('link', { name: 'ジョブ' }).focus()
    // 押してもフォーカスが移らないので, blur で閉じて click でまた開くことはない
    fireEvent.pointerDown(button)
    fireEvent.click(button)
    expect(button).toHaveAttribute('aria-expanded', 'false')
    await waitFor(() => expect(button).toHaveFocus())
  })

  it('Esc で閉じてボタンに戻り, 外を押しても閉じる', async () => {
    stubApi()
    renderStage('/train')
    await screen.findAllByRole('link', { name: /sales/ })
    fireEvent.click(openButton())
    const button = screen.getByRole('button', { name: '移動のメニューを閉じる' })
    const menu = document.getElementById(button.getAttribute('aria-controls')!)!
    const link = within(menu).getByRole('link', { name: 'ジョブ' })
    link.focus()
    fireEvent.keyDown(link, { key: 'Escape' })
    expect(button).toHaveAttribute('aria-expanded', 'false')
    expect(button).toHaveFocus()

    fireEvent.click(button)
    expect(button).toHaveAttribute('aria-expanded', 'true')
    fireEvent.pointerDown(screen.getByRole('main'))
    expect(button).toHaveAttribute('aria-expanded', 'false')
  })

  it('実行中のジョブの数を閉じたメニューのボタンにも出す', async () => {
    const inner = stubApi()
    const running = [{ id: 'j1', project_id: 'p1', status: 'running', run_id: null }]
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) =>
      String(input).startsWith('/api/train/jobs') ? Response.json(running) : inner(input, init),
    )
    renderStage('/train')
    const button = await screen.findByRole('button', { name: /実行中/ })
    expect(button).toHaveAccessibleName('移動のメニューを開く (1 件のジョブが実行中)')
    expect(button).toHaveAttribute('aria-expanded', 'false')
  })
})

describe('学習の起動の画面の調整する欄', () => {
  it('学習するものの要約と「学習を開始」を出し, 欄はたたんだ「調整する」に入れる', async () => {
    stubApi()
    renderStage('/train/projects/p1/launch')
    const summary = await screen.findByRole('region', { name: '学習するもの' })
    await waitFor(() =>
      expect(summary).toHaveTextContent('train.py を train.yaml の設定で学習します'),
    )
    expect(screen.getByRole('button', { name: '学習を開始' })).toBeInTheDocument()
    const toggle = await adjustToggle()
    expect(toggle).toHaveAccessibleName('調整する、既定のまま')
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    // たたんだ中身は開くまで描かない
    expect(screen.queryByLabelText('学習のスクリプト')).not.toBeInTheDocument()
    // 起動の前の確認は ① に置く
    expect(screen.getByRole('button', { name: '学習の設定を確認する' })).toBeVisible()
    fireEvent.click(toggle)
    expect(toggle).toHaveAttribute('aria-expanded', 'true')
    expect(screen.getByLabelText('学習のスクリプト')).toBeInTheDocument()
  })

  it('たたんだままでも, 問題の設定の監視する指標を入れて要約に出し, 変えた項目に数えない', async () => {
    const inner = stubApi()
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      if (url.startsWith('/api/train/projects/p1/validate'))
        return Response.json({
          ok: true,
          error: null,
          diff: {},
          monitor_in_default: false,
          mode_in_default: false,
          config: { trainer: { epochs: 3 } },
        })
      if (url.startsWith('/api/train/problems/training'))
        return Response.json({
          problems: [
            {
              problem: '総菜を作る量',
              problem_path: '/home/problems/sales/problem.yaml',
              project_path: '/work/sales',
              monitor: 'valid/mae',
              mode: 'min',
              reason: null,
              updated_at: null,
            },
          ],
        })
      return inner(input, init)
    })
    renderStage('/train/projects/p1/launch')
    const summary = await screen.findByRole('region', { name: '学習するもの' })
    await waitFor(
      () =>
        expect(summary).toHaveTextContent(
          '監視する指標は問題「総菜を作る量」の設定から valid/mae を入れました。',
        ),
      { timeout: 3000 },
    )
    const toggle = await adjustToggle()
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    expect(toggle).toHaveAccessibleName('調整する、既定のまま')
    // 開くと, フォームの欄にも入れた値と出どころが出る
    fireEvent.click(toggle)
    expect(await launchEditor()).toHaveValue(
      'trainer:\n  epochs: 3\n  monitor: valid/mae\n  mode: min\n',
    )
  })

  it('実験から開いたときもたたんで始める', async () => {
    stubApi()
    renderStage('/train/projects/p1/launch?run=r1')
    await screen.findByRole('region', { name: '学習するもの' })
    expect(await adjustToggle()).toHaveAttribute('aria-expanded', 'false')
  })

  it('下書きを戻したときはたたんだまま, たたんだ行に変えた項目の数を出す', async () => {
    stubApi()
    const saved = {
      script: 'train.py',
      configPath: 'configs/experiment/train.yaml',
      text: 'trainer:\n  epochs: 9\n  precision: bf16\n',
    }
    window.localStorage.setItem(
      'ml-dashboard:drafts',
      JSON.stringify({ 'launch:p1:': { value: saved, time: new Date().toISOString() } }),
    )
    renderStage('/train/projects/p1/launch')
    expect(await screen.findByText(/下書きから戻しました/)).toBeInTheDocument()
    const toggle = await adjustToggle()
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    await waitFor(() => expect(toggle).toHaveAccessibleName('調整する、2 項目を変えた'))
  })

  it('フォームにエラーのある欄があるまま, たたんで開始を押すと, 「調整する」を開いてその欄に移る', async () => {
    const inner = stubApi()
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) =>
      String(input).startsWith('/api/train/projects/p1/validate')
        ? Response.json({
            ok: true,
            error: null,
            diff: {},
            monitor_in_default: true,
            config: { trainer: { epochs: 3 } },
          })
        : inner(input, init),
    )
    renderStage('/train/projects/p1/launch')
    const toggle = await adjustToggle()
    fireEvent.click(toggle)
    const epochs = await screen.findByLabelText('エポック数')
    fireEvent.change(epochs, { target: { value: '0' } })
    fireEvent.blur(epochs)
    await waitFor(() => expect(epochs).toHaveAttribute('aria-invalid', 'true'))
    fireEvent.click(toggle)
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    const start = screen.getByRole('button', { name: '学習を開始' })
    await waitFor(() => expect(start).toBeEnabled())
    fireEvent.click(start)
    expect(
      await screen.findByText('フォームにエラーのある欄があります。直してから開始してください。'),
    ).toBeInTheDocument()
    expect(toggle).toHaveAttribute('aria-expanded', 'true')
    await waitFor(() => expect(epochs).toHaveFocus())
  })

  it('スクリプトが無いときは, 要約にも理由を出す', async () => {
    const inner = stubApi()
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) =>
      String(input).split('?')[0] === '/api/train/projects/p1'
        ? Response.json({ ...DETAIL, scripts: [] })
        : inner(input, init),
    )
    renderStage('/train/projects/p1/launch')
    const summary = await screen.findByRole('region', { name: '学習するもの' })
    expect(summary).toHaveTextContent('学習のスクリプトがありません')
  })

  it('失敗したジョブは「失敗の理由」に原因が分からないことと標準出力の最後の行を出し, やり直すボタンを置く', async () => {
    const inner = stubApi()
    const failed = {
      id: 'j1',
      project_id: 'p1',
      project_name: 'sales',
      script: 'train.py',
      place: 'local',
      gpu: null,
      config: 'configs/experiment/train.yaml',
      created_at: '2026-11-28T10:00:00+09:00',
      pid: 1,
      status: 'finished',
      state: 'failed',
      return_code: 1,
      run_id: null,
      run: null,
      finished_at: '2026-11-28T10:01:00+09:00',
      stop_requested: false,
      force_count: 0,
      attached: false,
      hostname: 'host',
      default_config: null,
      remaining_sec: null,
      problem_id: null,
      progress: null,
      config_text: null,
    }
    const output = [
      ...Array.from({ length: 12 }, (_, i) => `line ${i}`),
      'ValueError: 壊れた値',
    ].join('\n')
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input).split('?')[0]
      if (url === '/api/train/jobs/j1') return Response.json(failed)
      if (url === '/api/train/jobs/j1/output') return Response.json({ text: output })
      return inner(input, init)
    })
    renderStage('/train/jobs/j1')
    const reason = await screen.findByRole('region', { name: '失敗の理由' })
    await waitFor(() =>
      expect(within(reason).getByLabelText('標準出力の最後の行')).toHaveTextContent(
        'ValueError: 壊れた値',
      ),
    )
    expect(within(reason).getByLabelText('標準出力の最後の行')).not.toHaveTextContent('line 2')
    expect(within(reason).getByText('原因が分かりませんでした。')).toBeInTheDocument()
    // 原因が分からないときは末尾を開いて見せる
    expect(
      within(reason)
        .getByText(/^エラーの文/)
        .closest('details')!.open,
    ).toBe(true)
    // やり直すボタンは「失敗の理由」の中だけに置く
    expect(screen.getAllByRole('button', { name: '同じ設定でやり直す' })).toHaveLength(1)
    expect(within(reason).getByRole('button', { name: '同じ設定でやり直す' })).toBeInTheDocument()
    // 標準出力の全体はたたんだ「詳しく見る」に置き, 開くまで描かない
    const toggle = screen.getByRole('button', { name: /^詳しく見る/ })
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    expect(screen.queryByLabelText('学習の標準出力')).toBeNull()
    fireEvent.click(toggle)
    expect(screen.getByLabelText('学習の標準出力')).toHaveTextContent('line 2')
    // 「詳しく見る」の中に緑のボタンを置かない
    const panel = document.getElementById(toggle.getAttribute('aria-controls')!)!
    expect(panel.querySelectorAll('.bg-primary-bg')).toHaveLength(0)
  })

  it('列の無いデータで失敗したジョブは, 無い列と直す場所を出し, エラーの文を畳む', async () => {
    const inner = stubApi()
    const failed = {
      id: 'j1',
      project_id: 'p1',
      project_name: 'sales',
      script: 'train.py',
      place: 'local',
      gpu: null,
      config: 'configs/experiment/train.yaml',
      created_at: '2026-11-28T10:00:00+09:00',
      pid: 1,
      status: 'finished',
      state: 'failed',
      return_code: 1,
      run_id: null,
      run: null,
      finished_at: '2026-11-28T10:01:00+09:00',
      stop_requested: false,
      force_count: 0,
      attached: false,
      hostname: 'host',
      default_config: null,
      remaining_sec: null,
      problem_id: null,
      progress: null,
      config_text: null,
    }
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input).split('?')[0]
      if (url === '/api/train/jobs/j1') return Response.json(failed)
      if (url === '/api/train/jobs/j1/output')
        return Response.json({ text: `KeyError: "['rain'] not in index"` })
      return inner(input, init)
    })
    renderStage('/train/jobs/j1')
    const reason = await screen.findByRole('region', { name: '失敗の理由' })
    expect(
      await within(reason).findByText('データに「rain」の列がありません。'),
    ).toBeInTheDocument()
    expect(within(reason).getByText(/データの分析の段階で/)).toBeInTheDocument()
    expect(
      within(reason)
        .getByText(/^エラーの文/)
        .closest('details')!.open,
    ).toBe(false)
  })
})

/** ジョブの一覧と要件の画面のための, ジョブの記録 */
function jobOf(id: string, status: 'running' | 'finished', state: string) {
  return {
    id,
    project_id: 'p1',
    project_name: 'sales',
    script: 'train.py',
    place: 'local',
    gpu: null,
    config: 'configs/experiment/train.yaml',
    created_at: '2026-11-28T10:00:00+09:00',
    pid: 1,
    status,
    state,
    return_code: status === 'running' ? null : 0,
    run_id: null,
    run: null,
    finished_at: status === 'running' ? null : '2026-11-28T10:01:00+09:00',
    stop_requested: false,
    force_count: 0,
    attached: false,
    hostname: 'host',
    default_config: null,
    remaining_sec: null,
    problem_id: null,
    progress: null,
    config_text: null,
  }
}

describe('ジョブと追加の依存の画面の 3 つの欄', () => {
  it('ジョブの一覧は, 実行中の学習を ① に出し, 終わった学習は「詳しく見る」にたたむ', async () => {
    const inner = stubApi()
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input).split('?')[0] === '/api/train/jobs')
        return Response.json([
          jobOf('j2', 'running', 'running'),
          jobOf('j1', 'finished', 'completed'),
        ])
      return inner(input, init)
    })
    renderStage('/train/jobs')
    expect(await screen.findByRole('heading', { name: '実行中 (1)' })).toBeVisible()
    expect(screen.getByRole('button', { name: 'すぐに止める' })).toBeVisible()
    const toggle = screen.getByRole('button', { name: /^詳しく見る/ })
    expect(toggle).toHaveAccessibleName('詳しく見る、終わったジョブ 1 件')
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    expect(screen.queryByRole('heading', { name: '終了 (1)' })).toBeNull()
    fireEvent.click(toggle)
    expect(screen.getByRole('heading', { name: '終了 (1)' })).toBeVisible()
    const panel = document.getElementById(toggle.getAttribute('aria-controls')!)!
    expect(panel.querySelectorAll('.bg-primary-bg')).toHaveLength(0)
  })

  it('ジョブの一覧は, 実行中の学習が無ければ ① にそのことを出す', async () => {
    const inner = stubApi()
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input).split('?')[0] === '/api/train/jobs')
        return Response.json([jobOf('j1', 'finished', 'completed')])
      return inner(input, init)
    })
    renderStage('/train/jobs')
    expect(await screen.findByText(/^実行中の学習はありません。/)).toBeVisible()
    expect(screen.getByRole('button', { name: /^詳しく見る/ })).toHaveAttribute(
      'aria-expanded',
      'false',
    )
  })

  it('ジョブの一覧は, 最後に終わった学習が失敗していれば, 実行中の学習があっても ① にそのことと失敗の理由へのリンクを出す', async () => {
    const inner = stubApi()
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input).split('?')[0] === '/api/train/jobs')
        return Response.json([
          jobOf('j3', 'running', 'running'),
          {
            ...jobOf('j1', 'finished', 'completed'),
            finished_at: '2026-11-28T09:30:00+09:00',
          },
          jobOf('j2', 'finished', 'failed'),
        ])
      return inner(input, init)
    })
    renderStage('/train/jobs')
    expect(await screen.findByText('最後に終わった学習は失敗しました。')).toBeVisible()
    expect(screen.getByRole('link', { name: '失敗の理由を見る' })).toHaveAttribute(
      'href',
      '/train/jobs/j2',
    )
    expect(screen.getByRole('heading', { name: '実行中 (1)' })).toBeVisible()
    // 終わったジョブの数を, たたんだ見出しの行に出す
    expect(screen.getByRole('button', { name: /^詳しく見る/ })).toHaveAccessibleName(
      '詳しく見る、終わったジョブ 2 件',
    )
  })

  it('ジョブの一覧は, 最後に終わった学習が成功していれば失敗の文を出さない', async () => {
    const inner = stubApi()
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input).split('?')[0] === '/api/train/jobs')
        return Response.json([
          {
            ...jobOf('j1', 'finished', 'failed'),
            finished_at: '2026-11-28T09:30:00+09:00',
          },
          jobOf('j2', 'finished', 'completed'),
        ])
      return inner(input, init)
    })
    renderStage('/train/jobs')
    expect(await screen.findByText(/^実行中の学習はありません。/)).toBeVisible()
    expect(screen.queryByText('最後に終わった学習は失敗しました。')).toBeNull()
  })

  it('ジョブの一覧は, 終わった時刻 (finished_at) が無いジョブを起動した時刻で並べて, 最後に終わった学習を選ぶ', async () => {
    const inner = stubApi()
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input).split('?')[0] === '/api/train/jobs')
        return Response.json([
          // 9:00 に起動して 10:30 に終わった失敗のジョブ
          {
            ...jobOf('j1', 'finished', 'failed'),
            created_at: '2026-11-28T09:00:00+09:00',
            finished_at: '2026-11-28T10:30:00+09:00',
          },
          // 終わった時刻の無い (前の記録の) 完了のジョブ. 起動した 10:00 を終わった時刻とみなす
          { ...jobOf('j2', 'finished', 'completed'), finished_at: null },
        ])
      return inner(input, init)
    })
    renderStage('/train/jobs')
    expect(await screen.findByText('最後に終わった学習は失敗しました。')).toBeVisible()
    expect(screen.getByRole('link', { name: '失敗の理由を見る' })).toHaveAttribute(
      'href',
      '/train/jobs/j1',
    )
  })

  it('ジョブの一覧は, 終わった時刻が無いジョブでも, 起動した時刻が新しければ最後に終わった学習として選ぶ', async () => {
    const inner = stubApi()
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input).split('?')[0] === '/api/train/jobs')
        return Response.json([
          {
            ...jobOf('j1', 'finished', 'failed'),
            created_at: '2026-11-28T09:00:00+09:00',
            finished_at: '2026-11-28T09:30:00+09:00',
          },
          { ...jobOf('j2', 'finished', 'completed'), finished_at: null },
        ])
      return inner(input, init)
    })
    renderStage('/train/jobs')
    expect(await screen.findByText(/^実行中の学習はありません。/)).toBeVisible()
    expect(screen.queryByText('最後に終わった学習は失敗しました。')).toBeNull()
  })

  it('ジョブの詳細で進み具合が出ないときは, 「標準出力を見る」で「詳しく見る」を開いて標準出力へ送る', async () => {
    const inner = stubApi()
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input).split('?')[0]
      if (url === '/api/train/jobs/j2') return Response.json(jobOf('j2', 'running', 'running'))
      if (url === '/api/train/jobs/j2/output') return Response.json({ text: 'reading data' })
      return inner(input, init)
    })
    renderStage('/train/jobs/j2')
    const toggle = await screen.findByRole('button', { name: /^詳しく見る/ })
    expect(toggle).toHaveAccessibleName('詳しく見る、標準出力の末尾')
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    fireEvent.click(await screen.findByRole('button', { name: '標準出力を見る' }))
    const output = await screen.findByLabelText('学習の標準出力')
    expect(screen.getByRole('button', { name: /^詳しく見る/ })).toHaveAttribute(
      'aria-expanded',
      'true',
    )
    expect(output).toHaveFocus()
    await waitFor(() => expect(output).toHaveTextContent('reading data'))
    // 緑のボタンにしない
    expect(screen.getByRole('button', { name: '標準出力を見る' })).not.toHaveClass('bg-primary-bg')
  })

  it('ジョブが無ければ, 「詳しく見る」を出さない', async () => {
    stubApi()
    renderStage('/train/jobs')
    expect(await screen.findByText('まだ学習を起動していません')).toBeVisible()
    expect(screen.queryByRole('button', { name: /^詳しく見る/ })).toBeNull()
  })

  it('追加の依存の画面は, 機能のカードを ① に出し, 書き方の説明は「詳しく見る」にたたむ', async () => {
    const inner = stubApi()
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input).split('?')[0] === '/api/train/projects/p1/requirements')
        return Response.json({
          python: '/usr/bin/python3',
          checked_at: '2026-11-28T10:00:00+09:00',
          error: null,
          requirements: [],
        })
      return inner(input, init)
    })
    renderStage('/train/projects/p1/requirements')
    expect(await screen.findByText(/^確認した Python:/)).toBeVisible()
    expect(screen.getByRole('button', { name: '再確認' })).toBeVisible()
    const toggle = screen.getByRole('button', { name: /^詳しく見る/ })
    expect(toggle).toHaveAccessibleName('詳しく見る、書き方の説明')
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    expect(screen.queryByRole('heading', { name: '追加の依存の書き方' })).toBeNull()
    fireEvent.click(toggle)
    expect(screen.getByRole('heading', { name: '追加の依存の書き方' })).toBeVisible()
    expect(document.querySelectorAll('.bg-primary-bg')).toHaveLength(0)
  })
})
