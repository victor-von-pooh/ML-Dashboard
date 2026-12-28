import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type {
  JobInfo,
  LogEntry,
  ProjectDetail,
  RunBrief,
  RunDetail,
  RunResults,
  Verdict,
} from '../../api/client'
import { StageApp, type StageAppProps } from '../../StageApp'
import type { Unfinished } from '../../lib/nextTries'

const RUN_ID = 'demo/2026-11-28/10-00-00'
// ジョブの無い (端末から起動した) 別の実験
const OTHER_ID = 'demo/2026-11-28/09-00-00'

const PROJECT: ProjectDetail = {
  id: 'p1',
  name: 'demo',
  path: '/work/demo',
  python: '/usr/bin/python3',
  created_at: '2026-01-01T00:00:00',
  run_count: 1,
  latest_run: null,
  output_dirs: [],
  scripts: ['train.py'],
  experiment_configs: ['configs/experiment/train.yaml'],
}

/** fit を終えた (run.json が完了の) 実験. bundle は推論パッケージを書き出したか */
function runOf(bundle: boolean, id = RUN_ID): RunDetail {
  const files = ['run.json', 'final_model.pt', ...(bundle ? ['inference/inference.yaml'] : [])]
  return {
    id,
    name: 'demo',
    started_at: '2026-11-28T10:00:00+09:00',
    status: 'completed',
    epochs: 3,
    planned_epochs: 3,
    best: null,
    duration_sec: 30,
    early_stopped_epoch: null,
    diff: {},
    final_metrics: {},
    progress: null,
    error: null,
    model: { name: 'net', path: 'model_spec.yaml', origin_known: true },
    path: '/work/demo/outputs/demo/2026-11-28/10-00-00',
    config: {},
    seed: null,
    device: null,
    parameter_count: null,
    model_structure: null,
    optimizer: null,
    scheduler: null,
    env: [],
    packages: {},
    files: files.map((path) => ({ path, size: 1, kind: 'other', downloadable: true })),
    has_git_diff: false,
    notices: [],
  } as unknown as RunDetail
}

/** この実験を学習したジョブ. running の間は学習のスクリプトが終了処理をしている */
function jobOf(status: 'running' | 'finished', returnCode = 0): JobInfo {
  // ジョブの状態はバックエンドが決める (実験は完了. 動いていれば終了処理中, 終了コードが 0 でなければ失敗)
  const state: JobInfo['state'] =
    status === 'running' ? 'finishing' : returnCode === 0 ? 'completed' : 'failed'
  return {
    state,
    id: '0123456789ab',
    project_id: 'p1',
    script: 'train.py',
    config: 'configs/experiment/train.yaml',
    created_at: '2026-11-28T10:00:00+09:00',
    pid: 1,
    status,
    return_code: status === 'finished' ? returnCode : null,
    run_id: RUN_ID,
    finished_at: null,
    stop_requested: false,
    force_count: 0,
    attached: true,
    hostname: 'host',
    default_config: null,
    project_name: 'demo',
    run: { status: 'completed', epochs: 3, planned_epochs: 3, diff: {} },
    progress: null,
    config_text: null,
  } as unknown as JobInfo
}

type ClassNote = NonNullable<RunResults['class_note']>

/** 答えを変えられる API の様子 */
interface ApiState {
  /** ジョブの一覧 (error は 500 で答える) */
  jobs: JobInfo[] | 'error'
  /** RUN_ID の実験が推論パッケージを書き出したか */
  bundle: boolean
  /** 実験の詳細の替える項目 (省くと runOf のまま) */
  run?: Partial<RunDetail>
  /** OTHER_ID の実験の詳細の替える項目 */
  other?: Partial<RunDetail>
  /** 実験の一覧 (省くと空) */
  runs?: RunDetail[]
  /** 実験の詳細の答えを待たせる間の約束 (null は待たせない) */
  runGate: Promise<void> | null
  /** 結果の良し悪しの判定 (省くと返さない) */
  verdict?: Verdict
  /** 比べ終えていないもの (省くと無い) */
  unfinished?: Unfinished
  /** train.log の記録 (省くと 404) */
  log?: LogEntry[]
  /** 結果を問題の言葉で書いたもの (省くと返さない) */
  brief?: RunBrief
  /** 問題の答えと違うクラスを数えたことの知らせ (省くと返さない) */
  classNote?: ClassNote
  /** 結果の答えを待たせる Promise (省くと待たせない) */
  resultsGate?: Promise<void>
  /** 結果の項目のうち替えるもの (省くと空の結果) */
  results?: Record<string, unknown>
  /** 段ごとの進捗 (error は 500 で答える. 省くと段が 1 つの問題) */
  parts?: { name: string; state: string; summary: string; selectable: boolean }[] | 'error'
}

/** API の頭 base の下に, state に合わせて答える fetch */
function stubApi(base: string, state: ApiState) {
  const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input)
    if (!url.startsWith(`${base}/`)) return new Response(null, { status: 404 })
    const path = decodeURIComponent(url.slice(base.length).split('?')[0]!)
    if (path === '/jobs')
      return state.jobs === 'error'
        ? Response.json({ detail: 'error' }, { status: 500 })
        : Response.json(state.jobs)
    for (const id of [RUN_ID, OTHER_ID]) {
      const run = `/projects/p1/runs/${id}`
      if (path === run) {
        if (id === OTHER_ID) return Response.json({ ...runOf(true, OTHER_ID), ...state.other })
        // 待たせる前に決めた中身を返す (待つ間に書き出した推論パッケージは, 次の読み直しで見える)
        const bundle = state.bundle
        if (state.runGate) await state.runGate
        return Response.json({ ...runOf(bundle), ...state.run })
      }
      if (path === `${run}/results`) {
        if (state.resultsGate) await state.resultsGate
        return Response.json({
          evaluations: [],
          samples: [],
          trajectories: [],
          policy_outcomes: [],
          notices: [],
          verdict: state.verdict ?? null,
          unfinished: state.unfinished ?? null,
          brief: state.brief ?? null,
          class_note: state.classNote ?? null,
          ...state.results,
        })
      }
      if (path === `${run}/log` && state.log) return Response.json(state.log)
      if (path === `${run}/relaunch`) return Response.json({ reason: null })
    }
    if (path === '/progress/parts')
      return state.parts === 'error'
        ? Response.json({ detail: 'error' }, { status: 500 })
        : Response.json({ current: null, parts: state.parts ?? [] })
    if (path === '/projects/p1/notes') return Response.json({})
    if (path === '/projects/p1') return Response.json(PROJECT)
    if (path === '/projects') return Response.json([PROJECT])
    if (path === '/projects/p1/runs') return Response.json(state.runs ?? [])
    if (path === '/batches') return Response.json([])
    return Response.json({ detail: 'not found' }, { status: 404 })
  })
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

/** パス path (basename の下) を開いてルートの部品を描く */
function renderAt(
  path: string,
  basename = '',
  apiBase = '/api',
  embedded = false,
  extra: Partial<StageAppProps> = {},
) {
  window.history.pushState({}, '', `${basename}${path}`)
  render(
    <StageApp
      basename={basename}
      apiBase={apiBase}
      project={null}
      onProjectChange={() => {}}
      onProjectsChange={() => {}}
      embedded={embedded}
      {...extra}
    />,
  )
}

// ジョブの一覧は動いているジョブがある間 1.5 秒ごとに読み直すので, 変わるのを長めに待つ
const SLOW = { timeout: 5000 }

beforeEach(() => {
  // jsdom は要素を画面に寄せないので, タブが選んだタブを見せる呼び出しを空にする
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

describe('実験の詳細の次の段階への案内', () => {
  it.each([
    { label: '単独', basename: '', apiBase: '/api', embedded: false },
    { label: 'ML-Studio の下', basename: '/train', apiBase: '/api/train', embedded: true },
  ])(
    '$label: 学習の終了処理の間は案内を出さず, ジョブが終わると開き直さずに推論パッケージの案内に変わる',
    async ({ basename, apiBase, embedded }) => {
      const state: ApiState = { jobs: [jobOf('running')], bundle: false, runGate: null }
      const fetchMock = stubApi(apiBase, state)
      renderAt(`/projects/p1/runs/${RUN_ID}`, basename, apiBase, embedded)

      // run.json は完了でもジョブが動いている間は, 終了処理の途中であることとジョブへのリンク
      expect(await screen.findByText(/スクリプトが学習後の処理/, {}, SLOW)).toBeInTheDocument()
      expect(screen.getByText('終了処理中')).toBeInTheDocument()
      expect(screen.getByRole('link', { name: 'ジョブを開く' })).toHaveAttribute(
        'href',
        `${basename}/jobs/0123456789ab`,
      )
      expect(screen.queryByText('この実験を推論の段階で使うには')).not.toBeInTheDocument()
      expect(screen.queryByText(/学習の結果から作る/)).not.toBeInTheDocument()

      // ジョブが終わっても, 実験の詳細の読み直しが解けるまでは古いファイルの一覧
      // (推論パッケージなし) で「学習の結果から作る」を出さない
      let release = () => {}
      state.runGate = new Promise((resolve) => {
        release = resolve
      })
      state.bundle = true
      state.jobs = [jobOf('finished')]
      await waitFor(
        () => expect(screen.queryByText(/スクリプトが学習後の処理/)).not.toBeInTheDocument(),
        SLOW,
      )
      expect(screen.queryByText('この実験を推論の段階で使うには')).not.toBeInTheDocument()
      expect(screen.queryByText(/学習の結果から作る/)).not.toBeInTheDocument()

      // 読み直した実験の詳細 (推論パッケージあり) で, 開き直さずに「実験の一覧から登録」の案内に変わる
      state.runGate = null
      release()
      expect(await screen.findByText(/実験の一覧から登録/, {}, SLOW)).toBeInTheDocument()
      expect(screen.getByText('この実験を推論の段階で使うには')).toBeInTheDocument()
      expect(screen.queryByText(/スクリプトが学習後の処理/)).not.toBeInTheDocument()
      await waitFor(() =>
        expect(
          fetchMock.mock.calls.every(([input]) => String(input).startsWith(`${apiBase}/`)),
        ).toBe(true),
      )
    },
    15_000,
  )

  it('ジョブの無い (端末から起動した) 実験には, 今まで通り案内を出す', async () => {
    stubApi('/api', { jobs: [], bundle: false, runGate: null })
    renderAt(`/projects/p1/runs/${RUN_ID}`)
    expect(await screen.findByText(/学習の結果から作る/, {}, SLOW)).toBeInTheDocument()
    expect(screen.queryByText(/スクリプトが学習後の処理/)).not.toBeInTheDocument()
  })

  it.each([
    { label: '失敗', job: jobOf('finished', 1), text: /途中で失敗しました/ },
    {
      label: '中断',
      job: {
        ...jobOf('finished', -2),
        state: 'stopped' as const,
        stop_requested: true,
        force_count: 1,
      },
      text: /途中で中断しました/,
    },
  ])(
    '終了処理で$labelしたジョブの実験には, 案内を出さずジョブの状態を出す',
    async ({ label, job, text }) => {
      stubApi('/api', { jobs: [job], bundle: false, runGate: null })
      renderAt(`/projects/p1/runs/${RUN_ID}`)
      expect(await screen.findByText(text, {}, SLOW)).toBeInTheDocument()
      expect(screen.getByText(label)).toBeInTheDocument()
      expect(screen.getByRole('link', { name: 'ジョブを開く' })).toHaveAttribute(
        'href',
        '/jobs/0123456789ab',
      )
      expect(screen.queryByText('この実験を推論の段階で使うには')).not.toBeInTheDocument()
    },
  )

  it('OS に強制終了されたジョブの実験には強制終了の注意を出し, 止めたジョブには出さない', async () => {
    stubApi('/api', { jobs: [jobOf('finished', -9)], bundle: false, runGate: null })
    renderAt(`/projects/p1/runs/${RUN_ID}`)
    expect(await screen.findByText(/途中で失敗しました/, {}, SLOW)).toBeInTheDocument()
    expect(screen.getByRole('note')).toHaveTextContent('学習のプロセスが OS に強制終了されました。')
    cleanup()
    vi.unstubAllGlobals()

    // 止める操作も SIGKILL を送るので, ユーザーが止めたジョブは強制終了とみなさない
    const stopped = {
      ...jobOf('finished', -9),
      state: 'stopped' as const,
      stop_requested: true,
      force_count: 1,
    }
    stubApi('/api', { jobs: [stopped], bundle: false, runGate: null })
    renderAt(`/projects/p1/runs/${RUN_ID}`)
    expect(await screen.findByText(/途中で中断しました/, {}, SLOW)).toBeInTheDocument()
    expect(screen.queryByText(/OS に強制終了されました/)).not.toBeInTheDocument()
  })

  it('ジョブの一覧を読めなければ, 案内を出し続ける', async () => {
    stubApi('/api', { jobs: 'error', bundle: false, runGate: null })
    renderAt(`/projects/p1/runs/${RUN_ID}`)
    expect(await screen.findByText(/学習の結果から作る/, {}, SLOW)).toBeInTheDocument()
    expect(screen.queryByText(/スクリプトが学習後の処理/)).not.toBeInTheDocument()
  })

  it('別の実験に移ったら, 前の実験のジョブの様子を持ち越さずに見直す', async () => {
    stubApi('/api', { jobs: [jobOf('running')], bundle: false, runGate: null })
    renderAt(`/projects/p1/runs/${RUN_ID}`)
    expect(await screen.findByText(/スクリプトが学習後の処理/, {}, SLOW)).toBeInTheDocument()

    // 同じ画面の部品のまま, ジョブの無い実験 (推論パッケージあり) に移る
    act(() => {
      window.history.pushState({}, '', `/projects/p1/runs/${OTHER_ID}`)
      window.dispatchEvent(new PopStateEvent('popstate'))
    })
    expect(await screen.findByText(/実験の一覧から登録/, {}, SLOW)).toBeInTheDocument()
    expect(screen.queryByText(/スクリプトが学習後の処理/)).not.toBeInTheDocument()
  })

  describe('次の段階へのボタン', () => {
    /** ML-Studio に載せたとき推論パッケージのある実験の詳細を開く */
    async function openShell(extra: Partial<StageAppProps>) {
      stubApi('/api/train', { jobs: [], bundle: true, runGate: null })
      renderAt(`/projects/p1/runs/${RUN_ID}`, '/train', '/api/train', true, extra)
      return screen.findByText(/実験の一覧から登録/, {}, SLOW)
    }

    it('nextStage があれば段階の名前のボタンと文を出し, 押すとその鍵で onStageChange を呼ぶ', async () => {
      const onStageChange = vi.fn()
      await openShell({ onStageChange, nextStage: 'infer' })
      expect(screen.getByText(/次にすること: 推論の段階へ進みます/)).toBeInTheDocument()
      expect(onStageChange).not.toHaveBeenCalled()
      fireEvent.click(screen.getByRole('button', { name: '推論の段階へ' }))
      expect(onStageChange).toHaveBeenCalledWith('infer')
      expect(onStageChange).toHaveBeenCalledTimes(1)
    })

    it('段に分けた問題で学習が済んでいない段があれば, ボタンを出さず, その段の学習を案内する', async () => {
      stubApi('/api/train', {
        jobs: [],
        bundle: true,
        runGate: null,
        parts: [
          { name: '1 段目', state: 'done', summary: '', selectable: true },
          { name: '傘', state: 'none', summary: '', selectable: true },
        ],
      })
      renderAt(`/projects/p1/runs/${RUN_ID}`, '/train', '/api/train', true, {
        onStageChange: vi.fn(),
        nextStage: 'infer',
        project: 'q1',
      })
      expect(
        await screen.findByText(/2 段目「傘」の学習がまだ済んでいません/, {}, SLOW),
      ).toBeInTheDocument()
      expect(screen.queryByRole('button', { name: '推論の段階へ' })).toBeNull()
      expect(screen.queryByText(/次にすること: 推論の段階へ進みます/)).toBeNull()
    })

    it('段ごとの進捗を読めなければ, ボタンを出さず, 段ごとに学習が済んでいるかを確認する案内を出す', async () => {
      stubApi('/api/train', { jobs: [], bundle: true, runGate: null, parts: 'error' })
      renderAt(`/projects/p1/runs/${RUN_ID}`, '/train', '/api/train', true, {
        onStageChange: vi.fn(),
        nextStage: 'infer',
        project: 'q1',
      })
      expect(
        await screen.findByText(/段ごとの学習の進捗を読めませんでした/, {}, { timeout: 10000 }),
      ).toBeInTheDocument()
      expect(screen.queryByRole('button', { name: '推論の段階へ' })).toBeNull()
    })

    it('全ての段の学習が済んでいれば, 推論の段階へのボタンを出す', async () => {
      stubApi('/api/train', {
        jobs: [],
        bundle: true,
        runGate: null,
        parts: [
          { name: '1 段目', state: 'done', summary: '', selectable: true },
          { name: '傘', state: 'done', summary: '', selectable: true },
        ],
      })
      renderAt(`/projects/p1/runs/${RUN_ID}`, '/train', '/api/train', true, {
        onStageChange: vi.fn(),
        nextStage: 'infer',
        project: 'q1',
      })
      expect(await screen.findByRole('button', { name: '推論の段階へ' }, SLOW)).toBeInTheDocument()
      // 問題を選んでいるときは, 推論の段階が最も新しい実験を自動で登録することを言う
      expect(screen.getByText(/推論パッケージが自動で登録されます/)).toBeInTheDocument()
    })

    it('nextStage が null ならボタンを出さず, 後ろに要る段階が無い文を出す', async () => {
      stubApi('/api/train', { jobs: [], bundle: true, runGate: null })
      renderAt(`/projects/p1/runs/${RUN_ID}`, '/train', '/api/train', true, {
        onStageChange: vi.fn(),
        nextStage: null,
      })
      expect(
        await screen.findByText(/この後に必要な段階はありません/, {}, SLOW),
      ).toBeInTheDocument()
      expect(screen.queryByRole('button', { name: /の段階へ/ })).toBeNull()
      expect(screen.getByText(/実験の一覧から登録/)).toBeInTheDocument()
    })

    it('nextStage が undefined か単独ならボタンを出さず, 今の文だけを出す', async () => {
      await openShell({ onStageChange: vi.fn() })
      expect(screen.queryByRole('button', { name: /の段階へ/ })).toBeNull()
      expect(screen.queryByText(/この後に必要な段階はありません/)).toBeNull()
      expect(screen.queryByText(/次にすること/)).toBeNull()
      cleanup()
      await openShell({ nextStage: 'infer' })
      expect(screen.queryByRole('button', { name: /の段階へ/ })).toBeNull()
      expect(screen.queryByText(/次にすること/)).toBeNull()
    })
  })

  describe('結果の良し悪しの判定', () => {
    const RED: Verdict = {
      level: 'bad',
      title: '比べる相手を明らかに下回りました',
      text: 'テスト用の 12 行で、accuracy は 41.7% (5/12) でした。同じ 12 行で、いつも「no」と答えるだけで 75.0% 当たります。',
      chance: 'この差が偶然で起きる見込み: 50 回に 1 回ほど',
      reason: null,
      split: 'test',
      rows: 12,
      p_value: 0.014,
      columns: [],
      recorded: true,
      measure: 'metric',
      unit: '行',
    }

    /** ML-Studio に載せたとき判定を持つ実験の詳細を開く (見出しは段をつないだ判定があればそのラベル) */
    async function openWith(verdict: Verdict) {
      stubApi('/api/train', { jobs: [], bundle: true, runGate: null, verdict })
      renderAt(`/projects/p1/runs/${RUN_ID}`, '/train', '/api/train', true, {
        onStageChange: vi.fn(),
        nextStage: 'infer',
      })
      const name = verdict.chain?.label ?? verdict.title
      return screen.findByRole('heading', { level: 2, name }, SLOW)
    }

    /** 段をつないだ判定のコピー (推論の段階の結論と同じ判定) */
    function chainOf(level: Verdict['level'], label: string): NonNullable<Verdict['chain']> {
      return {
        level,
        label,
        heading: `${label}の理由`,
        reason: '理由。',
        note: null,
        stale_note: null,
      }
    }

    it('段をつないだ判定が赤なら, この段だけの判定が緑でも次の段階への案内を止める', async () => {
      await openWith({
        ...RED,
        level: 'good',
        title: '比べる相手を上回りました',
        chain: chainOf('bad', '当てにならない'),
      })
      expect(screen.queryByRole('button', { name: '推論の段階へ' })).toBeNull()
      expect(screen.getByRole('button', { name: '直し方を見る' })).toBeInTheDocument()
      // 次に試すことも見出しの色 (赤) で並べる
      const tries = screen.getByRole('region', { name: '次に試すこと' })
      expect(within(tries).getAllByRole('heading', { level: 3 })[0]).toHaveTextContent(
        'データを見直す',
      )
    })

    it('段をつないだ判定が緑なら, この段だけの判定が赤でも次の段階への案内を出す', async () => {
      await openWith({ ...RED, chain: chainOf('good', '当てになる') })
      expect(await screen.findByRole('button', { name: '推論の段階へ' })).toBeInTheDocument()
      expect(screen.queryByRole('button', { name: '直し方を見る' })).toBeNull()
      expect(screen.queryByRole('button', { name: '承知の上で進む' })).toBeNull()
    })

    it('赤では次の段階へのボタンを出さず, 直し方と承知の上で進むボタンを出す', async () => {
      await openWith(RED)
      expect(screen.getByText(RED.text!)).toBeInTheDocument()
      expect(screen.getByText(RED.chance!)).toBeInTheDocument()
      expect(screen.queryByRole('button', { name: '推論の段階へ' })).toBeNull()

      // 次に試すことは, データの見直しを先に勧める (評価の行の数を添える)
      const tries = screen.getByRole('region', { name: '次に試すこと' })
      expect(within(tries).getAllByRole('heading', { level: 3 })[0]).toHaveTextContent(
        'データを見直す',
      )
      expect(within(tries).getByText(/評価に使った行は 12 行しかありません/)).toBeInTheDocument()

      // 直し方を見ると, 次に試すことの見出しへ移る
      fireEvent.click(screen.getByRole('button', { name: '直し方を見る' }))
      expect(within(tries).getByRole('heading', { name: '次に試すこと' })).toHaveFocus()

      // 承知の上で進むと案内を出す
      fireEvent.click(screen.getByRole('button', { name: '承知の上で進む' }))
      expect(await screen.findByRole('button', { name: '推論の段階へ' })).toBeInTheDocument()
      expect(screen.queryByRole('button', { name: '承知の上で進む' })).toBeNull()
    })

    it('緑で推論へ進めないときは, 次に試すことに理由を出す (ML-Studio の外)', async () => {
      const good: Verdict = { ...RED, level: 'good', title: '比べる相手を上回りました' }
      stubApi('/api/train', { jobs: [], bundle: true, runGate: null, verdict: good })
      renderAt(`/projects/p1/runs/${RUN_ID}`, '/train', '/api/train', true, {})
      await screen.findByRole('heading', { name: good.title }, SLOW)
      const tries = screen.getByRole('region', { name: '次に試すこと' })
      expect(within(tries).queryByRole('button', { name: '推論へ進む' })).toBeNull()
      expect(
        within(tries).getByText('ML-Studio から開くと、推論の段階へ進めます。'),
      ).toBeInTheDocument()
    })

    it('黄は注意を添えて次の段階へのボタンを出す', async () => {
      await openWith({
        ...RED,
        level: 'unclear',
        title: '比べる相手と差があるとは言えません',
        chance: 'この差が偶然で起きる見込み: 3 回に 1 回ほど',
      })
      expect(await screen.findByRole('button', { name: '推論の段階へ' })).toBeInTheDocument()
      expect(screen.getByText(/差がはっきりしないまま進めることになります/)).toBeInTheDocument()
      expect(screen.queryByRole('button', { name: '直し方を見る' })).toBeNull()
    })

    it('評価がそろっていなければ, 先に進めることを残したまま, エラーの記録を開くボタンを出す', async () => {
      const verdict: Verdict = {
        ...RED,
        level: 'unclear',
        title: '評価がそろっていないので、上回ったとは言えません',
        chance: null,
      }
      stubApi('/api/train', {
        jobs: [jobOf('finished')],
        bundle: true,
        runGate: null,
        verdict,
        unfinished: 'evaluations',
        log: [
          { time: '2026-12-27T10:00:00', level: 'INFO', message: '学習完了' },
          { time: '2026-12-27T10:00:01', level: 'ERROR', message: '評価をやめました' },
        ],
      })
      renderAt(`/projects/p1/runs/${RUN_ID}`, '/train', '/api/train', true, {
        onStageChange: vi.fn(),
        nextStage: 'infer',
      })
      await screen.findByRole('heading', { level: 2, name: verdict.title }, SLOW)
      // 緑でない理由は評価が欠けたことなので, モデルやデータの見直しを勧めない
      expect(screen.getByText(/評価がそろわないまま進めることになります/)).toBeInTheDocument()
      expect(screen.queryByText('別のモデルを試す')).toBeNull()
      expect(await screen.findByRole('button', { name: '推論の段階へ' })).toBeInTheDocument()

      // たたんだ「詳しく見る」が開き, エラーの記録だけが見える
      const toggle = screen.getByRole('button', { name: '詳しく見る' })
      expect(toggle).toHaveAttribute('aria-expanded', 'false')
      fireEvent.click(screen.getByRole('button', { name: 'ログを開く' }))
      expect(toggle).toHaveAttribute('aria-expanded', 'true')
      expect(await screen.findByText('評価をやめました', {}, SLOW)).toBeInTheDocument()
      expect(screen.queryByText('学習完了')).toBeNull()
      // 絞り込みを外せば, 他の記録も読める
      fireEvent.click(screen.getByRole('button', { name: /INFO/ }))
      expect(screen.getByText('学習完了')).toBeInTheDocument()
    })

    it.each([
      {
        unfinished: 'payoff' as const,
        title: '損得を数えていないので、上回ったとは言えません',
        left: /答えた損得で数えないまま進めることになります/,
        next: '損得で比べられるようにする',
      },
      {
        unfinished: 'no_prediction' as const,
        title: '予測を使わずに決める場合と比べていないので、上回ったとは言えません',
        left: /予測を使わずに決める場合と比べないまま進めることになります/,
        next: '予測を使わずに決める場合と比べられるようにする',
      },
    ])(
      '比べ終えていなければ, 差がはっきりしないとは書かず, 比べ終えることを先に勧める ($unfinished)',
      async ({ unfinished, title, left, next }) => {
        const verdict: Verdict = { ...RED, level: 'unclear', title, chance: null }
        stubApi('/api/train', {
          jobs: [jobOf('finished')],
          bundle: true,
          runGate: null,
          verdict,
          unfinished,
        })
        renderAt(`/projects/p1/runs/${RUN_ID}`, '/train', '/api/train', true, {
          onStageChange: vi.fn(),
          nextStage: 'infer',
        })
        await screen.findByRole('heading', { level: 2, name: title }, SLOW)
        expect(screen.getByText(left)).toBeInTheDocument()
        expect(screen.getByRole('heading', { name: next })).toBeInTheDocument()
        expect(screen.queryByText('別のモデルを試す')).toBeNull()
      },
    )

    it('判定できなければ理由を出し, 次の段階へのボタンは止めない', async () => {
      await openWith({
        level: 'unknown',
        title: '判定できません',
        text: null,
        chance: null,
        reason: 'この実験は判定に使う数を記録していません',
        split: null,
        rows: null,
        p_value: null,
        columns: [],
        recorded: false,
        measure: 'metric',
        unit: '行',
      })
      expect(screen.getByText('この実験は判定に使う数を記録していません')).toBeInTheDocument()
      expect(await screen.findByRole('button', { name: '推論の段階へ' })).toBeInTheDocument()
    })
  })

  describe('問題の言葉の見出しと要点', () => {
    it('見出しを予測することにし, 要点の文を出し, 学習の中の値は畳む', async () => {
      stubApi('/api', {
        jobs: [],
        bundle: true,
        runGate: null,
        brief: {
          title: 'その日に傘が要るかを予測する',
          problem: '3 日後に折り畳み傘を持っていくか',
          part: '傘',
          lines: ['テスト用の 548 日のうち、当たり 500 日、見逃し 46 日、空振り 2 日。'],
        },
      })
      renderAt(`/projects/p1/runs/${RUN_ID}`)
      expect(
        await screen.findByRole('heading', { name: /その日に傘が要るかを予測する/ }, SLOW),
      ).toBeInTheDocument()
      expect(screen.getByText(/問題: 3 日後に折り畳み傘を持っていくか/)).toBeInTheDocument()
      expect(screen.getByText(/見逃し 46 日/)).toBeInTheDocument()
      // デバイスと乱数シードは閉じた「学習の細部」の中
      const details = screen.getByText(/学習の細部/).closest('details')!
      expect(details).not.toHaveAttribute('open')
      expect(details).toContainElement(screen.getByText('デバイス'))
      // 推論の段階の案内に内部の場所を出さない (「詳しく」の中だけ)
      expect(
        screen.getByText(/「推論パッケージを足す」→「実験の一覧から登録」で、この実験を選びます。/),
      ).toBeInTheDocument()
    })

    it.each([
      { unit: '対数変換をかけた後の単位', hint: 'エポック 3 (min) · 対数変換をかけた後の単位' },
      { unit: '元の単位', hint: 'エポック 3 (min)' },
      { unit: '前処理で作り直した値の単位', kind: 'class' as const, hint: 'エポック 3 (min)' },
    ])('ベストの値が$unitなら「$hint」と添える', async ({ unit, kind, hint }) => {
      stubApi('/api', {
        jobs: [],
        bundle: true,
        run: {
          best: { monitor: 'valid/mae', mode: 'min', epoch: 3, value: 0.27 },
          target_kind: kind,
          target_unit: { name: unit, key: unit, scales: [] },
        },
        runGate: null,
      })
      renderAt(`/projects/p1/runs/${RUN_ID}`)
      expect(await screen.findByText(hint, {}, SLOW)).toBeInTheDocument()
    })

    it('結果の読み込み中は見出しを出さず, 読み込みが終わってから予測することを出す', async () => {
      let release = () => {}
      const resultsGate = new Promise<void>((resolve) => {
        release = resolve
      })
      stubApi('/api', {
        jobs: [],
        bundle: true,
        runGate: null,
        resultsGate,
        brief: {
          title: 'その日に傘が要るかを予測する',
          problem: '3 日後に折り畳み傘を持っていくか',
          part: '傘',
          lines: [],
        },
      })
      renderAt(`/projects/p1/runs/${RUN_ID}`)
      // 実験の詳細の読み込みは終わり, 結果はまだ読み込み中の間
      expect(await screen.findByText('見出しを読み込み中', {}, SLOW)).toBeInTheDocument()
      expect(screen.queryByRole('heading', { name: /demo/ })).not.toBeInTheDocument()
      release()
      expect(
        await screen.findByRole('heading', { name: /その日に傘が要るかを予測する/ }, SLOW),
      ).toBeInTheDocument()
      expect(screen.queryByText('見出しを読み込み中')).not.toBeInTheDocument()
    })
  })
})

describe('問題の答えと違うクラスを当たりとして数えた実験の知らせ', () => {
  const TITLE = 'この実験は「2」を当たりとして数えています'
  const GREEN: Verdict = {
    level: 'good',
    title: '比べる相手を上回りました',
    text: 'テスト用の 50 行で、accuracy は 84.0% (42/50) でした。',
    chance: null,
    reason: null,
    split: 'test',
    rows: 50,
    p_value: 0.001,
    columns: [],
    recorded: true,
    measure: 'metric',
    unit: '行',
  }

  it('数の読み方が変わるので, 判定より先に出す', async () => {
    stubApi('/api', {
      jobs: [],
      bundle: true,
      runGate: null,
      verdict: GREEN,
      classNote: {
        title: TITLE,
        reason: '数え方の文。',
        choices: [
          { title: '「1」を当たりにしたい場合', text: '学習し直す文。' },
          { title: '「2」を当たりにしたい場合', text: '答えを直す文。' },
        ],
      },
    })
    renderAt(`/projects/p1/runs/${RUN_ID}`)
    const verdict = await screen.findByRole('heading', { name: GREEN.title }, SLOW)
    const note = screen.getByRole('region', { name: TITLE })
    expect(within(note).getByText('数え方の文。')).toBeInTheDocument()
    const terms = within(note).getAllByRole('term')
    const texts = within(note).getAllByRole('definition')
    expect(terms.map((term) => term.textContent)).toEqual([
      '「1」を当たりにしたい場合',
      '「2」を当たりにしたい場合',
    ])
    expect(texts.map((text) => text.textContent)).toEqual(['学習し直す文。', '答えを直す文。'])
    expect(note.compareDocumentPosition(verdict)).toBe(Node.DOCUMENT_POSITION_FOLLOWING)
  })

  it('知らせの無い実験では何も出さない', async () => {
    stubApi('/api', { jobs: [], bundle: true, runGate: null, verdict: GREEN })
    renderAt(`/projects/p1/runs/${RUN_ID}`)
    await screen.findByRole('heading', { name: GREEN.title }, SLOW)
    expect(screen.queryByText(/当たりとして数えています/)).toBeNull()
  })
})

describe('段に分けた問題の実験の詳細で同じ文を繰り返さない', () => {
  const REASON =
    '学習のプロジェクトの記録がありません (問題の設定の段階で学習のプロジェクトを書き出してください)。'

  it('名前の欄, 推論へ進めない理由, 次にすることの文は 1 回ずつ出す', async () => {
    // 同じ並びに同じ key の部品があると, 描き直すたびに名前の欄が増える
    const errors = vi.spyOn(console, 'error')
    stubApi('/api/train', {
      jobs: [],
      bundle: true,
      runGate: null,
      verdict: {
        level: 'good',
        title: '比べる相手を上回りました',
        text: 'テスト用の 30 行で、MAE は 0.6584 でした。',
        chance: null,
        reason: null,
        split: 'test',
        rows: 30,
        p_value: 0.001,
        columns: [],
        recorded: true,
        measure: 'metric',
        unit: '行',
      },
      parts: [
        { name: '天気', state: 'done', summary: '', selectable: true },
        { name: '傘', state: 'blocked', summary: REASON, selectable: true },
      ],
    })
    renderAt(`/projects/p1/runs/${RUN_ID}`, '/train', '/api/train', true, {
      onStageChange: vi.fn(),
      nextStage: 'infer',
      project: 'q1',
    })
    await screen.findByRole('heading', { name: '比べる相手を上回りました' }, SLOW)
    const tries = screen.getByRole('region', { name: '次に試すこと' })
    await within(tries).findByText(/まだ学習を始められません/, {}, SLOW)
    const body = document.body.textContent ?? ''
    const count = (text: string) => body.split(text).length - 1

    expect(screen.getAllByText('名前:')).toHaveLength(1)
    expect(count('2 段目「傘」は、まだ学習を始められません。')).toBe(1)
    expect(count('推論の段階へ進めます。')).toBe(1)
    // 推論へ進めない理由は「推論へ進む」の下だけに出し, 下の「次にすること」で繰り返さない
    expect(
      within(tries).getByText(/全ての段の学習が済むと、推論の段階へ進めます。$/),
    ).toBeInTheDocument()
    expect(screen.queryByText(/^次にすること:/)).toBeNull()
    // 理由は直前の文にあるので「この理由」と近くを指す
    expect(body).toContain('この理由のとおりに直してから、学習してください。')
    expect(body).not.toContain('上の理由')
    expect(errors.mock.calls.some((args) => String(args[0]).includes('same key'))).toBe(false)
    errors.mockRestore()
  })
})

describe('実験の詳細の詳しく見る欄', () => {
  it('詳細のタブはたたんだ「詳しく見る」に入れ, 開くと出す', async () => {
    stubApi('/api', { jobs: [], bundle: true, runGate: null })
    renderAt(`/projects/p1/runs/${RUN_ID}`)
    const toggle = await screen.findByRole('button', { name: '詳しく見る' }, SLOW)
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    expect(screen.queryByRole('tablist', { name: '実験の詳細' })).not.toBeInTheDocument()
    // 推論の段階で使う案内は ① に出す
    expect(screen.getByText('この実験を推論の段階で使うには')).toBeVisible()
    fireEvent.click(toggle)
    expect(toggle).toHaveAttribute('aria-expanded', 'true')
    expect(screen.getByRole('tablist', { name: '実験の詳細' })).toBeInTheDocument()
  })

  it('URL でタブを指して開いたときは, 「詳しく見る」を開いて始める', async () => {
    stubApi('/api', { jobs: [], bundle: true, runGate: null })
    renderAt(`/projects/p1/runs/${RUN_ID}?tab=config`)
    const toggle = await screen.findByRole('button', { name: '詳しく見る' }, SLOW)
    expect(toggle).toHaveAttribute('aria-expanded', 'true')
    expect(screen.getByRole('tab', { name: /学習の設定/ })).toHaveAttribute('aria-selected', 'true')
  })
})

describe('式を組み立てて学習した実験で求めたもの', () => {
  const sample = {
    name: 'use_1',
    kind: 'file',
    path: 'samples/use_1/final.bin',
    size: 10,
    newer_version: false,
    title: '装置の場所',
    caption: '装置の場所 = p。',
  }

  it('詳しく見るを開かなくても, 使う値の名前を見出しにして出す', async () => {
    stubApi('/api', {
      jobs: [],
      bundle: true,
      runGate: null,
      results: { composed: true, samples: [sample] },
    })
    renderAt(`/projects/p1/runs/${RUN_ID}`)
    expect(await screen.findByRole('heading', { name: '装置の場所' }, SLOW)).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: '学習で求めたもの' })).toBeInTheDocument()
    expect(screen.getByText('装置の場所 = p。')).toBeInTheDocument()
  })

  it('同じ件の音は, ほかの件の音と混ぜずに 1 か所に並べる', async () => {
    const sound = (item: number, order: number, caption: string) => ({
      ...sample,
      name: `use_1_${item}_sound_${order}`,
      kind: 'audio',
      path: `samples/use_1_${item}_sound_${order}/final.wav`,
      caption,
    })
    const samples = [
      sound(1, 2, '求めた音 1'),
      sound(2, 1, 'もとの音 2'),
      sound(1, 1, 'もとの音 1'),
    ]
    stubApi('/api', { jobs: [], bundle: true, runGate: null, results: { composed: true, samples } })
    renderAt(`/projects/p1/runs/${RUN_ID}`)
    const cellOf = async (caption: string) =>
      (await screen.findByText(caption, {}, SLOW)).closest('figure')!.parentElement!
    const first = await cellOf('もとの音 1')
    const captions = Array.from(first.querySelectorAll('figcaption'), (item) => item.textContent)
    expect(captions).toEqual(['もとの音 1', '求めた音 1'])
    expect(first.querySelectorAll('audio')).toHaveLength(2)
    expect(await cellOf('もとの音 2')).not.toBe(first)
  })

  it('学習で良くならず始めの解を答えにした実験では, そのことと次に試すことを出す', async () => {
    const state: ApiState = {
      jobs: [],
      bundle: true,
      runGate: null,
      run: {
        best: { monitor: 'valid/loss', mode: 'min', epoch: 3, value: 0.6 },
        final_weights: 'begin',
      },
      results: { composed: true, samples: [sample] },
    }
    const told = /無作為に試した中で最も良い解を答えにしました。学習率を下げて再実行すると/
    stubApi('/api', state)
    renderAt(`/projects/p1/runs/${RUN_ID}`)
    expect(await screen.findByText(told, {}, SLOW)).toBeInTheDocument()
    // 学習のベストのエポックの重みではないことが, 値の近くでも分かる
    expect(screen.getByText('final_model.pt は学習を始めた解')).toBeInTheDocument()
    cleanup()

    // ベストのエポックを答えにした実験には出さない
    stubApi('/api', { ...state, run: { ...state.run, final_weights: 'best' } })
    renderAt(`/projects/p1/runs/${RUN_ID}`)
    expect(await screen.findByText('final_model.pt はベストモデル', {}, SLOW)).toBeInTheDocument()
    expect(screen.queryByText(told)).not.toBeInTheDocument()
  })

  it('式に書いた数があれば、その数を変えて解き直す画面へ進める', async () => {
    const config = { compose: { constants: { 単価: [2, 3] }, unknowns: { 出力: { shape: [2] } } } }
    stubApi('/api', {
      jobs: [],
      bundle: true,
      runGate: null,
      run: { config },
      results: { composed: true, samples: [sample] },
    })
    renderAt(`/projects/p1/runs/${RUN_ID}`)
    const link = await screen.findByRole('link', { name: '数を変える' }, SLOW)
    expect(link).toHaveAttribute(
      'href',
      `/projects/p1/launch?${new URLSearchParams({ run: RUN_ID }).toString()}`,
    )
    // モデルの無い課題では, 学習に時間がかかると書かない
    expect(screen.queryByText(/モデルを学習し直す/)).not.toBeInTheDocument()
  })

  it('同じ式を解いた前の実験があれば、答えを並べて比べる画面へ進める', async () => {
    const solved = (price: number, formula = 'sum(単価 * 出力)') => ({
      config: { compose: { constants: { 単価: [2, price] }, terms: { 費用: { formula } } } },
    })
    const open = (other: Partial<RunDetail>) => {
      const state: ApiState = {
        jobs: [],
        bundle: true,
        runGate: null,
        run: solved(8),
        other,
        runs: [runOf(true), { ...runOf(true, OTHER_ID), ...other }],
        results: { composed: true, samples: [sample] },
      }
      const fetchMock = stubApi('/api', state)
      renderAt(`/projects/p1/runs/${RUN_ID}`)
      return fetchMock
    }
    const before = { started_at: '2025-12-31T00:00:00' }
    open({ ...solved(3), ...before })
    const query = new URLSearchParams([
      ['run', OTHER_ID],
      ['run', RUN_ID],
    ])
    expect(await screen.findByRole('link', { name: '前の答えと比べる' }, SLOW)).toHaveAttribute(
      'href',
      `/projects/p1/compare?${query.toString()}`,
    )
    cleanup()

    // 式の違う実験は, 前の答えとして出さない
    const fetchMock = open({ ...solved(3, 'max(単価 * 出力)'), ...before })
    expect(await screen.findByRole('link', { name: '数を変える' }, SLOW)).toBeInTheDocument()
    await waitFor(() =>
      expect(
        fetchMock.mock.calls.some(([input]) =>
          decodeURIComponent(String(input)).endsWith(OTHER_ID),
        ),
      ).toBe(true),
    )
    expect(screen.queryByRole('link', { name: /答え/ })).not.toBeInTheDocument()
  })

  it('変えられる数が無ければ、数を変える入口を出さない', async () => {
    stubApi('/api', {
      jobs: [],
      bundle: true,
      runGate: null,
      run: { config: { compose: { terms: { 近さ: { formula: 'mean(dist(p))' } } } } },
      results: { composed: true, samples: [sample] },
    })
    renderAt(`/projects/p1/runs/${RUN_ID}`)
    expect(
      await screen.findByRole('heading', { name: '学習で求めたもの' }, SLOW),
    ).toBeInTheDocument()
    expect(screen.queryByRole('link', { name: '数を変える' })).not.toBeInTheDocument()
  })

  it('式を組み立てていない実験には出さない', async () => {
    stubApi('/api', { jobs: [], bundle: true, runGate: null, results: { samples: [sample] } })
    renderAt(`/projects/p1/runs/${RUN_ID}`)
    expect(await screen.findByRole('button', { name: /詳しく見る/ }, SLOW)).toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: '学習で求めたもの' })).not.toBeInTheDocument()
  })
})
