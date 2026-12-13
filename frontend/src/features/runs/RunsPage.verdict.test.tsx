import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { RunSummary, Verdict } from '../../api/client'
import { StageApp } from '../../StageApp'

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

const READINESS = {
  dataset: { key: 'data.dataset', value: 'data', path: '/work/demo/data', exists: true },
  model_spec: null,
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
  ready: true,
}

/** 判定の段階ごとの判定 */
function verdict(level: Verdict['level'], recorded = true): Verdict {
  return { level, title: level, columns: [], recorded }
}

/** 実験の概要 (index が大きいほど新しい) */
function run(index: number, extra: Partial<RunSummary> = {}): RunSummary {
  return {
    id: `demo/2026-01-01/0${index}-00-00`,
    name: 'demo',
    started_at: `2026-01-01T0${index}:00:00`,
    status: 'completed',
    epochs: 3,
    planned_epochs: 3,
    best: { monitor: 'valid/loss', mode: 'min', epoch: 2, value: 1 - index / 10 },
    duration_sec: 1,
    early_stopped_epoch: null,
    diff: {},
    final_metrics: {},
    progress: null,
    error: null,
    verdict: verdict('good'),
    ...extra,
  } as RunSummary
}

let runs: RunSummary[] = []

beforeEach(() => {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const path = decodeURIComponent(
        String(input)
          .split('?')[0]!
          .replace(/^\/api/, ''),
      )
      if (path === '/projects/p1/readiness') return Response.json(READINESS)
      if (path === '/projects/p1/environment') return Response.json(null)
      if (path === '/projects/p1/runs') return Response.json(runs)
      if (path === '/projects/p1/notes') return Response.json({})
      if (path === '/projects/p1') return Response.json(PROJECT)
      if (path === '/projects') return Response.json([PROJECT])
      if (path === '/batches' || path === '/jobs') return Response.json([])
      return Response.json({ detail: 'not found' }, { status: 404 })
    }),
  )
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  window.history.pushState({}, '', '/')
})

function renderProject() {
  window.history.pushState({}, '', '/projects/p1')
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
}

const SLOW = { timeout: 5000 }

describe('実験の一覧の判定と絞り込み', () => {
  it('表の左端の学習の評価の列に良し悪しのバッジを出し, 完了していない実験は「-」にする', async () => {
    runs = [
      run(3, { status: 'running', verdict: null }),
      run(2, { verdict: verdict('bad') }),
      run(1, { verdict: verdict('unclear') }),
    ]
    renderProject()
    const table = await screen.findByRole('table', {}, SLOW)
    const heads = within(table).getAllByRole('columnheader')
    expect(heads[0]).toHaveTextContent('学習の評価')
    const rows = within(table).getAllByRole('row').slice(1)
    expect(within(rows[0]!).getAllByRole('cell')[0]).toHaveTextContent('判定なし')
    expect(within(rows[1]!).getAllByRole('cell')[0]).toHaveTextContent('学習の評価: 失敗')
    expect(within(rows[2]!).getAllByRole('cell')[0]).toHaveTextContent('学習の評価: 注意')
  })

  it('判定に使う評価を記録していない実験は, 灰のバッジでなく「-」にし, 読み上げで「評価の記録がありません」と言う', async () => {
    runs = [
      run(3, { verdict: verdict('unknown', false) }),
      run(2, { verdict: verdict('unknown') }),
      run(1, { verdict: verdict('good') }),
    ]
    renderProject()
    const table = await screen.findByRole('table', {}, SLOW)
    const rows = within(table).getAllByRole('row').slice(1)
    const missing = within(rows[0]!).getAllByRole('cell')[0]!
    expect(missing).toHaveTextContent('評価の記録がありません')
    expect(missing).not.toHaveTextContent('判定できない')
    // 記録はあるが判定できない実験は, 直す物があるので灰のバッジのまま
    expect(within(rows[1]!).getAllByRole('cell')[0]).toHaveTextContent('学習の評価: 判定できない')
    expect(within(rows[2]!).getAllByRole('cell')[0]).toHaveTextContent('学習の評価: 良い')
  })

  it('ベストの実験が評価を記録していなければ, 右の欄に判定のバッジを出さない', async () => {
    runs = [run(2, { verdict: verdict('unknown', false) }), run(1, { verdict: verdict('good') })]
    renderProject()
    const side = await screen.findByRole('complementary', { name: 'このプロジェクトの要点' }, SLOW)
    expect(await within(side).findByText('0.8', {}, SLOW)).toBeVisible()
    expect(within(side).queryByText(/^学習の評価/)).toBeNull()
  })

  it('右の欄のベストの値の横に, その実験の判定のバッジを出す', async () => {
    runs = [run(2, { verdict: verdict('unclear') }), run(1, { verdict: verdict('good') })]
    renderProject()
    const side = await screen.findByRole('complementary', { name: 'このプロジェクトの要点' }, SLOW)
    // valid/loss は小さい方が良いので, ベストは新しい方の実験 (0.8)
    expect(await within(side).findByText('0.8', {}, SLOW)).toBeVisible()
    expect(within(side).getByText('学習の評価: 注意')).toBeVisible()
  })

  it('右の欄のベストは, 監視する指標を名前の表の名前で出す', async () => {
    runs = [run(2), run(1)]
    renderProject()
    const side = await screen.findByRole('complementary', { name: 'このプロジェクトの要点' }, SLOW)
    const best = await within(side).findByText('検証の loss (demo)', {}, SLOW)
    expect(best).toHaveAttribute('title', '記録の名前: valid/loss')
    expect(within(side).queryByText(/valid\/loss/)).toBeNull()
  })

  it('実験が 5 件までなら絞り込みの欄を出さない', async () => {
    runs = [5, 4, 3, 2, 1].map((index) => run(index))
    renderProject()
    await screen.findByRole('table', {}, SLOW)
    expect(screen.queryByRole('textbox', { name: '実験を絞り込む' })).toBeNull()
    expect(screen.queryByRole('group', { name: '状態で絞り込む' })).toBeNull()
  })

  it('実験が 6 件以上なら絞り込みの欄を出す', async () => {
    runs = [6, 5, 4, 3, 2, 1].map((index) => run(index))
    renderProject()
    await screen.findByRole('table', {}, SLOW)
    expect(screen.getByRole('textbox', { name: '実験を絞り込む' })).toBeVisible()
    expect(screen.getByRole('group', { name: '状態で絞り込む' })).toBeVisible()
  })

  it('6 件以上なら状態のチップを押して完了した実験だけに絞り込める', async () => {
    runs = [
      run(6, { status: 'running', verdict: null }),
      ...[5, 4, 3, 2, 1].map((index) => run(index)),
    ]
    renderProject()
    const table = await screen.findByRole('table', {}, SLOW)
    expect(within(table).getAllByRole('checkbox')).toHaveLength(6)
    const group = screen.getByRole('group', { name: '状態で絞り込む' })
    fireEvent.click(within(group).getByRole('button', { name: /^完了/ }))
    expect(within(group).getByRole('button', { name: /^完了/ })).toHaveAttribute(
      'aria-pressed',
      'true',
    )
    await vi.waitFor(() =>
      expect(within(screen.getByRole('table')).getAllByRole('checkbox')).toHaveLength(5),
    )
  })

  it('5 件まででも, URL で絞り込んでいれば欄を出す (外せるように)', async () => {
    runs = [2, 1].map((index) => run(index))
    window.history.pushState({}, '', '/projects/p1?status=running')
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
    expect(await screen.findByRole('group', { name: '状態で絞り込む' }, SLOW)).toBeVisible()
  })
})
