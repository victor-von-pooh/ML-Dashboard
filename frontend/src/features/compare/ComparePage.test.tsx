import { cleanup, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { RunDetail } from '../../api/client'
import { StageApp } from '../../StageApp'

const SLOW = { timeout: 5000 }
const MIXED = /当たりとして数えたクラスが違う実験が混ざっています/

/** 損の合計と, 当たりとして数えたクラスを持つ実験の詳細 */
function detail(hour: number, positive: string | null, loss: number): RunDetail {
  return {
    id: `demo/2026-01-01/0${hour}-00-00`,
    name: 'demo',
    started_at: `2026-01-01T0${hour}:00:00`,
    status: 'completed',
    epochs: 1,
    planned_epochs: 1,
    best: null,
    duration_sec: 1,
    early_stopped_epoch: null,
    diff: {},
    final_metrics: {},
    progress: null,
    error: null,
    config: {},
    files: [],
    evaluations: {
      values: [{ evaluation: 'decision_test', column: 'value', value: loss, diff: false }],
      guard: null,
      notice: null,
      positive,
    },
  } as unknown as RunDetail
}

let runs: RunDetail[] = []

beforeEach(() => {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const path = decodeURIComponent(
        String(input)
          .split('?')[0]!
          .replace(/^\/api/, ''),
      )
      if (path === '/projects/p1/runs') return Response.json(runs)
      if (path === '/projects/p1/notes') return Response.json({})
      if (path.endsWith('/history')) return Response.json({ columns: ['epoch'], rows: [] })
      const run = runs.find((item) => path === `/projects/p1/runs/${item.id}`)
      if (run) return Response.json(run)
      return Response.json({ detail: 'not found' }, { status: 404 })
    }),
  )
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  window.history.pushState({}, '', '/')
})

/** 比較の画面を開き, 評価の欄が出るまで待つ */
async function openCompare() {
  const query = runs.map((run) => `run=${encodeURIComponent(run.id)}`).join('&')
  window.history.pushState({}, '', `/projects/p1/compare?${query}`)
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
  return within(await screen.findByRole('region', { name: /^テスト用の評価/ }, SLOW))
}

describe('比較の画面の, 当たりとして数えたクラス', () => {
  it('違うクラスを数えた実験を比べるときは, 評価の表に知らせとクラスを出す', async () => {
    runs = [detail(1, '2', 20), detail(2, '1', 30)]
    const card = await openCompare()
    expect(await card.findByText(MIXED)).toBeInTheDocument()
    const rows = card.getAllByRole('row').slice(1)
    expect(within(rows[0]!).getByText('当たりは「2」')).toBeInTheDocument()
    expect(within(rows[1]!).getByText('当たりは「1」')).toBeInTheDocument()
  })

  it('同じクラスを数えた実験だけなら何も出さない', async () => {
    runs = [detail(1, '1', 20), detail(2, '1', 30), detail(3, null, 40)]
    const card = await openCompare()
    expect(await card.findAllByRole('row')).toHaveLength(4)
    expect(card.queryByText(MIXED)).toBeNull()
    expect(card.queryByText(/^当たりは/)).toBeNull()
  })
})
