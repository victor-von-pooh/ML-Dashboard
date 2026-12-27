import { cleanup, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { RunDetail } from '../../api/client'
import { StageApp } from '../../StageApp'

const SLOW = { timeout: 5000 }
const MIXED = /当たりとして数えたクラスが違う実験が混ざっています/
const MIXED_UNIT = /テスト用のずれを数えた値の単位が違う実験が混ざっています/

/** 損の合計と, 当たりとして数えたクラスを持つ実験の詳細 */
function detail(
  hour: number,
  positive: string | null,
  loss: number,
  name: string = 'demo',
): RunDetail {
  return {
    id: `${name}/2026-01-01/0${hour}-00-00`,
    name,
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

/** 比較の画面で shown の実験を開き, 評価の欄が出るまで待つ */
async function openCompare(shown = runs) {
  const query = shown.map((run) => `run=${encodeURIComponent(run.id)}`).join('&')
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

  it('名前の違う実験とは比べず, 同じ名前の中で違う実験だけにクラスを出す', async () => {
    runs = [detail(1, '1', 20), detail(2, '解約', 30, 'other')]
    const alone = await openCompare()
    expect(await alone.findAllByRole('row')).toHaveLength(3)
    expect(alone.queryByText(MIXED)).toBeNull()
    expect(alone.queryByText(/^当たりは/)).toBeNull()

    cleanup()
    runs = [...runs, detail(3, '2', 40)]
    const card = await openCompare()
    expect(await card.findByText(MIXED)).toBeInTheDocument()
    const rows = card.getAllByRole('row').slice(1)
    expect(within(rows[0]!).getByText('当たりは「1」')).toBeInTheDocument()
    expect(within(rows[1]!).queryByText(/^当たりは/)).toBeNull()
    expect(within(rows[2]!).getByText('当たりは「2」')).toBeInTheDocument()
  })

  it('同じクラスを数えた実験だけなら何も出さない', async () => {
    runs = [detail(1, '1', 20), detail(2, '1', 30), detail(3, null, 40)]
    const card = await openCompare()
    expect(await card.findAllByRole('row')).toHaveLength(4)
    expect(card.queryByText(MIXED)).toBeNull()
    expect(card.queryByText(/^当たりは/)).toBeNull()
  })
})

describe('比較の画面の, ずれを数えた値の単位', () => {
  /** 列ごとのずれと, 数えた値の単位を持つ実験の詳細 */
  function errors(
    hour: number,
    unit: string | null,
    mae: number,
    name?: string,
    target: string | null = null,
  ): RunDetail {
    const run = detail(hour, null, mae, name)
    return {
      ...run,
      best: { monitor: 'valid/mae', mode: 'min', epoch: 1, value: mae },
      target_unit: target === null ? null : { name: target, key: target, scales: [] },
      evaluations: {
        values: [{ evaluation: 'target_errors_test', column: 'mae', value: mae, diff: false }],
        guard: null,
        notice: null,
        positive: null,
        value_unit: unit === null ? null : { name: unit, key: unit, scales: [] },
      },
    } as unknown as RunDetail
  }

  it('違う単位で数えた実験を比べるときは, 評価の表に知らせと単位を出す', async () => {
    runs = [
      errors(1, '対数変換をかけた後の単位', 0.2),
      errors(2, '元の単位', 3000),
      errors(3, null, 5),
    ]
    const card = await openCompare()
    expect(await card.findByText(MIXED_UNIT)).toBeInTheDocument()
    expect(card.queryByText(MIXED)).toBeNull()
    const rows = card.getAllByRole('row').slice(1)
    expect(
      within(rows[0]!).getByText('テスト用のずれは対数変換をかけた後の単位'),
    ).toBeInTheDocument()
    expect(within(rows[1]!).getByText('テスト用のずれは元の単位')).toBeInTheDocument()
    expect(within(rows[2]!).getByText('テスト用のずれの単位は不明')).toBeInTheDocument()
  })

  it('同じ単位の実験だけか, 違うのが別の名前の実験だけなら何も出さない', async () => {
    runs = [
      errors(1, '元の単位', 3000),
      errors(2, '元の単位', 2800),
      errors(3, '標準化をかけた後の単位', 0.2, 'other'),
    ]
    const card = await openCompare()
    expect(await card.findAllByRole('row')).toHaveLength(4)
    expect(card.queryByText(MIXED_UNIT)).toBeNull()
    expect(card.queryByText(/^テスト用のずれは/)).toBeNull()
    expect(screen.queryByText(/大小を比べられません/)).toBeNull()
  })

  it('検証用の値の単位が違うときは, ベストと学習曲線を比べられないことと, 実験ごとの単位を出す', async () => {
    runs = [
      errors(1, '元の単位', 0.2, 'demo', '対数変換をかけた後の単位'),
      errors(2, '元の単位', 3000, 'demo', '元の単位'),
    ]
    const card = await openCompare()
    expect(card.queryByText(MIXED_UNIT)).toBeNull()
    const list = within(await screen.findByRole('region', { name: '実験' }, SLOW))
    expect(list.getByText(/大小を比べられません/)).toHaveTextContent(
      'テスト用のずれは元の単位でそろっているので、どの実験が良いかはテスト用の値で比べてください。',
    )
    expect(list.queryByText(/ベストは選んでいません/)).toBeNull()
    expect(list.getByText('対数変換をかけた後の単位')).toBeInTheDocument()
    expect(
      await screen.findByText(/^目的変数の単位が違う実験の曲線は、高さを比べられません/, {}, SLOW),
    ).toBeInTheDocument()
  })

  it('単位の分からない実験が混ざるときは, その実験の値と曲線を比べられないことを出す', async () => {
    runs = [errors(1, '元の単位', 3000, 'demo', '元の単位'), errors(2, null, 0.2, 'demo')]
    const card = await openCompare()
    expect(card.queryByText(MIXED_UNIT)).toBeNull()
    expect(card.getByText(/^テスト用のずれの単位が分からない実験が混ざっています/)).toBeVisible()
    const list = within(await screen.findByRole('region', { name: '実験' }, SLOW))
    expect(
      list.getByText(/^検証用の値の単位が分からない実験が混ざっています/),
    ).not.toHaveTextContent('ベスト')
    expect(list.getByText('単位は不明')).toBeInTheDocument()
    expect(
      await screen.findByText(/^目的変数の単位が分からない実験の曲線は/, {}, SLOW),
    ).toBeInTheDocument()
  })

  it('選んでいない実験からクラスを当てると分かれば, 検証用の値の単位は見ない', async () => {
    const compared = [errors(1, null, 0.3, 'demo', '元の単位'), errors(2, null, 0.2)]
    runs = [...compared, { ...errors(3, null, 0.1), target_kind: 'class' }]
    await openCompare(compared)
    const list = within(await screen.findByRole('region', { name: '実験' }, SLOW))
    await waitFor(() => expect(list.queryByText(/単位/)).toBeNull())
    expect(list.getAllByRole('row')).toHaveLength(3)
  })
})
