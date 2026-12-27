import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { RunParams } from '../../api/client'
import { StageApp } from '../../StageApp'

// 散布図は大きさのある画面が要るので, 点の数だけを出す
vi.mock('../../components/ScatterChart', () => ({
  ScatterChart: ({ points }: { points: unknown[] }) => <p>{`点 ${points.length} 個`}</p>,
}))

const SLOW = { timeout: 5000 }
const LOG = '対数変換をかけた後の単位'

/** 学習率と検証用の MAE とその単位, 元の単位で数えたテスト用の MAE を持つ実験 */
function run(
  hour: number,
  lr: number,
  mae: number,
  unit: string | null,
  test: number | null = null,
): RunParams {
  return {
    id: `demo/2026-01-01/0${hour}-00-00`,
    name: 'demo',
    started_at: `2026-01-01T0${hour}:00:00`,
    status: 'completed',
    best: { monitor: 'valid/mae', mode: 'min', epoch: 1, value: mae },
    final_metrics: {},
    params: { 'optimizer.lr': lr },
    evaluations:
      test === null
        ? []
        : [
            {
              evaluation: 'target_errors_test',
              column: 'mae',
              value: test,
              guard: false,
              diff: false,
              better: 'lower',
            },
          ],
    target_unit: unit === null ? null : { name: unit, key: unit, scales: [] },
    value_unit: test === null ? null : { name: '元の単位', key: '元の単位', scales: [] },
  }
}

let runs: RunParams[] = []

beforeEach(() => {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const path = String(input).split('?')[0]!
      if (path === '/api/projects/p1/params') return Response.json(runs)
      return Response.json({ detail: 'not found' }, { status: 404 })
    }),
  )
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  window.history.pushState({}, '', '/')
})

function openAnalysis() {
  window.history.pushState({}, '', '/projects/p1/analysis')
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

/** 「値ごとの結果」の表の, 値と最良の値 */
async function results() {
  const card = within(await screen.findByRole('region', { name: '値ごとの結果' }, SLOW))
  return card
    .getAllByRole('row')
    .slice(1)
    .map((row) =>
      within(row)
        .getAllByRole('cell')
        .slice(0, 3)
        .map((cell) => cell.textContent),
    )
}

it('検証用の値の単位が違う実験は混ぜずに, 選んだ単位の実験だけで比べる', async () => {
  runs = [
    run(5, 0.1, 0.2, LOG),
    run(4, 0.01, 0.3, LOG),
    run(3, 0.1, 500, '元の単位'),
    run(2, 0.01, 400, '元の単位'),
    run(1, 0.001, 600, '元の単位'),
  ]
  openAnalysis()
  expect(await results()).toEqual([
    ['0.01', '1', '400'],
    ['0.1', '1', '500'],
    ['0.001', '1', '600'],
  ])
  expect(screen.getByText('点 3 個')).toBeInTheDocument()
  const units = screen.getByLabelText('目的変数の単位')
  expect(within(units).getAllByRole('option')).toHaveLength(2)
  fireEvent.change(units, { target: { value: LOG } })
  expect((await results()).map((row) => row[0])).toEqual(['0.1', '0.01'])
})

it('単位の分からない実験が一番多くても, 選ぶ前は出さず, 選んでも最も良い実験を示さない', async () => {
  runs = [
    run(5, 0.1, 0.2, null),
    run(4, 0.01, 0.3, null, 300),
    run(3, 0.001, 0.1, null),
    run(2, 0.1, 500, '元の単位', 450),
    run(1, 0.01, 400, '元の単位'),
  ]
  openAnalysis()
  expect(await results()).toHaveLength(2)
  const units = screen.getByLabelText('目的変数の単位')
  const [, unknown] = within(units).getAllByRole('option')
  expect(unknown).toHaveTextContent('単位が分からない実験 (3 件)')
  fireEvent.change(units, { target: { value: (unknown as HTMLOptionElement).value } })
  expect(await screen.findByText('単位が分からないので比べられません')).toBeInTheDocument()
  expect(screen.queryByText(/^点 /)).toBeNull()
  expect(screen.queryByRole('region', { name: '値ごとの結果' })).toBeNull()
  // 結果と単位の欄は残し, ほかの組や値に替えられるようにする
  expect(screen.getByLabelText('縦軸: 結果')).toBeInTheDocument()
  expect(screen.getByLabelText('目的変数の単位')).toBeInTheDocument()
})

it('単位が同じなら, 単位の欄を出さずに全ての実験で比べる', async () => {
  runs = [run(2, 0.1, 500, '元の単位'), run(1, 0.01, 400, '元の単位')]
  openAnalysis()
  expect(await results()).toHaveLength(2)
  expect(screen.queryByLabelText('目的変数の単位')).toBeNull()
})

it('単位で分けて比べられる項目が無くなっても, 結果の欄からテスト用の値に替えて比べられる', async () => {
  runs = [run(2, 0.1, 0.2, LOG, 450), run(1, 0.01, 500, '元の単位', 480)]
  openAnalysis()
  expect(await screen.findByText('比べられる項目がありません', {}, SLOW)).toBeInTheDocument()
  const metric = screen.getByLabelText('縦軸: 結果')
  const shared = within(metric).getByRole('option', { name: /^評価 target_errors_test:mae/ })
  expect(
    screen.getByText(/^目的変数の単位が違う実験の値は大小を比べられないので/),
  ).toHaveTextContent(
    `縦軸を「${shared.textContent}」にすると、単位がそろうので分けずに比べられます。`,
  )
  fireEvent.change(metric, { target: { value: (shared as HTMLOptionElement).value } })
  expect(await results()).toEqual([
    ['0.1', '1', '450'],
    ['0.01', '1', '480'],
  ])
  expect(screen.queryByLabelText('目的変数の単位')).toBeNull()
})

it('テスト用の値でも比べられなければ, 替えるようには勧めない', async () => {
  runs = [run(2, 0.1, 0.2, LOG, 450), run(1, 0.01, 500, '元の単位')]
  openAnalysis()
  expect(
    await screen.findByText(/^目的変数の単位が違う実験の値は大小を比べられないので/, {}, SLOW),
  ).not.toHaveTextContent('縦軸を')
})
