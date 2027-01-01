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
  dataset_unused: false,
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
  return { level, title: level, columns: [], recorded, measure: 'metric', unit: '行' }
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

/** 単位の名前から単位を作る (同じ名前なら同じ単位) */
function unitOf(name: string | null) {
  return name === null ? null : { name, key: name, scales: [] }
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

function renderProject(query = '') {
  window.history.pushState({}, '', `/projects/p1${query}`)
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

/** 一覧と比較に出すテスト用のずれ (値の無い実験は空) */
const ERRORS = [
  { evaluation: 'target_errors_test', column: 'mae', value: 1, guard: false, diff: false },
]

const SLOW = { timeout: 5000 }

/** 「詳しく見る」のボタン (見出しの行) */
function detailsToggle() {
  return screen.findByRole('button', { name: /^詳しく見る/ }, SLOW)
}

/** 「詳しく見る」を開く (開いていればそのまま) */
async function openDetails() {
  const toggle = await detailsToggle()
  if (toggle.getAttribute('aria-expanded') === 'false') fireEvent.click(toggle)
}

describe('当たりとして数えたクラスの違う実験', () => {
  const MIXED = /当たりとして数えたクラスが違う実験が混ざっています/
  const counted = (positive: string | null) => ({ values: [], guard: null, notice: null, positive })

  it('違うクラスを数えた実験が並ぶときは, 知らせと実験ごとのクラスを出す', async () => {
    runs = [
      run(3, { evaluations: counted('1') }),
      run(2, { evaluations: counted('2') }),
      run(1, { evaluations: counted(null) }),
    ]
    renderProject()
    const rows = within(await screen.findByRole('table', {}, SLOW))
      .getAllByRole('row')
      .slice(1)
    expect(screen.getByText(MIXED)).toBeInTheDocument()
    expect(within(rows[0]!).getByText('当たりは「1」')).toBeInTheDocument()
    expect(within(rows[1]!).getByText('当たりは「2」')).toBeInTheDocument()
    expect(within(rows[2]!).queryByText(/^当たりは/)).toBeNull()
  })

  it('名前の違う実験とは比べず, 同じ名前の中で違う実験だけにクラスを出す', async () => {
    // 別の問題の実験 (当たりは「解約」) が並んでいるだけでは出さない
    runs = [
      run(2, { evaluations: counted('1') }),
      run(1, { name: 'other', evaluations: counted('解約') }),
    ]
    renderProject()
    await screen.findByRole('table', {}, SLOW)
    expect(screen.queryByText(MIXED)).toBeNull()
    expect(screen.queryByText(/^当たりは/)).toBeNull()

    cleanup()
    runs = [run(3, { evaluations: counted('2') }), ...runs]
    renderProject()
    const rows = within(await screen.findByRole('table', {}, SLOW))
      .getAllByRole('row')
      .slice(1)
    expect(screen.getByText(MIXED)).toBeInTheDocument()
    expect(within(rows[0]!).getByText('当たりは「2」')).toBeInTheDocument()
    expect(within(rows[1]!).getByText('当たりは「1」')).toBeInTheDocument()
    expect(within(rows[2]!).queryByText(/^当たりは/)).toBeNull()
  })

  it('数えたクラスが同じか, 1 つしか分からないときは何も出さない', async () => {
    runs = [
      run(4, { evaluations: counted('2') }),
      run(3, { evaluations: counted('2') }),
      run(2, { evaluations: counted(null) }),
      run(1),
    ]
    renderProject()
    await screen.findByRole('table', {}, SLOW)
    expect(screen.queryByText(MIXED)).toBeNull()
    expect(screen.queryByText(/^当たりは/)).toBeNull()
  })
})

describe('ずれを数えた値の単位の違う実験', () => {
  const MIXED = /テスト用のずれを数えた値の単位が違う実験が混ざっています/
  const counted = (unit: string | null, values = ERRORS) => ({
    values,
    guard: null,
    notice: null,
    positive: null,
    value_unit: unitOf(unit),
  })

  it('違う単位で数えた実験が並ぶときは, 知らせと実験ごとの単位を出す', async () => {
    runs = [
      run(4, { evaluations: counted('元の単位') }),
      run(3, { evaluations: counted('対数変換をかけた後の単位') }),
      run(2, { evaluations: counted(null) }),
      run(1, { evaluations: counted(null, []) }),
      run(0, { name: 'other', evaluations: counted('標準化をかけた後の単位') }),
    ]
    renderProject()
    const rows = within(await screen.findByRole('table', {}, SLOW))
      .getAllByRole('row')
      .slice(1)
    expect(screen.getByText(MIXED)).toBeInTheDocument()
    expect(within(rows[0]!).getByText('テスト用のずれは元の単位')).toBeInTheDocument()
    expect(
      within(rows[1]!).getByText('テスト用のずれは対数変換をかけた後の単位'),
    ).toBeInTheDocument()
    expect(within(rows[2]!).getByText('テスト用のずれの単位は不明')).toBeInTheDocument()
    expect(within(rows[3]!).queryByText(/^テスト用のずれ/)).toBeNull()
    expect(within(rows[4]!).queryByText(/^テスト用のずれ/)).toBeNull()
  })

  it('単位の分からない実験だけが混ざるときも, その実験は比べられないと伝える', async () => {
    const lost = '「テスト用のずれの単位は不明」の実験どうしは'
    runs = [run(3, { evaluations: counted('元の単位') }), run(2, { evaluations: counted(null) })]
    renderProject()
    const note = /^テスト用のずれの単位が分からない実験が混ざっています/
    expect(await screen.findByText(note, {}, SLOW)).not.toHaveTextContent(lost)
    expect(screen.getByText('テスト用のずれの単位は不明')).toBeInTheDocument()
    expect(screen.queryByText(MIXED)).toBeNull()

    // 不明の実験が 2 つ以上あれば, 不明どうしも比べられないと伝える
    cleanup()
    runs = [...runs, run(1, { evaluations: counted(null) })]
    renderProject()
    expect(await screen.findByText(note, {}, SLOW)).toHaveTextContent(lost)
  })

  it('単位が同じか, 名前の違う実験とだけ違うときは何も出さない', async () => {
    runs = [
      run(3, { evaluations: counted('元の単位') }),
      run(2, { evaluations: counted('元の単位') }),
      run(1, { name: 'other', evaluations: counted('標準化をかけた後の単位') }),
    ]
    renderProject()
    await screen.findByRole('table', {}, SLOW)
    expect(screen.queryByText(MIXED)).toBeNull()
    expect(screen.queryByText(/^テスト用のずれは/)).toBeNull()
  })
})

describe('検証用の値の単位の違う実験', () => {
  const NOTE = /が違う実験が混ざっています。検証用の値と学習曲線は前処理の後の単位なので/
  const UNKNOWN = /^検証用の値の単位が分からない実験が混ざっています/
  const LOG = '対数変換をかけた後の単位'
  /**
   * 学習した実験 (検証用の値は target の単位, テスト用のずれは test の単位で, undefined なら
   * テスト用のずれが無い)
   */
  const trained = (
    target: string | null,
    test: string | null | undefined,
    value: number,
  ): Partial<RunSummary> => ({
    best: { monitor: 'valid/mae', mode: 'min' as const, epoch: 2, value },
    target_unit: unitOf(target),
    evaluations: {
      values: test === undefined ? [] : ERRORS,
      guard: null,
      notice: null,
      positive: null,
      value_unit: unitOf(test ?? null),
    },
  })
  const side = async () =>
    within(
      await screen.findByRole('complementary', { name: 'このプロジェクトの要点' }, SLOW),
    ).getByText('ベスト').nextElementSibling

  it('ベストを選ばずに理由を出し, テスト用のずれで比べるように案内する', async () => {
    runs = [
      run(3, trained(LOG, '元の単位', 0.27)),
      run(2, trained('元の単位', '元の単位', 500)),
      run(1, trained(null, undefined, 0.2)),
    ]
    renderProject()
    const rows = within(await screen.findByRole('table', {}, SLOW))
      .getAllByRole('row')
      .slice(1)
    const note = screen.getByText(NOTE)
    expect(note).toHaveTextContent('ベストは選んでいません。')
    expect(note).toHaveTextContent(
      'テスト用のずれは元の単位でそろっているので、どの実験が良いかはテスト用の値で比べてください。',
    )
    expect(screen.queryByLabelText('同じ名前の実験のベスト')).toBeNull()
    expect(within(rows[0]!).getByText(LOG)).toBeInTheDocument()
    expect(within(rows[1]!).getByText('元の単位')).toBeInTheDocument()
    expect(within(rows[2]!).getByText('単位は不明')).toBeInTheDocument()
    expect(await side()).toHaveTextContent('選んでいません')
    // テスト用のずれの単位はそろっているので, その知らせは出さない
    expect(screen.queryByText(/テスト用のずれを数えた値の単位が違う/)).toBeNull()
  })

  it('前と今のテンプレートの実験が混ざるときは, 前処理でなくバッジの単位が同じ実験どうしを勧める', async () => {
    runs = [
      run(4, trained('元の単位', '元の単位', 480)),
      run(3, trained(LOG, '元の単位', 0.27)),
      run(2, trained('元の単位', '元の単位', 500)),
      run(1, trained(LOG, LOG, 0.28)),
    ]
    renderProject()
    const rows = within(await screen.findByRole('table', {}, SLOW))
      .getAllByRole('row')
      .slice(1)
    expect(screen.getByText(NOTE)).toHaveTextContent(
      'テスト用のずれも実験によって単位が違うので、「テスト用のずれは〜」のバッジが同じ実験どうしを、テスト用の値で比べてください。',
    )
    for (const row of rows.slice(0, 3)) {
      expect(within(row).getByText('テスト用のずれは元の単位')).toBeInTheDocument()
    }
    expect(within(rows[3]!).getByText(`テスト用のずれは${LOG}`)).toBeInTheDocument()
    expect(screen.queryByText(/テスト用のずれを数えた値の単位が違う/)).toBeNull()
  })

  it('標準偏差だけが違うときは, 前処理が違うとは言わずに, 標準偏差を行ごとに出す', async () => {
    const scaled = (index: number, scale: number) => {
      const extra = trained('標準化をかけた後の単位', '元の単位', 0.4)
      const unit = { ...extra.target_unit!, scales: [scale], scale_name: '標準偏差' }
      return run(index, { ...extra, target_unit: unit })
    }
    runs = [scaled(3, 2012), scaled(2, 2020), scaled(1, 3145)]
    renderProject()
    const rows = within(await screen.findByRole('table', {}, SLOW))
      .getAllByRole('row')
      .slice(1)
    expect(screen.queryByText(NOTE)).toBeNull()
    expect(
      screen.getByText(/^目的変数の前処理に使った標準偏差が違う実験が混ざっています/),
    ).toHaveTextContent('そのため、ベストは選んでいません。')
    const unit = '標準化をかけた後の単位'
    expect(within(rows[0]!).getByText(`${unit} (標準偏差 約 2020)`)).toBeInTheDocument()
    expect(within(rows[1]!).getByText(`${unit} (標準偏差 約 2020)`)).toBeInTheDocument()
    expect(within(rows[2]!).getByText(`${unit} (標準偏差 約 3150)`)).toBeInTheDocument()

    cleanup()
    runs = runs.slice(0, 2)
    renderProject()
    await screen.findByRole('table', {}, SLOW)
    expect(screen.queryByText(/標準偏差/)).toBeNull()
    expect(await side()).toHaveTextContent('0.4')
  })

  it('理由の違う名前が並ぶときは, 名前を添えて分けて伝える', async () => {
    runs = [
      run(4, trained(LOG, undefined, 0.27)),
      run(3, trained('元の単位', undefined, 500)),
      run(2, { ...trained('元の単位', undefined, 500), name: 'other' }),
      run(1, { ...trained(null, undefined, 0.2), name: 'other' }),
    ]
    renderProject()
    const first = await screen.findByText(/^「demo」の実験: 目的変数にかけた前処理/, {}, SLOW)
    expect(first).toHaveTextContent('そのため、ベストは選んでいません。')
    const second = screen.getByText(/^「other」の実験: 検証用の値の単位が分からない/)
    expect(second).not.toHaveTextContent('ベスト')
  })

  it('絞り込んで同じ単位の実験だけになっても, ベストを選ばない理由は出したままにする', async () => {
    runs = [
      run(3, { ...trained(LOG, '元の単位', 0.27), status: 'stopped' }),
      run(2, trained('元の単位', '元の単位', 500)),
      // 隠れている別の名前の実験のことは出さない
      run(1, { ...trained(LOG, undefined, 0.3), name: 'other', status: 'stopped' }),
      run(0, { ...trained('元の単位', undefined, 500), name: 'other', status: 'stopped' }),
    ]
    renderProject('?status=completed')
    expect(await screen.findByText(NOTE, {}, SLOW)).not.toHaveTextContent('の実験: ')
    expect(await side()).toHaveTextContent('選んでいません')
  })

  it('単位の分からない実験だけが混ざるときは, 除いてベストを選び, その行に印を付ける', async () => {
    runs = [
      run(3, trained('元の単位', '元の単位', 480)),
      run(2, trained('元の単位', '元の単位', 500)),
      run(1, trained(null, null, 0.2)),
    ]
    renderProject()
    const rows = within(await screen.findByRole('table', {}, SLOW))
      .getAllByRole('row')
      .slice(1)
    expect(within(rows[0]!).getByLabelText('同じ名前の実験のベスト')).toBeInTheDocument()
    expect(screen.queryByText(NOTE)).toBeNull()
    expect(screen.getByText(UNKNOWN)).toHaveTextContent(
      'ベストは、単位の分かる実験から選んでいます。',
    )
    expect(within(rows[2]!).getByText('単位は不明')).toBeInTheDocument()
    expect(within(rows[2]!).getByText('テスト用のずれの単位は不明')).toBeInTheDocument()
    expect(await side()).toHaveTextContent(
      '検証用の値の単位が分からない実験 1 件を除いて選びました。',
    )

    cleanup()
    runs = runs.slice(0, 2)
    renderProject()
    await screen.findByRole('table', {}, SLOW)
    expect(screen.queryByText(UNKNOWN)).toBeNull()
    expect(screen.queryByText('元の単位')).toBeNull()
  })
})

describe('途中で止めた実験だけに単位が付いている分類', () => {
  const at = (index: number, value: number, extra: Partial<RunSummary>) =>
    run(index, { best: { monitor: 'valid/loss', mode: 'min', epoch: 2, value }, ...extra })

  it.each(['', '?status=stopped'])(
    '一覧を「%s」で絞り込んでも, 単位を見ずに選ぶ',
    async (search) => {
      runs = [
        at(3, 0.9, { status: 'stopped', target_unit: unitOf('元の単位') }),
        at(2, 0.8, { status: 'stopped' }),
        at(1, 0.2, { target_kind: 'class' }),
      ]
      renderProject(search)
      await screen.findByRole('table', {}, SLOW)
      const side = screen.getByRole('complementary', { name: 'このプロジェクトの要点' })
      expect(within(side).getByText('ベスト').nextElementSibling).toHaveTextContent('0.2')
      expect(screen.queryByText(/単位/)).toBeNull()
    },
  )
})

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

  it('良し悪しを決めない実験は,「判定できない」のバッジでなく, 比べた結果の見出しを出す', async () => {
    const told = '学習の前より良い値になりました'
    runs = [
      run(2, { verdict: { ...verdict('unknown'), title: told, text: '比べた文。', reason: null } }),
      run(1, { verdict: { ...verdict('unclear'), title: '守れていない条件があります' } }),
    ]
    renderProject()
    const table = await screen.findByRole('table', {}, SLOW)
    const rows = within(table).getAllByRole('row').slice(1)
    const cell = within(rows[0]!).getAllByRole('cell')[0]!
    expect(cell).toHaveTextContent(`学習の評価: ${told}`)
    expect(cell).not.toHaveTextContent('判定できない')
    expect(within(rows[1]!).getAllByRole('cell')[0]).toHaveTextContent('学習の評価: 注意')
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
    const best = await within(side).findByText('検証用の loss (demo)', {}, SLOW)
    expect(best).toHaveAttribute('title', '記録の名前: valid/loss')
    expect(within(side).queryByText(/valid\/loss/)).toBeNull()
  })

  it('実験が 5 件までなら絞り込みの欄を出さない', async () => {
    runs = [5, 4, 3, 2, 1].map((index) => run(index))
    renderProject()
    await screen.findByRole('table', {}, SLOW)
    expect(await detailsToggle()).toHaveAccessibleName(
      '詳しく見る、プロジェクトの場所、分析と追加の依存の画面',
    )
    await openDetails()
    expect(screen.queryByRole('textbox', { name: '実験を絞り込む' })).toBeNull()
    expect(screen.queryByRole('group', { name: '状態で絞り込む' })).toBeNull()
  })

  it('実験が 6 件以上なら絞り込みの欄を出す', async () => {
    runs = [6, 5, 4, 3, 2, 1].map((index) => run(index))
    renderProject()
    await screen.findByRole('table', {}, SLOW)
    await openDetails()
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
    await openDetails()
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

describe('実験の一覧の 3 つの欄', () => {
  it('① に準備, 実験の表, 学習を起動, これまでの結果を並べ, 絞り込みと場所は「詳しく見る」にたたむ', async () => {
    runs = [6, 5, 4, 3, 2, 1].map((index) => run(index))
    renderProject()
    const table = await screen.findByRole('table', {}, SLOW)
    expect(within(table).getAllByRole('checkbox')).toHaveLength(6)
    expect(screen.getByRole('link', { name: '学習を起動' })).toBeVisible()
    expect(
      await screen.findByRole('complementary', { name: 'このプロジェクトの要点' }, SLOW),
    ).toHaveTextContent('これまでの結果')
    // ② は無い (学習の設定は学習の起動の画面の「調整する」で変える)
    expect(screen.queryByRole('button', { name: /^調整する/ })).toBeNull()
    const toggle = await detailsToggle()
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    // 中に何があるかを, たたんだ見出しの行に出す
    expect(toggle).toHaveAccessibleName(
      '詳しく見る、絞り込み、プロジェクトの場所、分析と追加の依存の画面',
    )
    // たたんだ中身は開くまで描かない
    expect(screen.queryByRole('textbox', { name: '実験を絞り込む' })).toBeNull()
    expect(screen.queryByRole('heading', { name: 'プロジェクトの場所' })).toBeNull()
    expect(screen.queryByRole('link', { name: '分析' })).toBeNull()
    fireEvent.click(toggle)
    expect(screen.getByRole('textbox', { name: '実験を絞り込む' })).toBeVisible()
    expect(screen.getByRole('heading', { name: 'プロジェクトの場所' })).toBeVisible()
    expect(screen.getByRole('link', { name: '分析' })).toBeVisible()
    expect(screen.getByRole('link', { name: '追加の依存' })).toBeVisible()
  })

  it('たたんだ欄の中に緑のボタンを置かない', async () => {
    runs = [6, 5, 4, 3, 2, 1].map((index) => run(index))
    renderProject()
    await screen.findByRole('table', {}, SLOW)
    const toggle = await detailsToggle()
    fireEvent.click(toggle)
    const panel = document.getElementById(toggle.getAttribute('aria-controls')!)!
    expect(within(panel).getByRole('link', { name: '分析' })).toBeVisible()
    expect(panel.querySelectorAll('.bg-primary-bg')).toHaveLength(0)
  })

  it('URL で絞り込んで開くと「詳しく見る」を開いて始め, ① の「絞り込みを外す」で全ての実験に戻す', async () => {
    runs = [run(3, { status: 'running', verdict: null }), run(2), run(1)]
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
    const table = await screen.findByRole('table', {}, SLOW)
    expect(within(table).getAllByRole('checkbox')).toHaveLength(1)
    expect(await detailsToggle()).toHaveAttribute('aria-expanded', 'true')
    expect(screen.getByText(/^絞り込んでいます \(1 \/ 3 件\)/)).toBeVisible()
    fireEvent.click(screen.getByRole('button', { name: '絞り込みを外す' }))
    await vi.waitFor(() =>
      expect(within(screen.getByRole('table')).getAllByRole('checkbox')).toHaveLength(3),
    )
    expect(screen.queryByRole('button', { name: '絞り込みを外す' })).toBeNull()
    expect(window.location.search).toBe('')
  })

  it('打ちかけの検索の文字も「絞り込みを外す」で消し, URL に書き戻さない', async () => {
    runs = [6, 5, 4, 3, 2, 1].map((index) => run(index))
    renderProject()
    await screen.findByRole('table', {}, SLOW)
    await openDetails()
    const search = screen.getByRole('textbox', { name: '実験を絞り込む' })
    fireEvent.change(search, { target: { value: 'zzz' } })
    // URL に書く前 (打ち終えるのを待つ間) でも, ① に絞り込んでいることが出る
    fireEvent.click(await screen.findByRole('button', { name: '絞り込みを外す' }))
    expect(search).toHaveValue('')
    await new Promise((resolve) => setTimeout(resolve, 600))
    expect(search).toHaveValue('')
    expect(window.location.search).toBe('')
    expect(within(screen.getByRole('table')).getAllByRole('checkbox')).toHaveLength(6)
  })
})
