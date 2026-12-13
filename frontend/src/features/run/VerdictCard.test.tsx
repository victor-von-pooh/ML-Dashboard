import { cleanup, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it } from 'vitest'
import type { Verdict } from '../../api/client'
import { VerdictCard } from './VerdictCard'

afterEach(cleanup)

type ColumnVerdict = Verdict['columns'][number]

/** 列ごとの判定 (傘の課題の 1 段目の数) */
function columnOf(overrides: Partial<ColumnVerdict>): ColumnVerdict {
  return {
    column: 'temp_mean',
    metric: 'mae',
    metric_name: 'MAE',
    value: 2.514,
    trivial_name: '今のやり方 (3 日後も前の日と同じと答える)',
    trivial_value: 2.442,
    skill: -0.029,
    level: 'unclear',
    small: false,
    p_value: 0.088,
    rows: 547,
    ...overrides,
  }
}

const MANY: Verdict = {
  level: 'unclear',
  title: '比べる相手と差があるとは言えません',
  text: 'テスト用の 547 行で、問題の設定で選んだ MAE を列ごとに比べました。temp_mean は、今のやり方 (3 日後も前の日と同じと答える) と差があるとは言えません。',
  chance: 'temp_mean の差が偶然で起きる見込み: 10 回に 1 回ほど。',
  reason: null,
  split: 'test',
  rows: 547,
  p_value: 0.088,
  columns: [
    columnOf({}),
    columnOf({
      column: 'humidity',
      value: 9.474,
      trivial_value: 12.18,
      skill: 0.222,
      level: 'good',
      p_value: 0.0001,
    }),
    columnOf({
      column: 'pressure',
      value: 4.865,
      trivial_name: 'いつも平均を返す場合',
      trivial_value: 5.352,
      skill: 0.091,
      level: 'good',
      small: true,
      p_value: 0.0001,
    }),
  ],
}

function renderCard(verdict: Verdict) {
  return render(
    <MemoryRouter>
      <VerdictCard
        verdict={verdict}
        proceeded={false}
        onProceed={() => {}}
        onShowFixes={() => {}}
      />
    </MemoryRouter>,
  )
}

describe('VerdictCard', () => {
  it('予測する列が複数なら, 列ごとの値と相手の値と判定を表で出す', () => {
    renderCard(MANY)
    expect(screen.getByText(MANY.text!)).toBeInTheDocument()
    const table = screen.getByRole('table', { name: '予測する列ごとの判定' })
    const rows = within(table).getAllByRole('row')
    // 見出しの行と 3 つの列
    expect(rows).toHaveLength(4)
    expect(rows[1]).toHaveTextContent('temp_mean')
    expect(rows[1]).toHaveTextContent('2.514')
    expect(rows[1]).toHaveTextContent('2.442')
    expect(rows[1]).toHaveTextContent('差がはっきりしない')
    expect(rows[2]).toHaveTextContent('上回る')
    // 緑でも差の割合が小さい列は「差が小さい」と割合を出す
    expect(rows[3]).toHaveTextContent('いつも平均を返す場合')
    expect(rows[3]).toHaveTextContent('差が小さい (9%)')
  })

  it('予測する列が 1 つなら表を出さず, 1 文だけにする', () => {
    renderCard({
      ...MANY,
      level: 'good',
      title: '比べる相手を上回りました',
      text: 'テスト用の 548 行で、問題の設定で選んだ cross-entropy loss は 0.297 でした。',
      columns: [
        columnOf({
          column: 'umbrella',
          metric: 'loss',
          metric_name: 'cross-entropy loss',
          value: 0.297,
          trivial_value: 0.562,
          level: 'good',
        }),
      ],
    })
    expect(screen.getByText(/cross-entropy loss は 0.297 でした/)).toBeInTheDocument()
    expect(screen.queryByRole('table')).toBeNull()
  })

  it('差が小さい列でも, 表の相手との割合が 20% 以上なら割合を出さない', () => {
    renderCard({
      ...MANY,
      columns: [
        columnOf({}),
        columnOf({ column: 'pressure', skill: 0.35, level: 'good', small: true }),
      ],
    })
    const table = screen.getByRole('table', { name: '予測する列ごとの判定' })
    const rows = within(table).getAllByRole('row')
    expect(rows[2]).toHaveTextContent('差が小さい')
    expect(rows[2]).not.toHaveTextContent('35%')
  })

  it('accuracy の列は % で出す', () => {
    renderCard({
      ...MANY,
      columns: [
        columnOf({
          column: 'a',
          metric: 'accuracy',
          metric_name: 'accuracy',
          value: 0.87,
          trivial_value: 0.755,
          level: 'good',
        }),
        columnOf({
          column: 'b',
          metric: 'accuracy',
          metric_name: 'accuracy',
          value: 0.6,
          trivial_value: 0.7,
          level: 'bad',
        }),
      ],
    })
    const rows = within(screen.getByRole('table')).getAllByRole('row')
    expect(rows[1]).toHaveTextContent('87.0%')
    expect(rows[1]).toHaveTextContent('75.5%')
    expect(rows[2]).toHaveTextContent('下回る')
  })
})
