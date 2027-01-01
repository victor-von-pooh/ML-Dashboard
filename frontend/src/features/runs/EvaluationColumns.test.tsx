import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import type { EvaluationValue } from '../../api/client'
import { collectColumns, sameLabelKeys } from '../../lib/evaluations'
import {
  ColumnLabel,
  EvaluationCell,
  EvaluationColumnPicker,
  GuardBadge,
} from './EvaluationColumns'

const diff: EvaluationValue = {
  evaluation: 'baseline_test',
  column: 'accuracy_diff',
  value: -0.05,
  guard: false,
  diff: true,
  better: 'higher',
  baseline: '最近傍',
}

describe('GuardBadge', () => {
  it('押すと落ちた指標の説明を開き, もう一度押すか Esc か外を押すと閉じる', () => {
    // Esc はルートの部品の範囲 (data-stage-root) の中で押したものだけを扱う
    render(
      <div data-stage-root>
        <GuardBadge
          guard={{ state: 'dropped', dropped: ['by_class: acc (差 -0.1)'], unknown: [] }}
        />
        <p>外</p>
      </div>,
    )
    const badge = screen.getByRole('button', { name: 'ガードレール指標: 低下' })
    // 開くまでは説明を出さず, title も付けない (読み上げを二重にしない)
    expect(badge).toHaveAttribute('aria-expanded', 'false')
    expect(badge).not.toHaveAttribute('title')
    expect(screen.queryByText(/by_class: acc/)).not.toBeInTheDocument()
    fireEvent.click(badge)
    expect(badge).toHaveAttribute('aria-expanded', 'true')
    expect(screen.getByRole('status')).toHaveTextContent('低下: by_class: acc (差 -0.1)')
    fireEvent.click(badge)
    expect(screen.queryByText(/by_class: acc/)).not.toBeInTheDocument()
    fireEvent.click(badge)
    fireEvent.keyDown(badge, { key: 'Escape' })
    expect(screen.queryByText(/by_class: acc/)).not.toBeInTheDocument()
    fireEvent.click(badge)
    fireEvent.pointerDown(screen.getByText('外'))
    expect(badge).toHaveAttribute('aria-expanded', 'false')
  })
  it('2 つ目を開くと 1 つ目が閉じ, Tab で離れると閉じる', () => {
    render(
      <>
        <GuardBadge guard={{ state: 'dropped', dropped: ['a: acc (差 -0.1)'], unknown: [] }} />
        <GuardBadge guard={{ state: 'unknown', dropped: [], unknown: ['b: 向きが分からない'] }} />
        <button type="button">次</button>
      </>,
    )
    const first = screen.getByRole('button', { name: 'ガードレール指標: 低下' })
    const second = screen.getByRole('button', { name: 'ガードレール指標: 判断不可' })
    fireEvent.click(first)
    expect(first).toHaveAttribute('aria-expanded', 'true')
    fireEvent.click(second)
    expect(first).toHaveAttribute('aria-expanded', 'false')
    expect(second).toHaveAttribute('aria-expanded', 'true')
    expect(screen.queryByText(/a: acc/)).not.toBeInTheDocument()
    // 状態の表示の外へフォーカスが移ると閉じる
    fireEvent.blur(second, { relatedTarget: screen.getByRole('button', { name: '次' }) })
    expect(second).toHaveAttribute('aria-expanded', 'false')
    // Esc は状態の表示にフォーカスが無くても (Safari など) 効く
    fireEvent.click(second)
    fireEvent.keyDown(document, { key: 'Escape' })
    expect(second).toHaveAttribute('aria-expanded', 'false')
  })
  it('説明の文を押しても (行き先が無いか目印を包む要素へのフォーカスの移り) 閉じない', () => {
    render(
      <main tabIndex={-1}>
        <GuardBadge guard={{ state: 'kept', dropped: [], unknown: [] }} />
      </main>,
    )
    const badge = screen.getByRole('button', { name: 'ガードレール指標: 維持' })
    fireEvent.click(badge)
    fireEvent.blur(badge, { relatedTarget: null })
    expect(badge).toHaveAttribute('aria-expanded', 'true')
    // 押すとフォーカスが状態の表示を包む main に移る場合も閉じない
    fireEvent.blur(badge, { relatedTarget: screen.getByRole('main') })
    fireEvent.focusIn(screen.getByRole('main'))
    expect(badge).toHaveAttribute('aria-expanded', 'true')
  })
  it('説明の文を押した後に Tab で目印の外へ移ると閉じる', () => {
    render(
      <main tabIndex={-1}>
        <GuardBadge guard={{ state: 'kept', dropped: [], unknown: [] }} />
        <button type="button">次</button>
      </main>,
    )
    const badge = screen.getByRole('button', { name: 'ガードレール指標: 維持' })
    fireEvent.click(badge)
    // 説明の文を押してフォーカスが main に移った後, Tab で次のボタンへ
    fireEvent.blur(badge, { relatedTarget: screen.getByRole('main') })
    fireEvent.focusIn(badge)
    expect(badge).toHaveAttribute('aria-expanded', 'true')
    fireEvent.focusIn(screen.getByRole('button', { name: '次' }))
    expect(badge).toHaveAttribute('aria-expanded', 'false')
  })
  it('守る指標の表が無い実験には目印を出さない', () => {
    const { container } = render(<GuardBadge guard={null} />)
    expect(container).toHaveTextContent(/^-$/)
    expect(screen.queryByRole('button')).toBeNull()
  })
})

describe('EvaluationCell', () => {
  it('悪い向きの差に「悪い」を付ける', () => {
    render(<EvaluationCell value={diff} />)
    expect(screen.getByText('悪い')).toBeInTheDocument()
    expect(screen.getByTitle('最近傍 との差')).toHaveTextContent('-0.05')
  })
  it('良い向きの差には符号と「良い」を付ける', () => {
    render(<EvaluationCell value={{ ...diff, value: 0.02 }} />)
    expect(screen.getByText('良い')).toBeInTheDocument()
    expect(screen.getByTitle('最近傍 との差')).toHaveTextContent('+0.02')
  })
  it('向きの分からない差は値だけ', () => {
    render(<EvaluationCell value={{ ...diff, better: null }} />)
    expect(screen.queryByText('悪い')).not.toBeInTheDocument()
    expect(screen.getByText('-0.05')).toBeInTheDocument()
  })
})

describe('ColumnLabel', () => {
  it('名前の分かる列は日本語の名前だけを出し, 英字の名前は見出しの説明に下げる. 知らない列は名前のまま. 向きの分かる列は向きを添える', () => {
    const column = {
      key: 'group_stability:silhouette_diff',
      evaluation: 'group_stability',
      column: 'silhouette_diff',
      guard: false,
      diff: true,
      better: 'higher' as const,
      baseline: '列の特徴をそのまま k-means で分けたグループ',
      rival: null,
    }
    const { container, rerender } = render(<ColumnLabel column={column} />)
    // 評価の名前はスクリーンリーダー用の名前にだけ残す (画面には出さない)
    expect(container.textContent).toBe(
      'シルエット係数 (比べる相手との差)(大きいほど良い) (group_stability)',
    )
    expect(screen.getByText('group_stability')).toHaveClass('sr-only')
    // 英字の列の名前と評価の名前は, 絞り込みに書く形で見出しの説明に置く
    expect(container.firstElementChild?.getAttribute('title')).toContain(
      '列: group_stability:silhouette_diff',
    )
    // 日本語の名前が同じ列と並ぶときは, 評価の種類を添えて見分ける
    // 比べる相手の名前のある評価は, 相手の名前で見分ける (英字の評価の名前は出さない)
    rerender(<ColumnLabel column={column} withEvaluation />)
    expect(
      screen.getByText('「列の特徴をそのまま k-means で分けたグループ」と比べた表'),
    ).toBeVisible()
    expect(screen.getByText('group_stability')).toHaveClass('sr-only')
    rerender(
      <ColumnLabel
        column={{
          ...column,
          key: 'baseline_test:accuracy',
          evaluation: 'baseline_test',
          column: 'accuracy',
          guard: true,
        }}
        withEvaluation
      />,
    )
    expect(screen.getByText('ガードレール指標の表')).toBeVisible()
    rerender(
      <ColumnLabel
        column={{
          ...column,
          key: 'trivial_test:accuracy',
          evaluation: 'trivial_test',
          column: 'accuracy',
          baseline: null,
        }}
        withEvaluation
      />,
    )
    // 相手の名前の無い評価は, 名前の分かる評価の日本語の名前で見分ける
    expect(container.textContent).toContain('accuracy比べる相手との比較')
    rerender(<ColumnLabel column={{ ...column, key: 'x:f1', column: 'f1', better: null }} />)
    expect(container.textContent).toBe('f1 (group_stability)')
    // 価格の最適化の売れた数の誤差は小さいほど良い
    rerender(
      <ColumnLabel
        column={{
          ...column,
          key: 'price_test:mae',
          evaluation: 'price_test',
          column: 'mae',
          diff: false,
          better: 'lower',
          baseline: null,
        }}
      />,
    )
    expect(container.textContent).toBe('販売数の MAE(小さいほど良い) (price_test)')
  })
})

describe('EvaluationCell の相手の名前', () => {
  it('相手ごとの値は, その実験の相手の名前を値の説明に出す', () => {
    render(
      <EvaluationCell
        value={{
          evaluation: 'trivial_test',
          column: 'trivial_correct',
          value: 30,
          guard: false,
          diff: false,
          rival: '常に「…」を返すモデル',
          rival_key: 'constant-常に「…」を返すモデル',
          rival_name: '常に「3」を返すモデル',
        }}
      />,
    )
    expect(screen.getByText('30')).toHaveAttribute('title', '相手: 常に「3」を返すモデル')
  })
})

describe('ColumnLabel の相手の名前', () => {
  it('相手ごとの列は, 長い名前でも折り返して見出しに出す', () => {
    const rival = '学習済みの特徴の上に頭だけ学習したモデル (backbone: openai/whisper-tiny)'
    render(
      <ColumnLabel
        column={{
          key: 'trivial_test:trivial_correct@3',
          evaluation: 'trivial_test',
          column: 'trivial_correct',
          guard: false,
          diff: false,
          better: null,
          baseline: null,
          rival,
        }}
      />,
    )
    expect(screen.getByText(rival)).toHaveClass('whitespace-normal')
  })
})

describe('sameLabelKeys', () => {
  it('日本語の名前が他の列と同じ列だけを返す', () => {
    const base = {
      guard: false,
      diff: false,
      better: 'higher' as const,
      baseline: null,
      rival: null,
    }
    const keys = sameLabelKeys([
      { ...base, key: 'a_test:accuracy', evaluation: 'a_test', column: 'accuracy' },
      { ...base, key: 'b_test:accuracy', evaluation: 'b_test', column: 'accuracy' },
      { ...base, key: 'trivial_test:rows', evaluation: 'trivial_test', column: 'rows' },
    ])
    expect([...keys]).toEqual(['a_test:accuracy', 'b_test:accuracy'])
  })
})

describe('EvaluationColumnPicker', () => {
  it('上限まで選ぶと他の列を選べない', () => {
    const columns = collectColumns([
      {
        values: [
          { ...diff, column: 'f1', value: 0.9, diff: false },
          { ...diff, column: 'f1_diff' },
          { ...diff, evaluation: 'other', column: 'score', value: 1, diff: false },
        ],
      },
    ])
    const onChange = vi.fn()
    render(
      <EvaluationColumnPicker
        columns={columns}
        chosen={columns.slice(0, 2)}
        limit={2}
        onChange={onChange}
      />,
    )
    expect(screen.getByRole('checkbox', { name: 'other:score' })).toBeDisabled()
    fireEvent.click(screen.getByRole('checkbox', { name: 'baseline_test:f1' }))
    expect(onChange).toHaveBeenCalledWith(['baseline_test:f1_diff'])
    fireEvent.change(screen.getByRole('textbox', { name: '評価の列を名前で探す' }), {
      target: { value: 'score' },
    })
    expect(screen.getAllByRole('checkbox')).toHaveLength(1)
  })
})
