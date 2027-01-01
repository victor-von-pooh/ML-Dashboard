import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { TryItem } from '../../lib/nextTries'
import { StageContext, type StageKey } from '../../lib/stage'
import { NextTries } from './NextTries'

afterEach(cleanup)

const ITEMS: TryItem[] = [
  {
    kind: 'infer',
    title: '推論へ進む',
    reason: 'この実験を推論の段階で使い、新しいデータの答えを出します。',
  },
  { kind: 'overfit', title: '覚えすぎを抑えて学び直す', reason: '覚えすぎています。' },
  { kind: 'model', title: '別のモデルを試す', reason: '別のテンプレートを組みます。' },
]

function renderTries({
  items = ITEMS,
  onStageChange,
  inferTarget = 'infer',
  inferNote = null,
  relaunchTo = '/projects/p/launch?run=r',
  onShowLog = () => {},
}: {
  items?: TryItem[]
  onStageChange?: (stage: StageKey) => void
  inferTarget?: StageKey | null
  inferNote?: string | null
  relaunchTo?: string | null
  onShowLog?: () => void
}) {
  return render(
    <MemoryRouter>
      <StageContext.Provider
        value={{
          project: 'p',
          onProjectChange: () => {},
          embedded: onStageChange !== undefined,
          onStageChange,
          onProgressChange: () => {},
        }}
      >
        <NextTries
          items={items}
          inferTarget={inferTarget}
          inferNote={inferNote}
          onShowLog={onShowLog}
          relaunchTo={relaunchTo}
          relaunchReason="実験の設定を読めません"
        />
      </StageContext.Provider>
    </MemoryRouter>,
  )
}

describe('NextTries', () => {
  it('候補を勧める順に並べ, 理由と行き先を付ける', () => {
    const onStageChange = vi.fn()
    renderTries({ onStageChange })
    const tries = screen.getByRole('region', { name: '次に試すこと' })
    const titles = within(tries)
      .getAllByRole('heading', { level: 3 })
      .map((heading) => heading.textContent)
    expect(titles).toEqual(['推論へ進む', '覚えすぎを抑えて学び直す', '別のモデルを試す'])
    expect(within(tries).getByText('覚えすぎています。')).toBeInTheDocument()

    // 推論と別のモデルは段階を移り, 学び直しは学習の起動の画面へのリンク
    fireEvent.click(within(tries).getByRole('button', { name: '推論へ進む' }))
    expect(onStageChange).toHaveBeenLastCalledWith('infer')
    fireEvent.click(within(tries).getByRole('button', { name: 'モデルの作成・選定の段階へ' }))
    expect(onStageChange).toHaveBeenLastCalledWith('model')
    expect(within(tries).getByRole('link', { name: '覚えすぎを抑えて学び直す' })).toHaveAttribute(
      'href',
      '/projects/p/launch?run=r',
    )
  })

  it('単独の起動では段階へのボタンを出さず, 再実行できなければ理由を出す', () => {
    renderTries({ relaunchTo: null })
    const tries = screen.getByRole('region', { name: '次に試すこと' })
    expect(within(tries).queryByRole('button')).toBeNull()
    expect(within(tries).getByText(/再実行できません: 実験の設定を読めません/)).toBeInTheDocument()
  })

  it('推論へ進めないときは推論のボタンを出さず, 理由と次にすることを出す', () => {
    renderTries({
      onStageChange: vi.fn(),
      inferTarget: null,
      inferNote:
        '2 段目「傘」の学習がまだ済んでいません。全ての段の学習が済むと、推論の段階へ進めます。',
    })
    expect(screen.queryByRole('button', { name: '推論へ進む' })).toBeNull()
    expect(screen.getByText(/2 段目「傘」の学習がまだ済んでいません/)).toBeInTheDocument()
  })

  it('評価のエラーを確かめる候補には, ログを開くボタンを付ける (段階の外でも押せる)', () => {
    const onShowLog = vi.fn()
    renderTries({
      items: [{ kind: 'log', title: '評価のエラーを確認する', reason: '評価がそろっていません。' }],
      onShowLog,
    })
    fireEvent.click(screen.getByRole('button', { name: 'ログを開く' }))
    expect(onShowLog).toHaveBeenCalledOnce()
  })

  it('候補が無ければ何も出さない', () => {
    const { container } = renderTries({ items: [] })
    expect(container).toBeEmptyDOMElement()
  })
})
