import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import type { RunDetail } from '../../api/client'
import { ConfigTab } from './RunTabs'

// 学習の設定のタブが読む欄だけを持つ実験
const run = {
  diff: { 'optimizer.name': { default: 'Adam', experiment: 'SGD' } },
  config: { optimizer: { name: 'SGD', params: { lr: 0.1 } }, trainer: { epochs: 40 } },
  source: null,
} as unknown as RunDetail

describe('ConfigTab', () => {
  it('学習の設定の全体を, 項目の名前でも絞り込める', () => {
    render(<ConfigTab run={run} />)
    fireEvent.change(screen.getByPlaceholderText('項目の名前、キー、値で探す'), {
      target: { value: '学習率' },
    })
    expect(screen.getByText('optimizer.params.lr')).toBeInTheDocument()
    expect(screen.queryByText('trainer.epochs')).not.toBeInTheDocument()
  })
})
