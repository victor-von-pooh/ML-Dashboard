import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, expect, test, vi } from 'vitest'

import { StageContext, type StageValue } from '../../lib/stage'
import { isNonfiniteLoss } from '../../lib/nonfiniteLoss'
import { LossGuide } from './LossGuide'

afterEach(cleanup)

const STAGE: StageValue = {
  project: null,
  onProjectChange: () => {},
  embedded: true,
  onProgressChange: () => {},
}

test('loss が nan か無限大で止まったエラーだけを見分ける', () => {
  expect(isNonfiniteLoss('ValueError: valid の loss が nan になりました')).toBe(true)
  expect(isNonfiniteLoss('ValueError: train の loss が inf になりました。よくある原因は')).toBe(
    true,
  )
  expect(isNonfiniteLoss('ValueError: train の loss が -inf になりました')).toBe(true)
  expect(isNonfiniteLoss('ValueError: 監視する指標 valid/loss が nan になりました')).toBe(false)
  expect(isNonfiniteLoss(null)).toBe(false)
})

test('loss が nan で止まったら, 確かめる場所の 1 文とデータの分析の段階へのボタンを出す', () => {
  const onStageChange = vi.fn()
  render(
    <StageContext.Provider value={{ ...STAGE, onStageChange }}>
      <LossGuide error="ValueError: valid の loss が nan になりました" />
    </StageContext.Provider>,
  )
  expect(screen.getByText(/学習に使う列に欠損か無限大が残っていないか/)).toBeInTheDocument()
  // よくある原因は ML-Found のエラーの文にあるので, 案内では繰り返さない
  expect(screen.queryByText(/学習率/)).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: 'データの分析の段階へ' }))
  expect(onStageChange).toHaveBeenCalledWith('data')
})

test('単独では文だけを出し, 他のエラーでは何も出さない', () => {
  const { container } = render(<LossGuide error="ValueError: 列がありません" />)
  expect(container).toBeEmptyDOMElement()
  render(<LossGuide error="ValueError: valid の loss が nan になりました" />)
  expect(screen.getByText(/学習に使う列に欠損か無限大が残っていないか/)).toBeInTheDocument()
  expect(screen.queryByRole('button')).toBeNull()
})
