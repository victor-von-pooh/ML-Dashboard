import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, expect, test } from 'vitest'

import { MemoryGuide } from './MemoryGuide'

afterEach(cleanup)

const CONFIG = { data: { batch_size: 64 } }

test('メモリ不足で止まった実験には, 理由と「この設定で再実行」から値を下げる手順を出す', () => {
  render(
    <MemoryGuide
      error="OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB"
      returnCode={1}
      config={CONFIG}
      inline
    />,
  )
  expect(screen.getByText('メモリが足りなくなって止まりました。')).toBeTruthy()
  expect(
    screen.getByText(
      /「この設定で再実行」を押し、「調整する」で「バッチサイズ」を 64 から 32 に下げて/,
    ),
  ).toBeTruthy()
})

test('実験のエラーが無く, ジョブが OS に止められていれば強制終了の注意を出す', () => {
  render(<MemoryGuide error={null} returnCode={-9} config={CONFIG} />)
  expect(screen.getByRole('note')).toHaveTextContent('OS に強制終了されました')
  expect(screen.getByRole('note')).toHaveTextContent('64 から 32 に下げて')
})

test('メモリと強制終了のほかの原因では何も出さない', () => {
  const { container } = render(
    <MemoryGuide error={`KeyError: "['rain'] not in index"`} returnCode={1} config={CONFIG} />,
  )
  expect(container).toBeEmptyDOMElement()
  render(<MemoryGuide error={null} returnCode={null} config={CONFIG} />)
  expect(screen.queryByRole('note')).toBeNull()
})
