import { describe, expect, it } from 'vitest'

import { lastLines } from './output'

describe('lastLines', () => {
  it('空の行を除いて最後の行を返す', () => {
    expect(lastLines('a\n\nb\nc\n\n', 2)).toBe('b\nc')
  })

  it('行が足りなければ全てを返す', () => {
    expect(lastLines('a\n', 10)).toBe('a')
    expect(lastLines('', 10)).toBe('')
  })
})
