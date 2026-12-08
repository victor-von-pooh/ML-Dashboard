import { describe, expect, it } from 'vitest'

import { quoteParts, remainingParts } from './parts'

describe('remainingParts', () => {
  it('選んだ段を除き, 済んでいない段と学習中の段を段の順に分ける', () => {
    const remaining = remainingParts({
      current: '1 段目',
      parts: [
        { name: '1 段目', state: 'none', summary: '' },
        { name: '傘', state: 'none', summary: '' },
        { name: '3 段目', state: 'running', summary: '' },
        { name: '4 段目', state: 'stale', summary: '' },
        { name: '5 段目', state: 'done', summary: '' },
        { name: '6 段目', state: 'skip', summary: '' },
      ],
    })
    expect(remaining).toEqual({ todo: ['傘', '4 段目'], running: ['3 段目'] })
  })

  it('段が 1 つの問題では何も残らない', () => {
    expect(remainingParts({ current: null, parts: [] })).toEqual({ todo: [], running: [] })
  })

  it('段の名前を括って並べる', () => {
    expect(quoteParts(['傘', '2 段目'])).toBe('「傘」、「2 段目」')
  })
})
