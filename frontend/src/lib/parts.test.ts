import { describe, expect, it } from 'vitest'

import { quoteParts, remainingParts, remainingSentences } from './parts'

const part = (name: string, state: string, selectable = true, summary = '') =>
  ({ name, state, summary, selectable }) as never

describe('remainingParts', () => {
  it('済んだ段を除き, 状態ごとに分けて, 学習中でない最初の段を選ぶ', () => {
    const remaining = remainingParts({
      current: '1 段目',
      parts: [
        part('1 段目', 'done'),
        part('2 段目', 'running'),
        part('傘', 'stale'),
        part('4 段目', 'none'),
        part('5 段目', 'done'),
        part('6 段目', 'skip'),
        part('7 段目', 'blocked'),
      ],
    })
    expect(remaining).toEqual({
      none: ['4 段目'],
      stale: ['傘'],
      blocked: ['7 段目'],
      reasons: {},
      running: ['2 段目'],
      unnamed: [],
      first: { name: '傘', state: 'stale' },
    })
  })

  it('段が 1 つの問題では何も残らない', () => {
    expect(remainingSentences(remainingParts({ current: null, parts: [] }))).toEqual([])
  })

  it('済んでいない段を選んで学習する案内を, 状態に合わせて書く', () => {
    const none = remainingParts({
      current: '1 段目',
      parts: [part('1 段目', 'done'), part('傘', 'none')],
    })
    expect(remainingSentences(none).join('')).toBe(
      '「傘」の段の学習がまだ済んでいません。まず上部のバーにある「段」の欄で「傘」を選び、学習してください。全ての段の学習が済むと、推論の段階へ進めます。',
    )
    const stale = remainingParts({ current: '1 段目', parts: [part('傘', 'stale')] })
    expect(remainingSentences(stale).join('')).toContain(
      '「傘」の段の学習の結果が古くなっています。',
    )
    expect(remainingSentences(stale).join('')).toContain('学習し直してください。')
  })

  it('学習中の段だけが残れば, 終わるのを待つ案内にする', () => {
    const running = remainingParts({ current: '1 段目', parts: [part('傘', 'running')] })
    expect(remainingSentences(running)).toEqual([
      '「傘」の段は学習中です。',
      '学習が終わるのを待ってください。',
      '全ての段の学習が済むと、推論の段階へ進めます。',
    ])
  })

  it('上部のバーで選んだ段でも, 済んでいなければ残る段に数える', () => {
    const remaining = remainingParts({
      current: '傘',
      parts: [part('1 段目', 'done'), part('傘', 'none')],
    })
    expect(remaining.none).toEqual(['傘'])
  })

  it('名前の無い段は選ぶ段にせず, 名前を付ける案内を出す', () => {
    const remaining = remainingParts({
      current: '1 段目',
      parts: [part('1 段目', 'done'), part('2 番目の段', 'blocked', false)],
    })
    expect(remaining.first).toBeNull()
    expect(remainingSentences(remaining)).toEqual([
      '「2 番目の段」には名前が無いので選べません。問題の設定の段階で名前を付けてください。',
      '全ての段の学習が済むと、推論の段階へ進めます。',
    ])
  })

  it('学習を始められない段は, サーバーの理由を続けて書く', () => {
    const remaining = remainingParts({
      current: '1 段目',
      parts: [
        part('1 段目', 'done'),
        part(
          '傘',
          'blocked',
          true,
          'データセットがありません (データの分析の段階で書き出してください)。',
        ),
        part('3 段目', 'blocked', true, 'モデルの定義がありません'),
        part('4 段目', 'blocked'),
      ],
    })
    expect(remainingSentences(remaining)).toEqual([
      '「傘」の段は、まだ学習を始められません。データセットがありません (データの分析の段階で書き出してください)。',
      '「3 段目」の段は、まだ学習を始められません。モデルの定義がありません。',
      '「4 段目」の段は、まだ学習を始められません。',
      'まず上部のバーにある「段」の欄で「傘」を選び、上の理由のとおりに直してから、学習してください。',
      '全ての段の学習が済むと、推論の段階へ進めます。',
    ])
  })

  it('同じ名前の段は 1 回だけ書き, 理由の無い段は足りないものを用意する案内にする', () => {
    const remaining = remainingParts({
      current: '1 段目',
      parts: [part('1 段目', 'done'), part('傘', 'blocked'), part('傘', 'blocked')],
    })
    expect(remainingSentences(remaining)).toEqual([
      '「傘」の段は、まだ学習を始められません。',
      'まず上部のバーにある「段」の欄で「傘」を選び、その段で足りないもの (データセットやモデルの定義) を前の段階で用意してから、学習してください。',
      '全ての段の学習が済むと、推論の段階へ進めます。',
    ])
  })

  it('段の名前を括って並べる', () => {
    expect(quoteParts(['傘', '2 段目'])).toBe('「傘」、「2 段目」')
  })
})
