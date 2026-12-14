import { describe, expect, it } from 'vitest'

import { joinParts, partTitle, remainingParts, remainingSentences } from './parts'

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
    // 段は段の順と名前の題で返す (名前が既定の「N 段目」なら番号だけ)
    expect(remaining).toEqual({
      none: ['4 段目'],
      stale: ['3 段目「傘」'],
      blocked: ['7 段目'],
      reasons: {},
      running: ['2 段目'],
      unnamed: [],
      first: { name: '3 段目「傘」', state: 'stale' },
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
      '2 段目「傘」の学習がまだ済んでいません。まず上部のバーにある「段」の欄で 2 段目「傘」を選び、学習してください。全ての段の学習が済むと、推論の段階へ進めます。',
    )
    const stale = remainingParts({ current: '1 段目', parts: [part('傘', 'stale')] })
    expect(remainingSentences(stale).join('')).toContain(
      '1 段目「傘」の学習の結果が古くなっています。',
    )
    expect(remainingSentences(stale).join('')).toContain('学習し直してください。')
  })

  it('学習中の段だけが残れば, 終わるのを待つ案内にする', () => {
    const running = remainingParts({ current: '1 段目', parts: [part('傘', 'running')] })
    expect(remainingSentences(running)).toEqual([
      '1 段目「傘」は学習中です。',
      '学習が終わるのを待ってください。',
      '全ての段の学習が済むと、推論の段階へ進めます。',
    ])
  })

  it('上部のバーで選んだ段でも, 済んでいなければ残る段に数える', () => {
    const remaining = remainingParts({
      current: '傘',
      parts: [part('1 段目', 'done'), part('傘', 'none')],
    })
    expect(remaining.none).toEqual(['2 段目「傘」'])
  })

  it('名前の無い段は選ぶ段にせず, 名前を付ける案内を出す', () => {
    const remaining = remainingParts({
      current: '1 段目',
      parts: [part('1 段目', 'done'), part('2 段目', 'blocked', false)],
    })
    expect(remaining.first).toBeNull()
    expect(remainingSentences(remaining)).toEqual([
      '2 段目には名前が無いので選べません。問題の設定の段階で名前を付けてください。',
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
      '2 段目「傘」は、まだ学習を始められません。データセットがありません (データの分析の段階で書き出してください)。',
      '3 段目は、まだ学習を始められません。モデルの定義がありません。',
      '4 段目は、まだ学習を始められません。',
      'まず上部のバーにある「段」の欄で 2 段目「傘」を選び、その段の理由のとおりに直してから、学習してください。',
      '全ての段の学習が済むと、推論の段階へ進めます。',
    ])
  })

  it('理由が直前の文にあれば「この理由」と近くを指し, 推論へ進める文は 1 回だけ出す', () => {
    const remaining = remainingParts({
      current: '1 段目',
      parts: [
        part('天気', 'done'),
        part('傘', 'blocked', true, '学習のプロジェクトの記録がありません。'),
      ],
    })
    const sentences = remainingSentences(remaining)
    expect(sentences).toEqual([
      '2 段目「傘」は、まだ学習を始められません。学習のプロジェクトの記録がありません。',
      'まず上部のバーにある「段」の欄で 2 段目「傘」を選び、この理由のとおりに直してから、学習してください。',
      '全ての段の学習が済むと、推論の段階へ進めます。',
    ])
    expect(sentences.join('').split('推論の段階へ進めます').length - 1).toBe(1)
  })

  it('同じ名前の段は段の順で見分け, 理由の無い段は足りないものを用意する案内にする', () => {
    const remaining = remainingParts({
      current: '1 段目',
      parts: [part('1 段目', 'done'), part('傘', 'blocked'), part('傘', 'blocked')],
    })
    expect(remainingSentences(remaining)).toEqual([
      '2 段目「傘」、3 段目「傘」は、まだ学習を始められません。',
      'まず上部のバーにある「段」の欄で 2 段目「傘」を選び、その段で足りないもの (データセットやモデルの定義) を前の段階で用意してから、学習してください。',
      '全ての段の学習が済むと、推論の段階へ進めます。',
    ])
  })

  it('段の題を並べる', () => {
    expect(joinParts(['1 段目', '2 段目「傘」'])).toBe('1 段目、2 段目「傘」')
  })

  it('段の題は段の順と名前で, 名前が既定の「N 段目」なら番号だけ', () => {
    expect(partTitle('傘', 1)).toBe('2 段目「傘」')
    expect(partTitle('1 段目', 0)).toBe('1 段目')
    // 既定の名前でも順と番号が違えば名前を添える (「1 段目「1 段目」」とは並べない)
    expect(partTitle('1 段目', 1)).toBe('2 段目「1 段目」')
  })
})
