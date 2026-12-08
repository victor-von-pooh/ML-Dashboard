import type { PartsProgress } from '../api/client'

type PartState = NonNullable<PartsProgress['parts']>[number]['state']

/** 学習が済んだとみなす段の状態 (要らない段も含む) */
const SETTLED: ReadonlySet<PartState> = new Set<PartState>(['done', 'skip'])

/** 学習を終えた後に残る段 */
export interface RemainingParts {
  /** 学習がまだ済んでいない段 (段の順) */
  none: string[]
  /** 学習の結果が古くなった段 */
  stale: string[]
  /** 前提が足りず, まだ学習を始められない段 */
  blocked: string[]
  /** 学習中の段 */
  running: string[]
  /** 次に選ぶ段 (学習中を除いて最初に残る段. 無ければ null) と, その状態 */
  first: { name: string; state: PartState } | null
}

/**
 * 選んだ段のほかに, 学習が済んでいない段を状態ごとに返す (段に分けた問題で, 次に学習する段へ
 * 案内するため). 段が 1 つの問題では全て空
 *
 * @param progress - 段ごとの進捗
 * @returns 状態ごとの段と, 次に選ぶ段
 */
export function remainingParts(progress: PartsProgress): RemainingParts {
  const others = (progress.parts ?? []).filter(
    (part) => part.name !== progress.current && !SETTLED.has(part.state),
  )
  const named = (state: PartState) =>
    others.filter((part) => part.state === state).map((part) => part.name)
  const first = others.find((part) => part.state !== 'running')
  return {
    none: named('none'),
    stale: named('stale'),
    blocked: named('blocked'),
    running: named('running'),
    first: first ? { name: first.name, state: first.state } : null,
  }
}

/** 段の名前の並びを「A」、「B」にする */
export function quoteParts(names: string[]): string {
  return names.map((name) => `「${name}」`).join('、')
}

/**
 * 残る段の様子と次にすることの文 (残る段が無ければ空の並び)
 *
 * @param remaining - 残る段
 * @returns 画面に出す文の並び (「。」で閉じた文)
 */
export function remainingSentences(remaining: RemainingParts): string[] {
  const sentences: string[] = []
  if (remaining.none.length > 0)
    sentences.push(`${quoteParts(remaining.none)}の段の学習がまだ済んでいません。`)
  if (remaining.stale.length > 0)
    sentences.push(`${quoteParts(remaining.stale)}の段の学習の結果が古くなっています。`)
  if (remaining.blocked.length > 0)
    sentences.push(`${quoteParts(remaining.blocked)}の段は、まだ学習を始められません。`)
  if (remaining.running.length > 0)
    sentences.push(`${quoteParts(remaining.running)}の段は学習中です。`)
  if (sentences.length === 0) return []
  const first = remaining.first
  if (first !== null) {
    const action =
      first.state === 'stale'
        ? '学習し直してください'
        : first.state === 'blocked'
          ? '足りない前の段階を済ませてから学習してください'
          : '学習してください'
    sentences.push(`まず上部のバーにある「段」の欄で「${first.name}」を選び、${action}。`)
  } else {
    sentences.push('学習が終わるのを待ってください。')
  }
  sentences.push('全ての段の学習が済むと、推論の段階へ進めます。')
  return sentences
}
