import type { PartsProgress } from '../api/client'

/** 学習が済んだとみなす段の状態 (要らない段も含む) */
const SETTLED = new Set(['done', 'skip'])

/** 学習を終えた後に残る段 */
export interface RemainingParts {
  /** まだ学習が済んでいない段 (学習中を除く. 段の順) */
  todo: string[]
  /** 学習中の段 (段の順) */
  running: string[]
}

/**
 * 選んだ段のほかに, 学習が済んでいない段を返す (段に分けた問題で, 次に学習する段へ案内するため).
 * 段が 1 つの問題では空
 *
 * @param progress - 段ごとの進み
 * @returns 済んでいない段と学習中の段
 */
export function remainingParts(progress: PartsProgress): RemainingParts {
  const others = progress.parts.filter((part) => part.name !== progress.current)
  return {
    todo: others
      .filter((part) => !SETTLED.has(part.state) && part.state !== 'running')
      .map((part) => part.name),
    running: others.filter((part) => part.state === 'running').map((part) => part.name),
  }
}

/** 段の名前の並びを「A」、「B」にする */
export function quoteParts(names: string[]): string {
  return names.map((name) => `「${name}」`).join('、')
}
