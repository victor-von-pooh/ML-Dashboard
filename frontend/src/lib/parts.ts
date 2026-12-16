import type { PartsProgress } from '../api/client'
import { STAGE_NAMES } from './stage'

type Part = NonNullable<PartsProgress['parts']>[number]
type PartState = Part['state']

/** 学習が済んだとみなす段の状態 (要らない段も含む) */
const SETTLED: ReadonlySet<PartState> = new Set<PartState>(['done', 'skip'])

/**
 * 文に書く段 (「2 段目「傘」」. 名前が既定の「<段の順> 段目」なら「1 段目」のように番号だけ). ML-Studio の
 * 段の欄と段のカード, ML-Pathfinder の partTitle, ML-Provide の partTitleOf と同じ形
 *
 * @param name - 段の名前
 * @param index - 段の順 (0 から)
 * @returns 段の題
 */
export function partTitle(name: string, index: number): string {
  const order = `${index + 1} 段目`
  return name === order ? order : `${order}「${name}」`
}

/** 学習を終えた後に残る段 (段はどれも partTitle の題) */
export interface RemainingParts {
  /** 学習がまだ済んでいない段 (段の順) */
  none: string[]
  /** 学習の結果が古くなった段 */
  stale: string[]
  /** 前提が足りず, まだ学習を始められない段 */
  blocked: string[]
  /** 学習を始められない段の理由 (段の題から, サーバーの summary の文. 空なら無し) */
  reasons: Record<string, string>
  /** 学習中の段 */
  running: string[]
  /** 名前が無く, 上部のバーで選べない段 */
  unnamed: string[]
  /** 次に選ぶ段 (選べる段のうち, 学習中を除いて最初に残る段. 無ければ null) と, その状態 */
  first: { name: string; state: PartState } | null
}

/**
 * 学習が済んでいない段を状態ごとに返す (段に分けた問題で, 次に学習する段へ案内するため).
 * 選んだ段も除かずにサーバーの状態で数える (見ているジョブの段と上部のバーで選んだ段が
 * 違っても, 済んでいない段を見落とさないため). 段が 1 つの問題では全て空
 *
 * @param progress - 段ごとの進捗
 * @returns 状態ごとの段と, 次に選ぶ段
 */
export function remainingParts(progress: PartsProgress): RemainingParts {
  // 段の順は, 済んだ段も含めた進捗の並びの順 (サーバーが段の順で返す)
  const all = (progress.parts ?? []).map((part, index) => ({
    ...part,
    title: partTitle(part.name, index),
  }))
  const left = all.filter((part) => !SETTLED.has(part.state))
  const named = left.filter((part) => part.selectable !== false)
  const pick = (state: PartState) =>
    named.filter((part) => part.state === state).map((part) => part.title)
  const first = named.find((part) => part.state !== 'running')
  return {
    none: pick('none'),
    stale: pick('stale'),
    blocked: pick('blocked'),
    reasons: Object.fromEntries(
      named
        .filter((part) => part.state === 'blocked' && part.summary.trim() !== '')
        .map((part) => [part.title, closed(part.summary.trim())]),
    ),
    running: pick('running'),
    unnamed: left.filter((part) => part.selectable === false).map((part) => part.title),
    first: first ? { name: first.title, state: first.state } : null,
  }
}

/** 文を「。」で閉じる (サーバーの文が閉じていない場合のため) */
function closed(text: string): string {
  return text.endsWith('。') ? text : `${text}。`
}

/** 段の題の並びを「1 段目、2 段目「傘」」にする */
export function joinParts(titles: string[]): string {
  return titles.join('、')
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
    sentences.push(`${joinParts(remaining.none)}の学習がまだ済んでいません。`)
  if (remaining.stale.length > 0)
    sentences.push(`${joinParts(remaining.stale)}の学習の結果が古くなっています。`)
  // 始められない段は, 何を直せば始められるかが分かるように, 段ごとに理由を続ける
  // 同じ段が 2 回並んでも, 同じ文を 2 回出さない
  const blocked = [...new Set(remaining.blocked)]
  const unexplained = blocked.filter((name) => !remaining.reasons[name])
  for (const name of blocked) {
    const reason = remaining.reasons[name]
    if (reason) sentences.push(`${name}は、まだ学習を始められません。${reason}`)
  }
  if (unexplained.length > 0)
    sentences.push(`${joinParts(unexplained)}は、まだ学習を始められません。`)
  if (remaining.running.length > 0) sentences.push(`${joinParts(remaining.running)}は学習中です。`)
  if (remaining.unnamed.length > 0)
    sentences.push(
      `${joinParts(remaining.unnamed)}には名前が無いので選べません。${STAGE_NAMES.problem}の段階で名前を付けてください。`,
    )
  if (sentences.length === 0) return []
  const first = remaining.first
  if (first !== null) {
    // 直前の文が, 最初に学習する段の理由か (そうなら「この理由」と近くを指す)
    const reason = remaining.reasons[first.name]
    const reasonJustBefore =
      reason !== undefined &&
      sentences[sentences.length - 1] === `${first.name}は、まだ学習を始められません。${reason}`
    const action =
      first.state === 'stale'
        ? '学習し直してください'
        : first.state === 'blocked'
          ? remaining.reasons[first.name]
            ? `${reasonJustBefore ? 'この理由' : 'その段の理由'}のとおりに直してから、学習してください`
            : 'その段で足りないもの (データセットやモデルの定義) を前の段階で用意してから、学習してください'
          : '学習してください'
    sentences.push(`まず上部のバーにある「段」の欄で ${first.name}を選び、${action}。`)
  } else if (remaining.running.length > 0) {
    sentences.push('学習が終わるのを待ってください。')
  }
  sentences.push(`全ての段の学習が済むと、${STAGE_NAMES.infer}の段階へ進めます。`)
  return sentences
}
