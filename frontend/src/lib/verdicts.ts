import type { Verdict } from '../api/client'

// 判定のカードの見出しにする判定を決める.
// 段に分けた問題の最後の段で, 推論の段階が数えた段をつないだ判定のコピーがあれば, それを見出しにする
// (結論の画面と同じ判定)

type Chain = NonNullable<Verdict['chain']>

/** 見出しにできる, 段をつないだ判定のコピー (色とラベルがある) */
export type ChainCopy = Chain & { level: Verdict['level']; label: string }

/**
 * 判定に並ぶ, 段をつないだ判定のコピー
 *
 * @param verdict - 結果の良し悪しの判定
 * @returns コピー (無いか, 案内の文 note だけなら null)
 */
export function chainCopy(verdict: Verdict): ChainCopy | null {
  const chain = verdict.chain
  if (!chain?.level || !chain.label) return null
  return { ...chain, level: chain.level, label: chain.label }
}

/**
 * カードの見出しの判定の色. 赤の「承知の上で進む」, 黄の注意の文, 次に試すことの候補もこの色で決める
 * (使う人が見出しで見た色と案内が食い違わないようにするため)
 *
 * @param verdict - 結果の良し悪しの判定
 * @returns 段をつないだ判定のコピーがあればその色, 無ければこの段だけの判定の色
 */
export function headingLevel(verdict: Verdict): Verdict['level'] {
  return chainCopy(verdict)?.level ?? verdict.level
}

/**
 * 良し悪しを決めずに, 比べた結果だけを伝える判定か (式を組み立てて学習した実験). 判定できないときと
 * 同じ灰で届くが, 判定できない理由は無く, 比べた結果の文がある
 *
 * @param verdict - 結果の良し悪しの判定
 * @returns 比べた結果だけを伝える判定なら true
 */
export function isUndecided(verdict: Verdict): boolean {
  return verdict.level === 'unknown' && !verdict.reason && !!verdict.text
}
