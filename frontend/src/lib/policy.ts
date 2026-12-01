import type {
  BestValue,
  History,
  PolicyEndShare,
  PolicyGuards,
  PolicySpace,
  RunPolicy,
} from '../api/client'

// 表にする要素の上限 (要素の多い空間は先頭だけ)
export const MAX_POLICY_ROWS = 200

type Bounds = (number | null)[] | null | undefined

/** 範囲の値の表示. null は制限なし (無限大) */
export function formatBound(value: number | null | undefined): string {
  return value === null || value === undefined ? '制限なし' : String(value)
}

/** 空間の要素の数 (box は形の積, discrete は行動の数) */
export function spaceSize(space: PolicySpace): number {
  if (space.type === 'discrete') return space.n ?? 0
  if (space.low) return space.low.length
  return (space.shape ?? []).reduce((total, size) => total * size, 1)
}

export interface BoundRow {
  index: number
  spaceLow: number | null
  spaceHigh: number | null
  guardLow: number | null
  guardHigh: number | null
}

/** box の空間と守りの範囲を, 要素ごとの行にする (平らにした順) */
export function boundRows(
  space: PolicySpace,
  guardLow: Bounds,
  guardHigh: Bounds,
  limit = MAX_POLICY_ROWS,
): { rows: BoundRow[]; total: number } {
  const total = spaceSize(space)
  const rows = Array.from({ length: Math.min(total, limit) }, (_, index) => ({
    index,
    spaceLow: space.low?.[index] ?? null,
    spaceHigh: space.high?.[index] ?? null,
    guardLow: guardLow?.[index] ?? null,
    guardHigh: guardHigh?.[index] ?? null,
  }))
  return { rows, total }
}

export interface ActionRow {
  action: number
  allowed: boolean
}

/** discrete の行動を番号ごとの行にし, 選んでよいかを付ける (null は全て選んでよい) */
export function discreteRows(
  space: PolicySpace,
  allowed: number[] | null | undefined,
  limit = MAX_POLICY_ROWS,
): { rows: ActionRow[]; total: number } {
  const total = space.n ?? 0
  const start = space.start ?? 0
  const set = allowed ? new Set(allowed) : null
  const rows = Array.from({ length: Math.min(total, limit) }, (_, offset) => ({
    action: start + offset,
    allowed: set === null || set.has(start + offset),
  }))
  return { rows, total }
}

/** 外れたときの動きの説明 */
export function describeFallback(fallback: PolicyGuards['fallback']): string {
  if (fallback.kind === 'stop') return '止める (行動を返さない)'
  if (fallback.kind === 'handover') return '元の制御に戻す (行動を返さない)'
  if (fallback.kind === 'action') {
    const action = Array.isArray(fallback.action)
      ? `[${fallback.action.join(', ')}]`
      : String(fallback.action ?? '')
    return `決めた行動 ${action} にする`
  }
  return fallback.kind
}

/** モデルの出力の読み方の説明 */
export function describeHead(head: string | null | undefined): string {
  if (head === 'categorical') return '行動ごとのスコア (最も高い行動を選ぶ)'
  if (head === 'deterministic') return '出力が行動'
  return head ?? '不明'
}

/** 重みの sha256 の確かめの表示. 色だけに頼らず文字も付ける */
export function weightsStatus(status: RunPolicy['weights_status']): {
  label: string
  tone: 'good' | 'critical' | 'warning'
} {
  if (status === 'match') return { label: '一致', tone: 'good' }
  if (status === 'mismatch') return { label: '不一致 (読む側は読まない)', tone: 'critical' }
  if (status === 'missing') return { label: '重みなし', tone: 'warning' }
  return { label: '未確認', tone: 'warning' }
}

// 守り付きの評価の終え方の説明 (ML-Found の evaluate_policy の end)
const END_LABELS: Record<PolicyEndShare['end'], string> = {
  terminated: '環境が終了',
  truncated: '環境の時間切れ',
  max_steps: 'ステップ数の上限',
  stop: '安全上の制約で停止',
  handover: '安全上の制約で引き継ぎ',
  other: 'その他 (知らない値, 値なし)',
}

/** 終え方の説明 */
export function describeEnd(end: PolicyEndShare['end']): string {
  return END_LABELS[end]
}

/** 割合を百分率で出す (小数 1 桁). 無い割合は「-」 */
export function formatShare(ratio: number | null | undefined): string {
  if (ratio === null || ratio === undefined) return '-'
  return `${(ratio * 100).toFixed(1)}%`
}

// 学習の指標の成功の割合の列 (ML-Found の強化学習の検証の success)
export const SUCCESS_COLUMN = 'valid/success'

export interface SuccessValue {
  epoch: number
  value: number
}

/**
 * 学習の指標の成功の割合 (valid/success) の, ベストのエポックと最後のエポックの値.
 * bestEpoch はベストのエポック (無ければ null) で, best はそのエポックの値 (無ければ null).
 * 列が無いか値が 1 つも無ければ null
 */
export function trainingSuccess(
  history: History,
  best: BestValue | null | undefined,
): { bestEpoch: number | null; best: SuccessValue | null; last: SuccessValue } | null {
  if (!history.columns.includes(SUCCESS_COLUMN)) return null
  const points: SuccessValue[] = []
  history.rows.forEach((row, index) => {
    const value = row[SUCCESS_COLUMN]
    // 学習曲線と同じく, epoch の無い行は並びの番号
    if (typeof value === 'number' && Number.isFinite(value)) {
      points.push({ epoch: row.epoch ?? index + 1, value })
    }
  })
  const last = points.at(-1)
  if (!last) return null
  const found = best ? points.find((point) => point.epoch === best.epoch) : undefined
  return { bestEpoch: best?.epoch ?? null, best: found ?? null, last }
}
