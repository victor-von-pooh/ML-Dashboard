import type { RunNote, RunSummary } from '../api/client'

/**
 * 前処理の手順の日本語の名前 (キーは ML-EDA の手順の名前 op)
 *
 * データの分析の段階 (ML-Fathom の stepNames.ts) と同じ名前. 表に無い手順は op のまま出す
 */
const STEP_NAMES: Readonly<Record<string, string>> = {
  drop_columns: '列の削除',
  drop_missing: '欠損のある行の削除',
  drop_duplicates: '重複した行の削除',
  normalize_text: '表記ゆれの統一',
  filter_rows: '行の絞り込み',
  cast: '型の変換',
  impute: '欠損の補完',
  clip: '外れ値の切り詰め',
  log: '対数変換',
  standardize: '標準化',
  minmax: '最小最大正規化',
  one_hot: 'ワンホットエンコード',
  label_encode: 'ラベルエンコード',
  datetime_parts: '日時の分解',
  lag: 'ラグと移動平均',
  resize: '画像のリサイズ',
  grayscale: 'グレースケール化',
  rgb: 'RGB への変換',
  normalize: '画素の正規化',
  vocabulary: '語彙の作成とトークン化',
  resize_mask: 'マスクのリサイズ',
  sample_points: '点の数の統一',
  normalize_cloud: '点群の正規化',
  resample: 'リサンプリング',
  mix_channels: 'チャンネル数の統一',
  fix_length: '長さの統一',
}

type Step = NonNullable<NonNullable<RunSummary['inputs']>['steps']>[number]

/** 手順の 1 行 (日本語の名前と, かける列) */
export function stepText(step: Step): string {
  const name = Object.hasOwn(STEP_NAMES, step.op) ? STEP_NAMES[step.op]! : step.op
  return step.columns && step.columns.length > 0 ? `${name} (${step.columns.join('、')})` : name
}

/** 値を短い文字列にする (config の差分の値) */
function valueText(value: unknown): string {
  if (value === undefined) return '-'
  if (typeof value === 'string') return value
  return JSON.stringify(value)
}

/** 2 つの値が同じか (config の差分の値は JSON の値) */
function same(a: unknown, b: unknown): boolean {
  return JSON.stringify(a) === JSON.stringify(b)
}

/** 辞書のキーを並べ替えた JSON の文字列 (書いた順に依らずに値を比べるため) */
function stableText(value: unknown): string {
  return JSON.stringify(value, (_key, item: unknown) =>
    item && typeof item === 'object' && !Array.isArray(item)
      ? Object.fromEntries(
          Object.entries(item as Record<string, unknown>).sort(([a], [b]) =>
            a < b ? -1 : a > b ? 1 : 0,
          ),
        )
      : item,
  )
}

/**
 * 手順を比べるための形 (列の削除は列の並び順を問わない)
 *
 * データの分析の段階で列を外し直すと, 同じ列でも削除の並び順が変わる. 結果は同じなので違いにしない
 */
export function stepsKey(steps: Step[]): string {
  return stableText(
    steps.map((step) =>
      step.op === 'drop_columns' ? { ...step, columns: [...(step.columns ?? [])].sort() } : step,
    ),
  )
}

type Reading = NonNullable<NonNullable<RunSummary['inputs']>['reading']>

/** 条件から作る列 1 つ (読み込みの設定 derive の項目. 名前の無い項目は読まない) */
interface Derived {
  name: string
  column: unknown
  compare: unknown
  value: unknown
  /** 項目の全ての設定 (合う値と合わない値も含めて比べるため) */
  raw: Record<string, unknown>
}

/** 読み方の設定にある, 条件から作る列 (1 つなら辞書でも書ける. ML-EDA の derive_columns と同じ) */
function derivedColumns(reading: Reading): Derived[] {
  const specs = reading.options?.derive
  const list = Array.isArray(specs) ? specs : specs && typeof specs === 'object' ? [specs] : []
  const found: Derived[] = []
  for (const spec of list) {
    if (!spec || typeof spec !== 'object' || Array.isArray(spec)) continue
    const raw = spec as Record<string, unknown>
    if (typeof raw.name !== 'string' || raw.name.trim() === '') continue
    found.push({
      name: raw.name.trim(),
      column: raw.column,
      compare: raw.compare ?? '==',
      value: raw.value,
      raw,
    })
  }
  return found
}

/** 2 つの語をつなぐ (英数字との間だけ空白を入れる) */
function joinWords(left: string, right: string): string {
  return /[\x21-\x7e]$/.test(left) || /^[\x21-\x7e]/.test(right)
    ? `${left} ${right}`
    : `${left}${right}`
}

/** 比べ方と値を言葉にする (例: 1 以上). 分からない比べ方は null */
function predicateText(compare: unknown, value: unknown): string | null {
  const text = valueText(value)
  switch (compare) {
    case '==':
      return text
    case '!=':
      return `${text} 以外`
    case '<':
      return `${text} 未満`
    case '<=':
      return `${text} 以下`
    case '>':
      return `${text} より大きい`
    case '>=':
      return `${text} 以上`
    case 'in':
      return Array.isArray(value) ? `${value.map(valueText).join('、')} のどれか` : null
    case 'notna':
      return '欠損でない'
    case 'isna':
      return '欠損'
    default:
      return null
  }
}

/** 条件から作る列の条件を言葉にする (例: rain が 1 以上). 分からなければ null */
function conditionText(derived: Derived): string | null {
  const predicate = predicateText(derived.compare, derived.value)
  if (typeof derived.column !== 'string' || predicate === null) return null
  return joinWords(`${derived.column} が`, predicate)
}

/** 実験の読み方にある, 条件から作る列の 1 行 (例: umbrella (rain が 1 以上)) */
export function derivedText(reading: Reading): string {
  const derived = derivedColumns(reading)
  if (derived.length === 0) return 'なし'
  return derived
    .map((item) => {
      const condition = conditionText(item)
      return condition ? `${item.name} (${condition})` : item.name
    })
    .join('、')
}

/** 読み方を比べるための形 (書いた順に依らない) */
export function readingKey(reading: Reading): string {
  return stableText(reading)
}

/** 作り方の変わった列を言葉にする (例: umbrella の作り方を、rain が 1 以上から 5 以上に変えた) */
function derivedChange(before: Derived, after: Derived): string {
  const was = conditionText(before)
  const now = conditionText(after)
  if (!was || !now || was === now) return `${after.name} の作り方を変えた`
  // 元の列が同じなら, 2 つ目の列の名前を省く
  const nowText =
    before.column === after.column ? (predicateText(after.compare, after.value) ?? now) : now
  return `${after.name} の作り方を、${joinWords(joinWords(was, 'から'), joinWords(nowText, 'に'))}変えた`
}

/**
 * 元のデータの読み方の違い
 *
 * 条件から作る列 (傘を持っていくのは雨が何 mm 以上の日か, など) は, 同じ名前の列ごとに条件を言葉にする.
 * 他の設定 (読み込みの種類, 列の位置, 作る列を足した・外した) の違いは「データの読み方を変えた」に
 * まとめる
 */
function readingChanges(before: Reading, after: Reading): RunChange[] {
  const changes: RunChange[] = []
  const was = derivedColumns(before)
  const now = derivedColumns(after)
  for (const item of now) {
    const old = was.find((other) => other.name === item.name)
    if (old && stableText(old.raw) !== stableText(item.raw))
      changes.push({ kind: 'reading', text: derivedChange(old, item) })
  }
  const rest = (reading: Reading, derived: Derived[]) => {
    const { derive: _derive, ...options } = reading.options ?? {}
    return stableText({
      loader: reading.loader,
      options,
      names: derived.map((item) => item.name).sort(),
    })
  }
  if (rest(before, was) !== rest(after, now))
    changes.push({ kind: 'reading', text: 'データの読み方を変えた' })
  return changes
}

/** 実験の違いの 1 つ (何が, どう違うか) */
export interface RunChange {
  /** 違いの種類 (データの読み方, 使った列, 前処理の手順, モデルの定義, 学習の設定) */
  kind: 'reading' | 'features' | 'steps' | 'model' | 'config'
  /** 名前の案に使う短い言い方 (例: rain の列を足した) */
  text: string
}

/** 列の削除以外の手順 (使った列の違いと重ねて数えないため) */
function stepsBesidesDrop(steps: Step[]): Step[] {
  return steps.filter((step) => step.op !== 'drop_columns')
}

/**
 * 前の実験 before から実験 after への違いを, ユーザーの言葉で並べる
 *
 * 元のデータの読み方, 使った列, 前処理の手順, モデルの定義, 学習の設定 (config の差分) の順.
 * 読み方は, 目的変数の作り方のようにユーザーが自分で変えた一番大事な違いなので先に出す.
 * 使った列が変われば, 列の削除の手順の違いは数えない (同じことを 2 回言わないため).
 * 分からないもの (読めない入力, 読み方を記録していない前の実験) は比べない
 */
export function changesBetween(before: RunSummary, after: RunSummary): RunChange[] {
  const changes: RunChange[] = []
  const wasReading = before.inputs?.reading
  const nowReading = after.inputs?.reading
  if (wasReading && nowReading) changes.push(...readingChanges(wasReading, nowReading))
  const was = before.inputs?.features
  const now = after.inputs?.features
  let featuresChanged = false
  if (was && now) {
    const added = now.filter((name) => !was.includes(name))
    const removed = was.filter((name) => !now.includes(name))
    if (added.length > 0)
      changes.push({ kind: 'features', text: `${added.join(' と ')} の列を足した` })
    if (removed.length > 0)
      changes.push({ kind: 'features', text: `${removed.join(' と ')} の列を外した` })
    featuresChanged = added.length > 0 || removed.length > 0
  }
  const wasSteps = before.inputs?.steps
  const nowSteps = after.inputs?.steps
  if (wasSteps && nowSteps) {
    const differs = featuresChanged
      ? !same(stepsBesidesDrop(wasSteps), stepsBesidesDrop(nowSteps))
      : stepsKey(wasSteps) !== stepsKey(nowSteps)
    if (differs) changes.push({ kind: 'steps', text: '前処理の手順を変えた' })
  }
  const wasModel = before.model?.sha256
  const nowModel = after.model?.sha256
  if (wasModel && nowModel && wasModel !== nowModel) {
    const named = before.model?.name !== after.model?.name
    changes.push({
      kind: 'model',
      text: named ? `モデルの定義を ${after.model?.name} にした` : 'モデルの定義を変えた',
    })
  }
  const keys = [...new Set([...Object.keys(before.diff), ...Object.keys(after.diff)])].sort()
  for (const key of keys) {
    if (same(before.diff[key], after.diff[key])) continue
    changes.push({
      kind: 'config',
      text:
        after.diff[key] === undefined
          ? `${key} を default に戻した`
          : `${key} を ${valueText(after.diff[key])} にした`,
    })
  }
  return changes
}

/**
 * experiment.name が同じ実験のうち, run の直前に始めて完了した実験 (無ければ null)
 *
 * 失敗した実験と学習中の実験は, 使った列などを読めないことがあるので前の実験にしない
 */
export function previousRun(run: RunSummary, runs: RunSummary[]): RunSummary | null {
  let found: RunSummary | null = null
  for (const other of runs) {
    if (other.id === run.id || other.name !== run.name) continue
    if (other.status !== 'completed') continue
    if (other.started_at >= run.started_at) continue
    if (!found || other.started_at > found.started_at) found = other
  }
  return found
}

/** 名前の長さの上限 (サーバーと同じ) */
export const TITLE_LIMIT = 60

/**
 * 名前を付けていない実験への名前の案 (前の実験との違いから. 違いが分からなければ null)
 *
 * 学習の設定の違いは多くなりやすいので, 読み方, 使った列, 前処理の違いを先にし, 2 つまでにする.
 * 使った列が変わるとモデルの入力の幅も変わるので, そのときはモデルの定義の違いを案に入れない.
 * 名前の上限に入らない違いは落とし, 1 つ目も入らなければ末尾を「…」にして切る
 */
export function suggestedTitle(run: RunSummary, runs: RunSummary[]): string | null {
  const before = previousRun(run, runs)
  if (!before) return null
  const changes = changesBetween(before, run)
  const featuresChanged = changes.some((change) => change.kind === 'features')
  const shown = changes.filter((change) => !(featuresChanged && change.kind === 'model'))
  if (shown.length === 0) return null
  let title = shown[0]!.text
  if (title.length > TITLE_LIMIT) return `${title.slice(0, TITLE_LIMIT - 1).trimEnd()}…`
  const second = shown[1]
  if (second && title.length + 1 + second.text.length <= TITLE_LIMIT) title += `、${second.text}`
  return title
}

/** 一覧と比較に出す実験の名前 (付けた名前, 無ければ名前の案) と, 案かどうか */
export function runTitle(
  run: RunSummary,
  runs: RunSummary[],
  note: RunNote | undefined,
): { text: string; suggested: boolean } | null {
  if (note?.title) return { text: note.title, suggested: false }
  const text = suggestedTitle(run, runs)
  return text ? { text, suggested: true } : null
}
