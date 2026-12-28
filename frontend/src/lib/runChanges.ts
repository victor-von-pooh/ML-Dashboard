import type { RunNote, RunSummary } from '../api/client'
import { isKnownKey, numberChange } from './composeNumbers'
import { configLabel, configValueText } from './configNames'
import { stepName } from './names'

type Step = NonNullable<NonNullable<RunSummary['inputs']>['steps']>[number]

/** 手順の 1 行 (日本語の名前と, かける列) */
export function stepText(step: Step): string {
  const name = stepName(step.op)
  return step.columns && step.columns.length > 0 ? `${name} (${step.columns.join('、')})` : name
}

/** 値を短い文字列にする (作る列の条件の値) */
function valueText(value: unknown): string {
  if (value === undefined) return '-'
  if (typeof value === 'string') return value
  return JSON.stringify(value)
}

/** ML-Found が diff.yaml で, 片方に無い項目を表す文字列 */
const UNDEFINED_MARK = '<未定義>'

/**
 * config の差分の 1 項目の, 実験で使った値
 *
 * diff.yaml は項目ごとに default の値 (default) と実験の値 (experiment) を持つ.
 * 差分に無い項目 (default と同じ値) は undefined, default にあって実験に無い項目
 * (Optimizer を替えて無くなった引数など) は UNDEFINED_MARK のまま返す
 */
function experimentValue(entry: unknown): unknown {
  return entry && typeof entry === 'object' && !Array.isArray(entry) && 'experiment' in entry
    ? (entry as { experiment: unknown }).experiment
    : entry
}

/** config の差分の 1 項目の, default の値. 分からなければ undefined */
function defaultValue(entry: unknown): unknown {
  return entry && typeof entry === 'object' && !Array.isArray(entry) && 'default' in entry
    ? (entry as { default: unknown }).default
    : undefined
}

/**
 * config の差分の値を文に入れる形にする (真偽値の「する」「しない」は「」で囲む)
 */
function configValueWords(value: unknown): string {
  const text = configValueText(value)
  return typeof value === 'boolean' ? `「${text}」` : text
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
 * 列の削除の列を名前の順にそろえた手順 (比べるときと表に出すときに使う)
 *
 * データの分析の段階で列を外し直すと, 同じ列でも削除の並び順が変わる. 結果は同じなので違いにしない
 */
export function sortedSteps(steps: Step[]): Step[] {
  return steps.map((step) =>
    step.op === 'drop_columns' ? { ...step, columns: [...(step.columns ?? [])].sort() } : step,
  )
}

type Reading = NonNullable<NonNullable<RunSummary['inputs']>['reading']>

/** 条件から作る列 1 つ (読み込みの設定 derive の項目. 名前の無い項目は読まない) */
interface Derived {
  name: string
  column: unknown
  compare: unknown
  value: unknown
  /** 条件に合う行と合わない行に入れる値 */
  positive: unknown
  negative: unknown
}

/**
 * 読み方の設定にある, 条件から作る列 (名前の順)
 *
 * 1 つなら辞書でも書ける. 名前は文字列にして前後の空白を除く (ML-EDA の derive_columns と同じ).
 * 名前の順に並べるのは, 書いた順だけの違いを違いにしないため
 */
function derivedColumns(reading: Reading): Derived[] {
  const specs = reading.options?.derive
  const list = Array.isArray(specs) ? specs : specs && typeof specs === 'object' ? [specs] : []
  const found: Derived[] = []
  for (const spec of list) {
    if (!spec || typeof spec !== 'object' || Array.isArray(spec)) continue
    const raw = spec as Record<string, unknown>
    const name = raw.name ? String(raw.name).trim() : ''
    if (name === '') continue
    found.push({
      name,
      column: raw.column,
      compare: raw.compare === undefined ? '==' : raw.compare,
      value: raw.value,
      // 書いていなければ 1 と 0 (null と書いたときは null のまま. ML-EDA と同じ)
      positive: raw.positive === undefined ? 1 : raw.positive,
      negative: raw.negative === undefined ? 0 : raw.negative,
    })
  }
  return found.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0))
}

/** 2 つの語をつなぐ (英数字との間だけ空白を入れる) */
function joinWords(left: string, right: string): string {
  return /[\x21-\x7e]$/.test(left) || /^[\x21-\x7e]/.test(right)
    ? `${left} ${right}`
    : `${left}${right}`
}

/** 比べ方と値の言葉 (例: 1 以上) と, 「から」「に」の前に「という条件」が要るか */
interface Predicate {
  text: string
  /** 形容詞や否定で終わる言い方 (「1 より大きいから」と崩れるもの) */
  needsNoun: boolean
}

/**
 * 比べる値を数として読む (読めなければ null)
 *
 * ML-EDA の number_value と同じ読み方. 真偽値は数にしない. 文字列は全角を半角にし, 前後の空白と
 * 桁区切りのカンマを除いて読む
 */
export function numberValue(value: unknown): number | null {
  if (typeof value === 'number') return value
  if (typeof value !== 'string') return null
  const text = value.normalize('NFKC').trim().replaceAll(',', '').replaceAll('_', '')
  if (/^[+-]?(inf|infinity)$/i.test(text)) return text.startsWith('-') ? -Infinity : Infinity
  if (/^[+-]?nan$/i.test(text)) return NaN
  if (!/^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i.test(text)) return null
  return Number(text)
}

/**
 * 値を条件の文に書く形にする
 *
 * 数として読める文字列は「」で囲む. 数の列でなければ, ML-EDA は文字列のまま比べるので, '1' と 1 は
 * 違う条件になりうる. 見分けられるように書き分ける
 */
function literalText(value: unknown): string {
  return typeof value === 'string' && numberValue(value) !== null
    ? `「${value}」`
    : valueText(value)
}

/**
 * 比べ方と値を言葉にする. 分からない比べ方は null
 *
 * 値の扱いは ML-EDA の compared_values に合わせる. 大小を比べる (<, <=, >, >=) ときは数にそろえる
 * ので, '1' と 1.0 と '1,000' のような書き方の違いは同じ条件になる. 他の比べ方では, 数の列なら数に
 * そろえるが, 列の型はここでは分からないので書いた値のまま比べる. in の値は, 文字列ならカンマで
 * 分けて前後の空白を除き, リストでも文字列でもなければ 1 つの値とする
 */
function predicateOf(compare: unknown, value: unknown): Predicate | null {
  const ordered = (words: string): Predicate | null => {
    const number = numberValue(value)
    const text = number !== null ? String(number) : literalText(value)
    return { text: joinWords(text, words), needsNoun: words === 'より大きい' }
  }
  const plain = (words: string): Predicate => ({ text: words, needsNoun: false })
  switch (compare) {
    case '==':
      return { text: joinWords(literalText(value), 'と同じ'), needsNoun: true }
    case '!=':
      return plain(joinWords(literalText(value), '以外'))
    case '<':
      return ordered('未満')
    case '<=':
      return ordered('以下')
    case '>':
      return ordered('より大きい')
    case '>=':
      return ordered('以上')
    case 'in': {
      const items =
        typeof value === 'string' ? value.split(',') : Array.isArray(value) ? value : [value]
      const texts = items.map((item) => literalText(typeof item === 'string' ? item.trim() : item))
      return plain(joinWords(texts.join('、'), 'のどれか'))
    }
    case 'notna':
      return { text: '欠損でない', needsNoun: true }
    case 'isna':
      return plain('欠損')
    default:
      return null
  }
}

/** 条件から作る列の条件の言葉 (例: rain が 1 以上). 分からなければ null */
function conditionOf(derived: Derived): Predicate | null {
  const predicate = predicateOf(derived.compare, derived.value)
  if (typeof derived.column !== 'string' || predicate === null) return null
  return { ...predicate, text: joinWords(`${derived.column} が`, predicate.text) }
}

/** 入れる値が既定 (1 と 0) でなければ, その言い方 (例: 合うとき yes、合わないとき no) */
function labelsText(derived: Derived): string | null {
  if (derived.positive === 1 && derived.negative === 0) return null
  // null と書いた値は欠損になる
  const label = (value: unknown) => (value === null ? '欠損' : literalText(value))
  return `${joinWords('合うとき', label(derived.positive))}、${joinWords('合わないとき', label(derived.negative))}`
}

/** 条件から作る列 1 つの説明 (例: umbrella (rain が 1 以上)). 比べるときもこの文字列を使う */
function derivedItemText(derived: Derived): string {
  const condition = conditionOf(derived)
  const parts = [condition ? condition.text : '条件が分かりません', labelsText(derived)].filter(
    (part): part is string => part !== null,
  )
  return `${derived.name} (${parts.join('、')})`
}

/** 実験の読み方にある, 条件から作る列の 1 行 (名前の順. 無ければ「なし」) */
export function derivedText(reading: Reading): string {
  const derived = derivedColumns(reading)
  return derived.length > 0 ? derived.map(derivedItemText).join('、') : 'なし'
}

/** 「から」「に」の前の言い方 (形容詞や否定で終わるときは「という条件」を付ける) */
function asNoun(predicate: Predicate): string {
  return predicate.needsNoun ? `${predicate.text}という条件` : predicate.text
}

/**
 * 作り方の変わった列を言葉にする (例: umbrella の作り方を、rain が 1 以上から 5 以上に変えた)
 */
function derivedChange(before: Derived, after: Derived): string {
  const was = conditionOf(before)
  const now = conditionOf(after)
  // 比べ方を言葉にできない (ML-EDA が受け付けない比べ方) ときは, 作り方を変えたとだけ書く
  if (!was || !now) return `${after.name} の作り方を変えた`
  // 条件が同じなら, 違うのは合う行と合わない行に入れる値
  if (was.text === now.text) return `${after.name} の列に入れる値を変えた`
  // 元の列が同じなら, 2 つ目の列の名前を省く
  const nowPredicate =
    before.column === after.column ? (predicateOf(after.compare, after.value) ?? now) : now
  const from = joinWords(asNoun(was), 'から')
  const to = joinWords(asNoun(nowPredicate), 'に')
  return `${after.name} の作り方を、${joinWords(from, to)}変えた`
}

/**
 * 元のデータの読み方の違い
 *
 * 条件から作る列 (傘を持っていくのは雨が何 mm 以上の日か, など) は, 同じ名前の列ごとに, 画面に
 * 出す説明 (derivedItemText) で比べ, 違えば条件を言葉にする. 他の設定 (読み込みの種類, 列の位置,
 * 作る列を足した・外した) の違いは「データの読み方を変えた」にまとめる
 */
function readingChanges(before: Reading, after: Reading): RunChange[] {
  const changes: RunChange[] = []
  const was = derivedColumns(before)
  const now = derivedColumns(after)
  for (const item of now) {
    const old = was.find((other) => other.name === item.name)
    if (old && derivedItemText(old) !== derivedItemText(item))
      changes.push({ kind: 'reading', text: derivedChange(old, item) })
  }
  const rest = (reading: Reading, derived: Derived[]) => {
    const { derive: _derive, ...options } = reading.options ?? {}
    return stableText({ loader: reading.loader, options, names: derived.map((item) => item.name) })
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
 * 手順の列を名前の順にそろえる (違いを比べるとき)
 *
 * 手順の列の並びは, 手順が作る列の並びしか変えない. 使った列は並びを問わずに比べるので, 列の
 * 並びだけの違いは違いにしない (列の削除は表でもこの順に出す. sortedSteps). 列の無い列の削除は,
 * 削除が無いのと同じなので除く
 */
function columnsSorted(steps: Step[]): Step[] {
  return steps
    .filter((step) => !(step.op === 'drop_columns' && (step.columns ?? []).length === 0))
    .map((step) => ({ ...step, columns: [...(step.columns ?? [])].sort() }))
}

/**
 * 前処理の手順の違いを, 何の手順をどう変えたかで言う
 *
 * 手順は名前と列 (stepText. 列は名前の順にそろえたもの) で数え合わせる. 同じ名前の手順が 1 つずつ
 * 減って増え, 列だけが違えば「前処理の「標準化」の列を A から B にした」(列を書かない手順は
 * 「自動」. 列の無い列の削除は比べる前に除くので, 列が空から増えれば足した, 空になれば外したと
 * だけ言う). 増えた手順は「前処理に「欠損のある行の削除」を足した」, 減った手順は
 * 「前処理から「…」を外した」, 並びだけが違えば「前処理の手順の並びを変えた」. 手順の引数と
 * 当てはめた値は記録に無いので, 名前と列が同じ手順の違いは分からない
 */
function stepChanges(before: Step[], after: Step[]): RunChange[] {
  const remaining = after.map(stepText)
  const removed: Step[] = []
  for (const step of before) {
    const index = remaining.indexOf(stepText(step))
    if (index >= 0) remaining.splice(index, 1)
    else removed.push(step)
  }
  const added = after.filter((step) => {
    const index = remaining.indexOf(stepText(step))
    if (index < 0) return false
    remaining.splice(index, 1)
    return true
  })
  if (added.length === 0 && removed.length === 0)
    return [{ kind: 'steps', text: '前処理の手順の並びを変えた' }]
  const changes: RunChange[] = []
  // 同じ手順が 1 つずつ減って増えたなら, 列を変えたと言う
  for (const step of [...added]) {
    const was = removed.filter((other) => other.op === step.op)
    const now = added.filter((other) => other.op === step.op)
    if (was.length !== 1 || now.length !== 1) continue
    const from = was[0]!.columns ?? []
    const to = step.columns ?? []
    const columns = (list: string[]) => (list.length > 0 ? list.join('、') : '自動')
    const words = [columns(from), 'から', columns(to), 'にした'].reduce(
      joinWords,
      `前処理の「${stepName(step.op)}」の列を`,
    )
    changes.push({ kind: 'steps', text: words })
    added.splice(added.indexOf(step), 1)
    removed.splice(removed.indexOf(was[0]!), 1)
  }
  const quoted = (steps: Step[]) => steps.map((step) => `「${stepText(step)}」`).join('と')
  if (added.length > 0) changes.push({ kind: 'steps', text: `前処理に${quoted(added)}を足した` })
  if (removed.length > 0)
    changes.push({ kind: 'steps', text: `前処理から${quoted(removed)}を外した` })
  return changes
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
    const wasList = columnsSorted(featuresChanged ? stepsBesidesDrop(wasSteps) : wasSteps)
    const nowList = columnsSorted(featuresChanged ? stepsBesidesDrop(nowSteps) : nowSteps)
    if (!same(wasList, nowList)) changes.push(...stepChanges(wasList, nowList))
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
  // 実験の名前は, 矢印の前後の実験の名前に出ているので比べない
  const keys = [...new Set([...Object.keys(before.diff), ...Object.keys(after.diff)])]
    .filter((key) => key !== 'experiment.name')
    .sort()
  // 既定の値に戻した項目は 1 つの文にまとめ, 最初に戻した項目の場所に置く
  const reset: string[] = []
  let resetAt = -1
  const changed = keys.filter(
    (key) => !same(experimentValue(before.diff[key]), experimentValue(after.diff[key])),
  )
  // 既知の値は, 式の中の数を変えると一緒に外れる. ユーザーが変えたものではないので言わない
  const numbers = changed.some((key) => key.startsWith('compose.') && !isKnownKey(key))
  for (const key of changed) {
    if (numbers && isKnownKey(key)) continue
    const was = experimentValue(before.diff[key])
    const now = experimentValue(after.diff[key])
    // 式を組み立てた課題の数は, どの数をいくつからいくつにしたかで言う
    const present = (value: unknown) => (value === UNDEFINED_MARK ? undefined : value)
    const words = numberChange(
      key,
      present(was === undefined ? defaultValue(after.diff[key]) : was),
      present(now === undefined ? defaultValue(before.diff[key]) : now),
    )
    if (words) {
      changes.push(...words.map((text) => ({ kind: 'config' as const, text })))
      continue
    }
    const label = configLabel(key)
    if (now === undefined) {
      if (resetAt < 0) resetAt = changes.length
      reset.push(label)
      continue
    }
    changes.push({
      kind: 'config',
      // default にあって実験に無い項目は, Optimizer などを替えて指定しなくなった引数
      text:
        now === UNDEFINED_MARK
          ? joinWords(label, 'の指定をやめた')
          : joinWords(joinWords(joinWords(label, 'を'), configValueWords(now)), 'にした'),
    })
  }
  // 3 つ以上は最初の項目と数だけを書く (名前の案の上限に収まりやすくするため)
  if (reset.length > 0) {
    const items =
      reset.length >= 3 ? `${joinWords(reset[0]!, 'など')} ${reset.length} 項目` : reset.join('、')
    changes.splice(resetAt, 0, {
      kind: 'config',
      text: joinWords(joinWords(items, 'を'), '既定の値に戻した'),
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
 * 上限より長い案を「…」で切る
 *
 * 「」の中で切れると閉じない括弧が残る. そのときは開いたままの「の前まで戻し, 末尾の「と」と空白も
 * 除く (「前処理に「A」と「B」と「C…」でなく「前処理に「A」と「B」…」). 戻すと閉じた「」が 1 つも
 * 残らなければ, 「」の中を「…」で切って閉じる (「前処理に「欠損のある…」」)
 */
export function cutTitle(title: string): string {
  const cut = title.slice(0, TITLE_LIMIT - 1)
  const open = cut.lastIndexOf('「')
  if (open <= cut.lastIndexOf('」')) return `${cut.trimEnd()}…`
  const kept = cut.slice(0, open).replace(/[と\s]+$/, '')
  if (kept.includes('」')) return `${kept}…`
  // 「の中を切って閉じる. 切る範囲の末尾に「があって中が残らないときは, 「の前で切る
  const inner = title.slice(0, TITLE_LIMIT - 2)
  const inside = inner.lastIndexOf('「')
  if (inside > inner.lastIndexOf('」') && inside < inner.length - 1) {
    return `${inner.trimEnd()}…」`
  }
  return `${kept.trimEnd()}…`
}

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
  if (title.length > TITLE_LIMIT) return cutTitle(title)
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
