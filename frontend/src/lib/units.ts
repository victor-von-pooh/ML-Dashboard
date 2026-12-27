import type { RunSummary, ValueUnit } from '../api/client'
import type { NamedRun } from './evaluations'
import { formatMetric } from './format'
import { isUnitless } from './metrics'
import { STAGE_NAMES } from './stage'

/** 目的変数の値を変えていない実験の単位の名前 (ML-Quest の ORIGINAL_UNIT) */
const ORIGINAL_UNIT = '元の単位'

/** 元の値に戻せない手順をかけた単位の名前の頭 (バックエンドの value_units.py が付ける) */
const REBUILT_HEAD = '前処理で作り直した値'

/**
 * 標準化の標準偏差など, 前処理で割る数の比がここまでなら同じ単位とみなす. 学習用の行を少し足した
 * だけでも割る数は変わり, そのたびにベストを選べなくなるのを防ぐため
 */
const SAME_SCALE = 1.02

/**
 * 検証用の値を数えた単位の名前. 目的変数の値をそのまま使った実験と, 単位が無いか分からない値は null
 */
export function changedUnit(run: NamedRun): string | null {
  const unit = run.target_unit
  const plain = !run.best || run.target_kind === 'class' || isUnitless(run.best.monitor)
  return plain || unit == null || unit.name === ORIGINAL_UNIT ? null : unit.name
}

/**
 * クラスを当てる実験か. 途中で止めた実験は自分の記録だけでは分からないことがあるので, 名前が同じ
 * 実験を合わせて見る. 数を当てると分かる実験が 1 つでもあれば, 単位を見る側にする
 */
export function predictsClass(runs: Pick<NamedRun, 'target_kind'>[]): boolean {
  const kinds = new Set(runs.map((run) => run.target_kind))
  return kinds.has('class') && !kinds.has('value')
}

/** 単位が同じ実験の組 */
export interface UnitGroup<T> {
  /** 他の組と見分けるための値 */
  id: string
  /** 手順が同じかを比べる値 (ValueUnit の key) */
  key: string
  /** 画面に出す単位の名前. 同じ名前の別の組があれば, 前処理で割る数か番号を添える */
  label: string
  /** 前処理で割る数の名前 (標準化なら標準偏差. 割っていなければ null) */
  scale: string | null
  runs: T[]
}

/**
 * 実験を, 値の大小を比べてよい同じ単位の組に分ける. 単位の分からない実験は入れない.
 * 組の中のどの 2 つの実験も同じ単位なので, 1 組にまとまれば全ての実験を比べてよい
 */
export function groupByUnit<T>(
  runs: T[],
  read: (run: T) => ValueUnit | null | undefined,
): UnitGroup<T>[] {
  const counted = runs.flatMap((run) => {
    const unit = read(run)
    return unit == null ? [] : [{ run, unit }]
  })
  // 前処理で割る数の小さい順に入れて, 実験の並びが違っても同じ組になるようにする
  counted.sort((a, b) => compareScales(a.unit.scales, b.unit.scales))
  const groups: { unit: ValueUnit; low: number[]; high: number[]; runs: T[] }[] = []
  for (const { run, unit } of counted) {
    const group = groups.find(
      ({ unit: first, low, high }) =>
        first.key === unit.key &&
        unit.scales.every(
          (scale, index) =>
            Math.max(high[index]!, scale) <= Math.min(low[index]!, scale) * SAME_SCALE,
        ),
    )
    if (!group) {
      groups.push({ unit, low: unit.scales, high: unit.scales, runs: [run] })
      continue
    }
    group.low = group.low.map((scale, index) => Math.min(scale, unit.scales[index]!))
    group.high = group.high.map((scale, index) => Math.max(scale, unit.scales[index]!))
    group.runs.push(run)
  }
  return groups.map((group) => {
    const middles = group.low.map((scale, index) => Math.sqrt(scale * group.high[index]!))
    const same = groups.filter((item) => item.unit.name === group.unit.name)
    // 正解の列が 1 つで割る数だけが違う組は, その数で見分ける
    const scaled = same.every((item) => item.unit.key === group.unit.key && item.low.length === 1)
    const mark = scaled
      ? ` (${group.unit.scale_name} 約 ${formatMetric(Number(middles[0]!.toPrecision(3)))})`
      : ` その ${same.indexOf(group) + 1}`
    return {
      id: [group.unit.key, ...middles.map((scale) => scale.toPrecision(3))].join(':'),
      key: group.unit.key,
      label: `${group.unit.name}${same.length > 1 ? mark : ''}`,
      scale: group.unit.scale_name ?? null,
      runs: group.runs,
    }
  })
}

/** 前処理で割る数の並びを, 初めに違う数の大小で比べる */
function compareScales(a: number[], b: number[]): number {
  const index = a.findIndex((scale, position) => scale !== b[position])
  return index < 0 ? 0 : a[index]! - (b[index] ?? 0)
}

/** 単位を見る値. target は検証用の値と学習曲線, test はテスト用のずれ */
type UnitKind = 'target' | 'test'

/** 名前が同じ実験の, 単位の分かれ方 */
export interface UnitMix<T extends NamedRun = NamedRun> {
  groups: UnitGroup<T>[]
  /** 値はあるのに単位の分からない実験 */
  unknown: T[]
}

/** 名前が同じ実験を単位で分ける. known は, クラスを当てる実験かを見る名前が同じ全ての実験 */
function unitMix<T extends NamedRun>(
  runs: T[],
  kind: UnitKind,
  known: NamedRun[] = runs,
): UnitMix<T> {
  // クラスを当てる実験の検証用の値と, 正解率などには単位が無い
  if (kind === 'target' && predictsClass(known)) return { groups: [], unknown: [] }
  const shown =
    kind === 'target' ? runs.filter((run) => !isUnitless(run.best?.monitor ?? '')) : runs
  const read = (run: T) => (kind === 'target' ? run.target_unit : run.evaluations?.value_unit)
  const counted = (run: T) =>
    kind === 'target' ? run.best != null : (run.evaluations?.values ?? []).length > 0
  return {
    groups: groupByUnit(shown, read),
    unknown: shown.filter((run) => read(run) == null && counted(run)),
  }
}

/**
 * 値の大小を比べられない実験が混ざっている名前と, 単位の分かれ方. 違う単位が混ざるときと, 単位の
 * 分かる実験と分からない実験が混ざるときに入る. どの実験の単位も分からなければ入れない. 比べる相手は
 * 「最も良い実験」と同じく名前が同じ実験で, 別の問題の実験とは比べない. all は, 並べていない実験も
 * 入れたプロジェクトの実験 (クラスを当てる実験かを見るのに使う)
 *
 * 検証用の値 (target) は, どの学習のスクリプトも元の単位に戻さない. テスト用のずれ (test) は, 今の
 * スクリプトは元の単位で, 前のスクリプトは対数などをかけた後の値で数えている
 */
export function mixedUnits<T extends NamedRun>(
  runs: T[],
  kind: UnitKind,
  all: NamedRun[] = [],
): Map<string, UnitMix<T>> {
  const names = new Map<string, T[]>()
  for (const run of runs) names.set(run.name, [...(names.get(run.name) ?? []), run])
  const mixes = [...names].map(([name, same]) => {
    const known = [...same, ...all.filter((run) => run.name === name)]
    return [name, unitMix(same, kind, known)] as const
  })
  return new Map(
    mixes.filter(
      ([, { groups, unknown }]) => groups.length > 0 && groups.length + unknown.length > 1,
    ),
  )
}

/** 比べられない実験が混ざっている実験に添える, 単位の名前 (分からなければ null) */
export function unitLabels<T extends NamedRun>(
  mixes: Map<string, UnitMix<T>>,
): Map<T, string | null> {
  const labels = new Map<T, string | null>()
  for (const { groups, unknown } of mixes.values()) {
    for (const { label, runs } of groups) for (const run of runs) labels.set(run, label)
    for (const run of unknown) labels.set(run, null)
  }
  return labels
}

/** 最も良い実験を選んだ結果 */
export interface BestChoice {
  /** 選ぶ相手にした実験の名前 */
  name?: string
  /** 最も良い実験 (選べなければ undefined) */
  run?: RunSummary
  /** 検証用の値の単位が違う実験が混ざっていて, 選んでいないか */
  mixed: boolean
  /** 単位が分からないので候補に入れなかった実験の数 */
  unknown: number
}

/**
 * 最新の実験と同じ名前と指標の実験の中で最も良い実験を選ぶ. 検証用の値の単位が違う実験が
 * 混ざるときは, 値の小さい単位の実験が良く見えるだけなので選ばない. 単位が分かる実験と分からない
 * 実験が混ざるとき (書き出し直したデータセットで前に学習を止めた実験など) は, 分かる実験から選ぶ.
 * 検証用の値に単位が無い実験 (クラスを当てる, 正解率を監視する) は, 単位を見ずに選ぶ
 */
export function chooseBest(runs: RunSummary[], latest?: RunSummary): BestChoice {
  const name = latest?.name
  const named = runs.filter((run) => run.name === name)
  const same = named.filter((run) => run.best && run.best.monitor === latest?.best?.monitor)
  const { groups, unknown } = unitMix(same, 'target', named)
  if (groups.length > 1) return { name, mixed: true, unknown: 0 }
  const candidates = groups[0]?.runs ?? same
  const run = candidates.reduce<RunSummary | undefined>((best, item) => {
    if (!best?.best || !item.best) return item
    const better =
      item.best.mode === 'max'
        ? item.best.value > best.best.value
        : item.best.value < best.best.value
    return better ? item : best
  }, undefined)
  return { name, run, mixed: false, unknown: groups.length > 0 ? unknown.length : 0 }
}

/**
 * 検証用の値を比べられない実験が混ざっていることの知らせの文. 理由, ベストの選び方, 代わりの
 * 比べ方の順に書く. best はベストを選ぶ画面で, runs の中から選んだ結果
 */
export function targetNote<T extends NamedRun>(
  mix: UnitMix<T>,
  runs: T[],
  best?: BestChoice,
): string {
  // 標準偏差などだけが違うか. 学習用の行が違うので, テスト用の行も違うことが多い
  const rescaled = mix.groups.length > 1 && new Set(mix.groups.map(({ key }) => key)).size === 1
  const reason =
    mix.groups.length < 2
      ? '検証用の値の単位が分からない実験が混ざっています。その実験の検証用の値と学習曲線は、ほかの実験と大小を比べられません。'
      : rescaled
        ? `目的変数の前処理に使った${mix.groups[0]!.scale}が違う実験が混ざっています。この値は学習用の行から決まるので、同じ前処理でもデータや分割が違えば変わります。検証用の値と学習曲線はこの値で割った後の数なので、大小を比べられません。`
        : '目的変数にかけた前処理 (対数変換など) が違う実験が混ざっています。検証用の値と学習曲線は前処理の後の単位なので、大小を比べられません。'
  const chosen = best?.mixed
    ? 'そのため、ベストは選んでいません。'
    : best && best.unknown > 0
      ? 'ベストは、単位の分かる実験から選んでいます。'
      : ''
  return `${reason}${chosen}${testAdvice(mix, runs, rescaled)}`
}

/** 検証用の値の代わりに, テスト用のずれでどう比べればよいかの文 (書くことが無ければ空) */
function testAdvice<T extends NamedRun>(mix: UnitMix<T>, runs: T[], rescaled: boolean): string {
  const { groups, unknown } = unitMix(runs, 'test')
  const largest = Math.max(0, ...groups.map((group) => group.runs.length))
  const total = groups.reduce((sum, group) => sum + group.runs.length, unknown.length)
  const rows = rescaled ? 'テスト用の行が違う実験どうしでは、行の違いによる差も入ります。' : ''
  const [first] = groups
  if (!first || total < 2) {
    return mix.groups.length > 1 ? '検証用の値は、単位が同じ実験どうしで比べてください。' : ''
  }
  if (groups.length + unknown.length === 1) {
    const text = `テスト用のずれは${first.label}でそろっているので、`
    if (mix.groups.length > 1) {
      return `${text}どの実験が良いかはテスト用の値で比べてください。${rows}`
    }
    const covered = mix.unknown.some((run) => first.runs.includes(run))
    return covered ? `${text}テスト用の値なら比べられます。` : ''
  }
  if (largest < 2) {
    // 前の学習のスクリプトは, 対数などをかけた後の値でテスト用のずれを数えていた
    const old =
      groups.some(({ label }) => label !== ORIGINAL_UNIT) &&
      groups.every(({ label }) => !label.startsWith(REBUILT_HEAD))
    return `テスト用のずれも、単位が同じと分かる実験はまだありません。${
      old
        ? `前のバージョンで書き出した学習のプロジェクトなら、${STAGE_NAMES.problem}の段階で書き出し直してから学習し直すと、テスト用のずれが元の単位でそろいます。部品を組み合わせて作ったプロジェクトでは元の単位に戻らないので、比べたい実験の目的変数の前処理をそろえて学習し直してください。`
        : ''
    }`
  }
  const why =
    groups.length > 1
      ? 'テスト用のずれも実験によって単位が違うので'
      : 'テスト用のずれも単位の分からない実験があるので'
  return `${why}、「テスト用のずれは〜」のバッジが同じ実験どうしを、テスト用の値で比べてください。${unknownAdvice(unknown.length)}${rows}`
}

/** テスト用のずれの単位が分からない実験が count 個あるときに, 不明どうしも比べられないと伝える文 */
export function unknownAdvice(count: number): string {
  return count > 1
    ? '「テスト用のずれの単位は不明」の実験どうしは、単位が同じとは限らないので比べられません。'
    : ''
}
