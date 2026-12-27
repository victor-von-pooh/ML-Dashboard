import type { RunSummary, ValueUnit } from '../api/client'
import type { NamedRun } from './evaluations'
import { formatMetric } from './format'

/** 目的変数の値を変えていない実験の単位の名前 (ML-Quest の ORIGINAL_UNIT) */
const ORIGINAL_UNIT = '元の単位'

/** 元の値に戻せない手順をかけた単位の名前の頭 (バックエンドの value_units.py が付ける) */
const REBUILT_HEAD = '前処理で作り直した値'

/**
 * 割った値の比がここまでなら同じ単位とみなす. 学習用の行を少し足しただけでも標準化の標準偏差などは
 * 変わり, そのたびにベストを選べなくなるのを防ぐため
 */
const SAME_SCALE = 1.02

/** 元の単位と違う単位の名前 (元の単位か, 分からなければ null) */
export function changedUnit(unit: ValueUnit | null | undefined): string | null {
  return unit == null || unit.name === ORIGINAL_UNIT ? null : unit.name
}

/** 単位が同じ実験の組 */
export interface UnitGroup<T> {
  /** 他の組と見分けるための値 */
  id: string
  /** 手順が同じかを比べる値 (ValueUnit の key) */
  key: string
  /** 画面に出す単位の名前. 同じ名前の別の組があれば, 割った値か番号を添える */
  label: string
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
  // 割った値の小さい順に入れて, 実験の並びが違っても同じ組になるようにする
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
    // 正解の列が 1 つで割った値だけが違う組は, その値で見分ける
    const scaled = same.every((item) => item.unit.key === group.unit.key && item.low.length === 1)
    const mark = scaled
      ? ` (割った値 約 ${formatMetric(Number(middles[0]!.toPrecision(3)))})`
      : ` その ${same.indexOf(group) + 1}`
    return {
      id: [group.unit.key, ...middles.map((scale) => scale.toPrecision(3))].join(':'),
      key: group.unit.key,
      label: `${group.unit.name}${same.length > 1 ? mark : ''}`,
      runs: group.runs,
    }
  })
}

/** 割った値の並びを, 初めに違う値の大小で比べる */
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

function unitMix<T extends NamedRun>(runs: T[], kind: UnitKind): UnitMix<T> {
  const read = (run: T) => (kind === 'target' ? run.target_unit : run.evaluations?.value_unit)
  const counted = (run: T) =>
    kind === 'target' ? run.best != null : (run.evaluations?.values ?? []).length > 0
  return {
    groups: groupByUnit(runs, read),
    unknown: runs.filter((run) => read(run) == null && counted(run)),
  }
}

/**
 * 値の大小を比べられない実験が混ざっている名前と, 単位の分かれ方. 違う単位が混ざるときと, 単位の
 * 分かる実験と分からない実験が混ざるときに入る. どの実験の単位も分からなければ (分類など) 入れない.
 * 比べる相手は「最も良い実験」と同じく名前が同じ実験で, 別の問題の実験とは比べない.
 *
 * 検証用の値 (target) は, どの学習のスクリプトも元の単位に戻さない. テスト用のずれ (test) は, 今の
 * スクリプトは元の単位で, 前のスクリプトは対数などをかけた後の値で数えている
 */
export function mixedUnits<T extends NamedRun>(runs: T[], kind: UnitKind): Map<string, UnitMix<T>> {
  const names = new Map<string, T[]>()
  for (const run of runs) names.set(run.name, [...(names.get(run.name) ?? []), run])
  const mixes = [...names].map(([name, same]) => [name, unitMix(same, kind)] as const)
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
 * 実験が混ざるとき (書き出し直したデータセットで前に学習を止めた実験など) は, 分かる実験から選ぶ
 */
export function chooseBest(runs: RunSummary[], latest?: RunSummary): BestChoice {
  const name = latest?.name
  const same = runs.filter(
    (run) => run.best && run.name === name && run.best.monitor === latest?.best?.monitor,
  )
  const { groups, unknown } = unitMix(same, 'target')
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
  // 割った値だけが違うか. 学習用の行が違うので, テスト用の行も違うことが多い
  const rescaled = mix.groups.length > 1 && new Set(mix.groups.map(({ key }) => key)).size === 1
  const reason =
    mix.groups.length < 2
      ? '検証用の値の単位が分からない実験が混ざっています。その実験の検証用の値と学習曲線は、ほかの実験と大小を比べられません。'
      : rescaled
        ? '目的変数を割った値 (標準化なら標準偏差) が違う実験が混ざっています。割る値は学習用の行から決まるので、同じ前処理でもデータや分割が違えば変わります。検証用の値と学習曲線は割った後の値なので、大小を比べられません。'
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
        ? '学習のプロジェクトを書き出し直してから学習し直すと、テスト用のずれが元の単位でそろい、比べられるようになります。'
        : ''
    }`
  }
  const why =
    groups.length > 1
      ? 'テスト用のずれも実験によって単位が違うので'
      : 'テスト用のずれも単位の分からない実験があるので'
  return `${why}、「テスト用のずれは〜」のバッジが同じ実験どうしを、テスト用の値で比べてください。${rows}`
}
