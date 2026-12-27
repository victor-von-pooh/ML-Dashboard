import type { RunSummary, ValueUnit } from '../api/client'
import { mixedNames, type NamedRun } from './evaluations'

/** 目的変数の値を変えていない実験の単位の名前 (ML-Quest の ORIGINAL_UNIT) */
const ORIGINAL_UNIT = '元の単位'

/** 元の単位と違う単位の名前 (元の単位か, 分からなければ null) */
export function changedUnit(unit: ValueUnit | null | undefined): string | null {
  return unit == null || unit.name === ORIGINAL_UNIT ? null : unit.name
}

/**
 * 検証用の値と学習曲線の単位が違う実験が混ざっている, 実験の名前. どの学習のスクリプトも検証用の
 * 値は元の単位に戻さないので, 目的変数にかけた前処理が違えば数だけでは比べられない. 比べる相手と,
 * 分からない実験の扱いは mixedUnits と同じ
 */
export function mixedTargets(runs: NamedRun[]): Set<string> {
  return mixedNames(runs, (run) => run.target_unit?.key)
}

/**
 * テスト用のずれを数えた値の単位が, どの実験でも同じならその名前. 違う単位が混ざるか, 単位の
 * 分かる実験が 2 つ無ければ null
 */
export function sharedTestUnit(runs: NamedRun[]): string | null {
  const units = runs.flatMap((run) => run.evaluations?.value_unit ?? [])
  const same = units.length > 1 && new Set(units.map((unit) => unit.key)).size === 1
  return same ? (units[0]?.name ?? null) : null
}

/** 最も良い実験を選んだ結果 */
export interface BestChoice {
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
  const same = runs.filter(
    (run) => run.best && run.name === latest?.name && run.best.monitor === latest?.best?.monitor,
  )
  const known = same.filter((run) => run.target_unit != null)
  if (mixedTargets(known).size > 0) return { mixed: true, unknown: 0 }
  const candidates = known.length > 0 ? known : same
  const run = candidates.reduce<RunSummary | undefined>((best, item) => {
    if (!best?.best || !item.best) return item
    const better =
      item.best.mode === 'max'
        ? item.best.value > best.best.value
        : item.best.value < best.best.value
    return better ? item : best
  }, undefined)
  return { run, mixed: false, unknown: same.length - candidates.length }
}
