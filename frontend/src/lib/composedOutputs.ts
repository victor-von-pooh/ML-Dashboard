import type { Evaluation, Sample } from '../api/client'
import { isCsvSample } from './csv'

/**
 * 出すもの 1 つ. 見本か評価の片方を持つ. downloadOnly は図と同じ値の点ごとの表 (行が
 * 多いので, 画面に表は出さない)
 */
export type ComposedOutput = { name: string; downloadOnly: boolean } & (
  { sample: Sample; evaluation?: undefined } | { sample?: undefined; evaluation: Evaluation }
)

export interface ComposedGroup {
  key: string
  title: string
  outputs: ComposedOutput[]
}

// ML-Found が付ける名前. 使う値は use_<番号> で始まり (use_1_values, use_1_2 など),
// 名前を付けた求める値の表は solution_<名前か番号>
const USE_NAME = /^use_(\d+)(?:_|$)/
const SOLUTION_NAME = /^solution_./
// 求めた値をまとめた評価
const SOLUTION_TABLE = 'solution'

/** まとめる先. どちらの名前でもなければ null */
function groupOf(name: string): string | null {
  const use = USE_NAME.exec(name)
  if (use) return `use_${use[1]}`
  return SOLUTION_NAME.test(name) ? name : null
}

/** 図を先に, 表, ほかのファイルの順 */
function rank(output: ComposedOutput): number {
  if (!output.sample) return output.evaluation.kind === 'curve' ? 0 : 1
  if (isCsvSample(output.sample)) return 1
  return output.sample.kind === 'file' ? 2 : 0
}

const byName = (a: string, b: string) => a.localeCompare(b, undefined, { numeric: true })

/**
 * まとまりの見出し. 使う値の題は使う値の名前, 求めた値の題は求める値の名前 (p などの
 * 名前だけでは何の表か分からないので, 言葉を添える). 題の無い実験はファイルの名前から
 */
function heading(key: string, title: string | null | undefined): string {
  const use = USE_NAME.exec(key)
  if (use) return title ?? `使う値 ${use[1]}`
  return `求めた値「${title ?? key.slice('solution_'.length)}」`
}

/** 式を組み立てた実験の見本と評価を, 使う値と求めた値ごとにまとめる */
export function composedOutputs(samples: Sample[], evaluations: Evaluation[]): ComposedGroup[] {
  // 同じ名前の見本は後に書いた方
  const latest = new Map(samples.map((sample) => [sample.name, sample]))
  const all: ComposedOutput[] = [
    ...[...latest.values()].map((sample) => ({ name: sample.name, sample, downloadOnly: false })),
    ...evaluations.map((evaluation) => ({
      name: evaluation.name,
      evaluation,
      downloadOnly: false,
    })),
  ]
  const groups = new Map<string, ComposedOutput[]>()
  for (const output of all) {
    const key = groupOf(output.name)
    if (key) groups.set(key, [...(groups.get(key) ?? []), output])
  }
  const result = [...groups.keys()].sort(byName).map((key) => {
    const outputs = groups.get(key)!
    const title = outputs.map((output) => (output.sample ?? output.evaluation).title).find(Boolean)
    const drawn = outputs.some((output) => rank(output) === 0)
    return {
      key,
      title: heading(key, title),
      outputs: outputs
        .map((output) => ({ ...output, downloadOnly: drawn && output.name === `${key}_values` }))
        .sort((a, b) => rank(a) - rank(b) || byName(a.name, b.name)),
    }
  })
  if (result.length > 0) return result
  // 使う値も名前を付けた表も無ければ, 求めた値をまとめた表
  const solution = evaluations.find((evaluation) => evaluation.name === SOLUTION_TABLE)
  return solution
    ? [
        {
          key: SOLUTION_TABLE,
          title: '求めた値',
          outputs: [{ name: SOLUTION_TABLE, evaluation: solution, downloadOnly: false }],
        },
      ]
    : []
}
