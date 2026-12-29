import type { Evaluation, Sample } from '../api/client'
import { isCsvSample } from './csv'
import { evaluationTitle } from './metrics'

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
  /** 1 つの求める値だけの表なら, その名前 */
  unknown: string | null
  outputs: ComposedOutput[]
}

// ML-Found が付ける名前. 使う値は use_<番号> で始まり (use_1_values, use_1_2 など),
// 名前を付けた求める値の表は solution_<名前か番号>
const USE_NAME = /^use_(\d+)(?:_|$)/
const SOLUTION_NAME = /^solution_./
/** 求めた値をまとめた評価 */
export const SOLUTION_TABLE = 'solution'
// 学んだモデルの値の図は field_<モデルの名前か番号>_<出力の番号>
const FIELD_NAME = /^field_./
// 言語モデルに書かせた文の表は written_<分割>
const WRITTEN_NAME = /^written_./
// 前と後の文を隣どうしで読み比べる, 列の順 (ここに無い列は後ろに残す)
const WRITTEN_COLUMNS = ['model', 'prompt', 'before', 'prediction', 'target']
// 使う値を音にした見本は use_<番号>_<件>_sound_<順> (件の無い値では, 件の番号も無い)
const SOUND_NAME = /^(use_\d+(?:_\d+)?)_sound_\d+$/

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
function heading(key: string, title: string | null | undefined) {
  const use = USE_NAME.exec(key)
  if (use) return { title: title ?? `使う値 ${use[1]}`, unknown: null }
  const unknown = title ?? key.slice('solution_'.length)
  return { title: `求めた値「${unknown}」`, unknown }
}

/** 言語モデルに書かせた文の表ごとのまとまり */
function writtenGroups(evaluations: Evaluation[]): ComposedGroup[] {
  return evaluations
    .filter((evaluation) => WRITTEN_NAME.test(evaluation.name))
    .map((evaluation) => {
      const { name, title, columns } = evaluation
      const first = WRITTEN_COLUMNS.filter((column) => columns.includes(column))
      const rest = columns.filter((column) => !first.includes(column))
      return {
        key: name,
        title: title ?? evaluationTitle(name) ?? '書いた文',
        unknown: null,
        outputs: [
          {
            name,
            evaluation: { ...evaluation, columns: [...first, ...rest] },
            downloadOnly: false,
          },
        ],
      }
    })
}

/**
 * 式を組み立てた実験の見本と評価を, 書かせた文, 使う値, 求めた値ごとにまとめる. 言語モデルの
 * 良し悪しは数だけでは分からないので, 書かせた文を先に出す
 */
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
      ...heading(key, title),
      outputs: outputs
        .map((output) => ({ ...output, downloadOnly: drawn && output.name === `${key}_values` }))
        .sort((a, b) => rank(a) - rank(b) || byName(a.name, b.name)),
    }
  })
  const written = writtenGroups(evaluations)
  if (result.length > 0) return [...written, ...result]
  // 使う値も名前を付けた表も無ければ, 求めた値をまとめた表と, 学んだモデルの値の図
  const group = (key: string, title: string, found: (name: string) => boolean): ComposedGroup => ({
    key,
    title,
    unknown: null,
    outputs: all.filter((output) => found(output.name)).sort((a, b) => byName(a.name, b.name)),
  })
  return [
    ...written,
    group(SOLUTION_TABLE, '求めた値', (name) => name === SOLUTION_TABLE),
    group('field', '学んだモデルの値', (name) => FIELD_NAME.test(name)),
  ].filter((item) => item.outputs.length > 0)
}

/**
 * 出すものを, 画面に並べる 1 マスずつに分ける. 聞き比べる音が離れないように, 同じ件の音 (元の音,
 * 求めた音, 比べる音) は 1 つのマスにまとめる
 */
export function outputCells(outputs: ComposedOutput[]): ComposedOutput[][] {
  const cells = new Map<string, ComposedOutput[]>()
  for (const output of outputs) {
    const item = SOUND_NAME.exec(output.name)?.[1]
    const key = item ? `${item}_sound` : output.name
    cells.set(key, [...(cells.get(key) ?? []), output])
  }
  return [...cells.values()]
}
