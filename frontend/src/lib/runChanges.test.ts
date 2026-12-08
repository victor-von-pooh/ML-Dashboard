import { describe, expect, it } from 'vitest'

import type { RunSummary } from '../api/client'
import { changesBetween, runTitle, stepText, suggestedTitle } from './runChanges'

/** 傘の段の実験 (入力の列, モデルの定義の sha256, config の差分を変えられる) */
function run(
  id: string,
  started: string,
  features: string[] | null,
  sha = 'a'.repeat(64),
  diff: Record<string, unknown> = {},
): RunSummary {
  return {
    id,
    name: 'umbrella_classification',
    started_at: started,
    diff,
    model: { name: 'model', path: 'models/model.yaml', sha256: sha, origin_known: true },
    inputs: features && {
      features,
      steps: [
        {
          op: 'drop_columns',
          columns: ['date', 'cloud'].filter((name) => !features.includes(name)),
        },
        { op: 'standardize', columns: [] },
      ],
    },
  } as unknown as RunSummary
}

const FIRST = run('u/2026-12-08/21-51-11', '2026-12-08T21:51:11', ['temp_mean', 'humidity'])
const RAIN = run(
  'u/2026-12-08/22-02-03',
  '2026-12-08T22:02:03',
  ['temp_mean', 'rain', 'humidity'],
  'b'.repeat(64),
)

describe('実験の違いと名前の案', () => {
  it('入れた列を言葉にし, 列に合わせて変わったモデルの定義は名前の案に入れない', () => {
    expect(changesBetween(FIRST, RAIN).map((change) => change.text)).toEqual([
      'rain を入れた',
      'モデルの定義を変えた',
    ])
    expect(suggestedTitle(RAIN, [FIRST, RAIN])).toBe('rain を入れた')
    // 最初の実験は比べる前の実験が無い
    expect(suggestedTitle(FIRST, [FIRST, RAIN])).toBeNull()
  })

  it('列が同じなら, config の差分とモデルの定義の違いを名前の案にする', () => {
    const lr = run(
      'u/2026-12-08/23-00-00',
      '2026-12-08T23:00:00',
      RAIN.inputs!.features!,
      'c'.repeat(64),
      {
        'optimizer.params.lr': 0.01,
      },
    )
    expect(suggestedTitle(lr, [FIRST, RAIN, lr])).toBe(
      'モデルの定義を変えた、optimizer.params.lr を 0.01 にした',
    )
  })

  it('付けた名前を名前の案より先に使う', () => {
    const note = { title: '雨の量を足した', note: '', tags: [], starred: false }
    expect(runTitle(RAIN, [FIRST, RAIN], note)).toEqual({
      text: '雨の量を足した',
      suggested: false,
    })
    expect(runTitle(RAIN, [FIRST, RAIN], undefined)).toEqual({
      text: 'rain を入れた',
      suggested: true,
    })
  })

  it('入力の分からない実験は列と手順を比べない', () => {
    const unknown = run('u/2026-12-09/00-00-00', '2026-12-09T00:00:00', null, 'b'.repeat(64))
    expect(changesBetween(RAIN, unknown)).toEqual([])
  })

  it('手順を日本語の名前と列で書く', () => {
    expect(stepText({ op: 'drop_columns', columns: ['date', 'cloud'] })).toBe(
      '列の削除 (date、cloud)',
    )
    expect(stepText({ op: 'lead', columns: [] })).toBe('lead')
  })
})
