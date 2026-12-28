import { describe, expect, it } from 'vitest'

import type { Evaluation, Sample } from '../api/client'
import { composedOutputs } from './composedOutputs'

function sample(name: string, kind: string, file: string, title?: string): Sample {
  return { name, kind, path: `samples/${name}/${file}`, size: 10, newer_version: false, title }
}

function evaluation(name: string, kind = 'curve', title?: string): Evaluation {
  return { name, kind, columns: [], rows: [], better: {}, guard: false, total_rows: 0, title }
}

const names = (groups: ReturnType<typeof composedOutputs>) =>
  groups.map((group) => [group.title, group.outputs.map((output) => output.name)])

describe('composedOutputs', () => {
  it('使う値ごとにまとめ, 図を表より先に並べる', () => {
    const groups = composedOutputs(
      [
        sample('use_1_values', 'file', 'final.csv', '温度'),
        sample('use_1', 'image', 'final.png', '温度'),
        sample('field_u_0', 'image', 'final.png'),
        sample('use_10', 'file', 'final.csv', '十番目'),
      ],
      [evaluation('use_2_10'), evaluation('use_2_2'), evaluation('terms', 'table')],
    )
    expect(names(groups)).toEqual([
      ['温度', ['use_1', 'use_1_values']],
      ['使う値 2', ['use_2_2', 'use_2_10']],
      ['十番目', ['use_10']],
    ])
    // 図と同じ値の点ごとの表は, 画面に表を出さない
    expect(groups[0]!.outputs.map((output) => output.downloadOnly)).toEqual([false, true])
  })

  it('図の無い使う値の表は画面に出す', () => {
    const [group] = composedOutputs([sample('use_1_values', 'file', 'final.csv')], [])
    expect(group!.outputs[0]!.downloadOnly).toBe(false)
  })

  it('名前を付けた求めた値は, 名前を添えた見出しにする', () => {
    const groups = composedOutputs(
      [
        sample('solution_1', 'file', 'final.csv', '発電量'),
        sample('solution_p', 'file', 'final.csv'),
      ],
      [evaluation('solution', 'table')],
    )
    expect(names(groups)).toEqual([
      ['求めた値「発電量」', ['solution_1']],
      ['求めた値「p」', ['solution_p']],
    ])
  })

  it('使う値も名前を付けた表も無ければ, 求めた値をまとめた表を出す', () => {
    expect(names(composedOutputs([], [evaluation('solution', 'table')]))).toEqual([
      ['求めた値', ['solution']],
    ])
    expect(composedOutputs([], [evaluation('terms', 'table')])).toEqual([])
  })

  it('使う値も名前を付けた表も無ければ, 学んだモデルの値の図も出す', () => {
    const fields = ['field_u_10', 'field_u_2'].map((name) => sample(name, 'image', 'final.png'))
    expect(names(composedOutputs(fields, [evaluation('solution', 'table')]))).toEqual([
      ['求めた値', ['solution']],
      ['学んだモデルの値', ['field_u_2', 'field_u_10']],
    ])
  })
})
