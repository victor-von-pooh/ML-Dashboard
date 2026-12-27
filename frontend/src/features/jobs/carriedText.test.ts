import { parse } from 'yaml'
import { describe, expect, it } from 'vitest'

import { moveEdits, writeCarried } from './carriedText'

const entry = (key: string, value: unknown) => ({ key, value, template: null })

describe('writeCarried', () => {
  it('コメントを残して、前の問題の設定を書き込む', () => {
    const text = '# 普段使う差分 (書かなければ基準のまま)\n{}\n'
    const result = writeCarried(text, [
      entry('trainer.epochs', 200),
      entry('optimizer.params.betas', [0.9, 0.99]),
      entry('scheduler.name', null),
    ])
    expect(result).toContain('# 普段使う差分')
    expect(parse(result)).toEqual({
      trainer: { epochs: 200 },
      optimizer: { params: { betas: [0.9, 0.99] } },
      scheduler: { name: null },
    })
    expect(writeCarried(text, [])).toBe(text)
  })

  it('Optimizer の種類を替えるときは、ファイルに書いてある前の種類の引数を消す', () => {
    const text = 'optimizer:\n  name: SGD\n  params:\n    lr: 0.1\n    momentum: 0.9\n'
    const result = writeCarried(text, [
      entry('optimizer.name', 'Adam'),
      entry('optimizer.params.lr', 0.001),
    ])
    expect(parse(result)).toEqual({ optimizer: { name: 'Adam', params: { lr: 0.001 } } })
  })

  it('読めない中身には書き込まない', () => {
    expect(writeCarried('a: [\n', [entry('trainer.epochs', 200)])).toBe('a: [\n')
  })
})

describe('moveEdits', () => {
  it('書き換えた項目だけを残して、元の中身を取り替える', () => {
    const file = 'trainer:\n  epochs: 50\n  grad_clip_norm: 1\n'
    const carried = 'trainer:\n  epochs: 200\n  grad_clip_norm: 1\noptimizer:\n  name: SGD\n'
    const edited = 'trainer:\n  epochs: 200\noptimizer:\n  name: SGD\ndata:\n  sizes: [1, 2]\n'
    const back = moveEdits(edited, carried, file) ?? ''
    expect(parse(back)).toEqual({ trainer: { epochs: 50 }, data: { sizes: [1, 2] } })
    expect(parse(moveEdits(back, file, carried) ?? '')).toEqual(parse(edited))
    expect(moveEdits(carried, carried, file)).toBe(file)
    expect(moveEdits('a: [\n', carried, file)).toBeNull()
  })
})
