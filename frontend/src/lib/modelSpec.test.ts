import { describe, expect, it } from 'vitest'

import { describeModelSpec, modelSpecStatus } from './modelSpec'

describe('モデルの定義のコピー', () => {
  it('コピーした定義はコピーのファイルと sha256 の先頭を添える', () => {
    const spec = {
      path: 'models/model.yaml',
      status: 'copied',
      sha256: 'abcdef0123456789'.repeat(4),
    }
    expect(describeModelSpec(spec)).toBe(
      'models/model.yaml (コピーした: model_spec.yaml, sha256 abcdef012345)',
    )
  })

  it('写さなかった理由を言葉にし, 知らない値は写していないものとして値のまま出す', () => {
    // 理由の文は /api/names の skips (ML-Found の SKIP_REASONS) のまま. 末尾の「。」は外す
    expect(modelSpecStatus({ path: 'm.yaml', status: 'missing', sha256: null })).toBe(
      '学習を始めたときに定義のファイルが無かったので、コピーしていません',
    )
    expect(modelSpecStatus({ status: 'renamed' })).toBe('コピーしていません: renamed')
    expect(modelSpecStatus({ status: 'toString' })).toBe('コピーしていません: toString')
    expect(modelSpecStatus({ path: 'm.yaml' })).toBe('コピーしたか分かりません')
    expect(describeModelSpec({ status: 'link' })).toBe(
      '場所が分かりません (定義のファイルか途中のディレクトリがシンボリックリンクだったので、コピーしていません)',
    )
  })
})
