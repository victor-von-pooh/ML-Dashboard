import { describe, expect, it } from 'vitest'

import { launchWaitReason, type LaunchWait } from './launchWait'

const idle: LaunchWait = {
  running: false,
  checkingEnvironment: false,
  recheckingEnvironment: false,
  loadingConfig: false,
}

describe('launchWaitReason', () => {
  it('押せるときは理由を出さない', () => {
    expect(launchWaitReason(idle)).toBeNull()
  })

  it('環境を確認している間は, 何を待っているかを出す', () => {
    expect(launchWaitReason({ ...idle, checkingEnvironment: true })).toMatch(
      /^学習に使う環境を確認しています。/,
    )
    expect(launchWaitReason({ ...idle, recheckingEnvironment: true })).toMatch(
      /^学習に使う環境を確認し直しています。/,
    )
    expect(launchWaitReason({ ...idle, loadingConfig: true })).toMatch(
      /^学習の設定を読み込んでいます。/,
    )
  })

  it('動いている学習があれば, 確認の途中よりも先に出す', () => {
    expect(
      launchWaitReason({ ...idle, running: true, checkingEnvironment: true, loadingConfig: true }),
    ).toMatch(/^学習が動いています。/)
  })

  it('画面の文は「。」で閉じる', () => {
    for (const wait of [
      { ...idle, running: true },
      { ...idle, checkingEnvironment: true },
      { ...idle, recheckingEnvironment: true },
      { ...idle, loadingConfig: true },
    ]) {
      expect(launchWaitReason(wait)).toMatch(/。$/)
    }
  })
})
