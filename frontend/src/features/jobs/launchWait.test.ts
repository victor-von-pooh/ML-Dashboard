import { describe, expect, it } from 'vitest'

import { launchWaitReason, type LaunchWait } from './launchWait'

const idle: LaunchWait = {
  running: false,
  checkingEnvironment: false,
  recheckingEnvironment: false,
  buildingEnvironment: false,
  loadingConfig: false,
  colab: null,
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
    expect(launchWaitReason({ ...idle, buildingEnvironment: true })).toMatch(
      /^この PC の学習に使う環境を作っています。/,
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

  it('Colab で押せない理由は, 待てば終わる確認の後に出す', () => {
    const colab = '上の「学習する場所」で Google アカウントにログインすると押せます。'
    expect(launchWaitReason({ ...idle, colab })).toBe(colab)
    expect(launchWaitReason({ ...idle, colab, loadingConfig: true })).toMatch(
      /^学習の設定を読み込んでいます。/,
    )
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
