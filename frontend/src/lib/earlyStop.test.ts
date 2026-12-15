import { describe, expect, it } from 'vitest'

import { earlyStopText } from './earlyStop'

describe('earlyStopText', () => {
  it('監視する指標と待つ回数から, 止めた理由を 1 文で書く', () => {
    expect(earlyStopText({ epoch: 40, monitor: 'valid/loss', patience: 10, interval: 1 })).toBe(
      '検証用の loss が 10 エポック続けて良くならなかったので、40 エポックで止めました。',
    )
  })

  it('検証の間隔が 2 以上なら, 待つ回数を検証の回数で書き, 検証の間隔を添える', () => {
    expect(earlyStopText({ epoch: 40, monitor: 'valid/loss', patience: 5, interval: 2 })).toBe(
      '検証用の loss が 5 回続けて良くならなかったので、40 エポックで止めました。検証は 2 エポックごとです。',
    )
  })

  it('指標か待つ回数が分からなければ, 止めたエポックだけを書く', () => {
    expect(earlyStopText({ epoch: 40, monitor: 'valid/loss', patience: null })).toBe(
      'Early Stopping により 40 エポックで止めました。',
    )
    expect(earlyStopText({ epoch: 40, monitor: null, patience: 10 })).toBe(
      'Early Stopping により 40 エポックで止めました。',
    )
  })

  it('止めていなければ null', () => {
    expect(earlyStopText(null)).toBeNull()
    expect(earlyStopText(undefined)).toBeNull()
  })
})
