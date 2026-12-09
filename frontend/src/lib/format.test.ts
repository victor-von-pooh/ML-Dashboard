import { describe, expect, it } from 'vitest'

import {
  compareLabeler,
  formatBytes,
  formatDateTime,
  formatDuration,
  formatLogTime,
  formatMetric,
  formatRelative,
  shortPath,
  shortPathsIn,
} from './format'

describe('formatDuration', () => {
  it('秒, 分, 時間で表す', () => {
    expect(formatDuration(0.26)).toBe('0.26 秒')
    expect(formatDuration(42.3)).toBe('42.3 秒')
    expect(formatDuration(125)).toBe('2 分 5 秒')
    expect(formatDuration(3 * 3600 + 120)).toBe('3 時間 2 分')
    expect(formatDuration(null)).toBe('-')
  })
})

describe('formatMetric', () => {
  it('桁に合わせて表す', () => {
    expect(formatMetric(1)).toBe('1')
    expect(formatMetric(0.966666)).toBe('0.9667')
    expect(formatMetric(0.0000185)).toBe('1.850e-5')
    expect(formatMetric(1234.56)).toBe('1234.6')
    expect(formatMetric(548)).toBe('548')
    expect(formatMetric(-120)).toBe('-120')
    expect(formatMetric(0)).toBe('0')
    expect(formatMetric(undefined)).toBe('-')
  })
})

describe('formatBytes', () => {
  it('単位を付けて表す', () => {
    expect(formatBytes(512)).toBe('512 B')
    expect(formatBytes(31521)).toBe('31 KB')
    expect(formatBytes(5 * 1024 * 1024)).toBe('5.0 MB')
  })
})

describe('formatRelative', () => {
  it('今からの時間で表す', () => {
    const now = new Date('2026-11-12T12:00:00')
    expect(formatRelative('2026-11-12T11:59:30', now)).toBe('たった今')
    expect(formatRelative('2026-11-12T11:30:00', now)).toBe('30 分前')
    expect(formatRelative('2026-11-10T12:00:00', now)).toBe('2 日前')
  })
})

describe('formatDateTime', () => {
  it('オフセットの付いた時刻は書いたままの日時にする', () => {
    expect(formatDateTime('2026-11-08T22:00:01.123456+09:00')).toBe('2026-11-08 22:00:01')
  })

  it('末尾が Z の時刻は手元の時刻に直す', () => {
    const date = new Date('2026-12-09T02:21:47.000Z')
    const pad = (value: number) => String(value).padStart(2, '0')
    const expected =
      `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ` +
      `${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`
    expect(formatDateTime('2026-12-09T02:21:47.000Z')).toBe(expected)
  })
})

describe('formatLogTime', () => {
  it('最初の記録と同じ日付なら時刻だけ, 違えば月日も付ける', () => {
    expect(formatLogTime('2026-11-12 23:59:58,123', '2026-11-12')).toBe('23:59:58')
    expect(formatLogTime('2026-11-13 00:00:01,000', '2026-11-12')).toBe('11-13 00:00:01')
    expect(formatLogTime(null, '2026-11-12')).toBe('')
  })
})

describe('compareLabeler', () => {
  it('同じ名前の実験が 2 つ以上なら名前と月日と時刻を出す', () => {
    const label = compareLabeler(['spiral/2026-11-20/19-03-26', 'spiral/2026-11-21/08-00-00'])
    expect(label('spiral/2026-11-20/19-03-26')).toBe('spiral 11-20 19-03-26')
    expect(label('spiral/2026-11-21/08-00-00')).toBe('spiral 11-21 08-00-00')
  })

  it('名前が違えば名前と時刻を出す', () => {
    const label = compareLabeler(['spiral/2026-11-20/19-03-26', 'spiral_sgd/2026-11-20/19-05-00'])
    expect(label('spiral/2026-11-20/19-03-26')).toBe('spiral 19-03-26')
    expect(label('spiral_sgd/2026-11-20/19-05-00')).toBe('spiral_sgd 19-05-00')
    expect(compareLabeler(['spiral/2026-11-20/19-03-26'])('spiral/2026-11-20/19-03-26')).toBe(
      'spiral 19-03-26',
    )
  })

  it('名前が 2 種類以上でも, 同じ名前の実験には月日を足す', () => {
    const label = compareLabeler([
      'spiral/2026-11-20/19-03-26',
      'spiral/2026-11-21/19-03-26',
      'spiral_sgd/2026-11-20/19-05-00',
    ])
    expect(label('spiral/2026-11-20/19-03-26')).toBe('spiral 11-20 19-03-26')
    expect(label('spiral/2026-11-21/19-03-26')).toBe('spiral 11-21 19-03-26')
    expect(label('spiral_sgd/2026-11-20/19-05-00')).toBe('spiral_sgd 19-05-00')
  })

  it('形の違う ID はそのまま出す', () => {
    expect(compareLabeler(['odd'])('odd')).toBe('odd')
  })
})

describe('shortPath', () => {
  it('ホームの下を ~ にする', () => {
    expect(shortPath('/Users/alice/ml-projects/churn', '/Users/alice')).toBe('~/ml-projects/churn')
    expect(shortPath('/home/runner/work/x', '/home/runner')).toBe('~/work/x')
    expect(shortPath('/Users/alice', '/Users/alice')).toBe('~')
    expect(shortPath('/Users/John Doe/x', '/Users/John Doe')).toBe('~/x')
    expect(shortPath('/Users/alice/x', '/Users/alice/')).toBe('~/x')
  })

  it('ホームでない場所は, 名前の形が似ていても縮めない', () => {
    expect(shortPath('/home/datasets/x', '/home/runner')).toBe('/home/datasets/x')
    expect(shortPath('/Users/Shared/data', '/Users/alice')).toBe('/Users/Shared/data')
    expect(shortPath('/Users/alice2/x', '/Users/alice')).toBe('/Users/alice2/x')
  })

  it('ホームを受け取るまでと受け取れないときは, 全体のパスのまま返す', () => {
    expect(shortPath('/Users/alice/x')).toBe('/Users/alice/x')
    expect(shortPath('/Users/alice/x', null)).toBe('/Users/alice/x')
    expect(shortPath('/Users/alice/x', '')).toBe('/Users/alice/x')
    expect(shortPath('/Users/alice/x', '/')).toBe('/Users/alice/x')
  })

  it('ホームの外と相対パスはそのまま返す', () => {
    expect(shortPath('/private/tmp/x', '/Users/alice')).toBe('/private/tmp/x')
    expect(shortPath('outputs/dataset', '/Users/alice')).toBe('outputs/dataset')
  })
})

describe('shortPathsIn', () => {
  it('文の中のホームの下のパスを ~ にする', () => {
    expect(
      shortPathsIn(
        '記録したプロジェクト /Users/alice/ml-projects/x が無いか (/Users/alice/y)',
        '/Users/alice',
      ),
    ).toBe('記録したプロジェクト ~/ml-projects/x が無いか (~/y)')
    expect(shortPathsIn('場所 /Users/alice', '/Users/alice')).toBe('場所 ~')
  })

  it('ホームでない場所は縮めず, ホームを受け取るまでは文のまま返す', () => {
    expect(shortPathsIn('/home/datasets/x が無い', '/home/runner')).toBe('/home/datasets/x が無い')
    expect(shortPathsIn('/Users/alice2/x', '/Users/alice')).toBe('/Users/alice2/x')
    expect(shortPathsIn('/Users/alice/x')).toBe('/Users/alice/x')
    expect(shortPathsIn(null, '/Users/alice')).toBe('')
  })
})
