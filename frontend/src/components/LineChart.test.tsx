import { render, screen } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { ThemeContext } from '../lib/themeContext'
import { LineChart, type ChartSeries } from './LineChart'

// グラフは描かずに, 渡した設定を記録する (jsdom では canvas を描けないため)
const setOption = vi.hoisted(() => vi.fn())
vi.mock('echarts/core', () => ({
  use: () => {},
  init: () => ({
    on: () => {},
    resize: () => {},
    dispose: () => {},
    dispatchAction: () => {},
    setOption,
  }),
}))

interface DrawnSeries {
  symbol?: string
  showSymbol: boolean
  symbolSize: (value: unknown, params: { dataIndex: number }) => number
  connectNulls: boolean
  lineStyle: { width: number }
  emphasis: { lineStyle: { width: number } }
}

/** 系列を描き, グラフに渡した系列の設定と, 点ごとの記号の大きさを返す */
function drawn(series: ChartSeries[]) {
  render(
    <ThemeContext value={{ theme: 'light', toggle: () => {} }}>
      <LineChart series={series} label="見本" />
    </ThemeContext>,
  )
  expect(screen.getAllByRole('img', { name: '見本' })).not.toHaveLength(0)
  const option = setOption.mock.lastCall![0] as { series: DrawnSeries[] }
  return series.map((item, index) => {
    const found = option.series[index]!
    const sizes = item.points.map((_, dataIndex) => found.symbolSize(null, { dataIndex }))
    return { ...found, sizes }
  })
}

/** 最後に描いた図の, 凡例の印の形 */
function legendIcon(): string {
  return (setOption.mock.lastCall![0] as { legend: { icon: string } }).legend.icon
}

const points: [number, number | null][] = [
  [0, 1],
  [1, 3],
  [2, null],
  [3, 2],
]

describe('LineChart', () => {
  beforeEach(() => {
    vi.stubGlobal(
      'ResizeObserver',
      class {
        observe() {}
        disconnect() {}
      },
    )
    setOption.mockClear()
  })

  it('線で結ばない系列は, 値のある全ての点を指定の大きさで描き, 線を描かない', () => {
    const [found] = drawn([{ name: '道のり', color: '--series-1', points, dotSize: 12 }])
    expect(found!.symbol).toBe('circle')
    expect(found!.showSymbol).toBe(true)
    expect(found!.sizes).toEqual([12, 12, 0, 12])
    expect(found!.connectNulls).toBe(false)
    expect(found!.lineStyle.width).toBe(0)
    // 系列を強調したときも線を出さない
    expect(found!.emphasis.lineStyle.width).toBe(0)
  })

  it('とびとびの点しか無い系列も, 線で結ばないなら点だけを描く', () => {
    const apart: [number, number | null][] = [
      [0, 1],
      [1, null],
      [2, 3],
    ]
    const [dots, line] = drawn([
      { name: '点', color: '--series-1', points: apart, dotSize: 8 },
      { name: '線', color: '--series-2', points: apart },
    ])
    expect([dots!.connectNulls, dots!.lineStyle.width]).toEqual([false, 0])
    expect([line!.connectNulls, line!.lineStyle.width]).toEqual([true, 2])
    expect(line!.sizes).toEqual([8, 0, 8])
  })

  it('凡例の印は, 線で結ばない点の図では丸, 線の図では横棒にする', () => {
    const plain = [
      { name: '答え', color: '--series-1', points },
      { name: '予測', color: '--series-2', points },
    ]
    drawn(plain.map((item) => ({ ...item, dotSize: 8 })))
    expect(legendIcon()).toBe('circle')
    drawn(plain)
    expect(legendIcon()).toBe('roundRect')
  })

  it('指定の無い系列は線で結び, 前後に値の無い点だけに記号を付ける', () => {
    const [found] = drawn([{ name: 'loss', color: '--series-1', points }])
    expect(found).not.toHaveProperty('symbol')
    expect(found!.sizes).toEqual([0, 0, 0, 8])
    expect(found!.connectNulls).toBe(false)
    expect(found!.lineStyle.width).toBe(2)
    expect(found!.emphasis.lineStyle.width).toBe(2.5)
  })
})
