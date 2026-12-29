import { fireEvent, render, screen } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { Evaluation } from '../../api/client'
import type { ChartSeries } from '../../components/LineChart'
import { EvaluationCurve, EvaluationsTab } from './EvaluationsTab'

// グラフは描かずに, 渡した系列を記録する (jsdom では canvas を描けないため)
const drawn = vi.hoisted(() => ({ series: [] as ChartSeries[], integerX: false }))
vi.mock('../../components/LineChart', () => ({
  LineChart: (props: { series: ChartSeries[]; label: string; integerX: boolean }) => {
    Object.assign(drawn, { series: props.series, integerX: props.integerX })
    return <div role="img" aria-label={props.label} />
  },
}))

const roads: Evaluation = {
  name: 'use_1_1',
  split: 'test',
  kind: 'curve',
  x: '番号 (0 から)',
  columns: ['番号 (0 から)', '答え', '駅からの道のり'],
  rows: [
    { '番号 (0 から)': 0, 答え: 0, 駅からの道のり: 0.01 },
    { '番号 (0 から)': 1, 答え: 2.5, 駅からの道のり: 2.4 },
    { '番号 (0 から)': 2, 答え: 1.2, 駅からの道のり: 1.3 },
  ],
  description: '駅からの道のり = t[-1] (テスト用の 1 件目「町0」)',
  baseline: null,
  guard: false,
  better: {},
  epoch: 210,
  created_at: null,
  title: '駅からの道のり',
  draw: 'points',
  total_rows: 3,
}

describe('EvaluationCurve', () => {
  beforeEach(() => {
    drawn.series = []
  })

  it('線で結ばないと書いた評価は, 列ごとに大きさの違う点で描く', () => {
    render(<EvaluationCurve evaluation={roads} />)
    expect(
      screen.getByRole('img', {
        name: '駅からの道のり の点の図 (横軸 番号 (0 から)、系列: 答え、駅からの道のり)',
      }),
    ).toBeInTheDocument()
    expect(drawn.series.map((item) => [item.name, item.dotSize])).toEqual([
      ['答え', 12],
      ['駅からの道のり', 8],
    ])
    expect(drawn.series[1]!.points).toEqual([
      [0, 0.01],
      [1, 2.4],
      [2, 1.3],
    ])
    // 頂点の番号の間に, 0.5 のような目盛りを出さない
    expect(drawn.integerX).toBe(true)
    fireEvent.click(screen.getByText('表で見る'))
    expect(screen.getByRole('table')).toHaveTextContent('2.5')
  })

  it('描き方の無い評価は, 今までどおり線で描く', () => {
    for (const draw of [undefined, null]) {
      render(<EvaluationCurve evaluation={{ ...roads, draw }} />)
      expect(drawn.series).toHaveLength(2)
      expect(drawn.series.every((item) => item.dotSize === undefined)).toBe(true)
      expect(drawn.integerX).toBe(false)
    }
    expect(screen.getAllByRole('img', { name: /の曲線/ })).toHaveLength(2)
  })

  it('評価のタブの見出しでも, 点の図と曲線を分けて言う', () => {
    const view = render(<EvaluationsTab evaluations={[roads]} />)
    expect(screen.getByText('点の図')).toBeInTheDocument()
    view.rerender(<EvaluationsTab evaluations={[{ ...roads, draw: null }]} />)
    expect(screen.getByText('曲線')).toBeInTheDocument()
    expect(screen.queryByText('点の図')).not.toBeInTheDocument()
  })
})
