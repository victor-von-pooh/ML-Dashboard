import { fireEvent, render, screen, within } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import type { History } from '../../api/client'
import type { ChartMarker, ChartSeries } from '../../components/LineChart'
import { MetricCharts } from './MetricCharts'

// グラフは描かずに, 渡した系列を記録する (jsdom では canvas を描けないため)
const drawn = vi.hoisted(() => new Map<string, ChartSeries[]>())
const marked = vi.hoisted(() => new Map<string, ChartMarker[]>())
vi.mock('../../components/LineChart', () => ({
  LineChart: ({
    series,
    label,
    markers = [],
  }: {
    series: ChartSeries[]
    label: string
    markers?: ChartMarker[]
  }) => {
    drawn.set(label, series)
    marked.set(label, markers)
    return <div role="img" aria-label={label} />
  },
}))

// 5 エポックごとに検証し, FID を数える生成の学習 (ML-Quest の骨組みの形)
const history: History = {
  columns: ['epoch', 'train/loss', 'valid/loss', 'valid/fid', 'lr'],
  rows: Array.from({ length: 10 }, (_, index) => {
    const epoch = index + 1
    const judged = epoch % 5 === 0
    return {
      epoch,
      'train/loss': 1 / epoch,
      'valid/loss': judged ? 1.2 / epoch : null,
      'valid/fid': judged ? 300 / epoch : null,
      lr: 0.001,
    }
  }),
  lr_steps: [],
  named_lr_steps: {},
  x_columns: ['epoch'],
}

function card(name: string): HTMLElement {
  return screen.getByRole('img', { name: `${name} のエポックごとの推移` }).closest('section')!
}

describe('MetricCharts', () => {
  it('検証のエポックだけの valid/fid は空のエポックを飛ばしてつなぎ, 小さいほど良いと出す', () => {
    render(
      <MetricCharts
        history={history}
        best={{ monitor: 'valid/fid', mode: 'min', epoch: 10, value: 30 }}
        validInterval={5}
      />,
    )

    // 記録のある 5, 10 エポックだけを点で描き, 間をつなぐ
    const fid = drawn.get('fid のエポックごとの推移')!
    expect(fid).toHaveLength(1)
    expect(fid[0]!.sparse).toBe(true)
    expect(fid[0]!.points.filter(([, value]) => value != null).map(([x]) => x)).toEqual([5, 10])
    expect(within(card('fid')).getByText(/valid\/fid は記録のあるエポック/)).toBeInTheDocument()

    // 監視する指標は ML-Found の向き (推測ではない)
    const fidCard = within(card('fid'))
    expect(fidCard.getByText('小さいほど良い')).toBeInTheDocument()
    expect(fidCard.queryByText(/推測/)).not.toBeInTheDocument()
    expect(fidCard.getByText('監視する指標')).toBeInTheDocument()

    // 毎エポックの train/loss はつながず, loss は指標の表の向き (推測ではない)
    const loss = drawn.get('loss のエポックごとの推移')!
    // 凡例は見出しと同じ指標の名前 (記録の名前ではなく「学習用の loss」)
    expect(loss.map((item) => item.name)).toEqual(['学習用の loss', '検証用の loss'])
    expect(loss.find((item) => item.name === '学習用の loss')!.sparse).toBeUndefined()
    const lossDirection = within(card('loss')).getByText(/小さいほど良い/)
    expect(lossDirection).not.toHaveTextContent('(推測)')
    expect(lossDirection).toHaveAttribute('title', '指標の表の向き (問題の設定と同じ)')

    // 学習率には向きを出さない
    expect(within(card('lr')).queryByText(/ほど良い/)).not.toBeInTheDocument()
  })

  it('表を作る課題の valid/column_distance は小さいほど良いと出し, 最良のエポックに目印を置く', () => {
    // ML-Quest の表の生成の骨組みの形 (loss と, 検証の列ごとの分布の近さ)
    const table: History = {
      columns: ['epoch', 'train/loss', 'valid/loss', 'valid/column_distance', 'lr'],
      rows: [
        {
          epoch: 1,
          'train/loss': 0.9,
          'valid/loss': 0.8,
          'valid/column_distance': 0.42,
          lr: 0.001,
        },
        {
          epoch: 2,
          'train/loss': 0.6,
          'valid/loss': 0.55,
          'valid/column_distance': 0.18,
          lr: 0.001,
        },
        {
          epoch: 3,
          'train/loss': 0.5,
          'valid/loss': 0.5,
          'valid/column_distance': 0.24,
          lr: 0.001,
        },
      ],
      lr_steps: [],
      named_lr_steps: {},
      x_columns: ['epoch'],
    }
    render(
      <MetricCharts
        history={table}
        best={{ monitor: 'valid/column_distance', mode: 'min', epoch: 2, value: 0.18 }}
        validInterval={1}
      />,
    )
    const distance = within(card('column_distance'))
    expect(distance.getByText('小さいほど良い')).toBeInTheDocument()
    expect(distance.queryByText(/推測/)).not.toBeInTheDocument()
    expect(distance.getByText('監視する指標')).toBeInTheDocument()
    expect(marked.get('column_distance のエポックごとの推移')).toContainEqual(
      expect.objectContaining({ x: 2, label: 'best 2' }),
    )
  })

  it('横軸を環境のステップ数にすると, その列で並べ, 目印もその位置に置く', () => {
    // 強化学習の実験 (step の extra で env_steps を記録. 更新ごとの学習率もある)
    const rl: History = {
      columns: ['epoch', 'train/reward', 'env_steps', 'lr'],
      rows: [1, 2, 3].map((epoch) => ({
        epoch,
        'train/reward': epoch * 10,
        env_steps: epoch * 250,
        lr: 0.01,
      })),
      lr_steps: [
        { x: 1, lr: 0.01 },
        { x: 2, lr: 0.01 },
      ],
      named_lr_steps: {},
      x_columns: ['epoch', 'env_steps'],
    }
    render(
      <MetricCharts
        history={rl}
        best={{ monitor: 'train/reward', mode: 'max', epoch: 2, value: 20 }}
      />,
    )
    // 最初はエポックで並べ, 記録した列もグラフにする
    expect(screen.getByRole('img', { name: 'env_steps のエポックごとの推移' })).toBeInTheDocument()

    fireEvent.change(screen.getByLabelText('横軸'), { target: { value: 'env_steps' } })
    const reward = drawn.get('reward の env_steps に対する推移')!
    expect(reward[0]!.points).toEqual([
      [250, 10],
      [500, 20],
      [750, 30],
    ])
    expect(marked.get('reward の env_steps に対する推移')).toEqual([{ x: 500, label: 'best 2' }])
    // 横軸の列そのもののグラフと, エポックの軸の上の更新ごとの学習率は出さない
    expect(screen.queryByRole('img', { name: /^env_steps / })).not.toBeInTheDocument()
    expect(drawn.get('lr の env_steps に対する推移')).toHaveLength(1)
    expect(screen.getByText(/更新ごとの学習率は横軸がエポックのときだけ/)).toBeInTheDocument()
  })

  it('横軸の候補がエポックだけの実験には, 横軸を選ぶ欄を出さない', () => {
    render(<MetricCharts history={history} />)
    expect(screen.queryByLabelText('横軸')).not.toBeInTheDocument()
  })
})
