import { render, screen, within } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import type { RunDetail } from '../../api/client'
import { ChangesCard } from './ChangesCard'

/** 傘の段の実験 (入力の列とモデルの定義の sha256 を変えられる) */
function detail(started: string, features: string[], sha: string): RunDetail {
  return {
    name: 'umbrella_classification',
    started_at: started,
    diff: {},
    model: { name: 'model', path: 'models/model.yaml', sha256: sha, origin_known: true },
    inputs: { features, steps: [{ op: 'standardize', columns: [] }] },
  } as unknown as RunDetail
}

describe('何が違うかの欄', () => {
  it('前の実験から変えたことを言葉で書き, 違う項目に目印を付ける', () => {
    render(
      <ChangesCard
        runs={[
          {
            id: 'b',
            label: 'rain を入れた',
            name: 'rain を入れた',
            color: '--series-2',
            run: detail('2026-12-08T22:02:03', ['temp_mean', 'rain'], 'b'.repeat(64)),
          },
          {
            id: 'a',
            label: '最初',
            name: '最初',
            color: '--series-1',
            run: detail('2026-12-08T21:51:11', ['temp_mean'], 'a'.repeat(64)),
          },
        ]}
        configCount={0}
      />,
    )
    expect(
      screen.getByText('最初 → rain を入れた: rain を入れた、モデルの定義を変えた。'),
    ).toBeInTheDocument()
    expect(screen.getByText('学習の設定 (config) は同じです。')).toBeInTheDocument()
    const features = screen.getByRole('rowheader', { name: /学習に使った列/ })
    expect(within(features).getByText('違う')).toBeInTheDocument()
    const steps = screen.getByRole('rowheader', { name: /前処理の手順/ })
    expect(within(steps).queryByText('違う')).toBeNull()
  })
})
