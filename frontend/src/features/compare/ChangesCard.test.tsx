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
            label: 'rain の列を足した',
            name: 'rain の列を足した',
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
      screen.getByText('最初 → rain の列を足した: rain の列を足した、モデルの定義を変えた。'),
    ).toBeInTheDocument()
    expect(screen.getByText('学習の設定 (config) は同じです。')).toBeInTheDocument()
    const features = screen.getByRole('rowheader', { name: /学習に使った列/ })
    expect(within(features).getByText('違う')).toBeInTheDocument()
    const steps = screen.getByRole('rowheader', { name: /前処理の手順/ })
    expect(within(steps).queryByText('違う')).toBeNull()
  })

  it('違いが見つからなければ, 分かる範囲で無いと書く', () => {
    const same = detail('2026-12-08T21:51:11', ['temp_mean'], 'a'.repeat(64))
    render(
      <ChangesCard
        runs={[
          { id: 'a', label: '最初', name: '最初', color: '--series-1', run: same },
          {
            id: 'b',
            label: '次',
            name: '次',
            color: '--series-2',
            run: { ...same, started_at: '2026-12-08T22:00:00' },
          },
        ]}
        configCount={2}
      />,
    )
    expect(
      screen.getByText('最初 → 次: 分かる範囲では、違いは見つかりませんでした。'),
    ).toBeInTheDocument()
    expect(screen.getByText(/学習の設定 \(config\) は 2 項目が違います/)).toBeInTheDocument()
  })

  it('条件から作った列の違いを書き, 読み方の分からない実験には目印を付けない', () => {
    const umbrella = (started: string, value: string, dropped: string[]) =>
      ({
        ...detail(started, ['temp_mean'], 'a'.repeat(64)),
        inputs: {
          features: ['temp_mean'],
          steps: [{ op: 'drop_columns', columns: dropped }],
          reading: {
            loader: 'csv',
            options: { derive: [{ name: 'umbrella', column: 'rain', compare: '>=', value }] },
          },
        },
      }) as unknown as RunDetail
    const { unmount } = render(
      <ChangesCard
        runs={[
          {
            id: 'a',
            label: '1 mm',
            name: '1 mm',
            color: '--series-1',
            run: umbrella('2026-12-09T08:33:47', '1', ['rain', 'cloud']),
          },
          {
            id: 'b',
            label: '5 mm',
            name: '5 mm',
            color: '--series-2',
            run: umbrella('2026-12-09T08:40:42', '5', ['cloud', 'rain']),
          },
        ]}
        configCount={0}
      />,
    )
    expect(
      screen.getByText('1 mm → 5 mm: umbrella の作り方を、rain が 1 以上から 5 以上に変えた。'),
    ).toBeInTheDocument()
    const derived = screen.getByRole('rowheader', { name: /条件から作った列/ })
    expect(within(derived).getByText('違う')).toBeInTheDocument()
    expect(screen.getByText('umbrella (rain が 1 以上)')).toBeInTheDocument()
    // 列の削除の並び順だけが違う手順には目印を付けない
    const steps = screen.getByRole('rowheader', { name: /前処理の手順/ })
    expect(within(steps).queryByText('違う')).toBeNull()
    unmount()

    // 読み方を記録していない前の実験は「分かりません」にし, 違いにしない
    render(
      <ChangesCard
        runs={[
          {
            id: 'a',
            label: '前',
            name: '前',
            color: '--series-1',
            run: detail('2026-12-09T08:00:00', ['temp_mean'], 'a'.repeat(64)),
          },
          {
            id: 'b',
            label: '5 mm',
            name: '5 mm',
            color: '--series-2',
            run: umbrella('2026-12-09T08:40:42', '5', ['cloud', 'rain']),
          },
        ]}
        configCount={0}
      />,
    )
    const unknown = screen.getByRole('rowheader', { name: /条件から作った列/ })
    expect(within(unknown).queryByText('違う')).toBeNull()
    expect(screen.getByText('分かりません')).toBeInTheDocument()
  })
})
