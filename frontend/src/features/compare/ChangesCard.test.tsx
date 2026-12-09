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
    expect(screen.getByText('学習の設定は同じです。')).toBeInTheDocument()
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
    expect(
      screen.getByText('学習の設定は 2 項目が違います。下の「設定の違い」にあります。'),
    ).toBeInTheDocument()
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

  /** 作る列と削除する列を変えられる傘の段の実験 */
  function umbrellaRun(
    started: string,
    derive: unknown,
    options: Record<string, unknown> = {},
    dropped = ['rain', 'cloud'],
  ): RunDetail {
    return {
      ...detail(started, ['temp_mean'], 'a'.repeat(64)),
      inputs: {
        features: ['temp_mean'],
        steps: [{ op: 'drop_columns', columns: dropped }],
        reading: { loader: 'csv', options: { derive, ...options } },
      },
    } as unknown as RunDetail
  }

  /** 2 つの実験を並べて出す */
  function renderPair(first: RunDetail, second: RunDetail) {
    return render(
      <ChangesCard
        runs={[
          { id: 'a', label: '前', name: '前', color: '--series-1', run: first },
          { id: 'b', label: '後', name: '後', color: '--series-2', run: second },
        ]}
        configCount={0}
      />,
    )
  }

  /** 表の行に「違う」の目印があるか */
  function marked(name: RegExp): boolean {
    return within(screen.getByRole('rowheader', { name })).queryByText('違う') !== null
  }

  const rain = (value: string) => ({ name: 'umbrella', column: 'rain', compare: '>=', value })
  const hot = { name: 'hot', column: 'temp_max', compare: '>=', value: '30' }

  it('作る列が同じなら, 他の読み方の設定の違いは文だけに出し, 行に目印を付けない', () => {
    renderPair(
      umbrellaRun('2026-12-09T08:00:00', [rain('1')], { data_start: 6 }),
      umbrellaRun('2026-12-09T09:00:00', [rain('1')], { data_start: 7 }),
    )
    expect(screen.getByText('前 → 後: データの読み方を変えた。')).toBeInTheDocument()
    expect(marked(/条件から作った列/)).toBe(false)
  })

  it('作る列の書いた順だけが違えば, 文にも行にも違いを出さない', () => {
    renderPair(
      umbrellaRun('2026-12-09T08:00:00', [rain('1'), hot]),
      umbrellaRun('2026-12-09T09:00:00', [hot, rain('1')]),
    )
    expect(
      screen.getByText('前 → 後: 分かる範囲では、違いは見つかりませんでした。'),
    ).toBeInTheDocument()
    expect(marked(/条件から作った列/)).toBe(false)
    expect(
      screen.getAllByText('hot (temp_max が 30 以上)、umbrella (rain が 1 以上)'),
    ).toHaveLength(2)
  })

  it('作る列を足したときは, 文はまとめて書き, 行に目印を付ける', () => {
    renderPair(
      umbrellaRun('2026-12-09T08:00:00', []),
      umbrellaRun('2026-12-09T09:00:00', [rain('1')]),
    )
    expect(screen.getByText('前 → 後: データの読み方を変えた。')).toBeInTheDocument()
    expect(marked(/条件から作った列/)).toBe(true)
    expect(screen.getByText('なし')).toBeInTheDocument()
  })

  it('作る列を外したときも同じ', () => {
    renderPair(
      umbrellaRun('2026-12-09T08:00:00', [rain('1'), hot]),
      umbrellaRun('2026-12-09T09:00:00', [rain('1')]),
    )
    expect(screen.getByText('前 → 後: データの読み方を変えた。')).toBeInTheDocument()
    expect(marked(/条件から作った列/)).toBe(true)
  })

  it('列の削除の列は名前の順に出す', () => {
    renderPair(
      umbrellaRun('2026-12-09T08:00:00', [rain('1')], {}, ['rain', 'cloud']),
      umbrellaRun('2026-12-09T09:00:00', [rain('1')], {}, ['cloud', 'rain']),
    )
    expect(screen.getAllByText('列の削除 (cloud、rain)')).toHaveLength(2)
    expect(marked(/前処理の手順/)).toBe(false)
  })

  it('分からない値は違いに数えない (学習に使った列, モデルの定義)', () => {
    const known = detail('2026-12-09T08:00:00', ['temp_mean'], 'a'.repeat(64))
    const unknown = {
      ...detail('2026-12-09T09:00:00', ['temp_mean'], 'a'.repeat(64)),
      model: null,
      inputs: { features: null, steps: null, reading: null },
    } as unknown as RunDetail
    renderPair(known, unknown)
    expect(marked(/学習に使った列/)).toBe(false)
    expect(marked(/モデルの定義/)).toBe(false)
    expect(marked(/前処理の手順/)).toBe(false)
    // 後の実験の 4 行と, 前の実験の条件から作った列
    expect(screen.getAllByText('分かりません')).toHaveLength(5)
  })

  it('3 つの実験で 1 つが分からなくても, 他の 2 つが違えば目印を付ける', () => {
    const withSteps = (started: string, op: string) =>
      ({
        ...detail(started, ['temp_mean'], 'a'.repeat(64)),
        inputs: { features: ['temp_mean'], steps: [{ op, columns: [] }] },
      }) as unknown as RunDetail
    const unknown = {
      ...detail('2026-12-09T08:30:00', ['temp_mean'], 'a'.repeat(64)),
      inputs: { features: ['temp_mean'], steps: null },
    } as unknown as RunDetail
    const runs = [
      withSteps('2026-12-09T08:00:00', 'standardize'),
      unknown,
      withSteps('2026-12-09T09:00:00', 'minmax'),
    ]
    const { unmount } = render(
      <ChangesCard
        runs={runs.map((run, index) => ({
          id: String(index),
          label: String(index),
          name: String(index),
          color: '--series-1',
          run,
        }))}
        configCount={0}
      />,
    )
    expect(marked(/前処理の手順/)).toBe(true)
    unmount()

    // 分かる 2 つが同じなら目印を付けない
    render(
      <ChangesCard
        runs={[runs[0]!, unknown, withSteps('2026-12-09T09:00:00', 'standardize')].map(
          (run, index) => ({
            id: String(index),
            label: String(index),
            name: String(index),
            color: '--series-1',
            run,
          }),
        )}
        configCount={0}
      />,
    )
    expect(marked(/前処理の手順/)).toBe(false)
  })
})
