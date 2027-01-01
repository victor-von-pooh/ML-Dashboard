import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { Evaluation } from '../../api/client'
import { CountUnitContext } from '../../lib/countUnit'
import { getNames } from '../../lib/names'
import { EvaluationsTab } from './EvaluationsTab'

/**
 * 表の欄を, 行 (先頭の欄の文字か, 見出しを除いた行の番号) と列の見出しで引く.
 * 列を番号で引かず, 見出しの名前 (英字の名前を含む) で特定するため
 */
function cellAt(table: HTMLElement, row: string | number, header: RegExp): HTMLElement {
  const headers = within(table).getAllByRole('columnheader')
  const column = headers.findIndex((item) => header.test(item.textContent ?? ''))
  expect(column, `見出し ${header} の列`).toBeGreaterThanOrEqual(0)
  const rows = within(table).getAllByRole('row').slice(1)
  const found =
    typeof row === 'number'
      ? rows[row]
      : rows.find((item) => within(item).getAllByRole('cell')[0]?.textContent === row)
  expect(found, `行 ${row}`).toBeDefined()
  return within(found!).getAllByRole('cell')[column]!
}

const table: Evaluation = {
  name: 'safety',
  split: 'test',
  kind: 'table',
  x: null,
  columns: ['metric', 'value', 'diff'],
  rows: [{ metric: 'miss', value: 0.01, diff: null }],
  description: '見逃し',
  baseline: '今の処理',
  guard: true,
  better: {},
  epoch: 9,
  created_at: null,
  total_rows: 3000,
}

describe('EvaluationsTab', () => {
  it('式を組み立てた実験の比べる列は, 比べる相手の名前を見出しにする', () => {
    const measures: Evaluation = {
      ...table,
      name: 'measures',
      guard: false,
      columns: ['費用', '費用_baseline', '費用_known'],
      rows: [{ 費用: 1, 費用_baseline: 2, 費用_known: 1 }],
      baseline: '学習する前の状態',
      total_rows: 1,
    }
    const headers = () =>
      within(screen.getByRole('table'))
        .getAllByRole('columnheader')
        .map((header) => header.textContent)
    const view = render(<EvaluationsTab evaluations={[measures]} composed />)
    expect(headers()).toEqual(['費用', '費用 (学習する前の状態)', '費用 (分かっている値)'])
    // 相手の名前が無い評価は, ML-Quest の名前の表の「比べる相手」で呼ぶ
    view.rerender(<EvaluationsTab evaluations={[{ ...measures, baseline: null }]} composed />)
    expect(headers()).toEqual(['費用', '費用 (比べる相手)', '費用 (分かっている値)'])
    view.rerender(<EvaluationsTab evaluations={[measures]} />)
    expect(headers()).toEqual(['費用', '費用_baseline', '費用_known'])
  })

  it('守る指標の表を目印付きで, 列の順と添える情報と一緒に出す', () => {
    render(<EvaluationsTab evaluations={[table]} />)
    expect(screen.getByText('ガードレール指標')).toBeInTheDocument()
    const headers = within(screen.getByRole('table')).getAllByRole('columnheader')
    expect(headers.map((header) => header.textContent)).toEqual(['metric', 'value', 'diff'])
    expect(screen.getByText('見逃し')).toBeInTheDocument()
    expect(screen.getByText('今の処理')).toBeInTheDocument()
    // 比べる相手の見出しは, 名前の表の trivial の列の名前 (ML-Quest の trivial_name) から引く
    expect(screen.getByText('今の処理').previousElementSibling).toHaveTextContent('比べる相手')
    expect(screen.getByText('9')).toBeInTheDocument()
    expect(screen.getByText(/3,000 行のうち/)).toBeInTheDocument()
  })

  it('表を作る課題の列ごとの分布の近さは, 向きを見出しに添え, 値の無い欄を「-」にする', () => {
    // ML-Quest の表の生成の骨組みが書く evaluations/column_distance_valid.json の形.
    // 列の名前は ML-Quest の名前の表から引き, 元の名前を小さく添える
    const distance: Evaluation = {
      name: 'column_distance_valid',
      split: 'valid',
      kind: 'table',
      x: null,
      columns: ['column', 'type', 'distance', 'wasserstein', 'train_distance'],
      rows: [
        { column: 'age', type: 'number', distance: 0.16, wasserstein: 0.21, train_distance: 0.08 },
        {
          column: 'city',
          type: 'category',
          distance: 0.18,
          wasserstein: null,
          train_distance: 0.05,
        },
        {
          column: '(全ての列の平均)',
          type: null,
          distance: 0.17,
          wasserstein: null,
          train_distance: 0.065,
        },
      ],
      description: '作った表と検証用の本物の表の列ごとの分布の近さ',
      baseline: null,
      guard: false,
      better: { distance: 'lower', wasserstein: 'lower' },
      epoch: 2,
      created_at: null,
      total_rows: 3,
    }
    render(<EvaluationsTab evaluations={[distance]} />)
    const headers = within(screen.getByRole('table')).getAllByRole('columnheader')
    expect(headers.map((header) => header.textContent)).toEqual([
      '列column',
      '列の種類type',
      '分布の距離distance (小さいほど良い)',
      'Wasserstein 距離wasserstein (小さいほど良い)',
      '学習用の本物との分布の距離train_distance',
    ])
    const rows = within(screen.getByRole('table')).getAllByRole('row')
    expect(rows).toHaveLength(4)
    expect(
      within(rows[2]!)
        .getAllByRole('cell')
        .map((cell) => cell.textContent),
    ).toEqual(['city', 'category', '0.1800', '-', '0.05000'])
    expect(cellAt(screen.getByRole('table'), '(全ての列の平均)', /^列の種類/)).toHaveTextContent(
      /^-$/,
    )
  })

  it('並べる課題の人気順との差は, 一覧と同じく符号と良し悪しの目印を付ける', () => {
    // ML-Quest のランキングの骨組みが書く evaluations/ranking_test.json の形
    const better = 'higher' as const
    const ranking: Evaluation = {
      name: 'ranking_test',
      split: 'test',
      kind: 'table',
      x: null,
      columns: [
        'users',
        'k',
        'recall_at_k',
        'recall_at_k_baseline',
        'recall_at_k_diff',
        'ndcg',
        'ndcg_baseline',
        'ndcg_diff',
      ],
      rows: [
        {
          users: 27,
          k: 10,
          recall_at_k: 0.5679,
          recall_at_k_baseline: 0.4383,
          recall_at_k_diff: 0.1296,
          ndcg: 0.2,
          ndcg_baseline: 0.25,
          ndcg_diff: -0.05,
        },
      ],
      description: 'テスト用の反応で数えた上位 10 件の Recall@K と NDCG',
      baseline: '人気順 (学習用の反応の多い順)',
      guard: false,
      better: {
        recall_at_k: better,
        recall_at_k_baseline: better,
        recall_at_k_diff: better,
        ndcg: better,
        ndcg_baseline: better,
        ndcg_diff: better,
      },
      epoch: 3,
      created_at: null,
      total_rows: 1,
    }
    render(<EvaluationsTab evaluations={[ranking]} />)
    const cells = within(screen.getAllByRole('row')[1]!).getAllByRole('cell')
    expect(cells.map((cell) => cell.textContent)).toEqual([
      '27',
      '10',
      '0.5679',
      '0.4383',
      '+0.1296良い',
      '0.2000',
      '0.2500',
      '-0.05000悪い',
    ])
    expect(within(cells[4]!).getByTitle('人気順 (学習用の反応の多い順) との差')).toBeVisible()
    // 向きの無い差の列と, <指標> の列が表に無い差の列は数だけ
    render(
      <EvaluationsTab
        evaluations={[
          {
            ...ranking,
            name: 'other',
            columns: ['ndcg_diff', 'mrr_diff'],
            rows: [{ ndcg_diff: 0.1, mrr_diff: 0.2 }],
            better: { mrr_diff: better },
          },
        ]}
      />,
    )
    const other = within(screen.getAllByRole('table')[1]!).getAllByRole('cell')
    expect(other.map((cell) => cell.textContent)).toEqual(['0.1000', '0.2000'])
  })
  it('群分けの群の安定性は, 見出しを日本語の名前にし, 列の特徴をそのまま分けた群との差に良し悪しの目印を付ける', () => {
    // ML-Quest の群分けの骨組みが書く evaluations/group_stability.json の形
    const better = 'higher' as const
    const stability: Evaluation = {
      name: 'group_stability',
      split: 'all',
      kind: 'table',
      x: null,
      columns: ['k', 'method', 'repeats', 'ari', 'ari_baseline', 'ari_diff', 'silhouette_diff'],
      rows: [
        {
          k: 3,
          method: 'seed',
          repeats: 5,
          ari: 0.98,
          ari_baseline: 1,
          ari_diff: -0.02,
          silhouette_diff: 0.01,
        },
      ],
      description: null,
      baseline: '列の特徴をそのまま k-means で分けたグループ',
      guard: false,
      better: { ari: better, ari_baseline: better, ari_diff: better, silhouette_diff: better },
      epoch: 3,
      created_at: null,
      total_rows: 1,
    }
    render(<EvaluationsTab evaluations={[stability]} />)
    const headers = screen.getAllByRole('columnheader').map((cell) => cell.textContent)
    expect(headers[0]).toBe('グループの数k')
    // 日本語の名前を主にし, 英字の名前と向きを小さく添える
    expect(headers[3]).toBe('調整ランド指数 (ARI) の平均ari (大きいほど良い)')
    expect(headers[5]).toBe(
      '調整ランド指数 (ARI) の平均 (比べる相手との差)ari_diff (大きいほど良い)',
    )
    // 説明は ML-Quest の意味の文 (テンプレートが評価に書く指標の METRIC_EXTRA_NOTES)
    expect(screen.getAllByRole('columnheader')[3]).toHaveAttribute(
      'title',
      getNames().metric_notes.ari,
    )
    // silhouette の列が表に無い差の列は数だけ
    const cells = within(screen.getAllByRole('row')[1]!).getAllByRole('cell')
    expect(cells.map((cell) => cell.textContent)).toEqual([
      '3',
      'seed',
      '5',
      '0.9800',
      '1',
      '-0.02000悪い',
      '0.01000',
    ])
  })
  it('判定の表の, 問題の設定で選んだ指標で比べた行の列も, 見出しを日本語の名前にする', () => {
    // ML-Quest の列の予測のテンプレートが書く evaluations/trivial_test.json の形. 判定に使う行の後ろに,
    // 選んだ指標 (ここでは cross-entropy loss) で比べた行がある. 保存した表は全ての行に全ての列を持つ
    const empty = {
      metric: null,
      metric_name: null,
      column: null,
      value: null,
      trivial_value: null,
      diff_mean: null,
      diff_sd: null,
    }
    const trivial: Evaluation = {
      name: 'trivial_test',
      split: 'test',
      kind: 'table',
      x: null,
      columns: [
        'rows',
        'correct',
        'trivial_correct',
        'trivial_answer',
        'metric',
        'metric_name',
        'column',
        'value',
        'trivial_value',
        'diff_mean',
        'diff_sd',
        'trivial_name',
      ],
      rows: [
        {
          ...empty,
          rows: 225,
          correct: 210,
          trivial_correct: 171,
          trivial_answer: '関係しない',
          trivial_name: null,
        },
        {
          rows: 225,
          correct: 210,
          trivial_correct: null,
          trivial_answer: null,
          metric: 'loss',
          metric_name: 'cross-entropy loss',
          column: 'target',
          value: 0.21,
          trivial_value: 0.55,
          diff_mean: -0.34,
          diff_sd: 0.4,
          trivial_name: 'いつも学習用の割合で答える場合',
        },
      ],
      description: null,
      baseline: null,
      guard: false,
      better: {},
      epoch: 3,
      created_at: null,
      total_rows: 2,
    }
    render(<EvaluationsTab evaluations={[trivial]} />)
    const headers = screen.getAllByRole('columnheader').map((cell) => cell.textContent)
    // 足した列も, 日本語の名前を主にし, 英字の名前を小さく添える
    expect(headers.slice(4, 11)).toEqual([
      '比べた指標metric',
      '指標の名前metric_name',
      '予測する列column',
      'モデルの値value',
      '相手の値trivial_value',
      '差の平均diff_mean',
      '差の標準偏差diff_sd',
    ])
    // 前からある列の名前は変わらない
    expect(headers.slice(0, 4)).toEqual([
      '比べた行の数rows',
      'モデルが当てた数correct',
      '比べる相手が当てた数trivial_correct',
      '相手がいつも返す答えtrivial_answer',
    ])
    expect(headers[11]).toBe('比べる相手trivial_name')
    // 指標の名前は ML-Quest が書いた英字のまま出す
    const table = screen.getByRole('table')
    expect(cellAt(table, 1, /^指標の名前/).textContent).toBe('cross-entropy loss')
    expect(cellAt(table, 0, /^比べた指標/).textContent).toBe('-')
  })

  it('雑音の除去の判定の表は, 件で数えた列の名前と, SI-SDR と入力をそのまま返すモデルの名前を出す', () => {
    // ML-Quest の部品の組の雑音の除去が書く evaluations/trivial_test.json の形. 件ごとに SI-SDR を
    // 比べた行の後ろに, 選んだ指標 SI-SDR の行がある. 判定は件で数える (verdict.unit が件)
    const rival = '入力をそのまま返すモデル'
    const empty = {
      metric: null,
      metric_name: null,
      column: null,
      value: null,
      trivial_value: null,
      diff_mean: null,
      diff_sd: null,
    }
    const trivial: Evaluation = {
      name: 'trivial_test',
      split: 'test',
      kind: 'table',
      x: null,
      columns: [
        'rows',
        'better_rows',
        'worse_rows',
        'trivial_answer',
        'trivial_name',
        'trivial_kind',
        'metric',
        'metric_name',
        'column',
        'value',
        'trivial_value',
        'diff_mean',
        'diff_sd',
      ],
      rows: [
        {
          ...empty,
          rows: 40,
          better_rows: 39,
          worse_rows: 0,
          trivial_answer: null,
          trivial_name: rival,
          trivial_kind: 'constant',
        },
        {
          rows: 40,
          better_rows: null,
          worse_rows: null,
          trivial_answer: null,
          trivial_name: rival,
          trivial_kind: 'constant',
          metric: 'si_sdr',
          metric_name: 'SI-SDR',
          column: 'clean',
          value: 8.0,
          trivial_value: 5.0,
          diff_mean: 3.0,
          diff_sd: 2.0,
        },
      ],
      description:
        '指標の無い行は、SI-SDR がモデルのほうが高い件の数 (better_rows) と低い件の数 (worse_rows) です。',
      baseline: rival,
      guard: false,
      better: {},
      epoch: 3,
      created_at: null,
      total_rows: 2,
    }
    render(
      <CountUnitContext.Provider value="件">
        <EvaluationsTab evaluations={[trivial]} />
      </CountUnitContext.Provider>,
    )
    const headers = screen.getAllByRole('columnheader').map((cell) => cell.textContent)
    // 数える列は件で言い, 選んだ指標の行の列は行の実験と同じ名前
    expect(headers[0]).toBe('比べた件の数rows')
    expect(headers[4]).toBe('比べる相手trivial_name')
    expect(headers.slice(7, 10)).toEqual([
      '指標の名前metric_name',
      '予測する列column',
      'モデルの値value',
    ])
    // 指標と相手は, ML-Quest が書いた日本語の名前のまま出す
    const table = screen.getByRole('table')
    expect(cellAt(table, 1, /^指標の名前/).textContent).toBe('SI-SDR')
    expect(cellAt(table, 0, /^比べる相手/).textContent).toBe(rival)
    expect(cellAt(table, 1, /^比べる相手/).textContent).toBe(rival)
    // 件で数えた行の読み方は, 表の説明に出る
    expect(screen.getByText(/SI-SDR がモデルのほうが高い件の数/)).toBeInTheDocument()
  })

  it('数値の配列の判定の表は, チャンネルごとに 1 行を出し, 数え方を「件」と出す', () => {
    // ML-Quest の数値の配列の部品が書く evaluations/trivial_test.json の形 (2 チャンネルを別々に
    // 判定した行. 数える単位は unit の item)
    const rival = '位置ごとの平均を返すモデル'
    const trivial: Evaluation = {
      name: 'trivial_test',
      split: 'test',
      kind: 'table',
      x: null,
      columns: ['rows', 'trivial_name', 'column', 'unit', 'reason'],
      rows: [
        { rows: 8, trivial_name: rival, column: 'y0', unit: 'item', reason: null },
        {
          rows: 8,
          trivial_name: rival,
          column: 'y1',
          unit: 'item',
          reason: '値が変わらないので、判定に使いません。',
        },
      ],
      description: null,
      baseline: rival,
      guard: false,
      better: {},
      epoch: null,
      created_at: null,
      total_rows: 2,
    }
    render(
      <CountUnitContext.Provider value="件">
        <EvaluationsTab evaluations={[trivial]} />
      </CountUnitContext.Provider>,
    )
    const table = screen.getByRole('table')
    expect(cellAt(table, 0, /^数え方/).textContent).toBe('件')
    expect(cellAt(table, 1, /^数え方/).textContent).toBe('件')
    // 判定に使わない理由は, ML-Quest が書いた文のまま出す
    expect(cellAt(table, 1, /^判定に使わない理由/).textContent).toBe(
      '値が変わらないので、判定に使いません。',
    )
    expect(cellAt(table, 0, /^判定に使わない理由/).textContent).toBe('-')
  })

  it('異常の検知の評価は, 先頭に読み方と度合いの決め方, K, 回せる件数の上限を出し, 評価の日本語の名前を添える', () => {
    // ML-Quest の異常の検知の骨組みが書く evaluations/anomaly_test.json の形
    const anomaly: Evaluation = {
      ...table,
      name: 'anomaly_test',
      split: 'test',
      columns: ['rows', 'anomalies', 'k', 'precision_at_k', 'average_precision'],
      rows: [{ rows: 200, anomalies: 9, k: 10, precision_at_k: 0.7, average_precision: 0.741 }],
      description: null,
      baseline: null,
      guard: false,
      better: { precision_at_k: 'higher', average_precision: 'higher' },
      total_rows: 1,
    }
    render(
      <EvaluationsTab
        evaluations={[anomaly]}
        config={{ anomaly: { score: 'distance', k: 10, capacity: 20 } }}
      />,
    )
    const note = screen.getByRole('region', { name: '異常の検知の評価の読み方' })
    expect(within(note).getByText('学習用の正常の行の中心からの距離')).toBeInTheDocument()
    expect(within(note).getByText('10 件')).toBeInTheDocument()
    expect(within(note).getByText('20 件')).toBeInTheDocument()
    // 件数の上限は ML-Quest の振り分ける型の capacity の名前で呼ぶ
    expect(
      within(note).getByText('回せる件数の上限 (人が 1 回に確認する件数)', { exact: true }),
    ).toBeInTheDocument()
    expect(note.textContent).toContain(
      '異常スコアの高い順に、回せる件数の上限まで人の確認に回します。',
    )
    expect(screen.getByText('Precision@K と PR-AUC')).toBeInTheDocument()
    const headers = screen.getAllByRole('columnheader').map((cell) => cell.textContent)
    expect(headers).toEqual([
      '行の数rows',
      '異常の行の数anomalies',
      '上位の件数 Kk',
      'Precision@Kprecision_at_k (大きいほど良い)',
      'PR-AUCaverage_precision (大きいほど良い)',
    ])
  })
  it('config に anomaly の項目が無ければ読み方だけを出し, 異常の検知でない評価には出さない', () => {
    // 上位の行の要約 (行の id の列は名前のまま)
    const top: Evaluation = {
      ...table,
      name: 'anomaly_top_unlabeled',
      columns: ['rank', 'sensor_id', 'score', 'column', 'column_share'],
      rows: [{ rank: 1, sensor_id: 's-1', score: 6.2, column: 'pressure', column_share: 0.88 }],
      guard: false,
      total_rows: 1,
    }
    const { rerender } = render(<EvaluationsTab evaluations={[top]} config={{}} />)
    const note = screen.getByRole('region', { name: '異常の検知の評価の読み方' })
    expect(within(note).queryByText('上位の件数 K')).toBeNull()
    expect(screen.getByText('上位の行の要約')).toBeInTheDocument()
    expect(screen.getAllByRole('columnheader').map((cell) => cell.textContent)).toEqual([
      '順位rank',
      'sensor_id',
      '異常スコアscore',
      '最も外れた列column',
      'その列が占める割合column_share',
    ])
    rerender(<EvaluationsTab evaluations={[table]} config={{ anomaly: { k: 10 } }} />)
    expect(screen.queryByRole('region', { name: '異常の検知の評価の読み方' })).toBeNull()
  })

  it('効果を見積もるの評価は, 先頭に読み方と K (%) と配る数の上限を出し, K の欄を % で書く', () => {
    // ML-Quest の効果の見積もりの骨組みが書く evaluations/uplift_test.json の形
    const uplift: Evaluation = {
      ...table,
      name: 'uplift_test',
      columns: ['rows', 'treated', 'control', 'k', 'qini', 'uplift_at_k', 'effect', 'estimated'],
      rows: [
        {
          rows: 400,
          treated: 201,
          control: 199,
          k: 0.3,
          qini: 0.2103,
          uplift_at_k: 0.124,
          effect: 0.048,
          estimated: 0.051,
        },
      ],
      description: null,
      baseline: null,
      guard: false,
      better: { qini: 'higher', uplift_at_k: 'higher' },
      total_rows: 1,
    }
    render(<EvaluationsTab evaluations={[uplift]} config={{ uplift: { k: 0.3, budget: 500 } }} />)
    const note = screen.getByRole('region', { name: '効果の見積もりの評価の読み方' })
    expect(within(note).getByText('上位 30 %')).toBeInTheDocument()
    expect(within(note).getByText('500 件')).toBeInTheDocument()
    expect(note).toHaveTextContent('推論の段階では、効果の高い順に配る数の上限まで配ります。')
    expect(within(note).getByText(/上位 K 割の効果の差 \(uplift_at_k\)/)).toBeInTheDocument()
    expect(screen.getByText('Qini 係数と上位 K 割の効果の差')).toBeInTheDocument()
    expect(screen.getAllByRole('columnheader').map((cell) => cell.textContent)).toEqual([
      '行の数rows',
      '処置群の行の数treated',
      '対照群の行の数control',
      '上位の割合 Kk',
      'Qini 係数qini (大きいほど良い)',
      '上位 K 割の効果の差uplift_at_k (大きいほど良い)',
      '全体の効果の差effect',
      '効果の見積もりの平均estimated',
    ])
    expect(
      within(screen.getAllByRole('row')[1]!)
        .getAllByRole('cell')
        .map((cell) => cell.textContent),
    ).toEqual(['400', '201', '199', '上位 30 %', '0.2103', '0.1240', '0.04800', '0.05100'])
  })

  it('config に uplift の項目が無ければ読み方だけを出し, K の書き方を「上位 K 割」にする', () => {
    // 検証用の分割の評価 (uplift_valid)
    const uplift: Evaluation = {
      ...table,
      name: 'uplift_valid',
      split: 'valid',
      columns: ['rows', 'qini'],
      rows: [{ rows: 400, qini: 0.19 }],
      guard: false,
      better: { qini: 'higher' },
      total_rows: 1,
    }
    render(<EvaluationsTab evaluations={[uplift]} config={{ uplift: { k: 0, budget: null } }} />)
    const note = screen.getByRole('region', { name: '効果の見積もりの評価の読み方' })
    expect(within(note).queryByText('上位の割合 K')).toBeNull()
    expect(within(note).queryByText(/配る数の上限 \(ガードレール指標\)/)).toBeNull()
    // 上限を決めていない実験では, 上限まで配るとは書かない
    expect(note).toHaveTextContent(
      '推論の段階で配る数の上限を書くと、効果の高い順にその数まで、配る相手を選びます。',
    )
    expect(note).not.toHaveTextContent('上限まで配ります')
    expect(within(note).getByText(/上位 K 割の効果の差 \(uplift_at_k\)/)).toBeInTheDocument()
  })

  it('価格の最適化の評価は, 先頭に読み方と候補と上限 (%) を出し, 比と上限の欄を % で書く', () => {
    // ML-Quest の価格の最適化の骨組みが書く evaluations/price_test.json の形
    const price: Evaluation = {
      ...table,
      name: 'price_test',
      columns: [
        'rows',
        'products',
        'mae',
        'rmse',
        'elasticity',
        'elasticity_counted',
        'profit',
        'current_profit',
        'profit_gain',
        'profit_ratio',
        'changed',
        'max_change',
      ],
      rows: [
        {
          rows: 600,
          products: 40,
          mae: 1.284,
          rmse: 1.731,
          elasticity: -1.62,
          elasticity_counted: 40,
          profit: 5320.5,
          current_profit: 5144.2,
          profit_gain: 176.3,
          profit_ratio: 1.03427,
          changed: 27,
          max_change: 0.1,
        },
      ],
      description: null,
      baseline: null,
      guard: false,
      better: { mae: 'lower', rmse: 'lower', profit_gain: 'higher', profit_ratio: 'higher' },
      total_rows: 1,
    }
    render(
      <EvaluationsTab
        evaluations={[price]}
        config={{ price: { candidates: [-0.1, -0.05, 0, 0.05, 0.1], max_change: 0.1 } }}
      />,
    )
    const note = screen.getByRole('region', { name: '価格の最適化の評価の読み方' })
    expect(within(note).getByText('-10 %, -5 %, 0 %, +5 %, +10 %')).toBeInTheDocument()
    expect(within(note).getByText('値段を変える幅の上限 (ガードレール指標)')).toBeInTheDocument()
    expect(within(note).getByText('10 %')).toBeInTheDocument()
    expect(within(note).getByText(/値段の弾力性 \(elasticity\)/)).toBeInTheDocument()
    expect(within(note).getByText(/利益は \(値段 − 原価\) × 販売数/)).toBeInTheDocument()
    expect(screen.getByText('販売数の予測の誤差と見込みの利益')).toBeInTheDocument()
    expect(screen.getAllByRole('columnheader').map((cell) => cell.textContent)).toEqual([
      '行の数rows',
      '商品の数products',
      '販売数の MAEmae (小さいほど良い)',
      '販売数の RMSErmse (小さいほど良い)',
      '値段の弾力性の平均elasticity',
      '弾力性を数えた商品の数elasticity_counted',
      '選んだ値段での見込みの利益profit',
      '今の値段での見込みの利益current_profit',
      '見込みの利益の差profit_gain (大きいほど良い)',
      '見込みの利益の比profit_ratio (大きいほど良い)',
      '値段を変える商品の数changed',
      '値段を変える幅の上限max_change',
    ])
    expect(
      within(screen.getAllByRole('row')[1]!)
        .getAllByRole('cell')
        .map((cell) => cell.textContent),
    ).toEqual([
      '600',
      '40',
      '1.284',
      '1.731',
      '-1.620',
      '40',
      '5321',
      '5144',
      '176.3',
      '103.43 %',
      '27',
      '10 %',
    ])
  })

  it('config の price が無いか読めなければ読み方だけを出す', () => {
    const price: Evaluation = {
      ...table,
      name: 'price_valid',
      split: 'valid',
      columns: ['rows', 'mae', 'profit_ratio'],
      rows: [{ rows: 600, mae: 1.3, profit_ratio: null }],
      guard: false,
      better: { mae: 'lower', profit_ratio: 'higher' },
      total_rows: 1,
    }
    const { rerender } = render(<EvaluationsTab evaluations={[price]} config={{}} />)
    const note = screen.getByRole('region', { name: '価格の最適化の評価の読み方' })
    expect(within(note).queryByText('変える割合の候補')).toBeNull()
    expect(within(note).queryByText('値段を変える幅の上限 (ガードレール指標)')).toBeNull()
    // 今の利益が 0 以下で比の無い欄は「-」
    expect(cellAt(screen.getByRole('table'), 0, /profit_ratio/)).toHaveTextContent(/^-$/)
    // 候補に数でない値があるものと負の上限は出さない
    rerender(
      <EvaluationsTab
        evaluations={[price]}
        config={{ price: { candidates: [0, 'up'], max_change: -0.1 } }}
      />,
    )
    expect(within(note).queryByText('変える割合の候補')).toBeNull()
    expect(within(note).queryByText('値段を変える幅の上限 (ガードレール指標)')).toBeNull()
    // 今の値段の 0 を含まない候補は出さない
    rerender(
      <EvaluationsTab
        evaluations={[price]}
        config={{ price: { candidates: [-0.1, 0.1], max_change: 0.1 } }}
      />,
    )
    expect(within(note).queryByText('変える割合の候補')).toBeNull()
    expect(within(note).getByText('値段を変える幅の上限 (ガードレール指標)')).toBeInTheDocument()
    // 名前の形の違う評価 (price_items_test) には読み方を出さない
    rerender(<EvaluationsTab evaluations={[{ ...price, name: 'price_items_test' }]} config={{}} />)
    expect(screen.queryByRole('region', { name: '価格の最適化の評価の読み方' })).toBeNull()
  })

  describe('需要の予測と発注', () => {
    afterEach(() => {
      vi.unstubAllGlobals()
    })

    // ML-Quest の需要の予測と発注の骨組みが書く evaluations/demand_test.json と
    // evaluations/demand_levels_test.json の形
    const demand: Evaluation = {
      ...table,
      name: 'demand_test',
      columns: [
        'rows',
        'products',
        'mae',
        'pinball_loss',
        'order_cost',
        'order_cost_baseline',
        'order_cost_diff',
        'order_cost_ratio',
        'capped',
        'level',
        'max_order',
      ],
      rows: [
        {
          rows: 480,
          products: 24,
          mae: 3.42,
          pinball_loss: 1.18,
          order_cost: 912.5,
          order_cost_baseline: 1188,
          order_cost_diff: -275.5,
          order_cost_ratio: 0.76809,
          capped: 3,
          level: 0.8,
          max_order: 60,
        },
      ],
      description: null,
      baseline: null,
      guard: false,
      better: {
        mae: 'lower',
        pinball_loss: 'lower',
        order_cost: 'lower',
        order_cost_baseline: 'lower',
        order_cost_diff: 'lower',
        order_cost_ratio: 'lower',
      },
      total_rows: 1,
    }
    const levels: Evaluation = {
      ...demand,
      name: 'demand_levels_test',
      columns: ['level', 'loss'],
      rows: [
        { level: 0.1, loss: 0.71 },
        { level: 0.5, loss: 1.52 },
        { level: 0.8, loss: 1.31 },
      ],
      better: { loss: 'lower' },
      total_rows: 3,
    }
    const config = {
      demand: { levels: [0.1, 0.5, 0.8] },
      order: { shortage_cost: 4, holding_cost: 1, max_order: 60 },
    }

    it('先頭に読み方と水準, τ, 損, 上限を出し, 日本語の名前と向きと損の比 (%) を書く', () => {
      render(<EvaluationsTab evaluations={[demand, levels]} config={config} />)
      const note = screen.getByRole('region', { name: '需要の予測と発注の評価の読み方' })
      expect(within(note).getByText('0.1, 0.5, 0.8')).toBeInTheDocument()
      expect(within(note).getByText('発注に使う水準 τ').nextSibling).toHaveTextContent('0.8')
      expect(within(note).getByText('品切れの損 (1 つ足りないとき)').nextSibling).toHaveTextContent(
        '4',
      )
      expect(within(note).getByText('売れ残りの損 (1 つ余ったとき)').nextSibling).toHaveTextContent(
        '1',
      )
      expect(
        within(note).getByText('発注の数の上限 (ガードレール指標)').nextSibling,
      ).toHaveTextContent('60')
      expect(within(note).getByText(/売れる数を「在庫の数 \+ 発注の数」として/)).toBeInTheDocument()
      expect(screen.getByText('需要の予測の誤差と発注の損')).toBeInTheDocument()
      expect(screen.getByText('水準ごとの pinball loss')).toBeInTheDocument()
      const [summary, perLevel] = screen.getAllByRole('table')
      expect(
        within(summary!)
          .getAllByRole('columnheader')
          .map((cell) => cell.textContent),
      ).toEqual([
        '行の数rows',
        '商品の数products',
        '需要の MAEmae (小さいほど良い)',
        'pinball loss の平均pinball_loss (小さいほど良い)',
        '発注の損order_cost (小さいほど良い)',
        '発注の損 (比べる相手の値)order_cost_baseline (小さいほど良い)',
        '発注の損 (比べる相手との差)order_cost_diff (小さいほど良い)',
        '発注の損の比order_cost_ratio (小さいほど良い)',
        '上限に当たった行の数capped',
        '発注に使う水準 τlevel',
        '発注の数の上限max_order',
      ])
      expect(
        within(within(summary!).getAllByRole('row')[1]!)
          .getAllByRole('cell')
          .map((cell) => cell.textContent),
      ).toEqual([
        '480',
        '24',
        '3.420',
        '1.180',
        '912.5',
        '1188',
        // 比べる相手との差は符号と良し悪しの文字を添える
        '-275.5良い',
        '76.81 %',
        '3',
        '0.8000',
        '60',
      ])
      expect(
        within(perLevel!)
          .getAllByRole('columnheader')
          .map((cell) => cell.textContent),
      ).toEqual(['水準level', 'pinball lossloss (小さいほど良い)'])
      expect(within(perLevel!).getAllByRole('row')).toHaveLength(4)
    })

    it('demand_orders.csv があれば商品ごとの発注の数の表を出す', async () => {
      const fetchMock = vi.fn(
        async () =>
          new Response(
            'item,date,split,stock,quantile,order,previous,demand\nA,2026-03-01,test,2,11.4,9,10,12\n',
            {
              status: 200,
            },
          ),
      )
      vi.stubGlobal('fetch', fetchMock)
      const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
      render(
        <QueryClientProvider client={client}>
          <EvaluationsTab
            evaluations={[demand]}
            config={config}
            files={[{ path: 'demand_orders.csv', size: 120, kind: 'text', downloadable: true }]}
            projectId="p"
            runId="demand/2026-03-01/10-00-00"
          />
        </QueryClientProvider>,
      )
      const orders = await screen.findByRole('table', { name: '商品ごとの発注の数' })
      expect(within(orders).getAllByRole('columnheader')[5]).toHaveTextContent('order')
      expect(within(orders).getAllByRole('row')[1]).toHaveTextContent('9')
      expect(fetchMock).toHaveBeenCalledWith(
        '/api/projects/p/runs/demand/2026-03-01/10-00-00/files/demand_orders.csv',
      )
      expect(
        screen.getByRole('link', { name: /demand_orders\.csv をダウンロード/ }),
      ).toBeInTheDocument()
    })

    it('config が読めなければ読み方だけを出し, 表のファイルが無ければ表を出さない', () => {
      const { rerender } = render(
        <EvaluationsTab
          evaluations={[demand]}
          config={{ demand: { levels: [0.5, 0.1] }, order: { shortage_cost: 0, max_order: -1 } }}
        />,
      )
      const note = screen.getByRole('region', { name: '需要の予測と発注の評価の読み方' })
      expect(within(note).queryByText('学んだ水準')).toBeNull()
      expect(within(note).queryByText('発注に使う水準 τ')).toBeNull()
      expect(within(note).queryByText('発注の数の上限 (ガードレール指標)')).toBeNull()
      expect(screen.queryByText('商品ごとの発注の数')).toBeNull()
      // 前の期間の損が 0 で比の無い欄は「-」
      rerender(
        <EvaluationsTab
          evaluations={[{ ...demand, rows: [{ ...demand.rows[0], order_cost_ratio: null }] }]}
        />,
      )
      expect(cellAt(screen.getByRole('table'), 0, /order_cost_ratio/)).toHaveTextContent(/^-$/)
      // 名前の形の違う評価 (demand_items_test) には読み方を出さない
      rerender(<EvaluationsTab evaluations={[{ ...demand, name: 'demand_items_test' }]} />)
      expect(screen.queryByRole('region', { name: '需要の予測と発注の評価の読み方' })).toBeNull()
    })
  })
})

describe('EvaluationsTab (数値の配列の 1 件ごとの誤差)', () => {
  // ML-Quest の数値の配列の部品が書く evaluations/items_test.csv の形. 本物は scaled_rmse の
  // 大きい順に並んでいるが, 画面が自分で並べることを確かめるため, 順を崩してある
  const csv = [
    'file_name,scaled_rmse,rmse,mae,relative_l2,mean_rmse,flat_rmse,input_rmse,rmse:y0,rmse:y1',
    'x[15],0.8467,8.168,4.697,0.0271,5.011,5.2,4.939,11.55,0.005818',
    'x[31],1.6655,15.2,9.254,0.0506,3.026,2.127,2.802,21.5,0.01202',
    'x[29],0.8422,10.13,6.672,0.0344,14.0,12.68,2.158,14.33,0.003892',
  ].join('\n')

  function renderItems(size = csv.length, body = csv, status = 200) {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response(body, { status })),
    )
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={client}>
        <CountUnitContext.Provider value="件">
          <EvaluationsTab
            evaluations={[]}
            files={[{ path: 'evaluations/items_test.csv', size, kind: 'text', downloadable: true }]}
            projectId="p"
            runId="heat/2026-12-27/10-00-00"
          />
        </CountUnitContext.Provider>
      </QueryClientProvider>,
    )
  }

  afterEach(() => vi.unstubAllGlobals())

  it('列を ML-Quest の名前で出し, チャンネルの標準偏差で割った RMSE の大きい件から並べる', async () => {
    renderItems()
    const table = await screen.findByRole('table', { name: '1 件ごとの誤差' })
    const headers = within(table)
      .getAllByRole('columnheader')
      .map((cell) => cell.textContent)
    // rmse:<チャンネル> の列は名前の始まりから引く
    expect(headers[0]).toBe('件file_name')
    expect(headers[1]).toBe('チャンネルの標準偏差で割った RMSEscaled_rmse')
    expect(headers.at(-2)).toBe('y0 の RMSErmse:y0')
    expect(headers.at(-1)).toBe('y1 の RMSErmse:y1')
    // 書いた順でなく, scaled_rmse の大きい順
    const rows = within(table).getAllByRole('row').slice(1)
    expect(rows.map((row) => within(row).getAllByRole('cell')[0]!.textContent)).toEqual([
      'x[31]',
      'x[15]',
      'x[29]',
    ])
    expect(screen.getByText('1 件ごとの誤差')).toBeInTheDocument()
    expect(
      screen.getByText('チャンネルの標準偏差で割った RMSE の大きい件から並べています。'),
    ).toBeInTheDocument()
    expect(screen.getByText('3 件')).toBeInTheDocument()
  })

  it('数の列の見出しを押すと, その列の大きい順になり, もう一度押すと向きが変わる', async () => {
    renderItems()
    const table = await screen.findByRole('table', { name: '1 件ごとの誤差' })
    const firsts = () =>
      within(table)
        .getAllByRole('row')
        .slice(1)
        .map((row) => within(row).getAllByRole('cell')[0]!.textContent)
    fireEvent.click(within(table).getByRole('button', { name: /y0 の RMSE/ }))
    expect(firsts()).toEqual(['x[31]', 'x[29]', 'x[15]'])
    expect(within(table).getByRole('columnheader', { name: /y0 の RMSE/ })).toHaveAttribute(
      'aria-sort',
      'descending',
    )
    fireEvent.click(within(table).getByRole('button', { name: /y0 の RMSE/ }))
    expect(firsts()).toEqual(['x[15]', 'x[29]', 'x[31]'])
    // 並べ方を替えたら, 既定の並びの説明は出さない
    expect(screen.queryByText(/の大きい件から並べています/)).toBeNull()
  })

  it('空の欄は向きによらず最後に並べ, 200 件を超えたら残りをダウンロードで見られるようにする', async () => {
    const lines = Array.from({ length: 201 }, (_, i) => `x[${i}],${i === 0 ? '' : i}`)
    renderItems(1000, ['file_name,rmse', ...lines].join('\n'))
    const table = await screen.findByRole('table', { name: '1 件ごとの誤差' })
    const names = () =>
      within(table)
        .getAllByRole('row')
        .slice(1)
        .map((row) => within(row).getAllByRole('cell')[0]!.textContent)
    expect(names()).toHaveLength(200)
    expect(names()[0]).toBe('x[200]')
    expect(names()).not.toContain('x[0]')
    fireEvent.click(within(table).getByRole('button', { name: /RMSE/ }))
    expect(names()[0]).toBe('x[1]')
    expect(names()).not.toContain('x[0]')
    expect(screen.getByText('201 件のうち、先頭の 200 件を出しています')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: /items_test\.csv をダウンロード/ })).toBeInTheDocument()
  })

  it('読めないときは理由とダウンロードを出す', async () => {
    renderItems(csv.length, '', 500)
    expect(await screen.findByText(/読めませんでした/)).toBeInTheDocument()
    expect(screen.queryByRole('table')).toBeNull()
    expect(screen.getByRole('link', { name: /items_test\.csv をダウンロード/ })).toBeInTheDocument()
  })

  it('大きいファイルは表にせず, ダウンロードだけを出す', () => {
    renderItems(3 * 1024 * 1024)
    expect(screen.getByRole('link', { name: /items_test\.csv をダウンロード/ })).toBeInTheDocument()
    expect(screen.getByText('大きいので表にしていません (2 MiB まで)')).toBeInTheDocument()
    expect(screen.queryByRole('table')).toBeNull()
  })
})
