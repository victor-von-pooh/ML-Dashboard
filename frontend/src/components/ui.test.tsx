import { render, screen } from '@testing-library/react'
import { expect, test } from 'vitest'

import { MetricNotesContext } from '../lib/metricNotesContext'
import { getNames } from '../lib/names'
import { Card, MetricTitle, StatusBadge } from './ui'

test('見出しがある欄は見出しを名前にした区域になる', () => {
  render(
    <>
      <Card title="選んだ問題">中身</Card>
      <Card title="学習の準備">別の中身</Card>
    </>,
  )
  expect(screen.getByRole('region', { name: '選んだ問題' })).toHaveTextContent('中身')
  expect(screen.getByRole('region', { name: '学習の準備' })).toHaveTextContent('別の中身')
})

test('見出しの無い欄は名前が無く, 区域にならない', () => {
  render(<Card>中身だけ</Card>)
  expect(screen.queryByRole('region')).toBeNull()
  expect(screen.getByText('中身だけ').closest('section')).not.toHaveAttribute('aria-labelledby')
})

test('name を渡した欄は, 見出しの中のボタンを含めずにその名前の区域になる', () => {
  render(
    <Card
      name="メモ"
      title={
        <span>
          <button type="button">この実験に星を付ける</button>
          メモ
        </span>
      }
    >
      中身
    </Card>,
  )
  expect(screen.getByRole('region', { name: 'メモ' })).toHaveTextContent('中身')
  expect(screen.queryByRole('region', { name: /星を付ける/ })).toBeNull()
})

test('landmark={false} の欄は区域にならず, 見出しは h2 のまま', () => {
  render(
    <Card title="valid/loss" landmark={false}>
      グラフ
    </Card>,
  )
  expect(screen.queryByRole('region')).toBeNull()
  expect(screen.getByRole('heading', { level: 2, name: 'valid/loss' })).toBeInTheDocument()
  const section = screen.getByText('グラフ').closest('section')
  expect(section).not.toHaveAttribute('aria-labelledby')
  expect(section).not.toHaveAttribute('aria-label')
})

test('状態の表示は「状態: 完了」の名前で選べ, live にしない', () => {
  render(
    <>
      <StatusBadge status="completed" />
      <StatusBadge status="finishing" />
    </>,
  )
  const done = screen.getByRole('img', { name: '状態: 完了' })
  // 見た目の文字は残し, 説明は title から読む
  expect(done).toHaveTextContent('完了')
  expect(done).toHaveAccessibleDescription('最後まで学習しました')
  expect(screen.getByRole('img', { name: '状態: 終了処理中' })).toBeInTheDocument()
  // 動きの通知 (status, live) にしない
  expect(screen.queryByRole('status')).toBeNull()
  expect(done).not.toHaveAttribute('aria-live')
})

test('名前の分かる指標の見出しは日本語の名前を出し, 英字の名前は title に置く', () => {
  const { container, rerender } = render(<MetricTitle name="silhouette" />)
  expect(container).toHaveTextContent('シルエット係数グループのまとまりの良さ')
  expect(container).not.toHaveTextContent('silhouette')
  expect(container.firstElementChild).toHaveAttribute('title', '記録の名前: silhouette')
  // 機械学習の言葉は訳さずに出す. 説明は ML-Quest の意味の文 (問題の設定を渡さない共通の文)
  rerender(<MetricTitle name="loss" />)
  const common = getNames().metric_notes.loss!.replace(/。$/, '')
  expect(container).toHaveTextContent(`loss${common}`)
  // 実験の詳細では, その実験の役割に合う文を先に使う
  rerender(
    <MetricNotesContext.Provider value={{ loss: '実験の役割の文。' }}>
      <MetricTitle name="valid/loss" />
    </MetricNotesContext.Provider>,
  )
  expect(container).toHaveTextContent('検証用の loss実験の役割の文')
  // 段階のある名前は段階を添える (比較の画面で学習と検証を見分ける)
  rerender(<MetricTitle name="valid/accuracy" />)
  expect(container).toHaveTextContent('検証用の accuracy')
  rerender(<MetricTitle name="train/loss" />)
  expect(container).toHaveTextContent('学習用の loss')
  // 日本語の名前には段階との間に空白を入れない
  rerender(<MetricTitle name="valid/silhouette" />)
  expect(container).toHaveTextContent('検証用のシルエット係数')
  // 説明の無い指標も, 名前の表にあれば名前で出す (要点や見本の表と同じ名前)
  rerender(<MetricTitle name="valid/mae" />)
  expect(container).toHaveTextContent('検証用の MAE')
  expect(container.firstElementChild).toHaveAttribute('title', '記録の名前: valid/mae')
  // 学習曲線は前処理の後の値で数えるので, 元のデータの単位と読める言い方をしない
  for (const name of ['mae', 'rmse']) {
    expect(getNames().metric_notes[name]).toContain('予測する値と同じ単位')
    rerender(<MetricTitle name={`valid/${name}`} />)
    expect(container).toHaveTextContent(
      '学習に使った値の単位 (目的変数に対数変換などをかけたときは、かけた後の単位)',
    )
    expect(container).not.toHaveTextContent('予測する値と同じ単位')
  }
  rerender(<MetricTitle name="column_distance" />)
  expect(container).toHaveTextContent('作った表と本物の表の列ごとの分布の近さ')
  // 知らない名前は英字の名前のまま
  rerender(<MetricTitle name="f1" />)
  expect(container).toHaveTextContent('f1')
  expect(container.firstElementChild).not.toHaveAttribute('title')
})
