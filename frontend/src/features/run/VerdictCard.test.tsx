import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { Verdict } from '../../api/client'
import { StageContext, type StageValue } from '../../lib/stage'
import { VerdictCard } from './VerdictCard'

afterEach(cleanup)

type ColumnVerdict = Verdict['columns'][number]

/** 列ごとの判定 (傘の課題の 1 段目の数) */
function columnOf(overrides: Partial<ColumnVerdict>): ColumnVerdict {
  return {
    column: 'temp_mean',
    metric: 'mae',
    metric_name: 'MAE',
    value: 2.514,
    trivial_name: '今のやり方 (3 日後も前の日と同じと答える)',
    trivial_value: 2.442,
    skill: -0.029,
    level: 'unclear',
    small: false,
    p_value: 0.088,
    rows: 547,
    // 列の語はバックエンドが ML-Quest の column_label で決めて返す
    label: '差がはっきりしない',
    ...overrides,
  }
}

const MANY: Verdict = {
  level: 'unclear',
  recorded: true,
  measure: 'metric',
  unit: '行',
  title: '比べる相手と差があるとは言えません',
  text: 'テスト用の 547 行で、問題の設定で選んだ MAE を列ごとに比べました。temp_mean は、今のやり方 (3 日後も前の日と同じと答える) と差があるとは言えません。',
  chance: 'temp_mean の差が偶然で起きる見込み: 10 回に 1 回ほど。',
  reason: null,
  split: 'test',
  rows: 547,
  p_value: 0.088,
  columns: [
    columnOf({}),
    columnOf({
      column: 'humidity',
      value: 9.474,
      trivial_value: 12.18,
      skill: 0.222,
      level: 'good',
      p_value: 0.0001,
      label: '上回る',
    }),
    columnOf({
      column: 'pressure',
      value: 4.865,
      trivial_name: 'いつも平均を返す場合',
      trivial_value: 5.352,
      skill: 0.091,
      level: 'good',
      small: true,
      p_value: 0.0001,
      label: '差が小さい (9%)',
    }),
  ],
}

function renderCard(verdict: Verdict, onStageChange?: StageValue['onStageChange']) {
  const stage: StageValue = {
    project: null,
    onProjectChange: () => {},
    embedded: onStageChange !== undefined,
    onProgressChange: () => {},
    onStageChange,
  }
  return render(
    <StageContext.Provider value={stage}>
      <MemoryRouter>
        <VerdictCard
          verdict={verdict}
          proceeded={false}
          onProceed={() => {}}
          onShowFixes={() => {}}
        />
      </MemoryRouter>
    </StageContext.Provider>,
  )
}

describe('VerdictCard', () => {
  it('予測する列が複数なら, 列ごとの値と相手の値と判定を表で出す', () => {
    renderCard(MANY)
    expect(screen.getByText(MANY.text!)).toBeInTheDocument()
    const table = screen.getByRole('table', { name: '予測する列ごとの判定' })
    const rows = within(table).getAllByRole('row')
    // 見出しの行と 3 つの列
    expect(rows).toHaveLength(4)
    expect(rows[1]).toHaveTextContent('temp_mean')
    expect(rows[1]).toHaveTextContent('2.514')
    expect(rows[1]).toHaveTextContent('2.442')
    expect(rows[1]).toHaveTextContent('差がはっきりしない')
    expect(rows[2]).toHaveTextContent('上回る')
    // 緑でも差の割合が小さい列は「差が小さい」と割合を出す
    expect(rows[3]).toHaveTextContent('いつも平均を返す場合')
    expect(rows[3]).toHaveTextContent('差が小さい (9%)')
  })

  it('表では判定を列の名前のすぐ後ろに置く (横にスクロールしても判定が先に見えるように)', () => {
    renderCard(MANY)
    const table = screen.getByRole('table', { name: '予測する列ごとの判定' })
    const headers = within(table)
      .getAllByRole('columnheader')
      .map((cell) => cell.textContent)
    expect(headers).toEqual(['列', '判定', '指標', '値', '比べる相手', '相手の値'])
    const cells = within(within(table).getAllByRole('row')[1]!).getAllByRole('cell')
    expect(cells[0]).toHaveTextContent('差がはっきりしない')
  })

  it('狭い幅では列ごとに 1 枚のカードにし, 1 行目に列の名前と判定を並べる', () => {
    renderCard(MANY)
    const list = screen.getByRole('list', { name: '予測する列ごとの判定' })
    // 表は sm から, カードは sm より狭い幅だけで出す (同じ中身を 2 回読み上げないように片方は隠れる)
    expect(list).toHaveClass('sm:hidden')
    expect(screen.getByRole('table', { name: '予測する列ごとの判定' }).parentElement).toHaveClass(
      'hidden',
      'sm:block',
    )
    const items = within(list).getAllByRole('listitem')
    expect(items).toHaveLength(3)
    const [head, metric, rival] = Array.from(items[0]!.querySelectorAll('p'))
    expect(head).toHaveTextContent('temp_mean')
    expect(head).toHaveTextContent('差がはっきりしない')
    expect(metric).toHaveTextContent('2.514')
    expect(rival).toHaveTextContent('2.442')
    expect(items[2]).toHaveTextContent('差が小さい (9%)')
  })

  it('予測する列が 1 つなら表を出さず, 1 文だけにする', () => {
    renderCard({
      ...MANY,
      level: 'good',
      title: '比べる相手を上回りました',
      text: 'テスト用の 548 行で、問題の設定で選んだ cross-entropy loss は 0.297 でした。',
      columns: [
        columnOf({
          column: 'umbrella',
          metric: 'loss',
          metric_name: 'cross-entropy loss',
          value: 0.297,
          trivial_value: 0.562,
          level: 'good',
          label: '上回る',
        }),
      ],
    })
    expect(screen.getByText(/cross-entropy loss は 0.297 でした/)).toBeInTheDocument()
    expect(screen.queryByRole('table')).toBeNull()
    expect(screen.queryByRole('list', { name: '予測する列ごとの判定' })).toBeNull()
  })

  it('差が小さい列は, バックエンドが返す語をそのまま黄の印で出す', () => {
    // 表の相手との割合が 20% 以上の列は, ML-Quest が割合の無い語を返す
    renderCard({
      ...MANY,
      columns: [
        columnOf({}),
        columnOf({
          column: 'pressure',
          skill: 0.35,
          level: 'good',
          small: true,
          label: '差が小さい',
        }),
      ],
    })
    const table = screen.getByRole('table', { name: '予測する列ごとの判定' })
    const rows = within(table).getAllByRole('row')
    expect(rows[2]).toHaveTextContent('差が小さい')
    expect(rows[2]).not.toHaveTextContent('35%')
    expect(rows[2]).toHaveTextContent('▲')
  })

  it('accuracy の列は % で出す', () => {
    renderCard({
      ...MANY,
      columns: [
        columnOf({
          column: 'a',
          metric: 'accuracy',
          metric_name: 'accuracy',
          value: 0.87,
          trivial_value: 0.755,
          level: 'good',
          label: '上回る',
        }),
        columnOf({
          column: 'b',
          metric: 'accuracy',
          metric_name: 'accuracy',
          value: 0.6,
          trivial_value: 0.7,
          level: 'bad',
          label: '下回る',
        }),
      ],
    })
    const rows = within(screen.getByRole('table')).getAllByRole('row')
    expect(rows[1]).toHaveTextContent('87.0%')
    expect(rows[1]).toHaveTextContent('75.5%')
    expect(rows[2]).toHaveTextContent('下回る')
  })

  // 傘の課題の 2 段目. 損の差で判定し, 指標 (cross-entropy loss) の判定を添える
  const DECISION: Verdict = {
    level: 'good',
    recorded: true,
    measure: 'decision',
    unit: '行',
    title: 'いつも傘を持っていく場合を上回りました',
    text: '問題の設定で決めた損得で数えると、テスト用の 548 日の損は 174 でした。同じ 548 日で、いつも傘を持っていく場合の損は 414 でした。モデルの答えどおりに行動した方が、損が小さくなります。',
    chance: 'この差が偶然で起きる見込み: 1000 回に 1 回もない。',
    reason: null,
    split: 'test',
    rows: 548,
    p_value: 0.0001,
    columns: [],
    metric_verdict: {
      level: 'unclear',
      recorded: true,
      measure: 'metric',
      unit: '行',
      title: '比べる相手と差があるとは言えません',
      text: 'テスト用の 548 行で、問題の設定で選んだ cross-entropy loss は 0.55 でした。',
      chance: 'この差は偶然でもよく起きます。',
      reason: null,
      split: 'test',
      rows: 548,
      p_value: 0.4,
      columns: [],
    },
  }

  it('損の差で判定した実験は, 損の差の判定を見出しに, 指標の判定を「学習の当たり方」に出す', () => {
    renderCard(DECISION)
    expect(screen.getByRole('heading', { level: 2 })).toHaveTextContent(DECISION.title)
    expect(screen.getByText(DECISION.text!)).toBeInTheDocument()
    expect(screen.getByRole('heading', { level: 3, name: '学習の当たり方' })).toBeInTheDocument()
    const metric = DECISION.metric_verdict!
    expect(screen.getByText(metric.title)).toHaveTextContent('▲')
    expect(screen.getByText(metric.text!)).toBeInTheDocument()
    // 黄の注意は全体の判定 (緑) にだけ付けるので, 指標の判定が黄でも出さない
    expect(screen.queryByText(/差がはっきりしないまま進める/)).toBeNull()
  })

  it('損の差で判定した実験の列ごとの表は, 指標の判定の下に 1 つだけ出す', () => {
    const columns = MANY.columns
    renderCard({
      ...DECISION,
      columns,
      metric_verdict: { ...DECISION.metric_verdict!, columns },
    })
    expect(screen.getAllByRole('table', { name: '予測する列ごとの判定' })).toHaveLength(1)
  })

  it('指標で判定した実験には「学習の当たり方」を出さない', () => {
    renderCard(MANY)
    expect(screen.queryByText('学習の当たり方')).toBeNull()
  })

  it('式を組み立てて学習した実験の黄には, 差がはっきりしないと書かない', () => {
    render(
      <MemoryRouter>
        <VerdictCard
          verdict={{ ...MANY, columns: [], chance: null, title: '学習の前より悪い値があります' }}
          composed
          proceeded={false}
          onProceed={() => {}}
          onShowFixes={() => {}}
        />
      </MemoryRouter>,
    )
    expect(
      screen.getByText('次の段階へ進めますが、注意する所を残したまま進めることになります。'),
    ).toBeInTheDocument()
    expect(screen.queryByText(/差がはっきりしない/)).toBeNull()
  })

  it('良し悪しを決めない判定の見出しには, 分からないと読まれる ? の印を付けない', () => {
    const told: Verdict = { ...MANY, level: 'unknown', columns: [], chance: null }
    const { container } = renderCard(told)
    expect(container.querySelector('.lucide-info')).toBeInTheDocument()
    cleanup()
    const lost = renderCard({ ...told, text: null, reason: '評価を読めませんでした。' })
    expect(lost.container.querySelector('.lucide-info')).toBeNull()
  })

  it('段に分けた問題の後ろの段は, この段だけで数えた判定であることを見出しの下に添える', () => {
    const note =
      'この段だけで数えた判定です。前の段の予測を入れた判定は、推論の段階の結論に出ます。'
    renderCard({ ...DECISION, part_note: note })
    expect(screen.getByText(note)).toBeInTheDocument()
  })

  const CHAIN_REASON =
    '差がはっきりしない。問題の設定で決めた損得で数えると、答え合わせできた 11 日の損は 10 でした。いつも傘を持っていく場合の損は 8 で、差があるとは言えません。'
  const CHAIN: NonNullable<Verdict['chain']> = {
    level: 'unclear',
    label: '差がはっきりしない',
    heading: '差がはっきりしない理由',
    reason: CHAIN_REASON,
    note: null,
    stale_note: null,
  }
  const STALE =
    '推論の後に元の実験の評価が変わりました。推論の段階で結果を開くと今の判定になります。'

  const CHAIN_PART_NOTE =
    '前の段の予測を入れずに、この段だけで数えた判定です。この段は学習のときに前の段の予測ではなく実際の値を使うので、見出しの判定より良く出ることがあります。'
  const CHAINED: Verdict = { ...DECISION, part_note: CHAIN_PART_NOTE, chain: CHAIN }

  it('最後の段では, 推論の段階が数えた段をつないだ判定を見出しにし, コピーの文のまま出す', () => {
    renderCard(CHAINED, vi.fn())
    // 見出しは段をつないだ判定の色とラベル (結論の画面と同じ判定)
    const heading = screen.getByRole('heading', { level: 2 })
    expect(heading).toHaveTextContent('差がはっきりしない')
    expect(heading).toHaveClass('text-warning-text')
    expect(
      screen.getByText(
        '前の段の予測を入れて段をつないだ判定です。推論の段階の結論と同じ判定です。',
      ),
    ).toBeInTheDocument()
    expect(screen.getByText('差がはっきりしない理由')).toBeInTheDocument()
    expect(screen.getByText(CHAIN_REASON)).toBeInTheDocument()
    // 評価が変わっていなければ, 文も推論の段階へのボタンも出さない
    expect(screen.queryByText(STALE)).toBeNull()
    expect(screen.queryByRole('button')).toBeNull()
    // 黄の注意は見出しの判定 (黄) で出す
    expect(screen.getByText(/差がはっきりしないまま進める/)).toBeInTheDocument()
  })

  it('最後の段では, この段だけの判定をカードの下の欄に並べる', () => {
    renderCard(CHAINED)
    const part = screen.getByRole('region', { name: 'この段だけで数えた判定' })
    // 見出しと色が違いうるので, 印と色と文字で小さく出す
    const title = within(part).getByText(DECISION.title)
    expect(title).toHaveTextContent('✓')
    expect(title).toHaveClass('text-good-text')
    expect(within(part).getByText(CHAIN_PART_NOTE)).toBeInTheDocument()
    expect(within(part).getByText(DECISION.text!)).toBeInTheDocument()
    // 学習の当たり方は, この段だけの判定の欄の後ろに置く
    const fit = screen.getByRole('heading', { level: 3, name: '学習の当たり方' })
    expect(part.compareDocumentPosition(fit) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    // 案内の文だけの「段をつないだ判定」の欄は出さない
    expect(screen.queryByRole('region', { name: '段をつないだ判定' })).toBeNull()
  })

  it('段をつないだ判定が赤なら, この段だけの判定が緑でも直し方と承知の上で進むボタンを出す', () => {
    renderCard({
      ...CHAINED,
      chain: { ...CHAIN, level: 'bad', label: '当てにならない', heading: 'なぜ当てにできないか' },
    })
    expect(screen.getByRole('heading', { level: 2 })).toHaveClass('text-critical-text')
    expect(screen.getByRole('button', { name: '直し方を見る' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: '承知の上で進む' })).toBeInTheDocument()
  })

  it('段をつないだ判定が緑なら, この段だけの判定が赤でもボタンを出さない', () => {
    renderCard({
      ...CHAINED,
      level: 'bad',
      title: 'いつも傘を持っていく場合を明らかに下回りました',
      chain: { ...CHAIN, level: 'good', label: '当てになる', heading: '当てにできる理由' },
    })
    expect(screen.getByRole('heading', { level: 2 })).toHaveTextContent('当てになる')
    expect(screen.queryByRole('button', { name: '直し方を見る' })).toBeNull()
    expect(screen.queryByText(/差がはっきりしないまま進める/)).toBeNull()
    const part = screen.getByRole('region', { name: 'この段だけで数えた判定' })
    expect(within(part).getByText(/明らかに下回りました/)).toHaveTextContent('✕')
  })

  it('段をつないだ判定が灰でも, その判定を見出しにする', () => {
    renderCard({
      ...CHAINED,
      chain: {
        ...CHAIN,
        level: 'unknown',
        label: '判定できない',
        heading: 'なぜ判定できないか',
        reason: '答えの日の実際の値が、渡した表にまだありません。',
      },
    })
    const heading = screen.getByRole('heading', { level: 2 })
    expect(heading).toHaveTextContent('判定できない')
    expect(heading).toHaveClass('text-ink-2')
    expect(screen.getByText('なぜ判定できないか')).toBeInTheDocument()
    // 灰は案内を止めず, 黄の注意も出さない (この段だけの判定が緑でも同じ)
    expect(screen.queryByRole('button', { name: '直し方を見る' })).toBeNull()
    expect(screen.queryByText(/差がはっきりしないまま進める/)).toBeNull()
    const part = screen.getByRole('region', { name: 'この段だけで数えた判定' })
    expect(within(part).getByText(DECISION.title)).toHaveTextContent('✓')
  })

  it('推論の後に元の実験の評価が変わったら, 文と推論の段階で結果を見るボタンを出す', () => {
    const onStageChange = vi.fn()
    renderCard({ ...CHAINED, chain: { ...CHAIN, stale_note: STALE } }, onStageChange)
    // 古いコピーは今の結論と違いうるので, 結論と同じ判定だとは言い切らない
    expect(screen.queryByText(/推論の段階の結論と同じ判定です/)).toBeNull()
    expect(
      screen.getByText(
        '前の段の予測を入れて段をつないだ判定です。推論の段階が前に数えた判定です。',
      ),
    ).toBeInTheDocument()
    // コピーの判定はそのまま出す
    expect(screen.getByText(CHAIN_REASON)).toBeInTheDocument()
    expect(screen.getByText(STALE)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: '推論の段階で結果を見る' }))
    expect(onStageChange).toHaveBeenCalledExactlyOnceWith('infer')
  })

  it('単独 (onStageChange なし) では, 評価が変わった文だけを出し, ボタンは出さない', () => {
    renderCard({ ...CHAINED, chain: { ...CHAIN, stale_note: STALE } })
    expect(screen.getByText(STALE)).toBeInTheDocument()
    expect(screen.queryByRole('button')).toBeNull()
  })

  it('段をつないだ判定がまだ無ければ, この段だけの判定を見出しにし, 推論の段階で出ることを伝える', () => {
    const note = '段をつないだ判定は、推論の段階で段を順に推論すると出ます。'
    const partNote =
      'この段だけで数えた判定です。前の段の予測を入れた判定は、推論の段階の結論に出ます。'
    renderCard({
      ...DECISION,
      part_note: partNote,
      chain: { level: null, label: null, heading: null, reason: null, note, stale_note: null },
    })
    expect(screen.getByRole('heading', { level: 2 })).toHaveTextContent(DECISION.title)
    expect(screen.getByText(partNote)).toBeInTheDocument()
    const block = screen.getByRole('region', { name: '段をつないだ判定' })
    expect(within(block).getByText(note)).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: 'この段だけで数えた判定' })).toBeNull()
  })

  it('段をつないだ判定の無い実験には欄を出さない', () => {
    renderCard(DECISION)
    expect(screen.queryByRole('region', { name: '段をつないだ判定' })).toBeNull()
    expect(screen.queryByRole('region', { name: 'この段だけで数えた判定' })).toBeNull()
  })

  it('見逃しと空振りの数は「学習の当たり方」に出す', () => {
    const outcomes =
      'テスト用の 548 日のうち、「1」が正解なのは 134 日。そのうち 88 日は傘を持っていく。残りの 46 日は見逃す。'
    renderCard({ ...DECISION, outcomes })
    const line = screen.getByText(outcomes)
    // 指標の判定と同じ欄 (見出し「学習の当たり方」の後ろ) に並ぶ
    const heading = screen.getByRole('heading', { level: 3, name: '学習の当たり方' })
    expect(heading.compareDocumentPosition(line) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  })

  it('指標の判定が無くても, 数があれば「学習の当たり方」を出す', () => {
    renderCard({ ...DECISION, metric_verdict: null, outcomes: '数の文。' })
    expect(screen.getByRole('heading', { level: 3, name: '学習の当たり方' })).toBeInTheDocument()
    expect(screen.getByText('数の文。')).toBeInTheDocument()
  })

  it('全体が緑で指標が赤のときは, 赤のボタンを出さず, 指標の赤を印で出す', () => {
    renderCard({
      ...DECISION,
      metric_verdict: {
        ...DECISION.metric_verdict!,
        level: 'bad',
        title: '比べる相手を明らかに下回りました',
      },
    })
    expect(screen.queryByRole('button', { name: '直し方を見る' })).toBeNull()
    expect(screen.queryByRole('button', { name: '承知の上で進む' })).toBeNull()
    expect(screen.getByText('比べる相手を明らかに下回りました')).toHaveTextContent('✕')
  })
})
