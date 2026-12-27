import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { ApiContext, type Api, type JobInfo } from '../../api/client'
import { StageContext, type StageValue } from '../../lib/stage'
import { JobCard, ProgressBar } from './JobCard'

function wrap(children: ReactNode) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return (
    <QueryClientProvider client={client}>
      <MemoryRouter>{children}</MemoryRouter>
    </QueryClientProvider>
  )
}

/** fit の後に評価と推論パッケージを書き出すジョブ. 実験の状態は完了 */
function job(extra: Partial<JobInfo> = {}): JobInfo {
  return {
    id: '0123456789ab',
    project_id: 'demo',
    script: 'train.py',
    config: 'configs/experiment/train.yaml',
    created_at: '2026-11-28T10:00:00+09:00',
    pid: 1,
    status: 'running',
    return_code: null,
    run_id: 'outputs/demo/2026-11-28/10-00-00',
    finished_at: null,
    stop_requested: false,
    force_count: 0,
    attached: true,
    hostname: 'host',
    default_config: null,
    project_name: 'demo',
    run: { status: 'completed', epochs: 3, planned_epochs: 3, diff: {} },
    // ジョブの状態はバックエンドが決める (既定は終了処理中)
    state: 'finishing',
    remaining_sec: null,
    problem_id: null,
    progress: {
      phase: 'valid',
      epoch: 3,
      total_epochs: 3,
      batch: 10,
      total_batches: 10,
      stage: 'epoch_end',
      elapsed_sec: 30,
      updated_at: '2026-11-28T10:00:30+09:00',
      start_epoch: 1,
    },
    config_text: null,
    ...extra,
  } as JobInfo
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('JobCard', () => {
  it('評価だけが欠けた学習は, 推論パッケージが出来ていることと, 欠けた評価と, エラーの見方を出す', () => {
    const done = job({
      status: 'finished',
      state: 'completed',
      return_code: 1,
      missing_evaluations: ['比べる相手との比較', '今のやり方との比較'],
    })
    const { rerender } = render(wrap(<JobCard job={done} />))
    expect(screen.getByRole('img', { name: '状態: 完了' })).toBeInTheDocument()
    expect(
      screen.getByText(
        /推論パッケージは出来ています。学習の後の評価のうち「比べる相手との比較」と「今のやり方との比較」は、途中でエラーが出たのでできていません。/,
      ),
    ).toBeInTheDocument()
    // エラーの記録だけを選んだログのタブへ
    expect(screen.getByRole('link', { name: 'ログでエラーを確認する' })).toHaveAttribute(
      'href',
      '/projects/demo/runs/outputs/demo/2026-11-28/10-00-00?tab=log&level=error',
    )

    // 名前を読めなくても, 欠けていることは伝える. そろっていれば何も出さない
    rerender(wrap(<JobCard job={{ ...done, missing_evaluations: [] }} />))
    expect(screen.getByText(/学習の後の評価の一部は、途中でエラーが出たので/)).toBeInTheDocument()
    rerender(wrap(<JobCard job={{ ...done, missing_evaluations: null }} />))
    expect(screen.queryByText(/できていません/)).toBeNull()
  })

  it('Colab の学習は、場所と GPU と、始める前にしていることを出す', () => {
    const colab = job({ place: 'colab', gpu: 'T4', state: 'running', run: null, progress: null })
    const status = 'GPU (T4) を確保しています。'
    const { rerender } = render(
      wrap(<JobCard job={{ ...colab, run_id: null, colab_status: status }} />),
    )
    expect(screen.getByText('Google Colab (T4)')).toBeInTheDocument()
    expect(screen.getByText(status)).toBeInTheDocument()
    // 計算機の準備は長いので, この PC の学習に出す「10 分たっても」の案内は出さない
    expect(screen.queryByText(/分たっても進み具合が出ません/)).not.toBeInTheDocument()

    // 実験ができた後は, 手元の学習と同じ文. 接続が切れている間は, その文を足す
    const offline = 'Colab に接続できません。学習は Colab で続いています。'
    rerender(wrap(<JobCard job={{ ...colab, colab_status: offline }} />))
    expect(screen.getByText(/データを読み込んでいます/)).toBeInTheDocument()
    expect(screen.getByText(offline)).toBeInTheDocument()

    // やり直すと残高が減るので, 場所をボタンにも書く
    rerender(wrap(<JobCard job={{ ...colab, status: 'finished', state: 'stopped' }} />))
    expect(screen.getByRole('button', { name: '同じ設定でやり直す (Colab)' })).toBeEnabled()

    rerender(wrap(<JobCard job={{ ...colab, place: 'local', gpu: null }} />))
    expect(screen.queryByText(/Google Colab/)).not.toBeInTheDocument()
  })

  it('推論パッケージを書き出すまで「完了」を出さず, 終了処理の途中であることを出す', () => {
    const { rerender } = render(wrap(<JobCard job={job()} />))
    expect(screen.getByText('終了処理中')).toBeInTheDocument()
    expect(screen.queryByText('完了')).not.toBeInTheDocument()
    expect(screen.getByText(/スクリプトが学習後の処理/)).toBeInTheDocument()
    // 学習を終えたので, エポックの進捗バーは出さない
    expect(screen.queryByRole('progressbar')).not.toBeInTheDocument()
    // エポックで止める要求を読む学習は終えたので, すぐに止めるだけを出す
    expect(screen.queryByRole('button', { name: /エポック/ })).not.toBeInTheDocument()
    // 止める前の確認は, 推論パッケージが残らないことを伝える
    const confirm = vi.fn(() => false)
    vi.stubGlobal('confirm', confirm)
    fireEvent.click(screen.getByRole('button', { name: /すぐに止める/ }))
    expect(confirm).toHaveBeenCalledWith(expect.stringContaining('推論パッケージは残りません'))

    // プロセスが終わる (推論パッケージを書き終える) と完了
    rerender(
      wrap(
        <JobCard
          job={job({
            status: 'finished',
            state: 'completed',
            return_code: 0,
            finished_at: '2026-11-28T10:01:00+09:00',
            progress: null,
          })}
        />,
      ),
    )
    expect(screen.getByText('完了')).toBeInTheDocument()
    expect(screen.queryByText('終了処理中')).not.toBeInTheDocument()
    // ML-Studio の E2E テストと同じく, 状態の表示を役割と名前で選べる
    expect(screen.getByRole('img', { name: '状態: 完了' })).toBeInTheDocument()
  })

  it('同じプロセスだと確認できない場合は, 終了処理中のプロセスに割り込まず理由を出す', () => {
    render(wrap(<JobCard job={job({ attached: false })} />))
    expect(screen.getByText('終了処理中')).toBeInTheDocument()
    const force = screen.getByRole('button', { name: /すぐに止める/ })
    expect(force).toBeDisabled()
    expect(force).toHaveAccessibleDescription(/同じプロセスだと確認できないので/)
  })

  it('残りの時間はバックエンドの値を出し, 見積もれなければ出さない', () => {
    const running = job({
      state: 'running',
      run: { status: 'running', epochs: 1, planned_epochs: 3, diff: {} },
      remaining_sec: 90,
    } as Partial<JobInfo>)
    const { rerender } = render(wrap(<JobCard job={running} />))
    expect(screen.getByText(/残り約 2 分/)).toBeInTheDocument()
    rerender(wrap(<JobCard job={{ ...running, remaining_sec: null, remaining_after: 'epoch' }} />))
    expect(screen.queryByText(/残り約/)).not.toBeInTheDocument()
    expect(screen.getByText(/残り時間は、最初のエポックが終わると出ます。/)).toBeInTheDocument()
  })

  it('早期終了を使う学習は, 残り時間を上限として書く', () => {
    const running = job({
      state: 'running',
      run: { status: 'running', epochs: 1, planned_epochs: 3, diff: {} },
      remaining_sec: 90,
      may_stop_early: true,
    } as Partial<JobInfo>)
    render(wrap(<JobCard job={running} />))
    expect(screen.getByText(/残りは長くて 2 分ほどです。/)).toBeInTheDocument()
    expect(screen.getByText(/長くて残り 2 分ほど/)).toBeInTheDocument()
  })

  it('終了処理中は残りの時間を出さない', () => {
    render(wrap(<JobCard job={job({ remaining_sec: 90 })} />))
    expect(screen.getByText('終了処理中')).toBeInTheDocument()
    expect(screen.queryByText(/残り(は|約|時間)/)).not.toBeInTheDocument()
  })

  it('学習中は今の段階と進み具合を言葉で出す', () => {
    const running = job({
      state: 'running',
      run: { status: 'running', epochs: 1, planned_epochs: 3, diff: {} },
      remaining_sec: 42,
      progress: { ...job().progress!, phase: 'train', stage: 'batch' },
    } as Partial<JobInfo>)
    render(wrap(<JobCard job={running} detail />))
    expect(
      screen.getByText('学習しています (3 エポックのうち 3 エポック目)。残りは 1 分ほどです。'),
    ).toBeInTheDocument()
    const steps = screen.getByRole('list', { name: '学習が終わるまでの流れ' })
    expect(steps.querySelector('[aria-current="step"]')).toHaveTextContent('学習する')
    // 上の行は予定のエポック数だけ (終えたエポックの数をバーと並べない)
    expect(screen.getByText(/3 エポックの予定/)).toBeInTheDocument()
    expect(screen.queryByText(/1 \/ 3 エポック/)).not.toBeInTheDocument()
    // 止め方の違いは, 進み具合の後ろに閉じて置く
    const stopNote = screen.getByText('3 つの止め方の違い').closest('details')!
    expect(stopNote).not.toHaveAttribute('open')
    const sentence = screen.getByText(/学習しています/)
    expect(
      sentence.compareDocumentPosition(stopNote) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy()
  })

  it('予定のエポック数が記録に無ければ, 進捗のファイルの予定の数を出す', () => {
    const running = job({
      state: 'running',
      run: { status: 'running', epochs: 1, planned_epochs: null, diff: {} },
      progress: { ...job().progress!, total_epochs: 7 },
    } as Partial<JobInfo>)
    render(wrap(<JobCard job={running} />))
    expect(screen.getByText(/7 エポックの予定/)).toBeInTheDocument()
  })

  it('学習が始まる前は, データを読み込んでいることを出す', () => {
    const preparing = job({
      state: 'running',
      run: null,
      progress: null,
    } as Partial<JobInfo>)
    render(wrap(<JobCard job={preparing} detail />))
    expect(screen.getByText(/データを読み込んでいます/)).toHaveTextContent(
      '学習が始まると、進み具合と残り時間が出ます。',
    )
    expect(screen.queryByText(/progress\.json/)).not.toBeInTheDocument()
    const steps = screen.getByRole('list', { name: '学習が終わるまでの流れ' })
    expect(steps.querySelector('[aria-current="step"]')).toHaveTextContent('データを読む')
  })

  it('終了処理で止まったジョブは「完了」にしない', () => {
    render(
      wrap(
        <JobCard
          job={job({ status: 'finished', state: 'failed', return_code: 1, progress: null })}
        />,
      ),
    )
    expect(screen.getByText('失敗')).toBeInTheDocument()
    expect(screen.queryByText('完了')).not.toBeInTheDocument()
  })

  describe('推論の段階へ', () => {
    const finished = () =>
      job({
        status: 'finished',
        state: 'completed',
        return_code: 0,
        finished_at: '2026-11-28T10:01:00+09:00',
      })
    const files = [{ path: 'inference/inference.yaml' }]

    function staged(api: Partial<Record<keyof Api, unknown>>, stage: Partial<StageValue>) {
      const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
      return (
        <QueryClientProvider client={client}>
          <ApiContext.Provider
            value={
              {
                // 段が 1 つの問題 (段ごとの進捗は空)
                getPartsProgress: async () => ({ current: null, parts: [] }),
                ...api,
              } as unknown as Api
            }
          >
            <StageContext.Provider
              value={{
                project: 'demo',
                onProjectChange: () => {},
                embedded: true,
                onProgressChange: () => {},
                ...stage,
              }}
            >
              <MemoryRouter>
                <JobCard job={finished()} detail />
              </MemoryRouter>
            </StageContext.Provider>
          </ApiContext.Provider>
        </QueryClientProvider>
      )
    }

    it('完了したジョブで推論パッケージがあれば, ML-Studio の中で「推論の段階へ」を出し押すと移る', async () => {
      const onStageChange = vi.fn()
      const getRun = vi.fn(async () => ({ status: 'completed', files }))
      render(
        staged(
          { getRun, listJobs: async () => [finished()] },
          { onStageChange, nextStage: 'infer' },
        ),
      )
      fireEvent.click(await screen.findByRole('button', { name: '推論の段階へ' }))
      expect(onStageChange).toHaveBeenCalledWith('infer')
    })

    /** 取得が済んで描かれるまで待つ (読み込み中の不在と見分けるため) */
    async function settled(...mocks: ReturnType<typeof vi.fn>[]) {
      await waitFor(() => mocks.forEach((mock) => expect(mock).toHaveBeenCalled()))
      await act(async () => {
        await Promise.all(mocks.flatMap((mock) => mock.mock.results.map((r) => r.value)))
      })
    }
    const listJobs = () => vi.fn(async () => [finished()])

    it('推論パッケージもモデルの定義も無い実験では出さない', async () => {
      const getRun = vi.fn(async () => ({ status: 'completed', files: [] }))
      const jobs = listJobs()
      render(staged({ getRun, listJobs: jobs }, { onStageChange: vi.fn(), nextStage: 'infer' }))
      await settled(getRun, jobs)
      expect(screen.queryByRole('button', { name: '推論の段階へ' })).not.toBeInTheDocument()
    })

    it('ML-Studio の外では出さない', async () => {
      const getRun = vi.fn(async () => ({ status: 'completed', files }))
      const jobs = listJobs()
      render(staged({ getRun, listJobs: jobs }, {}))
      await settled(getRun, jobs)
      expect(screen.queryByRole('button', { name: '推論の段階へ' })).not.toBeInTheDocument()
    })

    it('同じ実験で別のジョブが動いていれば出さない', async () => {
      const getRun = vi.fn(async () => ({ status: 'completed', files }))
      const jobs = vi.fn(async () => [
        finished(),
        job({ id: 'ffffffffffff', created_at: '2026-11-28T11:00:00+09:00' }),
      ])
      render(staged({ getRun, listJobs: jobs }, { onStageChange: vi.fn(), nextStage: 'infer' }))
      await settled(getRun, jobs)
      expect(screen.queryByRole('button', { name: '推論の段階へ' })).not.toBeInTheDocument()
    })

    it('実験の判定が赤なら, 承知の上で進むまで出さない', async () => {
      const getRun = vi.fn(async () => ({ status: 'completed', files }))
      const getResults = vi.fn(async () => ({
        verdict: {
          level: 'bad',
          title: '比べる相手を明らかに下回りました',
          text: 'テスト用の 12 行で、accuracy は 41.7% (5/12) でした。',
          chance: 'この差が偶然で起きる見込み: 50 回に 1 回ほど',
          reason: null,
          split: 'test',
          rows: 12,
          p_value: 0.014,
          columns: [],
        },
      }))
      const jobs = listJobs()
      render(
        staged(
          { getRun, getResults, listJobs: jobs },
          { onStageChange: vi.fn(), nextStage: 'infer' },
        ),
      )
      expect(
        await screen.findByRole('heading', { name: '比べる相手を明らかに下回りました' }),
      ).toBeInTheDocument()
      expect(screen.queryByRole('button', { name: '推論の段階へ' })).not.toBeInTheDocument()
      // 直し方は実験の詳細の「次に試すこと」にあるので, ジョブからはそこへのリンク
      expect(screen.getByRole('link', { name: '直し方を見る' })).toHaveAttribute(
        'href',
        expect.stringContaining('/runs/'),
      )
      fireEvent.click(screen.getByRole('button', { name: '承知の上で進む' }))
      expect(await screen.findByRole('button', { name: '推論の段階へ' })).toBeInTheDocument()
    })

    it('見出しにする段をつないだ判定の色で止めるかを決める', async () => {
      const getRun = vi.fn(async () => ({ status: 'completed', files }))
      const part = {
        title: '比べる相手を上回りました',
        text: null,
        chance: null,
        reason: null,
        split: 'test',
        rows: 12,
        p_value: 0.01,
        columns: [],
      }
      const chain = (level: string, label: string) => ({
        level,
        label,
        heading: `${label}の理由`,
        reason: '理由。',
        note: null,
        stale_note: null,
      })
      // この段だけの判定が緑でも, 段をつないだ判定が赤なら止める
      const red = vi.fn(async () => ({
        verdict: { ...part, level: 'good', chain: chain('bad', '当てにならない') },
      }))
      const jobs = listJobs()
      const view = render(
        staged(
          { getRun, getResults: red, listJobs: jobs },
          { onStageChange: vi.fn(), nextStage: 'infer' },
        ),
      )
      expect(
        await screen.findByRole('heading', { level: 2, name: '当てにならない' }),
      ).toBeInTheDocument()
      expect(screen.queryByRole('button', { name: '推論の段階へ' })).not.toBeInTheDocument()
      expect(screen.getByRole('button', { name: '承知の上で進む' })).toBeInTheDocument()
      view.unmount()

      // この段だけの判定が赤でも, 段をつないだ判定が緑なら止めない
      const good = vi.fn(async () => ({
        verdict: { ...part, level: 'bad', chain: chain('good', '当てになる') },
      }))
      render(
        staged(
          { getRun, getResults: good, listJobs: listJobs() },
          { onStageChange: vi.fn(), nextStage: 'infer' },
        ),
      )
      expect(await screen.findByRole('button', { name: '推論の段階へ' })).toBeInTheDocument()
      expect(screen.queryByRole('button', { name: '承知の上で進む' })).not.toBeInTheDocument()
    })

    it('判定が緑でも黄でも, 完了したジョブに実験の詳細と同じ判定を出す', async () => {
      const getRun = vi.fn(async () => ({ status: 'completed', files }))
      const getResults = vi.fn(async () => ({
        verdict: {
          level: 'unclear',
          title: '比べる相手と差があるとは言えません',
          text: 'いつも傘を持っていかない場合と比べました。',
          chance: null,
          reason: null,
          split: 'test',
          rows: 12,
          p_value: 0.4,
          columns: [],
        },
      }))
      render(staged({ getRun, getResults, listJobs: listJobs() }, {}))
      expect(
        await screen.findByRole('heading', { name: '比べる相手と差があるとは言えません' }),
      ).toBeInTheDocument()
      expect(screen.getByText('いつも傘を持っていかない場合と比べました。')).toBeInTheDocument()
    })

    it('問題の答えと違うクラスを数えた実験なら, 実験の詳細と同じ知らせを出す', async () => {
      const getRun = vi.fn(async () => ({ status: 'completed', files }))
      const title = 'この実験は「2」を当たりとして数えています'
      const getResults = vi.fn(async () => ({
        verdict: null,
        class_note: { title, reason: '数え方の文。', choices: [] },
      }))
      render(staged({ getRun, getResults, listJobs: listJobs() }, {}))
      const note = await screen.findByRole('region', { name: title })
      expect(note).toHaveTextContent('数え方の文。')
    })

    it('段に分けた問題で学習が済んでいない段が残れば, 推論の段階でなくその段へ案内する', async () => {
      const getRun = vi.fn(async () => ({ status: 'completed', files }))
      const getPartsProgress = vi.fn(async () => ({
        current: '1 段目',
        parts: [
          { name: '1 段目', state: 'done', summary: '' },
          { name: '傘', state: 'none', summary: '' },
        ],
      }))
      const jobs = listJobs()
      render(
        staged(
          { getRun, getPartsProgress, listJobs: jobs },
          { onStageChange: vi.fn(), nextStage: 'infer' },
        ),
      )
      expect(await screen.findByText(/2 段目「傘」の学習がまだ済んでいません/)).toHaveTextContent(
        'まず上部のバーにある「段」の欄で 2 段目「傘」を選び、学習してください。',
      )
      expect(getPartsProgress).toHaveBeenCalledWith('demo')
      expect(screen.queryByRole('button', { name: '推論の段階へ' })).not.toBeInTheDocument()
    })

    it('段ごとの進捗を読めなければ, 推論の段階へのボタンを出さず, 確認する案内を出す', async () => {
      const getRun = vi.fn(async () => ({ status: 'completed', files }))
      const getPartsProgress = vi.fn(async () => {
        throw new Error('読めません')
      })
      render(
        staged(
          { getRun, getPartsProgress, listJobs: listJobs() },
          { onStageChange: vi.fn(), nextStage: 'infer' },
        ),
      )
      expect(await screen.findByText(/段ごとの学習の進捗を読めませんでした/)).toBeInTheDocument()
      expect(screen.queryByRole('button', { name: '推論の段階へ' })).not.toBeInTheDocument()
    })

    it('段に分けた問題で全ての段の学習が済めば, 推論の段階へのボタンを出す', async () => {
      const getRun = vi.fn(async () => ({ status: 'completed', files }))
      const getPartsProgress = vi.fn(async () => ({
        current: '傘',
        parts: [
          { name: '1 段目', state: 'done', summary: '' },
          { name: '傘', state: 'done', summary: '' },
        ],
      }))
      render(
        staged(
          { getRun, getPartsProgress, listJobs: listJobs() },
          { onStageChange: vi.fn(), nextStage: 'infer' },
        ),
      )
      expect(await screen.findByRole('button', { name: '推論の段階へ' })).toBeInTheDocument()
      expect(screen.queryByText(/学習がまだ済んでいません/)).not.toBeInTheDocument()
    })

    it('実験の詳細を読み込む間は出さず, 読み終えると出す', async () => {
      let release: (value: unknown) => void = () => {}
      const getRun = vi.fn(() => new Promise((resolve) => (release = resolve)))
      const jobs = listJobs()
      render(staged({ getRun, listJobs: jobs }, { onStageChange: vi.fn(), nextStage: 'infer' }))
      await waitFor(() => expect(getRun).toHaveBeenCalled())
      expect(screen.queryByRole('button', { name: '推論の段階へ' })).not.toBeInTheDocument()
      release({ status: 'completed', files })
      expect(await screen.findByRole('button', { name: '推論の段階へ' })).toBeInTheDocument()
    })
  })
})

describe('ProgressBar', () => {
  it('読み上げの値を済んだ数の整数にする', () => {
    render(<ProgressBar label="エポック" value={1.5} max={3} detail="2 / 3" />)
    const bar = screen.getByRole('progressbar', { name: 'エポック' })
    expect(bar).toHaveAttribute('aria-valuenow', '1')
    expect(bar).toHaveAttribute('aria-valuetext', '2 / 3')
  })

  it('読み上げの値を 0 から全体の数の間に収め, 数でない値は出さない', () => {
    const { rerender } = render(<ProgressBar label="バッチ" value={5} max={3} detail="" />)
    const bar = screen.getByRole('progressbar', { name: 'バッチ' })
    expect(bar).toHaveAttribute('aria-valuenow', '3')
    rerender(<ProgressBar label="バッチ" value={-1} max={3} detail="" />)
    expect(bar).toHaveAttribute('aria-valuenow', '0')
    rerender(<ProgressBar label="バッチ" value={Number.NaN} max={3} detail="" />)
    expect(bar).not.toHaveAttribute('aria-valuenow')
  })
})

describe('JobCard の終わった時刻', () => {
  it('終わった時刻 (finished_at) が無いジョブは, 起動の時刻だけを出して「終了」を出さない', () => {
    render(
      wrap(<JobCard job={job({ status: 'finished', state: 'completed', finished_at: null })} />),
    )
    expect(screen.getByText(/^開始 /)).toBeInTheDocument()
    expect(screen.queryByText(/ · 終了 /)).toBeNull()
  })

  it('終わった時刻があるジョブは, 「終了」と時刻を出す', () => {
    render(
      wrap(
        <JobCard
          job={job({
            status: 'finished',
            state: 'completed',
            finished_at: '2026-11-28T10:01:00+09:00',
          })}
        />,
      ),
    )
    expect(screen.getByText(/ · 終了 /)).toBeInTheDocument()
  })
})
