import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { ApiContext, type Api, type ColabPlan, type ColabStatus } from '../../api/client'
import { PlaceCard } from './PlaceCard'
import { useColabPlace } from './useColabPlace'

const STATUS: ColabStatus = {
  logged_in: true,
  balance: 80,
  rate: 0,
  error: null,
  gpus: [
    { name: 'T4', memory_gb: 16 },
    { name: 'A100', memory_gb: 40 },
  ],
}
const PLAN: ColabPlan = {
  files: 14,
  size: 104_092,
  seconds: 0.03,
  outside: [],
  runs: [],
  warnings: [],
}

/** 起動の画面と同じつなぎ方で, 場所の選択と「学習を開始」を押せない理由を描く */
function Harness({
  text,
  unreadable,
  script,
}: {
  text: string
  unreadable: boolean
  script: string
}) {
  const state = useColabPlace({
    projectId: 'demo',
    text,
    script,
    defaultConfig: undefined,
    loading: false,
    unreadable,
  })
  return (
    <>
      <PlaceCard state={state} starting={false} />
      <output aria-label="理由">{state.waitReason ?? '押せる'}</output>
      <output aria-label="GPU の値">{state.gpu}</output>
      <output aria-label="確認した場所">{JSON.stringify(state.confirmedPlaces)}</output>
      <button onClick={state.forget}>始めた</button>
    </>
  )
}

function show(api: Partial<Record<keyof Api, unknown>>, unreadable = false, script = 'train.py') {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const wrap = (text: string) => (
    <QueryClientProvider client={client}>
      <ApiContext.Provider value={api as unknown as Api}>
        <Harness text={text} unreadable={unreadable} script={script} />
      </ApiContext.Provider>
    </QueryClientProvider>
  )
  const view = render(wrap(''))
  return { edit: (text: string) => view.rerender(wrap(text)), leave: view.unmount }
}

const reason = () => screen.getByRole('status', { name: '理由' }).textContent
const confirmed = () => screen.getByRole('status', { name: '確認した場所' }).textContent
const chooseColab = () =>
  fireEvent.click(screen.getByRole('radio', { name: 'Google Colab の GPU' }))

beforeEach(() => window.localStorage.clear())

describe('PlaceCard', () => {
  it('既定はこの PC で、Colab を選ぶまで Google に問い合わせない', () => {
    const getColab = vi.fn(async () => STATUS)
    show({ getColab })
    expect(screen.getByRole('radio', { name: 'この PC' })).toBeChecked()
    expect(reason()).toBe('押せる')
    expect(getColab).not.toHaveBeenCalled()
  })

  it('Colab では、残高と送るものを出し、確認のチェックを入れるまで始められない', async () => {
    show({ getColab: async () => STATUS, planColab: async () => PLAN })
    chooseColab()
    expect(await screen.findByText('80.00 コンピューティング ユニット')).toBeInTheDocument()
    expect(await screen.findByText(/14 ファイル \(102 KB\)/)).toBeInTheDocument()
    expect(reason()).toMatch(/チェックを入れると押せます。$/)

    expect(confirmed()).toBe('')
    fireEvent.click(screen.getByRole('checkbox'))
    expect(reason()).toBe('押せる')
    expect(confirmed()).toBe('[]')
    fireEvent.change(screen.getByRole('combobox', { name: 'GPU' }), { target: { value: 'A100' } })
    expect(screen.getByRole('status', { name: 'GPU の値' })).toHaveTextContent('A100')

    // この PC に戻せば, 確認は要らない
    fireEvent.click(screen.getByRole('radio', { name: 'この PC' }))
    expect(reason()).toBe('押せる')
    expect(screen.queryByRole('checkbox')).not.toBeInTheDocument()
  })

  it('設定が指す外の場所か前の実験が増えたら見せて、確認し直してもらう', async () => {
    const planColab = vi.fn(async (_id: string, text: string) =>
      text === '' ? PLAN : { ...PLAN, outside: ['/data/private'], runs: ['/p/outputs/r1'] },
    )
    const { edit } = show({ getColab: async () => STATUS, planColab })
    chooseColab()
    fireEvent.click(await screen.findByRole('checkbox'))
    expect(reason()).toBe('押せる')
    // 増えた場所を読み上げる要素は, 調べ直す間も残す (作り直すと読み上げられないため)
    const [region] = screen.getAllByRole('status')

    edit('data:\n  dir: /data/private\n')
    expect(reason()).toMatch(/^送るファイルを確認しています。/)
    expect(await screen.findByText('/data/private')).toBeInTheDocument()
    expect(region).toContainElement(screen.getByText('/data/private'))
    expect(region).toContainElement(screen.getByText('/p/outputs/r1'))
    expect(screen.getByRole('checkbox')).not.toBeChecked()
    expect(reason()).toMatch(/チェックを入れると押せます。$/)
    expect(confirmed()).toBe('')

    // 起動の API には, 画面に出した場所をそのまま渡す
    fireEvent.click(screen.getByRole('checkbox'))
    expect(confirmed()).toBe('["/data/private","/p/outputs/r1"]')
  })

  it('GPU を使わない設定なら、GPU の欄で知らせる', async () => {
    const warning = 'experiment.device が cpu なので、Colab の GPU を使わずに学習します。'
    show({
      getColab: async () => STATUS,
      planColab: async () => ({ ...PLAN, warnings: [warning] }),
    })
    chooseColab()
    expect(await screen.findByText(warning)).toBeInTheDocument()
  })

  it('学習の設定を読めなければ、送るファイルを調べずに理由を出す', async () => {
    const planColab = vi.fn(async () => PLAN)
    show({ getColab: async () => STATUS, planColab }, true)
    chooseColab()
    await screen.findByText('80.00 コンピューティング ユニット')
    expect(reason()).toMatch(/^学習の設定を読めないので/)
    expect(planColab).not.toHaveBeenCalled()
  })

  it('段階を移って戻っても場所と GPU を戻し、送ってよいかは確認し直してもらう', async () => {
    const api = { getColab: async () => STATUS, planColab: async () => PLAN }
    const { leave } = show(api)
    chooseColab()
    fireEvent.click(await screen.findByRole('checkbox'))
    fireEvent.change(screen.getByRole('combobox', { name: 'GPU' }), { target: { value: 'A100' } })
    leave()

    show(api)
    expect(screen.getByRole('radio', { name: 'Google Colab の GPU' })).toBeChecked()
    expect(screen.getByRole('status', { name: 'GPU の値' })).toHaveTextContent('A100')
    expect(await screen.findByRole('checkbox')).not.toBeChecked()

    // 学習を始めた後に開くと, 既定の場所に戻る
    fireEvent.click(screen.getByRole('button', { name: '始めた' }))
    cleanup()
    show(api)
    expect(screen.getByRole('radio', { name: 'この PC' })).toBeChecked()
  })

  it('送れないときは理由を出して始めず、直した後に再確認できる', async () => {
    let large = true
    show({
      getColab: async () => STATUS,
      planColab: async () => {
        if (large) throw new Error('送るファイルが大きすぎます (9.0 GB)。')
        return PLAN
      },
    })
    chooseColab()
    expect(await screen.findByText(/送るファイルが大きすぎます/)).toBeInTheDocument()
    expect(reason()).toMatch(/^このままでは始められません。/)

    large = false
    fireEvent.click(screen.getByRole('button', { name: '再確認' }))
    expect(await screen.findByRole('checkbox')).not.toBeChecked()
    expect(screen.queryByText(/送るファイルが大きすぎます/)).not.toBeInTheDocument()
  })

  it('学習のスクリプトが無ければ、確認の途中のままにせずに理由を出す', async () => {
    const planColab = vi.fn(async () => PLAN)
    show({ getColab: async () => STATUS, planColab }, false, '')
    chooseColab()
    await screen.findByText('80.00 コンピューティング ユニット')
    expect(reason()).toBe('学習のスクリプトが見つからないので、始められません。')
    expect(screen.queryByText(/送るファイルを確認しています/)).not.toBeInTheDocument()
    expect(planColab).not.toHaveBeenCalled()
  })

  it('ログインしていなければ、Google のページとコードの欄を順に出す', async () => {
    let loggedIn = false
    const finishColabLogin = vi.fn(async () => {
      loggedIn = true
    })
    show({
      getColab: async () => ({ ...STATUS, logged_in: loggedIn }),
      planColab: async () => PLAN,
      startColabLogin: async () => ({ url: 'https://accounts.google.com/o/oauth2/auth?x=1' }),
      finishColabLogin,
    })
    chooseColab()
    fireEvent.click(await screen.findByRole('button', { name: 'Google アカウントでログイン' }))
    expect(reason()).toMatch(/ログインすると押せます。$/)
    const link = await screen.findByRole('link', { name: /Google のページを開く/ })
    expect(link).toHaveAttribute('href', 'https://accounts.google.com/o/oauth2/auth?x=1')
    expect(link).toHaveAttribute('target', '_blank')

    const finish = screen.getByRole('button', { name: 'このコードでログイン' })
    expect(finish).toBeDisabled()
    fireEvent.change(screen.getByRole('textbox'), { target: { value: '4/abc' } })
    fireEvent.click(finish)
    expect(await screen.findByText('80.00 コンピューティング ユニット')).toBeInTheDocument()
    expect(finishColabLogin).toHaveBeenCalledWith('4/abc', expect.anything())
    // 押したボタンごと欄が消えるので, 続きの欄に移る
    await waitFor(() => expect(screen.getByRole('combobox', { name: 'GPU' })).toHaveFocus())
  })

  it('ログインできなければ、理由を出して初めからやり直せる', async () => {
    show({
      getColab: async () => ({ ...STATUS, logged_in: false }),
      startColabLogin: async () => ({ url: 'https://accounts.google.com/o/oauth2/auth?x=1' }),
      finishColabLogin: async () => {
        throw new Error('ログインできませんでした。')
      },
    })
    chooseColab()
    fireEvent.click(await screen.findByRole('button', { name: 'Google アカウントでログイン' }))
    fireEvent.change(await screen.findByRole('textbox'), { target: { value: 'bad' } })
    fireEvent.click(screen.getByRole('button', { name: 'このコードでログイン' }))
    expect(await screen.findByText('ログインできませんでした。')).toBeInTheDocument()
    const again = screen.getByRole('button', { name: 'Google アカウントでログイン' })
    expect(again).toBeEnabled()
    expect(again).toHaveFocus()

    // 押し直したら, 前に失敗した理由は消す
    fireEvent.click(again)
    expect(await screen.findByRole('textbox')).toHaveValue('')
    expect(screen.queryByText('ログインできませんでした。')).not.toBeInTheDocument()
  })

  it('ログインの途中で場所を選び直しても、開いたページのコードを使える', async () => {
    show({
      getColab: async () => ({ ...STATUS, logged_in: false }),
      startColabLogin: async () => ({ url: 'https://accounts.google.com/o/oauth2/auth?x=1' }),
    })
    chooseColab()
    fireEvent.click(await screen.findByRole('button', { name: 'Google アカウントでログイン' }))
    fireEvent.change(await screen.findByRole('textbox'), { target: { value: '4/abc' } })
    fireEvent.click(screen.getByRole('radio', { name: 'この PC' }))
    chooseColab()
    expect(screen.getByRole('textbox')).toHaveValue('4/abc')
  })

  it('つながらないときは、ログインを求めずに理由と再確認のボタンを出す', async () => {
    const getColab = vi
      .fn()
      .mockResolvedValueOnce({ ...STATUS, logged_in: null, error: 'Colab の応答がありません。' })
      .mockResolvedValue(STATUS)
    show({ getColab, planColab: async () => PLAN })
    chooseColab()
    expect(await screen.findByText(/Colab の応答がありません。/)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /ログイン/ })).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: '再確認' }))
    await waitFor(() =>
      expect(screen.getByText('80.00 コンピューティング ユニット')).toBeInTheDocument(),
    )
  })
})
