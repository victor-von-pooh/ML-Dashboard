import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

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
const PLAN: ColabPlan = { files: 14, size: 104_092, seconds: 0.03, outside: [] }

/** 起動の画面と同じつなぎ方で, 場所の選択と「学習を開始」を押せない理由を描く */
function Harness({ text }: { text: string }) {
  const state = useColabPlace({
    projectId: 'demo',
    text,
    script: 'train.py',
    defaultConfig: undefined,
    loading: false,
  })
  return (
    <>
      <PlaceCard state={state} />
      <output aria-label="理由">{state.waitReason ?? '押せる'}</output>
      <output aria-label="GPU の値">{state.gpu}</output>
    </>
  )
}

function show(api: Partial<Record<keyof Api, unknown>>) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const wrap = (text: string) => (
    <QueryClientProvider client={client}>
      <ApiContext.Provider value={api as unknown as Api}>
        <Harness text={text} />
      </ApiContext.Provider>
    </QueryClientProvider>
  )
  const view = render(wrap(''))
  return { edit: (text: string) => view.rerender(wrap(text)) }
}

const reason = () => screen.getByRole('status', { name: '理由' }).textContent
const chooseColab = () =>
  fireEvent.click(screen.getByRole('radio', { name: 'Google Colab の GPU' }))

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
    expect(await screen.findByText('80.00 ユニット')).toBeInTheDocument()
    expect(await screen.findByText(/14 ファイル、102 KB/)).toBeInTheDocument()
    expect(reason()).toMatch(/チェックを入れると押せます。$/)

    fireEvent.click(screen.getByRole('checkbox'))
    expect(reason()).toBe('押せる')
    fireEvent.change(screen.getByRole('combobox', { name: 'GPU' }), { target: { value: 'A100' } })
    expect(screen.getByRole('status', { name: 'GPU の値' })).toHaveTextContent('A100')

    // この PC に戻せば, 確認は要らない
    fireEvent.click(screen.getByRole('radio', { name: 'この PC' }))
    expect(reason()).toBe('押せる')
    expect(screen.queryByRole('checkbox')).not.toBeInTheDocument()
  })

  it('設定が指す外の場所が増えたら見せて、確認し直してもらう', async () => {
    const planColab = vi.fn(async (_id: string, text: string) =>
      text === '' ? PLAN : { ...PLAN, outside: ['/data/private'] },
    )
    const { edit } = show({ getColab: async () => STATUS, planColab })
    chooseColab()
    fireEvent.click(await screen.findByRole('checkbox'))
    expect(reason()).toBe('押せる')

    edit('data:\n  dir: /data/private\n')
    expect(reason()).toMatch(/^送るファイルを確認しています。/)
    expect(await screen.findByText('/data/private')).toBeInTheDocument()
    expect(screen.getByRole('checkbox')).not.toBeChecked()
    expect(reason()).toMatch(/チェックを入れると押せます。$/)
  })

  it('送れない設定では、理由を出して始めない', async () => {
    show({
      getColab: async () => STATUS,
      planColab: async () => {
        throw new Error('送るファイルが大きすぎます (9.0 GB)。')
      },
    })
    chooseColab()
    expect(await screen.findByText(/送るファイルが大きすぎます/)).toBeInTheDocument()
    expect(reason()).toMatch(/^送るファイルを決められませんでした。/)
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

    const finish = screen.getByRole('button', { name: 'ログインを終える' })
    expect(finish).toBeDisabled()
    fireEvent.change(screen.getByRole('textbox'), { target: { value: '4/abc' } })
    fireEvent.click(finish)
    expect(await screen.findByText('80.00 ユニット')).toBeInTheDocument()
    expect(finishColabLogin).toHaveBeenCalledWith('4/abc', expect.anything())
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
    fireEvent.click(screen.getByRole('button', { name: 'ログインを終える' }))
    expect(await screen.findByText('ログインできませんでした。')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Google アカウントでログイン' })).toBeEnabled()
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
    await waitFor(() => expect(screen.getByText('80.00 ユニット')).toBeInTheDocument())
  })
})
