import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { ApiContext, type Api, type JobPlace } from '../../api/client'
import { KeepAwakeNote, SleepNotice } from './KeepAwake'

/** `/api/info` の keep_awake を替えて起動の画面の文を描く */
function showNotice(keepAwake: boolean, place: JobPlace = 'local') {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const api = { info: async () => ({ home: '/home/u', keep_awake: keepAwake }) }
  return render(
    <QueryClientProvider client={client}>
      <ApiContext.Provider value={api as unknown as Api}>
        <SleepNotice place={place} />
      </ApiContext.Provider>
    </QueryClientProvider>,
  )
}

describe('SleepNotice', () => {
  it('Colab を選んだら、スリープを止めることと、接続が長く切れると止まることを伝える', async () => {
    showNotice(true, 'colab')
    const text = await screen.findByText(/学習の間は、このアプリが PC のスリープを止めます。/)
    expect(text).toHaveTextContent(/20 分ほど接続できないと、Colab が計算機を終了し/)
    expect(text).not.toHaveTextContent(/開けたままに/)
  })

  it('止められる PC では、スリープを止めることと蓋と通知の遅れを伝える', async () => {
    showNotice(true)
    expect(
      await screen.findByText(/学習の間は、このアプリが PC のスリープを止めます。/),
    ).toBeInTheDocument()
    expect(
      screen.getByText(/ノート PC の蓋を閉じると学習が止まるので、開けたままにしてください。/),
    ).toBeInTheDocument()
    expect(screen.getByText(/数分から十数分遅れることがあります。/)).toBeInTheDocument()
  })

  it('止められない PC では、OS の設定ですることを伝える', async () => {
    showNotice(false)
    expect(
      await screen.findByText(/この PC では、学習の間にスリープを止められません。/),
    ).toBeInTheDocument()
    expect(screen.getByText(/OS の設定でスリープしないようにしてください。/)).toBeInTheDocument()
    expect(screen.queryByText(/このアプリが PC のスリープを止めます/)).not.toBeInTheDocument()
  })
})

describe('KeepAwakeNote', () => {
  it.each([
    { state: 'on', awake: /学習が終わるまで、この PC はスリープしません。/ },
    { state: 'off', awake: /OS の設定でスリープしないようにしてください。/ },
  ] as const)(
    'Colab の学習では、接続が長く切れると止まることも伝える ($state)',
    ({ state, awake }) => {
      render(<KeepAwakeNote state={state} place="colab" />)
      const text = screen.getByText(awake)
      expect(text).toHaveTextContent(/20 分ほど接続できないと、Colab が計算機を終了し/)
      expect(text).not.toHaveTextContent(/蓋を閉じると学習が止まります/)
    },
  )

  it('止めている間は、スリープしないことと蓋を伝える', () => {
    render(<KeepAwakeNote state="on" place="local" />)
    expect(screen.getByText(/学習が終わるまで、この PC はスリープしません。/)).toBeInTheDocument()
  })

  it('止められなかったときは、OS の設定ですることを伝える', () => {
    render(<KeepAwakeNote state="off" place="local" />)
    expect(screen.getByText(/この PC のスリープを止められませんでした。/)).toBeInTheDocument()
  })

  it('仕組みの無い PC では、そのことを伝える', () => {
    render(<KeepAwakeNote state="unsupported" place="local" />)
    expect(
      screen.getByText(/この PC では、学習の間にスリープを止められません。/),
    ).toBeInTheDocument()
  })

  it('記録の無いジョブには何も出さない', () => {
    const { container } = render(<KeepAwakeNote state={null} place="local" />)
    expect(container).toBeEmptyDOMElement()
  })
})
