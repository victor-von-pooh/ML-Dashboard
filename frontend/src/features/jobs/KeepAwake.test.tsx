import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { ApiContext, type Api } from '../../api/client'
import { KeepAwakeNote, SleepNotice } from './KeepAwake'

/** `/api/info` の keep_awake を替えて起動の画面の文を描く */
function showNotice(keepAwake: boolean) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  const api = { info: async () => ({ home: '/home/u', keep_awake: keepAwake }) }
  return render(
    <QueryClientProvider client={client}>
      <ApiContext.Provider value={api as unknown as Api}>
        <SleepNotice />
      </ApiContext.Provider>
    </QueryClientProvider>,
  )
}

describe('SleepNotice', () => {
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
  it('止めている間は、スリープしないことと蓋を伝える', () => {
    render(<KeepAwakeNote state="on" />)
    expect(screen.getByText(/学習が終わるまで、この PC はスリープしません。/)).toBeInTheDocument()
  })

  it('止められなかったときは、OS の設定ですることを伝える', () => {
    render(<KeepAwakeNote state="off" />)
    expect(screen.getByText(/この PC のスリープを止められませんでした。/)).toBeInTheDocument()
  })

  it('仕組みの無い PC では、そのことを伝える', () => {
    render(<KeepAwakeNote state="unsupported" />)
    expect(
      screen.getByText(/この PC では、学習の間にスリープを止められません。/),
    ).toBeInTheDocument()
  })

  it('記録の無いジョブには何も出さない', () => {
    const { container } = render(<KeepAwakeNote state={null} />)
    expect(container).toBeEmptyDOMElement()
  })
})
