import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { CandidatePicker } from './CandidatePicker'

function renderPicker(chosen: string[], currentSpec?: string) {
  vi.stubGlobal(
    'fetch',
    vi.fn(async () =>
      Response.json({
        default_spec: 'models/model.yaml',
        specs: [{ name: 'model', path: 'models/model.yaml', size: 10, reason: null }],
      }),
    ),
  )
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <CandidatePicker
          projectId="p1"
          script="train.py"
          defaultConfig="configs/default.yaml"
          currentSpec={currentSpec}
          chosen={chosen}
          onChange={() => {}}
        />
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('CandidatePicker', () => {
  it('0 個のときは, 選ばなければ今の config の定義で 1 つ学習すると出す', async () => {
    renderPicker([], 'models/model.yaml')
    expect(
      await screen.findByText('選ばなければ今の config の models/model.yaml で 1 つ学習します'),
    ).toBeInTheDocument()
    expect(screen.queryByText(/選んだ候補: 0 個/)).not.toBeInTheDocument()
  })

  it('config に model.spec が無いときは default の定義と言う', async () => {
    renderPicker([])
    expect(
      await screen.findByText('選ばなければ default の models/model.yaml で 1 つ学習します'),
    ).toBeInTheDocument()
  })

  it('選んだときは個数を出す', async () => {
    renderPicker(['models/model.yaml'])
    expect(await screen.findByText('選んだ候補: 1 個')).toBeInTheDocument()
  })
})
