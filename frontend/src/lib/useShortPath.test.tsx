import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { renderHook, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { expect, it, vi } from 'vitest'

import { ApiContext, api as defaultApi } from '../api/client'
import type { AppInfo as Info } from '../api/client'
import { useShortPath } from './useShortPath'

/** /api/info の応答を差し替えた API の下で描く */
function wrapperWith(info: () => Promise<Info>) {
  const api = { ...defaultApi, info }
  return function Wrapper({ children }: { children: ReactNode }) {
    return (
      <QueryClientProvider
        client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}
      >
        <ApiContext.Provider value={api}>{children}</ApiContext.Provider>
      </QueryClientProvider>
    )
  }
}

it('ホームを受け取るまでは全体のパスのまま, 受け取ったらその下を ~ にする', async () => {
  const wrapper = wrapperWith(() => Promise.resolve({ home: '/home/runner' } as Info))
  const { result } = renderHook(() => useShortPath(), { wrapper })
  expect(result.current('/home/runner/x')).toBe('/home/runner/x')
  await waitFor(() => expect(result.current('/home/runner/x')).toBe('~/x'))
  expect(result.current('/home/datasets/x')).toBe('/home/datasets/x')
})

it('ホームを受け取れなければ全体のパスのまま', async () => {
  const info = vi.fn(() => Promise.reject(new Error('失敗')))
  const { result } = renderHook(() => useShortPath(), { wrapper: wrapperWith(info) })
  await waitFor(() => expect(info).toHaveBeenCalled())
  expect(result.current('/Users/alice/x')).toBe('/Users/alice/x')
})
