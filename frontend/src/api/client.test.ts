import { afterEach, describe, expect, it, vi } from 'vitest'

import { ApiError, COPY_REFUSED_CODE, createApi, isCopyRefused, request } from './client'

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('request のエラー', () => {
  it('応答の detail を文に, code をエラーの種類にする', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        Response.json({ detail: '起動しません', code: 'model_spec_copy_refused' }, { status: 400 }),
      ),
    )
    const error: unknown = await request('/api/x').catch((caught: unknown) => caught)
    expect(error).toBeInstanceOf(ApiError)
    expect((error as ApiError).message).toBe('起動しません')
    // バックエンドの COPY_REFUSED_CODE と同じ値
    expect(COPY_REFUSED_CODE).toBe('model_spec_copy_refused')
    expect(isCopyRefused(error)).toBe(true)
  })

  it('code の無い応答と JSON でない応答は code が null', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => Response.json({ detail: 'エラー' }, { status: 400 })),
    )
    const plain: unknown = await request('/api/x').catch((caught: unknown) => caught)
    expect((plain as ApiError).code).toBeNull()
    expect(isCopyRefused(plain)).toBe(false)
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('oops', { status: 500, statusText: 'Server Error' })),
    )
    const text: unknown = await request('/api/x').catch((caught: unknown) => caught)
    expect((text as ApiError).message).toBe('500 Server Error')
    expect((text as ApiError).code).toBeNull()
  })

  it('入力の検証のエラー (422) は欄ごとに 1 行, 既定の 404 はエンドポイントのエラーの文にする', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        Response.json(
          {
            detail: [
              { loc: ['body', 'path'], msg: '空です' },
              { loc: ['query', 'limit'], msg: '数ではありません' },
            ],
          },
          { status: 422, statusText: 'Unprocessable Entity' },
        ),
      ),
    )
    const invalid: unknown = await request('/api/x').catch((caught: unknown) => caught)
    expect((invalid as ApiError).message).toBe('path: 空です\nlimit: 数ではありません')
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => Response.json({ detail: 'Not Found' }, { status: 404 })),
    )
    const route: unknown = await request('/api/x').catch((caught: unknown) => caught)
    expect((route as ApiError).message).toBe('API のエンドポイントが見つかりません (404)')
    expect((route as ApiError).status).toBe(404)
  })
})

it('段を選んでいれば, 全ての呼び出しに段の名前をヘッダーで送る', async () => {
  const fetchMock = vi.fn(async () => Response.json([]))
  vi.stubGlobal('fetch', fetchMock)
  await createApi('/api/train', '天気').listProjects()
  await createApi('/api/train').listProjects()
  const headers = (call: unknown[]) => (call[1] as RequestInit).headers as Record<string, string>
  expect(headers(fetchMock.mock.calls[0] as unknown[])['x-ml-part']).toBe(
    encodeURIComponent('天気'),
  )
  expect(headers(fetchMock.mock.calls[1] as unknown[])['x-ml-part']).toBeUndefined()
  vi.unstubAllGlobals()
})
