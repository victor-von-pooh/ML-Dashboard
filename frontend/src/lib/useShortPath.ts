import { useQuery } from '@tanstack/react-query'
import { useCallback } from 'react'

import { useApi } from '../api/client'
import { shortPath, shortPathsIn } from './format'

/** `/api/info` のホーム (他の画面と同じ問い合わせなので 1 回だけ読む. 受け取るまでは無し) */
function useHome(): string | undefined {
  const api = useApi()
  const info = useQuery({ queryKey: ['info'], queryFn: api.info, staleTime: Infinity })
  return info.data?.home
}

/**
 * 場所をホームの下を ~ にした短い形にする関数を返す
 *
 * 受け取るまでと受け取れないときは全体のパスのまま返す
 */
export function useShortPath(): (path: string) => string {
  const home = useHome()
  return useCallback((path: string) => shortPath(path, home), [home])
}

/** 文の中のホームの下のパスを短くする関数を返す (理由の文など) */
export function useShortPathsIn(): (text: string | null | undefined) => string {
  const home = useHome()
  return useCallback((text: string | null | undefined) => shortPathsIn(text, home), [home])
}
