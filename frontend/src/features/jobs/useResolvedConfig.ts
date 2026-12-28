import { useQuery } from '@tanstack/react-query'

import { useApi, type JobPlace } from '../../api/client'
import { useDebounced } from '../../lib/useDebounced'

/**
 * 実験用の学習の設定の中身を default と合わせた, 学習に使う設定を読む. 書き換えている間は,
 * 手を止めるまで前の結果を返す
 */
export function useResolvedConfig(
  projectId: string,
  script: string,
  text: string,
  place: JobPlace,
  defaultConfig?: string,
) {
  const api = useApi()
  const debounced = useDebounced(text, 400)
  return useQuery({
    queryKey: [
      ...['projects', projectId, 'resolve', script, debounced],
      ...(place === 'local' ? [] : [place]),
      ...(defaultConfig === undefined ? [] : [defaultConfig]),
    ],
    queryFn: () => api.validateConfig(projectId, debounced, script, defaultConfig, place),
    placeholderData: (previous) => previous,
  })
}
