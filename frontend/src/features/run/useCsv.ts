import { useQueries, useQuery } from '@tanstack/react-query'

import type { Sample } from '../../api/client'
import { fetchApi } from '../../components/common-utils'
import { parseCsv, type CsvTable } from '../../lib/csv'

/** 表にして見る CSV の大きさの上限 */
const MAX_CSV_BYTES = 2 * 1024 * 1024

/** 実験のファイルを文字で読み, CSV の表にする */
async function fetchCsv(url: string): Promise<CsvTable> {
  const response = await fetchApi(url)
  if (!response.ok) throw new Error(`読めませんでした (${response.status})`)
  return parseCsv(await response.text())
}

/** 表にしない大きさの CSV か */
export function isLargeCsv(sample: Sample): boolean {
  return sample.size > MAX_CSV_BYTES
}

const csvQuery = (url: string, sample: Sample) => ({
  queryKey: ['sample-csv', url, sample.size, sample.created_at],
  queryFn: () => fetchCsv(url),
  enabled: !isLargeCsv(sample),
  staleTime: Infinity,
})

/** 見本の CSV を読む (上限を超えるファイルは読まない) */
export function useCsv(url: string, sample: Sample) {
  return { large: isLargeCsv(sample), table: useQuery(csvQuery(url, sample)) }
}

/** 複数の見本の CSV をまとめて読む */
export function useCsvs(items: { url: string; sample: Sample }[]) {
  return useQueries({ queries: items.map(({ url, sample }) => csvQuery(url, sample)) })
}
