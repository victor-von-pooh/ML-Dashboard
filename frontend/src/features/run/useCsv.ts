import { useQueries, useQuery } from '@tanstack/react-query'

import type { Sample } from '../../api/client'
import { fetchApi } from '../../components/common-utils'
import { parseCsv, type CsvTable } from '../../lib/csv'

/** 全ての行を読む CSV の大きさの上限. 超えるファイルは, 始めのこの大きさだけを読む */
const MAX_CSV_BYTES = 2 * 1024 * 1024

/** 大きい CSV の始めの方だけを読み, 残りは受け取らずに止めて, 表にする */
async function headTable(body: ReadableStream<Uint8Array>, total: number): Promise<CsvTable> {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let text = ''
  let size = 0
  while (size < MAX_CSV_BYTES) {
    const { done, value } = await reader.read()
    if (done) return parseCsv(text + decoder.decode())
    size += value.byteLength
    // 途中で切れた日本語の文字は, 次の分と合わせて読む
    text += decoder.decode(value, { stream: true })
  }
  await reader.cancel()
  return parseCsv(text, size / total)
}

/** 実験のファイルを文字で読み, CSV の表にする */
async function fetchCsv(url: string, sample: Sample): Promise<CsvTable> {
  const response = await fetchApi(url)
  if (!response.ok) throw new Error(`読めませんでした (${response.status})`)
  if (isLargeCsv(sample) && response.body) return headTable(response.body, sample.size)
  return parseCsv(await response.text())
}

/** 始めの方だけを読む大きさの CSV か */
export function isLargeCsv(sample: Sample): boolean {
  return sample.size > MAX_CSV_BYTES
}

const csvQuery = (url: string, sample: Sample) => ({
  queryKey: ['sample-csv', url, sample.size, sample.created_at],
  queryFn: () => fetchCsv(url, sample),
  staleTime: Infinity,
})

/** 見本の CSV を読む (上限を超えるファイルは, 始めの方だけ) */
export function useCsv(url: string, sample: Sample) {
  return useQuery(csvQuery(url, sample))
}

/** 複数の見本の CSV をまとめて読む (全ての行を比べるので, 上限を超えるファイルは読まない) */
export function useCsvs(items: { url: string; sample: Sample }[]) {
  return useQueries({
    queries: items.map(({ url, sample }) => ({
      ...csvQuery(url, sample),
      enabled: !isLargeCsv(sample),
    })),
  })
}
