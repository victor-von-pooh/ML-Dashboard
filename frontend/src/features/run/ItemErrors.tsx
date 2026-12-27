import { useQuery } from '@tanstack/react-query'
import clsx from 'clsx'
import { ArrowDown, ArrowUp } from 'lucide-react'
import { useMemo, useState } from 'react'

import type { RunFile } from '../../api/client'
import { fetchApi } from '../../components/common-utils'
import { Card, ErrorBox, Spinner } from '../../components/ui'
import { parseCsv, type CsvTable } from '../../lib/csv'
import { useCountUnit } from '../../lib/countUnit'
import { formatMetric } from '../../lib/format'
import { useMetricNotes } from '../../lib/metricNotesContext'
import { evaluationTitle, metricLabel } from '../../lib/metrics'
import { DownloadLink } from './CsvSample'

// 表にして見る CSV の大きさの上限と, 出す件の数 (見本の CSV と同じ)
const MAX_ITEMS_BYTES = 2 * 1024 * 1024
const MAX_ITEMS_ROWS = 200

// 並べ替えの既定の列. 左から順に, 表にある最初の列で大きい順に並べる. scaled_rmse はチャンネルの
// 標準偏差で割った RMSE で, 単位の違うチャンネルがあっても 1 つの順にできる
const DEFAULT_ORDER = ['scaled_rmse', 'rmse']

/** 実験のファイルを文字で読み, CSV の表にする */
async function fetchTable(url: string): Promise<CsvTable> {
  const response = await fetchApi(url)
  if (!response.ok) throw new Error(`読めませんでした (${response.status})`)
  return parseCsv(await response.text())
}

/** 並べ替えの列と向き */
type Order = { column: string; descending: boolean }

/** 数の値を比べる (空の値は向きによらず最後) */
function compareCells(left: string, right: string, descending: boolean): number {
  const a = left.trim() === '' ? NaN : Number(left)
  const b = right.trim() === '' ? NaN : Number(right)
  if (Number.isNaN(a) || Number.isNaN(b)) return Number.isNaN(a) ? (Number.isNaN(b) ? 0 : 1) : -1
  return descending ? b - a : a - b
}

/** 1 件ごとの誤差の表 (CSV を読んだ後. 列の名前は ML-Quest の表から引く) */
function ItemErrorsTable({ table, name }: { table: CsvTable; name: string }) {
  const notes = useMetricNotes()
  const unit = useCountUnit()
  const first = DEFAULT_ORDER.find((column) => table.columns.includes(column))
  const [order, setOrder] = useState<Order | null>(
    first === undefined ? null : { column: first, descending: true },
  )
  const rows = useMemo(() => {
    if (order === null) return table.rows
    const at = table.columns.indexOf(order.column)
    return [...table.rows].sort((a, b) => compareCells(a[at]!, b[at]!, order.descending))
  }, [table, order])
  const shown = rows.slice(0, MAX_ITEMS_ROWS)
  const label = (column: string) => metricLabel(column, name, notes, unit)
  const lead = first === undefined ? null : label(first)
  return (
    <div className="space-y-1">
      {lead && order !== null && order.column === first && order.descending && (
        <p className="text-xs text-ink-3">{lead.label} の大きい件から並べています。</p>
      )}
      <div className="relative max-h-[420px] overflow-auto rounded-lg border border-line">
        <table aria-label={evaluationTitle(name) ?? name} className="w-full text-sm">
          <thead className="sticky top-0 bg-surface-2 text-left text-xs text-ink-2">
            <tr>
              {table.columns.map((column) => {
                const named = label(column)
                const numeric = table.numeric.has(column)
                const sorted = order?.column === column
                return (
                  <th
                    key={column}
                    scope="col"
                    aria-sort={sorted ? (order.descending ? 'descending' : 'ascending') : undefined}
                    className={clsx(
                      'px-3 py-1.5 align-bottom font-medium whitespace-nowrap',
                      numeric && 'text-right',
                    )}
                    title={named?.note ?? undefined}
                  >
                    {/* 数の列は押して並べ替える (同じ列をもう一度押すと向きが変わる) */}
                    {numeric ? (
                      <button
                        type="button"
                        className="inline-flex items-end gap-1 text-right font-medium hover:text-ink"
                        onClick={() =>
                          setOrder({
                            column,
                            descending: sorted ? !order.descending : true,
                          })
                        }
                      >
                        <span>
                          <span className="block">{named?.label ?? column}</span>
                          {named && (
                            <span className="block font-mono text-[10px] font-normal text-ink-3">
                              {column}
                            </span>
                          )}
                        </span>
                        {sorted &&
                          (order.descending ? (
                            <ArrowDown className="size-3.5" aria-hidden />
                          ) : (
                            <ArrowUp className="size-3.5" aria-hidden />
                          ))}
                      </button>
                    ) : (
                      <>
                        <span className="block">{named?.label ?? column}</span>
                        {named && (
                          <span className="block font-mono text-[10px] font-normal text-ink-3">
                            {column}
                          </span>
                        )}
                      </>
                    )}
                  </th>
                )
              })}
            </tr>
          </thead>
          <tbody>
            {shown.map((row, index) => (
              <tr key={index} className="border-t border-line">
                {table.columns.map((column, place) => {
                  const value = row[place]!
                  const empty = value.trim() === ''
                  const numeric = table.numeric.has(column)
                  return (
                    <td
                      key={column}
                      className={clsx(
                        'px-3 py-1 whitespace-nowrap',
                        numeric ? 'tabular-nums text-right' : 'text-ink',
                        empty && 'text-ink-3',
                      )}
                    >
                      {empty ? '-' : numeric ? formatMetric(Number(value)) : value}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="text-xs text-ink-3">
        {rows.length > MAX_ITEMS_ROWS
          ? `${rows.length.toLocaleString()} 件のうち、先頭の ${MAX_ITEMS_ROWS.toLocaleString()} 件を出しています`
          : `${rows.length.toLocaleString()} 件`}
      </p>
    </div>
  )
}

/**
 * 数値の配列の 1 件ごとの誤差の表 (実験の evaluations/items_<分割>.csv). 1 件が 1 行で, 既定では
 * チャンネルの標準偏差で割った RMSE (無ければ RMSE) の大きい件から並べる. 列の名前は ML-Quest の
 * 評価の列の名前 (rmse:<チャンネル> など名前がデータで決まる列も) で出す
 */
export function ItemErrors({ url, file }: { url: string; file: RunFile }) {
  const name = file.path.slice('evaluations/'.length, -'.csv'.length)
  const large = file.size > MAX_ITEMS_BYTES
  const table = useQuery({
    queryKey: ['item-errors', url, file.size],
    queryFn: () => fetchTable(url),
    enabled: !large,
    staleTime: Infinity,
  })
  const title = evaluationTitle(name)
  return (
    <Card
      landmark={false}
      title={
        <span className="flex items-center gap-2">
          <span className="font-mono">{name}</span>
          {title && <span className="text-sm font-normal text-ink-2">{title}</span>}
          <span className="text-xs font-normal text-ink-3">表</span>
        </span>
      }
    >
      <div className="space-y-2">
        {table.error && <ErrorBox error={table.error} live={false} />}
        {!large && table.isPending && <Spinner />}
        {table.data && <ItemErrorsTable table={table.data} name={name} />}
        {/* 表に出すのは先頭の件だけなので, 残りを見られるようにいつも出す */}
        <DownloadLink
          url={url}
          sample={{
            name,
            kind: 'file',
            path: file.path,
            size: file.size,
            newer_version: false,
          }}
        />
        {large && <p className="text-xs text-ink-3">大きいので表にしていません (2 MiB まで)</p>}
      </div>
    </Card>
  )
}
