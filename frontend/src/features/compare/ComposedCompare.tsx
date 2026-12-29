import clsx from 'clsx'
import { Fragment } from 'react'

import { useApi, type RunDetail } from '../../api/client'
import { useResultsList } from '../../api/hooks'
import { Card, ErrorBox, Spinner } from '../../components/ui'
import {
  alignTables,
  changedNumbers,
  csvCells,
  differenceText,
  evaluationCells,
  formulaShape,
  numberingIn,
  resultRows,
  writtenDifference,
  type AlignedColumn,
  type CompareRow,
  type PlainTable,
} from '../../lib/composedCompare'
import { composedOutputs, type ComposedGroup, type ComposedOutput } from '../../lib/composedOutputs'
import { isCsvSample } from '../../lib/csv'
import { formatMetric } from '../../lib/format'
import { Output } from '../run/ComposedOutputs'
import { isLargeCsv, useCsvs } from '../run/useCsv'

/** 比べる実験 1 つ分 */
export interface ComposedRun {
  id: string
  /** 表の見出しに出す短い名前 (付けた名前か, 始めた時刻). 変えた数は表の中にあるので添えない */
  name: string
  /** ほかの表に出している名前 */
  label: string
  color: string
  run: RunDetail
}

/** 画面に出す行の数の上限 (実験の画面の表と同じ) */
const MAX_ROWS = 200
/** 差の列も出す, 値の違う列の数の上限 (多いと表が横に長くなり, 値を見比べにくい) */
const MAX_DIFFERENCE_COLUMNS = 2

const cellText = (value: number | string | null) =>
  typeof value === 'number' ? formatMetric(value) : (value ?? '-')

/** 1 つ目の実験からの差の字. 差を言えなければ null */
function rowDifference({ values, written, relative }: CompareRow): string | null {
  const [before, after] = values
  if (written === 'text' || before == null || after == null) return null
  return written === 'number'
    ? writtenDifference(String(before), String(after))
    : differenceText(before, after, relative)
}

/** 実験の色の印と名前 */
function RunName({ run, className }: { run: ComposedRun; className?: string }) {
  return (
    <span className={clsx('inline-flex max-w-full items-center gap-1.5', className)}>
      <span
        className="h-1 w-3 shrink-0 rounded-full"
        style={{ background: `var(${run.color})` }}
        aria-hidden
      />
      <span className="min-w-0 truncate" title={run.label}>
        {run.name}
      </span>
    </span>
  )
}

/** 変えた数と結果の値の表. 実験を列に並べ, 2 つなら差も出す */
function ValueTable({
  groups,
  runs,
}: {
  groups: { title: string; rows: CompareRow[]; empty?: string }[]
  runs: ComposedRun[]
}) {
  const pair = runs.length === 2
  return (
    <div className="relative overflow-x-auto rounded-lg border border-line">
      <table aria-label="変えた数と結果の値" className="w-full text-sm">
        <thead className="bg-surface-2 text-left text-xs text-ink-2">
          <tr>
            <th scope="col" className="min-w-40 px-3 py-1.5 font-medium">
              項目
            </th>
            {runs.map((run) => (
              <th key={run.id} scope="col" className="max-w-56 px-3 py-1.5 text-right font-medium">
                <RunName run={run} />
              </th>
            ))}
            {pair && (
              <th scope="col" className="px-3 py-1.5 text-right font-medium">
                差
              </th>
            )}
          </tr>
        </thead>
        {groups.map((group) => (
          <tbody key={group.title}>
            <tr className="border-t border-line bg-surface-2/50">
              <th
                colSpan={runs.length + (pair ? 2 : 1)}
                scope="rowgroup"
                className="px-3 py-1.5 text-left text-xs font-semibold text-ink-2"
              >
                {group.title}
              </th>
            </tr>
            {group.rows.length === 0 && (
              <tr className="border-t border-line">
                <td colSpan={runs.length + (pair ? 2 : 1)} className="px-3 py-1.5 text-ink-3">
                  {group.empty}
                </td>
              </tr>
            )}
            {group.rows.map((row) => (
              <tr key={`${row.name}/${row.note}`} className="border-t border-line">
                <th scope="row" className="px-3 py-1.5 text-left font-normal text-ink">
                  {row.name}
                  {row.note && <span className="block text-[11px] text-ink-3">{row.note}</span>}
                </th>
                {row.values.map((value, index) => (
                  <td
                    key={runs[index]!.id}
                    className={clsx(
                      'px-3 py-1.5 text-right',
                      value === null && 'text-ink-3',
                      typeof value === 'string' && row.written !== 'number'
                        ? 'max-w-72 text-xs [overflow-wrap:anywhere]'
                        : 'whitespace-nowrap tabular-nums',
                      row.written === 'text' && 'font-mono',
                    )}
                  >
                    {cellText(value)}
                  </td>
                ))}
                {pair && (
                  <td className="px-3 py-1.5 text-right whitespace-nowrap text-ink-2 tabular-nums">
                    {rowDifference(row)}
                  </td>
                )}
              </tr>
            ))}
          </tbody>
        ))}
      </table>
    </div>
  )
}

/** 行をそろえた表の 1 つの値. 書かせた文のような長い文字は, 表を横に伸ばさずに折り返す */
function AlignedCell({ column, value }: { column: AlignedColumn; value: number | string | null }) {
  if (column.numeric) return cellText(value)
  return <div className="max-w-64 min-w-24 break-words">{cellText(value)}</div>
}

/** 行をそろえた求めた値の表. 値の違う列だけを実験ごとに並べ, 違う値を太字にする */
function AlignedTable({
  columns,
  runs,
  label,
}: {
  columns: AlignedColumn[]
  runs: ComposedRun[]
  label: string
}) {
  const rows = columns[0]!.cells[0]!.length
  const changed = columns.filter((column) => !column.shared)
  const withDifference = (column: AlignedColumn) =>
    runs.length === 2 &&
    column.numeric &&
    !column.numbering &&
    changed.length <= MAX_DIFFERENCE_COLUMNS
  const head = 'px-3 py-1.5 font-medium whitespace-nowrap'
  return (
    <div className="space-y-1">
      <div className="relative max-h-[480px] overflow-auto rounded-lg border border-line">
        <table aria-label={label} className="w-full text-sm">
          <thead className="sticky top-0 bg-surface-2 text-left text-xs text-ink-2">
            <tr>
              {columns.map((column) =>
                column.shared ? (
                  <th
                    key={column.name}
                    scope="col"
                    rowSpan={changed.length > 0 ? 2 : 1}
                    className={clsx(head, 'align-bottom', column.numeric && 'text-right')}
                  >
                    {column.name}
                  </th>
                ) : (
                  <th
                    key={column.name}
                    scope="colgroup"
                    colSpan={runs.length + (withDifference(column) ? 1 : 0)}
                    className={clsx(head, 'border-l border-line text-center')}
                  >
                    {column.name}
                  </th>
                ),
              )}
            </tr>
            {changed.length > 0 && (
              <tr>
                {changed.map((column) => (
                  <Fragment key={column.name}>
                    {runs.map((run, index) => (
                      <th
                        key={run.id}
                        scope="col"
                        className={clsx(
                          'max-w-52 px-3 pb-1.5 text-right font-normal',
                          index === 0 && 'border-l border-line',
                        )}
                      >
                        <RunName run={run} />
                      </th>
                    ))}
                    {withDifference(column) && (
                      <th scope="col" className="px-3 pb-1.5 text-right font-normal">
                        差
                      </th>
                    )}
                  </Fragment>
                ))}
              </tr>
            )}
          </thead>
          <tbody>
            {Array.from({ length: Math.min(rows, MAX_ROWS) }, (_, row) => (
              <tr key={row} className="border-t border-line">
                {columns.map((column) => {
                  const cell = clsx(
                    'px-3 py-1',
                    column.numeric && 'text-right whitespace-nowrap tabular-nums',
                  )
                  if (column.shared)
                    return (
                      <td key={column.name} className={cell}>
                        <AlignedCell column={column} value={column.cells[0]![row]!} />
                      </td>
                    )
                  return (
                    <Fragment key={column.name}>
                      {runs.map((run, index) => (
                        <td
                          key={run.id}
                          className={clsx(
                            cell,
                            index === 0 && 'border-l border-line',
                            column.differs[index]![row] && 'font-semibold',
                          )}
                        >
                          <AlignedCell column={column} value={column.cells[index]![row]!} />
                        </td>
                      ))}
                      {withDifference(column) && (
                        <td className={clsx(cell, 'text-ink-2')}>
                          {differenceText(column.cells[0]![row]!, column.cells[1]![row]!) ?? '-'}
                        </td>
                      )}
                    </Fragment>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="text-xs text-ink-3">
        {rows > MAX_ROWS &&
          `${rows.toLocaleString()} 行のうち、先頭の ${MAX_ROWS.toLocaleString()} 行を出しています。`}
        {changed.length === 0
          ? '求めた値は、どの実験でも同じです。'
          : '太字は、1 つ目の実験と違う値です。'}
        {columns.some((column) => column.numbering) &&
          '順番や割り当ての値は、0 から数えた番号です。'}
      </p>
    </div>
  )
}

/** そろえて並べられないもの (図, 大きさの違う表, 片方に無いもの) を, 実験ごとに出す */
function SideBySide({
  outputs,
  runs,
  projectId,
}: {
  outputs: (ComposedOutput | undefined)[]
  runs: ComposedRun[]
  projectId: string
}) {
  return (
    <div className="grid grid-cols-1 items-start gap-4 lg:grid-cols-2">
      {runs.map((run, index) => {
        const output = outputs[index]
        return (
          <div key={run.id} className="min-w-0 space-y-2">
            <p className="text-xs text-ink-2">
              <RunName run={run} />
            </p>
            {output ? (
              <Output output={output} projectId={projectId} runId={run.id} />
            ) : (
              <p className="text-sm text-ink-3">この実験にはありません。</p>
            )}
          </div>
        )
      })}
    </div>
  )
}

/** 実験ごとの同じ名前の出力 1 組. 表なら行をそろえて並べる */
function ComparedOutput({
  outputs,
  runs,
  projectId,
  label,
  numbered,
}: {
  outputs: (ComposedOutput | undefined)[]
  runs: ComposedRun[]
  projectId: string
  label: string
  /** 列の値が, 順番か割り当ての番号か */
  numbered: (column: string) => boolean
}) {
  const { runFileUrl } = useApi()
  const samples = outputs.flatMap((output, index) =>
    output?.sample && isCsvSample(output.sample)
      ? [{ url: runFileUrl(projectId, runs[index]!.id, output.sample.path), sample: output.sample }]
      : [],
  )
  const files = useCsvs(samples)
  const separate = <SideBySide outputs={outputs} runs={runs} projectId={projectId} />
  const evaluations = outputs.flatMap((output) =>
    output?.evaluation && output.evaluation.kind !== 'curve' ? [output.evaluation] : [],
  )
  let tables: PlainTable[] = []
  if (evaluations.length === runs.length) tables = evaluations.map(evaluationCells)
  else if (samples.length === runs.length && !samples.some(({ sample }) => isLargeCsv(sample))) {
    if (files.some((file) => file.isPending)) return <Spinner />
    tables = files.flatMap((file) => (file.data ? [csvCells(file.data)] : []))
  }
  if (tables.length < runs.length) return separate
  const columns = alignTables(tables, numbered)
  return columns ? (
    <AlignedTable columns={columns} runs={runs} label={label} />
  ) : (
    <>
      <p className="mb-2 text-xs text-ink-3">
        行の数か列が実験で違うので、行をそろえずに実験ごとに出しています。
      </p>
      {separate}
    </>
  )
}

/** 実験ごとのまとまりを, 同じ使う値 (求めた値) どうしで組にする */
function pairGroups(groups: ComposedGroup[][]) {
  const keys = [...new Set(groups.flatMap((items) => items.map((group) => group.key)))]
  return keys.map((key) => {
    const found = groups.map((items) => items.find((group) => group.key === key))
    const { title, unknown } = found.find((group) => group !== undefined)!
    // 図と同じ値の点ごとの表は, 図だけを並べれば足りる (実験の画面からダウンロードできる)
    const shown = found.map(
      (group) => group?.outputs.filter((output) => !output.downloadOnly) ?? [],
    )
    const names = [...new Set(shown.flatMap((outputs) => outputs.map((output) => output.name)))]
    return {
      key,
      title,
      unknown,
      outputs: names.map((name) => ({
        name,
        items: shown.map((outputs) => outputs.find((output) => output.name === name)),
      })),
    }
  })
}

/**
 * 式を組み立てて学習した実験どうしの, 変えた数と答えの比べ.
 * 数を変えて解き直した後に知りたいのは答えがどう変わったかなので, 学習曲線より先に出す
 */
export function ComposedCompare({ runs, projectId }: { runs: ComposedRun[]; projectId: string }) {
  const results = useResultsList(
    projectId,
    runs.map((run) => run.id),
  )
  const failed = results.find((result) => result.error)
  if (failed) return <ErrorBox error={failed.error} />
  const loaded = results.map((result) => result.data)
  const configs = runs.map((run) => run.run.config)
  const sameFormula = new Set(configs.map(formulaShape)).size === 1
  const groups = pairGroups(
    loaded.map((result) => (result ? composedOutputs(result.samples, result.evaluations) : [])),
  )
  const verdicts: CompareRow = {
    name: '学習の評価',
    values: loaded.map((result) => result?.verdict?.title ?? null),
  }
  const values = resultRows(loaded)
  return (
    <Card title="変えた数と答え">
      {results.some((result) => result.isPending) ? (
        <Spinner />
      ) : (
        <div className="space-y-6">
          {!sameFormula && (
            <p className="text-sm text-ink-2">
              式も違う実験です。違う所は、下の「設定の違い」にあります。
            </p>
          )}
          <ValueTable
            runs={runs}
            groups={[
              {
                title: '変えた数',
                rows: changedNumbers(configs),
                empty: '式の中の数は同じです。',
              },
              {
                title: '結果の値',
                rows: verdicts.values.some((value) => value !== null)
                  ? [verdicts, ...values]
                  : values,
                empty: '結果の値がありません。',
              },
            ]}
          />
          {groups.map((group) => (
            <section key={group.key} aria-label={group.title} className="space-y-2">
              <h3 className="text-sm font-semibold text-ink">{group.title}</h3>
              {group.outputs.map((output) => (
                <ComparedOutput
                  key={output.name}
                  outputs={output.items}
                  runs={runs}
                  projectId={projectId}
                  label={`${group.title}の比較`}
                  numbered={numberingIn(group, configs)}
                />
              ))}
            </section>
          ))}
        </div>
      )}
    </Card>
  )
}
