import type { RunDetail } from '../../api/client'
import { Card } from '../../components/ui'
import { changesBetween, derivedText, readingKey, stepsKey, stepText } from '../../lib/runChanges'

/** 比べる実験 1 つ分 (表の見出し, 色, 実験の詳細) */
interface ChangeRun {
  id: string
  /** 表の見出しの名前 (定義で分けたときは定義の名前も添える) */
  label: string
  /** 違いの文に使う短い名前 (実験の名前と時刻) */
  name: string
  color: string
  run: RunDetail
}

/** モデルの定義の名前 (中身の違う同じ名前を見分けるため, sha256 の先頭 8 文字を添える) */
function modelText(run: RunDetail): string | null {
  if (!run.model) return null
  return run.model.sha256 ? `${run.model.name} (${run.model.sha256.slice(0, 8)})` : run.model.name
}

/**
 * 比べる実験の, 何が違うかの欄
 *
 * 条件から作った列, 学習に使った列, 前処理の手順, モデルの定義, 学習の設定 (config の違いの数) を並べ, 始めた順に
 * 前の実験から変えたことを言葉で書く. config だけを比べると, データを書き出し直して列を変えた
 * 実験が「同じ」に見えるので, それを補う
 */
export function ChangesCard({ runs, configCount }: { runs: ChangeRun[]; configCount: number }) {
  const ordered = [...runs].sort((a, b) => a.run.started_at.localeCompare(b.run.started_at))
  const lines = ordered.slice(1).map((item, index) => {
    const before = ordered[index]!
    const changes = changesBetween(before.run, item.run)
    return {
      id: item.id,
      text: `${before.name} → ${item.name}: ${
        changes.length > 0
          ? `${changes.map((change) => change.text).join('、')}。`
          : '分かる範囲では、違いは見つかりませんでした。'
      }`,
    }
  })
  // keys は違いを見分けるための形 (無ければ出す文字列で比べる)
  const rows: { name: string; values: (string | null)[]; keys?: (string | null)[] }[] = [
    {
      name: '条件から作った列',
      values: runs.map((item) => {
        const reading = item.run.inputs?.reading
        return reading ? derivedText(reading) : null
      }),
      keys: runs.map((item) => {
        const reading = item.run.inputs?.reading
        return reading ? readingKey(reading) : null
      }),
    },
    {
      name: '学習に使った列',
      values: runs.map((item) => item.run.inputs?.features?.join('、') ?? null),
    },
    {
      name: '前処理の手順',
      values: runs.map((item) => item.run.inputs?.steps?.map(stepText).join(' → ') ?? null),
      keys: runs.map((item) => {
        const steps = item.run.inputs?.steps
        return steps ? stepsKey(steps) : null
      }),
    },
    { name: 'モデルの定義', values: runs.map((item) => modelText(item.run)) },
  ]
  // 分からない値 (null) は比べない
  const differs = (row: { values: (string | null)[]; keys?: (string | null)[] }) => {
    const known = (row.keys ?? row.values).filter((value) => value !== null)
    return new Set(known).size > 1
  }
  return (
    <Card name="何が違うか" title="何が違うか" padded={false}>
      <div className="space-y-1 px-4 py-3 text-sm">
        {lines.map((line) => (
          <p key={line.id}>{line.text}</p>
        ))}
        <p className="text-ink-3">
          {configCount > 0
            ? `学習の設定 (config) は ${configCount} 項目が違います。下の「config の違い」にあります。`
            : '学習の設定 (config) は同じです。'}
        </p>
      </div>
      <div className="overflow-x-auto border-t border-line">
        <table className="w-full text-sm">
          <thead className="text-left text-xs text-ink-3">
            <tr className="border-b border-line">
              <th className="px-4 py-2 font-medium">項目</th>
              {runs.map((item) => (
                <th key={item.id} className="px-4 py-2 font-medium">
                  <span className="flex items-center gap-1.5">
                    <span
                      className="h-1 w-3 rounded-full"
                      style={{ background: `var(${item.color})` }}
                      aria-hidden
                    />
                    {item.label}
                  </span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.name} className="border-b border-line last:border-b-0">
                <th scope="row" className="px-4 py-1.5 text-left text-xs font-medium text-ink-2">
                  {row.name}
                  {differs(row) && <span className="sr-only">、</span>}
                  {differs(row) && (
                    <span className="ml-1.5 whitespace-nowrap rounded-full bg-accent-soft px-1.5 text-[11px] text-accent-text">
                      違う
                    </span>
                  )}
                </th>
                {row.values.map((value, index) => (
                  <td key={runs[index]?.id} className="px-4 py-1.5 text-xs break-all">
                    {value ?? <span className="text-ink-3">分かりません</span>}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  )
}
