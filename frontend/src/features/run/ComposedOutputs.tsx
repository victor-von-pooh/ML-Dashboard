import { useApi, type Evaluation, type Sample } from '../../api/client'
import { Card } from '../../components/ui'
import { composedOutputs, outputCells, type ComposedOutput } from '../../lib/composedOutputs'
import { DownloadLink } from './CsvSample'
import { EvaluationCurve, EvaluationTable } from './EvaluationsTab'
import { SampleContent } from './SamplesTab'

/** 1 つの図か表かファイルと, その説明 */
export function Output({
  output,
  projectId,
  runId,
}: {
  output: ComposedOutput
  projectId: string
  runId: string
}) {
  const { runFileUrl } = useApi()
  const { sample, evaluation } = output
  const caption = sample ? sample.caption : evaluation.description
  return (
    <figure className="min-w-0 space-y-2">
      {!sample ? (
        evaluation.kind === 'curve' ? (
          <EvaluationCurve evaluation={evaluation} />
        ) : (
          <EvaluationTable evaluation={evaluation} />
        )
      ) : output.downloadOnly ? (
        <DownloadLink url={runFileUrl(projectId, runId, sample.path)} sample={sample} />
      ) : (
        <SampleContent sample={sample} projectId={projectId} runId={runId} />
      )}
      {caption && <figcaption className="text-xs break-words text-ink-2">{caption}</figcaption>}
    </figure>
  )
}

/**
 * 式を組み立てて学習した実験で, 学習の後に使う値 (答えの表, 作った画像, 信号の図) を出す.
 * 出すものが無ければ何も出さない
 */
export function ComposedOutputs({
  samples,
  evaluations,
  projectId,
  runId,
}: {
  samples: Sample[]
  evaluations: Evaluation[]
  projectId: string
  runId: string
}) {
  const groups = composedOutputs(samples, evaluations)
  if (groups.length === 0) return null
  return (
    <Card title="学習で求めたもの" className="mb-6">
      <div className="space-y-6">
        {groups.map((group) => (
          <section key={group.key} aria-label={group.title} className="space-y-2">
            <h3 className="text-sm font-semibold text-ink">{group.title}</h3>
            {/* 線の図が 1 件ごとに分かれるときは横に 2 つ並べる */}
            <div
              className={
                group.outputs.filter((item) => !item.downloadOnly).length > 1
                  ? 'grid grid-cols-1 items-start gap-4 lg:grid-cols-2'
                  : 'space-y-3'
              }
            >
              {outputCells(group.outputs).map((cell) => (
                // 同じ件の音は, 縦に並べる
                <div key={cell[0]!.name} className="min-w-0 space-y-4">
                  {cell.map((output) => (
                    <Output key={output.name} output={output} projectId={projectId} runId={runId} />
                  ))}
                </div>
              ))}
            </div>
          </section>
        ))}
      </div>
    </Card>
  )
}
