import { RefreshCw } from 'lucide-react'
import { Link, useParams } from 'react-router'

import { useProject, useRecheckRequirements, useRequirements } from '../../api/hooks'
import { Button, ErrorBox, Fold, PageHeader, Spinner, StageCrumbs } from '../../components/ui'
import { formatDateTime } from '../../lib/format'
import { RequirementCard } from './RequirementCard'
import { useShortPath } from '../../lib/useShortPath'

/** プロジェクトの Python で確かめた, ML-Found の追加の依存のカードの一覧 */
export function RequirementsPage() {
  const short = useShortPath()
  const { projectId = '' } = useParams()
  const project = useProject(projectId)
  const report = useRequirements(projectId)
  const recheck = useRecheckRequirements(projectId)

  return (
    <>
      <PageHeader
        breadcrumb={
          <StageCrumbs
            links={[{ to: `/projects/${projectId}`, label: project.data?.name ?? projectId }]}
          />
        }
        title="追加の依存"
        subtitle="標準では入らない機能 (強化学習の環境、MuJoCo、ROS 2、CUDA など) が入っているかどうかと、入れ方"
        actions={
          <>
            <Link
              to={`/projects/${projectId}/launch`}
              className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-line bg-surface px-3 text-sm font-medium hover:bg-surface-2"
            >
              学習を起動
            </Link>
            <Button
              icon={RefreshCw}
              onClick={() => recheck.mutate()}
              disabled={recheck.isPending || report.isPending}
            >
              {recheck.isPending ? '確認しています' : '再確認'}
            </Button>
          </>
        }
      />

      {report.isPending ? (
        <Spinner label="プロジェクトの Python で確認しています" />
      ) : report.error ? (
        <ErrorBox error={report.error} live={false} />
      ) : (
        <div className="space-y-4">
          <p className="text-xs text-ink-3">
            確認した Python:{' '}
            <span className="font-mono break-all" title={report.data.python}>
              {short(report.data.python)}
            </span>
            {' · '}
            {formatDateTime(report.data.checked_at)}。入れるときは、この Python
            の環境でコマンドを実行します。入れた後は「再確認」を押します。
          </p>
          {recheck.error && <ErrorBox error={recheck.error} />}
          {report.data.error && (
            <ErrorBox error={report.data.error} live={false}>
              <p className="mt-1 text-xs text-ink-2">
                確認できない間も学習は起動できます。
                足りなければ学習のスクリプトが入れ方を示して止まります。
              </p>
            </ErrorBox>
          )}
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {report.data.requirements.map((requirement) => (
              <RequirementCard key={requirement.name} requirement={requirement} />
            ))}
          </div>
          {/* ③ 詳しく見る欄. config に requires を書く方法は, 学習のスクリプトを書く人が要るときに
              読む説明なので, たたんで置く (R32) */}
          <Fold title="詳しく見る" summary="書き方の説明">
            <h3 className="mb-3 text-[15px] font-bold">学習に必要な機能の書き方</h3>
            <div className="space-y-2 text-sm text-ink-2">
              <p>
                既定の学習の設定の一番上に <code className="font-mono">requires</code> を書くと、
                {
                  '足りない機能があるときに学習の起動の画面で開始のボタンが押せなくなり、次の手順が出ます。'
                }
              </p>
              <pre className="rounded-md bg-surface-2 px-3 py-2 font-mono text-xs">
                {'# configs/default/train.yaml\nrequires: [rl]'}
              </pre>
              <p className="text-xs text-ink-3">
                学習ごとに変える場合は、既定の学習の設定に{' '}
                <code className="font-mono">requires: []</code>{' '}
                を書き、実験用の学習の設定の値で替えます。
                {'既定に無い項目は、実験用の学習の設定に書けません。'}
              </p>
            </div>
          </Fold>
        </div>
      )}
    </>
  )
}
