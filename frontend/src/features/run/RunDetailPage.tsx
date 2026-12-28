import { Play, TriangleAlert } from 'lucide-react'
import { useEffect, useRef, useState, type ReactNode } from 'react'
import { Link, useParams, useSearchParams } from 'react-router'

import {
  useHistory,
  useJobs,
  useLog,
  usePartsProgress,
  useProject,
  useRelaunch,
  useResults,
  useRun,
} from '../../api/hooks'
import { CopyButton } from '../requirements/RequirementCard'
import {
  Button,
  Card,
  ErrorBox,
  Fold,
  PageHeader,
  Spinner,
  StageCrumbs,
  StatusBadge,
  Tabs,
} from '../../components/ui'
import { tabPanelProps } from '../../components/common-utils'
import { useStableId } from '../../lib/a11y'
import { formatDateTime, formatDuration, formatMetric } from '../../lib/format'
import { groupImageSeries } from '../../lib/images'
import { CountUnitContext, ROW_UNIT } from '../../lib/countUnit'
import { MetricNotesContext } from '../../lib/metricNotesContext'
import { metricText, validInterval } from '../../lib/metrics'
import { jobPhaseOf, nextStage } from '../../lib/nextStage'
import { remainingParts, remainingSentences } from '../../lib/parts'
import { jobStatus } from '../../lib/progress'
import { nextStepText, STAGE_NAMES, useMainVariant, useStage } from '../../lib/stage'
import { changedUnit } from '../../lib/units'
import type { RunFile } from '../../api/client'
import { EvaluationsTab } from './EvaluationsTab'
import { LossGuide } from './LossGuide'
import { MemoryGuide } from './MemoryGuide'
import { PolicyTab } from './PolicyTab'
import { ImageTimeline } from './ImageTimeline'
import { MetricCharts } from './MetricCharts'
import { NotePanel } from './NotePanel'
import { ConfigTab, EnvTab, FilesTab, LogTab, ModelTab } from './RunTabs'
import { SamplesTab } from './SamplesTab'
import { TrajectoriesTab } from './TrajectoriesTab'
import { RunTitleField } from './RunTitleField'
import { TaskPanel } from './TaskPanel'
import { ClassNoteCard } from './ClassNoteCard'
import { ComposedOutputs } from './ComposedOutputs'
import { SolveAgainCard } from './SolveAgainCard'
import { VerdictCard } from './VerdictCard'
import { NextTries } from './NextTries'
import { nextTries, overfitOf } from '../../lib/nextTries'
import { useShortPath } from '../../lib/useShortPath'
import { headingLevel } from '../../lib/verdicts'
import { earlyStopText } from '../../lib/earlyStop'

// 同じファイルの一覧からは同じ並びを返し, 描画のたびに作り直さないようにする
const seriesCache = new WeakMap<RunFile[], ReturnType<typeof groupImageSeries>>()
function seriesOf(files: RunFile[]) {
  const cached = seriesCache.get(files)
  if (cached) return cached
  const series = groupImageSeries(files)
  seriesCache.set(files, series)
  return series
}

const TAB_IDS = [
  'charts',
  'evaluations',
  'samples',
  'policy',
  'trajectories',
  'images',
  'config',
  'model',
  'env',
  'log',
  'files',
] as const
type TabId = (typeof TAB_IDS)[number]

/** URL の値を画面のタブに直す */
function toTab(value: string | null): TabId {
  return TAB_IDS.find((id) => id === value) ?? 'charts'
}

/** final_model.pt の重みの説明 (ML-Found の run.json の final_weights) */
const FINAL_WEIGHTS: Record<string, string> = {
  best: 'final_model.pt はベストモデル',
  last: 'final_model.pt は最後のエポック',
  partial: 'final_model.pt は途中までの重み',
  begin: 'final_model.pt は学習を始めた解',
}

/** 意味の文を読む前の空の表 (描くたびに新しい辞書を作らないため) */
const NO_NOTES: Record<string, string> = {}

export function RunDetailPage() {
  const { projectId = '', '*': runId = '' } = useParams()
  const project = useProject(projectId)
  const run = useRun(projectId, runId)
  const running = run.data?.status === 'running'
  const history = useHistory(projectId, runId, running)
  // task.yaml, evaluations/, samples/, policy/, trajectories/ (無い実験は空で, 何の実験かの欄と評価, 見本, 方策, 軌跡のタブを出さない)
  const results = useResults(projectId, runId, running)
  // この実験を学習したジョブ (ダッシュボードから起動したもの. ジョブの一覧の project_id と
  // run_id で結ぶ). run.json が完了でも, 動いている間は学習のスクリプトが推論パッケージなどを
  // 書き出している途中. 読めなかった場合 (読み直しの失敗も) は, 案内を出し続けるために
  // ジョブが無いものとみなす
  const jobs = useJobs()
  const { phase, job: ownJob } = jobs.error
    ? { phase: 'none' as const, job: null }
    : jobs.data
      ? jobPhaseOf(jobs.data, projectId, runId)
      : { phase: null, job: null }

  // 学習したジョブの終了コード (止めたジョブは強制終了の見分けに使わない. 止める操作でも
  // SIGKILL を送るため)
  const killedCode = ownJob && !ownJob.stop_requested ? ownJob.return_code : null

  // 学習が終わったら, 最後のエポックの記録と学習の後の評価と見本を読み直す
  const wasRunning = useRef(false)
  const refetchHistory = history.refetch
  const refetchResults = results.refetch
  useEffect(() => {
    if (wasRunning.current && !running) {
      void refetchHistory()
      void refetchResults()
    }
    wasRunning.current = running
  }, [running, refetchHistory, refetchResults])

  // 学習のジョブが終わったら, 書き出した推論パッケージ (ファイルの一覧) と学習の後の
  // 評価と見本を読み直し, 開き直さずに次の段階への案内を出す. 終わりを見てから実験の
  // 詳細の読み直しが解けるまでは, 推論パッケージの無い古いファイルの一覧で案内を決めない.
  // 動いているのを見たか (seen), 終わりを見たか (ended), 読み直しが解けたか (reread) を
  // 描画の間に合わせ, 別の実験に移ったら初めから見る
  // 判定が赤の実験で「承知の上で進む」を押した実験 (保存しない. 別の実験に移るか開き直すと止める)
  const [proceededRun, setProceededRun] = useState<string | null>(null)
  // 判定のカードの「直し方を見る」で移る先 (次に試すことの見出し)
  const triesRef = useRef<HTMLHeadingElement>(null)
  const [watch, setWatch] = useState({ runId, seen: false, ended: false, reread: false })
  if (watch.runId !== runId) {
    setWatch({ runId, seen: false, ended: false, reread: false })
  } else if (phase === 'running' && (!watch.seen || watch.ended)) {
    setWatch({ runId, seen: true, ended: false, reread: false })
  } else if (phase !== null && phase !== 'running' && watch.seen && !watch.ended) {
    setWatch({ runId, seen: true, ended: true, reread: false })
  }
  const refetchRun = run.refetch
  const awaitingReread = watch.runId === runId && watch.ended && !watch.reread
  useEffect(() => {
    if (!awaitingReread) return
    void refetchHistory()
    // 実験の詳細と判定 (学習の終了処理で書く評価) の読み直しが解けたら (失敗しても) 今の中身で
    // 案内を決める. 別の実験に移っていれば捨てる
    void Promise.allSettled([refetchRun(), refetchResults()]).finally(() =>
      setWatch((current) =>
        current.runId === runId && current.ended ? { ...current, reread: true } : current,
      ),
    )
  }, [awaitingReread, runId, refetchRun, refetchHistory, refetchResults])
  const rereading =
    phase !== null && phase !== 'running' && watch.runId === runId && watch.seen && !watch.reread
  const jobPhase = rereading ? null : phase
  const [params, setParams] = useSearchParams()
  const requestedTab = toTab(params.get('tab'))
  const log = useLog(projectId, runId, requestedTab === 'log')
  const idBase = useStableId('run')
  const relaunch = useRelaunch(projectId, runId)
  const relaunchHintId = useStableId('relaunch')

  // 再読み込みやリンクで同じタブを開けるように, タブは URL に保存
  const setTab = (id: TabId) => setParams(id === 'charts' ? {} : { tab: id }, { replace: true })
  // 「ログを開く」を押した回数 (「詳しく見る」を開き, ログのタブへ送る)
  const [logShown, setLogShown] = useState(0)
  const detail = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (logShown === 0) return
    const element = document.getElementById(`${idBase}-tab-log`)
    element?.scrollIntoView?.({ block: 'start' })
    element?.focus({ preventScroll: true })
  }, [logShown, idBase])

  const breadcrumb = (
    <StageCrumbs
      links={[{ to: `/projects/${projectId}`, label: project.data?.name ?? projectId }]}
    />
  )

  if (run.isPending) {
    return (
      <>
        <PageHeader breadcrumb={breadcrumb} title={runId} />
        <Spinner />
      </>
    )
  }
  if (run.error) {
    return (
      <>
        <PageHeader breadcrumb={breadcrumb} title="実験を開けません" />
        <ErrorBox error={run.error} live={false}>
          <Link
            to={`/projects/${projectId}`}
            className="mt-1 inline-block text-accent-text hover:underline"
          >
            実験の一覧に戻る
          </Link>
        </ErrorBox>
      </>
    )
  }
  const data = run.data

  // 番号の付いた画像 (エポックごとの生成画像など) の並び. 無い実験で画像のタブを
  // 開いた場合 (共有したリンクなど) は学習曲線を表示
  const series = seriesOf(data.files)
  const evaluations = results.data?.evaluations ?? []
  // 次の段階への案内 (モデルの定義か推論パッケージを持つ完了した実験. 学習のジョブが
  // 動いている間と終了処理で止まった場合は, 案内の代わりにジョブの様子を出す)
  const {
    show: showNextStage,
    hasBundle,
    finishing,
    halted,
  } = nextStage({ ...data, job: jobPhase })
  const hasFile = (path: string) => data.files.some((file) => file.path === path)
  // 結果の良し悪しの判定 (完了した実験だけ). カードの見出しの判定が赤なら, 承知の上で進むまで次の段階への案内を
  // 出さず, 判定を読む間も出さない (赤の実験で案内が一瞬出ないため. 読めなければ出す)
  const verdict = data.status === 'completed' ? (results.data?.verdict ?? null) : null
  const proceeded = proceededRun === `${projectId}/${runId}`
  const verdictHolds =
    data.status === 'completed' &&
    (results.isPending || (verdict != null && headingLevel(verdict) === 'bad' && !proceeded))
  // 次に試すこと (判定が無ければ空). 式だけで決まる課題は, 値が途中から悪くなっても覚えすぎではない
  const memorizes = !results.data?.composed || results.data.composed_on_data
  const tries = verdict
    ? nextTries(
        verdict,
        memorizes ? overfitOf(history.data, data.best, data.early_stopped_epoch) : null,
        results.data?.unfinished,
        results.data?.composed,
      )
    : []
  // 学習の記録が無く評価だけを持つ実験 (学習曲線の代わりに評価のタブへ案内する)
  const untrained =
    !hasFile('run.json') &&
    !hasFile('history.csv') &&
    data.files.some((file) => file.path.startsWith('evaluations/'))
  const samples = results.data?.samples ?? []
  const trajectories = results.data?.trajectories ?? []
  // 評価と見本は, 読み終えて無いと分かった場合だけ学習曲線に戻す (読む間は待つ)
  const missing =
    (requestedTab === 'images' && series.length === 0) ||
    (requestedTab === 'evaluations' && !results.isPending && evaluations.length === 0) ||
    (requestedTab === 'samples' && !results.isPending && samples.length === 0) ||
    (requestedTab === 'policy' && !results.isPending && !results.data?.policy) ||
    (requestedTab === 'trajectories' && !results.isPending && trajectories.length === 0)
  const tab: TabId = missing ? 'charts' : requestedTab
  const sampleNames = new Set(samples.map((sample) => sample.name)).size

  // 学習中 (running) は「経過」と「最新」(終わってからの学習時間と最終の値の
  // 代わり)
  // ベストモデルを選ばない実験 (best が無い) も, 監視する指標の最後の値を出す
  const monitor = data.best?.monitor ?? data.monitor ?? undefined
  const others = Object.entries(data.final_metrics).filter(
    ([key]) => (key.startsWith('valid/') || key.startsWith('train_eval/')) && key !== monitor,
  )
  // 結果を問題の言葉で書いたもの (実験にコピーした問題の設定から. 無い実験は実験の名前と
  // 指標の値で出す)
  const brief = results.data?.brief ?? null
  // 保存した重みがどのエポックか (要点が問題の言葉のときは, 学習の細部に置く)
  const weightsHint =
    data.final_weights && data.final_weights !== 'partial'
      ? FINAL_WEIGHTS[data.final_weights]
      : undefined
  // 学習の起動の画面 (この実験の設定から始める)
  const relaunchTo = `/projects/${projectId}/launch?${new URLSearchParams({ run: data.id }).toString()}`
  const bestStat = (
    <Stat
      label="ベスト"
      metric={data.best ? metricText(data.best.monitor) : undefined}
      value={formatMetric(data.best?.value)}
      hint={
        [
          data.best ? `エポック ${data.best.epoch} (${data.best.mode})` : null,
          // 目的変数に対数などをかけた実験の値は, データの列の値と比べられない
          changedUnit(data),
          brief?.title ? weightsHint : null,
        ]
          .filter(Boolean)
          .join(' · ') || undefined
      }
    />
  )

  return (
    <>
      <PageHeader
        breadcrumb={breadcrumb}
        title={
          <span className="flex items-center gap-3">
            {/* 結果の読み込み中は見出しを出さない (読み込みが終わると実験の名前から
                「予測すること」に変わり, ユーザーが読んでいる間に見出しが入れ替わるため) */}
            {results.isPending ? (
              <>
                {/* 帯は枠線の色にする (bg-surface-2 は地と同じ色で見えず, バッジだけが浮くため) */}
                <span
                  aria-hidden
                  className="inline-block h-6 w-48 rounded bg-line motion-safe:animate-pulse"
                />
                <span className="sr-only">見出しを読み込み中</span>
              </>
            ) : (
              (brief?.title ?? data.name)
            )}
            <StatusBadge status={data.status} />
          </span>
        }
        subtitle={`学習の結果を確認し、${STAGE_NAMES.infer}の段階で使うかを決める。`}
        actions={
          // 起動できない実験 (source.yaml が無い実験など) は押せなくし, 理由を出す
          // 読めなかった場合は, 起動の画面でエラーを出すのでそのまま開ける
          !relaunch.data?.reason ? (
            <Link
              to={relaunchTo}
              className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-line bg-surface px-3 text-sm font-medium text-ink transition-colors hover:bg-surface-2 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
            >
              <Play className="size-4" aria-hidden />
              この設定で再実行
            </Link>
          ) : (
            <Button icon={Play} disabled aria-describedby={relaunchHintId}>
              この設定で再実行
            </Button>
          )
        }
      />
      {relaunch.data?.reason && (
        <p id={relaunchHintId} className="-mt-4 mb-4 text-right text-xs text-ink-3">
          再実行できません: {relaunch.data.reason}
        </p>
      )}
      {/* いつの, どの実験か (見出しの 1 行の説明の代わりに, 小さく添える) */}
      <p className="-mt-3 mb-4 text-[13px] text-ink-3 tabular-nums">
        {brief?.problem && (
          <>
            問題: {brief.problem}
            {brief.part && <> (「{brief.part}」の段)</>}
            {' · '}
          </>
        )}
        {formatDateTime(data.started_at)} · {data.id}
        {data.model && (
          <>
            {' · '}モデルの定義:{' '}
            <span className="font-mono" title={data.model.path}>
              {data.model.name}
            </span>
          </>
        )}
      </p>
      {/* key は同じ並びの「詳しく見る」の欄と分ける (同じ key だと, 描き直すたびに名前の欄が増えるため) */}
      <RunTitleField key={`title:${data.id}`} projectId={projectId} run={data} />
      {results.data?.class_note && <ClassNoteCard note={results.data.class_note} />}
      {verdict && (
        <VerdictCard
          verdict={verdict}
          unfinished={results.data?.unfinished}
          composed={results.data?.composed}
          proceeded={proceeded}
          onProceed={() => setProceededRun(`${projectId}/${runId}`)}
          onShowFixes={() => triesRef.current?.focus()}
        />
      )}
      {results.data?.composed && (
        <ComposedOutputs
          samples={samples}
          evaluations={evaluations}
          projectId={projectId}
          runId={data.id}
        />
      )}
      {results.data?.composed && !running && (
        <SolveAgainCard
          projectId={projectId}
          run={data}
          relaunchTo={relaunch.data?.reason ? null : relaunchTo}
        />
      )}
      {verdict && (
        <NextTriesCard
          items={tries}
          canProceed={showNextStage && !verdictHolds}
          onShowLog={() => {
            setParams({ tab: 'log', level: 'error' }, { replace: true })
            setLogShown((count) => count + 1)
            // たたんでいれば, 見出しのボタンを押して開く (欄は 5 つのアプリで共通の部品で, 開いたかを
            // 中だけで持つ. 作り直すと, 書きかけのメモが消える)
            detail.current
              ?.querySelector<HTMLElement>(':scope > section > h2 > [aria-expanded="false"]')
              ?.click()
          }}
          relaunchTo={relaunch.data?.reason ? null : relaunchTo}
          relaunchReason={relaunch.data?.reason ?? null}
          headingRef={triesRef}
        />
      )}
      {showNextStage && !verdictHolds && (
        <NextStageNote
          hasBundle={hasBundle}
          hasModel={data.model != null}
          path={data.path ?? null}
          shownInTries={tries.some((item) => item.kind === 'infer')}
        />
      )}
      {finishing && ownJob && (
        <p className="mb-4 flex flex-wrap items-center gap-2 text-xs text-ink-2">
          <StatusBadge status="finishing" />
          <span>
            学習を終え、スクリプトが学習後の処理 (評価や推論パッケージの書き出しなど) をしています。
            終わるとこの実験を{STAGE_NAMES.infer}の段階で使う方法が出ます。
          </span>
          <Link to={`/jobs/${ownJob.id}`} className="text-accent-text hover:underline">
            ジョブを開く
          </Link>
        </p>
      )}
      {halted && ownJob && (
        <p className="mb-4 flex flex-wrap items-center gap-2 text-xs text-ink-2">
          <StatusBadge status={jobStatus(ownJob)} />
          <span>
            学習のジョブが、学習後の処理 (評価や推論パッケージの書き出しなど) の途中で
            {jobStatus(ownJob) === 'stopped' ? '中断しました' : '失敗しました'}。
            推論パッケージを書き終えていない場合があるので、{STAGE_NAMES.infer}
            の段階で使う方法は表示しません。 ジョブの出力を確認してください。
          </span>
          <Link to={`/jobs/${ownJob.id}`} className="text-accent-text hover:underline">
            ジョブを開く
          </Link>
        </p>
      )}
      {data.error ? (
        <ErrorBox error={data.error} live={false}>
          <LossGuide error={data.error} />
          <MemoryGuide
            error={data.error}
            returnCode={killedCode}
            config={data.config}
            onColab={ownJob?.place === 'colab'}
            inline
          />
        </ErrorBox>
      ) : (
        // 強制終了は実験のエラーが残らないので, 学習したジョブの終了コードで見分ける
        <MemoryGuide
          error={null}
          returnCode={killedCode}
          config={data.config}
          onColab={ownJob?.place === 'colab'}
        />
      )}
      {data.notices.map((notice) => (
        <p key={notice} className="mb-4 flex items-start gap-1.5 text-sm text-warning-text">
          <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
          {notice}
        </p>
      ))}
      {data.final_weights === 'partial' && (
        <p className="mb-4 flex items-start gap-1.5 text-sm text-warning-text">
          <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
          エポックの途中で止め、前のエポックの重みに戻せなかったので、final_model.pt
          は途中までの重みです
        </p>
      )}
      {/* 値を直接求める課題で, 学習のどのエポックも, 学習を始めた解より悪かったとき */}
      {data.final_weights === 'begin' && (
        <p className="mb-4 flex items-start gap-1.5 text-sm text-warning-text">
          <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
          学習しても良くならなかったので、無作為に試した中で最も良い解を答えにしました。学習率を下げて再実行すると、もっと良い解が見つかることがあります。
        </p>
      )}

      <Card title="要点" className="mb-6">
        {brief && brief.lines.length > 0 && (
          <div className="mb-4 space-y-1 text-sm text-ink">
            {brief.lines.map((line, index) => (
              <p key={`${index}-${line}`}>{line}</p>
            ))}
          </div>
        )}
        <dl className="grid grid-cols-2 gap-x-6 gap-y-4 md:grid-cols-3 xl:grid-cols-6">
          {!brief?.title && bestStat}
          <Stat
            label="エポック"
            value={
              <>
                {data.epochs}
                {data.planned_epochs != null && (
                  <span className="text-base font-normal text-ink-3"> / {data.planned_epochs}</span>
                )}
              </>
            }
            // Early Stopping で止めたときは, 予定より少ないエポックで終えた理由の 1 文
            hint={
              earlyStopText(data.early_stop) ??
              (data.early_stopped_epoch
                ? `Early Stopping (${data.early_stopped_epoch})`
                : undefined)
            }
          />
          <Stat
            label={running ? '経過' : '学習時間'}
            value={formatDuration(running ? data.progress?.elapsed_sec : data.duration_sec)}
            hint={brief?.title ? undefined : weightsHint}
          />
        </dl>
        {/* 学習の中の値 (指標の名前, パラメータ数, デバイス, 乱数シード) は, 慣れた人だけが開けばよい */}
        <details className="mt-4">
          <summary className="cursor-pointer text-[13px] text-ink-3">
            学習の細部 (指標の値、パラメータ数、デバイス、乱数シード)
          </summary>
          <dl className="mt-3 grid grid-cols-2 gap-x-6 gap-y-4 md:grid-cols-3 xl:grid-cols-4">
            {brief?.title && bestStat}
            <Stat
              label="パラメータ数"
              value={data.parameter_count != null ? data.parameter_count.toLocaleString() : '-'}
            />
            <Stat
              label="デバイス"
              value={data.device ?? '-'}
              hint={data.seed != null ? `seed ${data.seed}` : undefined}
            />
            <Stat
              label={
                monitor ? (running ? '最新' : '最終') : running ? '最新エポック' : '最終エポック'
              }
              metric={monitor ? metricText(monitor) : undefined}
              value={formatMetric(monitor ? data.final_metrics[monitor] : undefined)}
              hint={others
                .map(([key, value]) => `${metricText(key)} ${formatMetric(value)}`)
                .join(' · ')}
            />
          </dl>
        </details>
      </Card>

      {results.data?.notices.map((notice, index) => (
        <p key={index} className="mb-4 flex items-start gap-1.5 text-sm text-warning-text">
          <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
          {notice}
        </p>
      ))}

      {/* ③ 詳しく見る欄. 何の実験か, メモ, 詳細のタブは見るだけなので, たたんで置く.
          URL でタブを指して開いたときは, 指すタブを見せるために開いて始める */}
      <div ref={detail}>
        <Fold key={`fold:${data.id}`} title="詳しく見る" defaultOpen={params.has('tab')}>
          {results.data?.task && (
            <div className="mb-6">
              <TaskPanel task={results.data.task} />
            </div>
          )}

          <div className="mb-6">
            <NotePanel key={data.id} projectId={projectId} runId={data.id} />
          </div>

          <Tabs<TabId>
            idBase={idBase}
            label="実験の詳細"
            value={tab}
            onChange={setTab}
            items={[
              { id: 'charts', label: '学習曲線' },
              // 読む間に URL で開いたタブは, 選んだ状態を保つために数なしで出す
              ...(evaluations.length > 0 || (results.isPending && tab === 'evaluations')
                ? [
                    {
                      id: 'evaluations' as const,
                      label: '評価',
                      count: results.isPending ? undefined : evaluations.length,
                    },
                  ]
                : []),
              ...(sampleNames > 0 || (results.isPending && tab === 'samples')
                ? [
                    {
                      id: 'samples' as const,
                      label: '見本',
                      count: results.isPending ? undefined : sampleNames,
                    },
                  ]
                : []),
              ...(results.data?.policy || (results.isPending && tab === 'policy')
                ? [{ id: 'policy' as const, label: '方策' }]
                : []),
              ...(trajectories.length > 0 || (results.isPending && tab === 'trajectories')
                ? [
                    {
                      id: 'trajectories' as const,
                      label: '軌跡',
                      count: results.isPending ? undefined : trajectories.length,
                    },
                  ]
                : []),
              ...(series.length > 0
                ? [{ id: 'images' as const, label: '画像の推移', count: series.length }]
                : []),
              { id: 'config', label: '学習の設定', count: Object.keys(data.diff).length },
              { id: 'model', label: 'モデル' },
              { id: 'env', label: '環境' },
              { id: 'log', label: 'ログ' },
              { id: 'files', label: 'ファイル', count: data.files.length },
            ]}
          />
          {/* 実験の役割に合う, 指標の意味の文 (読む前と, 問題の設定のコピーが無い実験は共通の文) */}
          <MetricNotesContext.Provider value={results.data?.metric_notes ?? NO_NOTES}>
            <div className="mt-4" {...tabPanelProps(idBase, tab)}>
              {tab === 'charts' &&
                (history.data ? (
                  <MetricCharts
                    history={history.data}
                    best={data.best}
                    earlyStoppedEpoch={data.early_stopped_epoch}
                    validInterval={validInterval(data.config)}
                    untrained={untrained}
                  />
                ) : history.error ? (
                  <ErrorBox error={history.error} live={false} />
                ) : (
                  <Spinner />
                ))}
              {/* 読み直しに失敗しても, 前に読めた中身を出し続ける */}
              {tab === 'evaluations' &&
                (results.data ? (
                  // 判定で数えた単位 (ファイルのデータの実験は件. 評価の表の列の名前を言い分ける)
                  <CountUnitContext.Provider value={results.data.verdict?.unit ?? ROW_UNIT}>
                    <EvaluationsTab
                      evaluations={evaluations}
                      config={data.config}
                      files={data.files}
                      projectId={projectId}
                      runId={data.id}
                      composed={results.data.composed}
                    />
                  </CountUnitContext.Provider>
                ) : results.error ? (
                  <ErrorBox error={results.error} live={false} />
                ) : (
                  <Spinner />
                ))}
              {tab === 'samples' &&
                (results.data ? (
                  <SamplesTab
                    samples={samples}
                    projectId={projectId}
                    runId={data.id}
                    history={history.data}
                    historyFailed={history.error != null && !history.data}
                    best={data.best}
                    validInterval={validInterval(data.config)}
                  />
                ) : results.error ? (
                  <ErrorBox error={results.error} live={false} />
                ) : (
                  <Spinner />
                ))}
              {tab === 'policy' &&
                (results.data?.policy ? (
                  <PolicyTab
                    policy={results.data.policy}
                    outcomes={results.data.policy_outcomes}
                    history={history.data}
                    best={data.best}
                  />
                ) : results.error ? (
                  <ErrorBox error={results.error} live={false} />
                ) : (
                  <Spinner />
                ))}
              {tab === 'trajectories' &&
                (results.data ? (
                  <TrajectoriesTab
                    trajectories={trajectories}
                    projectId={projectId}
                    runId={data.id}
                  />
                ) : results.error ? (
                  <ErrorBox error={results.error} live={false} />
                ) : (
                  <Spinner />
                ))}
              {tab === 'images' && (
                <ImageTimeline series={series} projectId={projectId} runId={data.id} />
              )}
              {tab === 'config' && <ConfigTab run={data} />}
              {tab === 'model' && <ModelTab run={data} />}
              {tab === 'env' && <EnvTab run={data} projectId={projectId} />}
              {tab === 'log' &&
                (log.data ? (
                  // 「ログを開く」を押すたびに, エラーの記録だけを選んだ形に戻す
                  <LogTab
                    key={logShown}
                    entries={log.data}
                    errorsOnly={params.get('level') === 'error'}
                  />
                ) : log.error ? (
                  <ErrorBox error={log.error} live={false} />
                ) : (
                  <Spinner />
                ))}
              {tab === 'files' && <FilesTab run={data} projectId={projectId} />}
            </div>
          </MetricNotesContext.Provider>
        </Fold>
      </div>
    </>
  )
}

/** 要点のカードの 1 つの値 (名前, 値, 補足) */
/**
 * 要点の 1 つの値. 指標の名前 (metric) は見出しの 2 行目に置き, 言葉の途中で折り返さないように
 * 空白の所で折り返す (空白の無い長い名前だけは途中でも折り返す)
 */
function Stat({
  label,
  metric,
  value,
  hint,
}: {
  label: string
  metric?: string
  value: ReactNode
  hint?: string
}) {
  return (
    <div className="min-w-0">
      <dt className="text-[13px] text-ink-3" title={metric ? `${label} ${metric}` : label}>
        <span className="block truncate">{label}</span>
        {metric && (
          <span className="line-clamp-2 break-keep [overflow-wrap:anywhere]">{metric}</span>
        )}
      </dt>
      <dd className="tabular-nums truncate text-[20px] font-semibold">{value}</dd>
      {hint && (
        <dd className="truncate text-[13px] text-ink-3" title={hint}>
          {hint}
        </dd>
      )}
    </div>
  )
}

/**
 * 次の段階へのボタンの行き先 (推論の段階への案内と「次に試すこと」の「推論へ進む」で同じ決まりにする)
 *
 * 段に分けた問題では, 学習が済んでいない段が残る間は推論の段階へ進ませない (推論は全ての段の
 * 学習の結果を使うため. ジョブの画面の案内と同じ決まり). 段ごとの進捗は ML-Studio で問題を
 * 選んでいるときだけ読む. 画面を開いてから読み終えるまでは, ボタンを出さない
 */
function useNextTarget() {
  const { onStageChange, nextStage: next, project } = useStage()
  const staged = onStageChange !== undefined && project !== null
  const parts = usePartsProgress(staged ? project : null)
  const partsReady = !staged || (parts.isSuccess && parts.isFetchedAfterMount)
  const sentences = staged && parts.data ? remainingSentences(remainingParts(parts.data)) : []
  const blocked = !partsReady || sentences.length > 0
  // ML-Studio に載せたとき次の段階があるときだけボタンを出す (null と単独では文だけ)
  const target = onStageChange !== undefined && next && !blocked ? next : null
  return { staged, parts, partsReady, sentences, blocked, target }
}

/** 判定のすぐ下の「次に試すこと」. 推論へ進む候補のボタンは推論の段階への案内と同じ条件で出す */
function NextTriesCard({
  items,
  canProceed,
  onShowLog,
  relaunchTo,
  relaunchReason,
  headingRef,
}: {
  items: ReturnType<typeof nextTries>
  /** 推論の段階への案内を出せる実験か */
  canProceed: boolean
  onShowLog: () => void
  relaunchTo: string | null
  relaunchReason: string | null
  headingRef: React.Ref<HTMLHeadingElement>
}) {
  const { onStageChange } = useStage()
  const { staged, parts, partsReady, sentences, target } = useNextTarget()
  // 推論へ進めないときは, 理由と次にすることを出す (勧めた候補に行き先が無いと困るため).
  // 段の進捗を読んでいる間は出さない
  const inferNote = !canProceed
    ? null
    : onStageChange === undefined
      ? `ML-Studio から開くと、${STAGE_NAMES.infer}の段階へ進めます。`
      : staged && parts.isError
        ? `段ごとの学習の進捗を読めませんでした。全ての段の学習が済んでいるかを確認してから、${STAGE_NAMES.infer}の段階へ進んでください。`
        : partsReady && sentences.length > 0
          ? sentences.join('')
          : partsReady && target !== 'infer'
            ? `上部の段階の並びから、${STAGE_NAMES.infer}の段階を開いてください。`
            : null
  return (
    <NextTries
      ref={headingRef}
      items={items}
      inferTarget={canProceed && target === 'infer' ? target : null}
      inferNote={inferNote}
      onShowLog={onShowLog}
      relaunchTo={relaunchTo}
      relaunchReason={relaunchReason}
    />
  )
}

/** 比べて選んだ実験を次の段階 (推論) で使う案内 */
function NextStageNote({
  hasBundle,
  hasModel,
  path,
  shownInTries,
}: {
  hasBundle: boolean
  hasModel: boolean
  path: string | null
  /** 推論へ進めない理由を「次に試すこと」の「推論へ進む」の下に出したか (出したら, ここで繰り返さない) */
  shownInTries: boolean
}) {
  const short = useShortPath()
  const stage = useStage()
  const mainVariant = useMainVariant()
  const { onStageChange } = stage
  const { staged, parts, partsReady, sentences, blocked, target } = useNextTarget()
  // ML-Studio で問題を選んでいるときは, 推論の段階が開いたときに最も新しい実験を自動で登録する
  // (ML-Provide の決まり). 自分で選ぶのは, この実験が最も新しくないときだけ
  const usage = !hasBundle
    ? `${STAGE_NAMES.infer}の段階の「推論パッケージを足す」→「学習の結果から作る」で、この実験のフォルダを選びます。`
    : staged
      ? `${STAGE_NAMES.infer}の段階を開くと、学習した最も新しい実験 (比べる相手を明らかに下回った実験を除く) の推論パッケージが自動で登録されます。他の実験を使うときは、${STAGE_NAMES.infer}の段階の「推論パッケージを足す」→「実験の一覧から登録」で選びます。`
      : `${STAGE_NAMES.infer}の段階の「推論パッケージを足す」→「実験の一覧から登録」で、この実験を選びます。`
  // 選ぶもの (重みとコピーしたモデルの定義) とプロジェクトの config への影響は, 慣れた人のために畳む
  const detail =
    (hasBundle
      ? '推論パッケージ (inference/) を学習のスクリプトが書き出しています。'
      : 'フォルダの重みと、コピーしたモデルの定義 (model_spec.yaml) を使います。') +
    (hasModel ? 'プロジェクトの既定の学習の設定にある model.spec は書き換えません。' : '')
  return (
    <>
      {!shownInTries && partsReady && sentences.length > 0 && (
        <p role="status" className="mb-2 text-sm text-ink">
          次にすること: {sentences.join('')}
        </p>
      )}
      {!shownInTries && staged && parts.isError && (
        <p role="status" className="mb-2 text-sm text-ink-2">
          段ごとの学習の進捗を読めませんでした。上部のバーの「段」の欄で段を切り替え、全ての段の学習が済んでいるかを確認してから、
          {STAGE_NAMES.infer}の段階へ進んでください。
        </p>
      )}
      <details className="mb-4 text-xs text-ink-3" open={target !== null}>
        <summary className="cursor-pointer">この実験を{STAGE_NAMES.infer}の段階で使うには</summary>
        <p className="mt-1">{blocked ? usage : nextStepText(stage, usage)}</p>
        {target !== null && (
          <Button variant={mainVariant} className="mt-2" onClick={() => onStageChange?.(target)}>
            {STAGE_NAMES[target]}の段階へ
          </Button>
        )}
        {path && (
          <p className="mt-1 flex flex-wrap items-center gap-2">
            <span>実験のフォルダ:</span>
            <code className="font-mono break-all text-ink-2" title={path}>
              {short(path)}
            </code>
            <CopyButton text={path} label="実験のフォルダの場所" />
          </p>
        )}
        <details className="mt-1">
          <summary className="cursor-pointer">詳しく</summary>
          <p className="mt-1">{detail}</p>
        </details>
      </details>
    </>
  )
}
