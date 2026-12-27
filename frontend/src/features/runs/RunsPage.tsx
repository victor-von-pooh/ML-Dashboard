import clsx from 'clsx'
import {
  ArrowDown,
  ArrowUp,
  FlaskConical,
  ChartScatter,
  PackageCheck,
  GitCompareArrows,
  Play,
  Search,
  Trophy,
} from 'lucide-react'
import { useEffect, useMemo, useState, type ReactNode } from 'react'
import { Link, useNavigate, useParams, useSearchParams } from 'react-router'

import {
  encodeRunId,
  type GuardCheck,
  type RunNote,
  type RunStatus,
  type RunSummary,
  type Verdict,
} from '../../api/client'
import { VerdictBadge, type VerdictLevel } from '../../components/common'
import {
  useNextPath,
  useNotes,
  useProject,
  useReadiness,
  useRuns,
  useSaveNote,
} from '../../api/hooks'
import { runTitle } from '../../lib/runChanges'
import {
  Button,
  Card,
  EmptyState,
  ErrorBox,
  Fold,
  PageHeader,
  Spinner,
  StageCrumbs,
  StatusBadge,
} from '../../components/ui'
import {
  EVALUATION_SORT_PREFIX,
  GUARD_LABELS,
  MAX_LIST_COLUMNS,
  NO_COLUMNS,
  chooseColumns,
  findColumn,
  collectColumns,
  findValue,
  initialDesc,
  matchesValueFilters,
  mixedPositives,
  parseValueFilters,
  problemMetrics,
  sameLabelKeys,
  type EvaluationColumn,
} from '../../lib/evaluations'
import { formatDateTime, formatDuration, formatMetric, formatRelative } from '../../lib/format'
import { MAX_COMPARE, metricText, summarizeDiff } from '../../lib/metrics'
import { modelKey, modelLabels } from '../../lib/modelGroups'
import { levelBadge, stateName } from '../../lib/names'
import { RunningJobs } from '../jobs/RunningJobs'
import { ReadinessCard } from '../projects/ReadinessCard'
import { StarButton } from '../run/NotePanel'
import { useStage } from '../../lib/stage'
import { chooseBest, mixedUnits, unitLabels } from '../../lib/units'
import { useShortPath } from '../../lib/useShortPath'
import { isUndecided } from '../../lib/verdicts'
import {
  ColumnLabel,
  EvaluationCell,
  EvaluationColumnPicker,
  GuardBadge,
} from './EvaluationColumns'
import { PositiveBadge, PositiveNote } from './PositiveClass'
import { TargetNote, UnitBadge, UnitNote } from './ValueUnit'

// 並べ替えの名前. 評価の列は ev:<評価の名前>:<列>
type FixedSortKey = 'started' | 'best' | 'duration' | 'epochs'
type SortKey = FixedSortKey | `${typeof EVALUATION_SORT_PREFIX}${string}`
const SORT_KEYS: FixedSortKey[] = ['started', 'best', 'duration', 'epochs']

// リンクをボタンと同じ見た目にする (ほかの操作と, 単独の起動での主なボタン)
const LINK_CLASS =
  'inline-flex h-8 items-center gap-1.5 rounded-lg border border-line bg-surface-2 px-3 text-[15px] font-medium text-ink hover:bg-line/40'
const PRIMARY_LINK_CLASS =
  'inline-flex h-8 items-center gap-1.5 rounded-lg border border-primary-border bg-primary-bg px-3 text-[15px] font-bold text-primary-text hover:brightness-90'

const GUARD_FILTERS: GuardCheck['state'][] = ['dropped', 'kept', 'unknown']

// 絞り込みの欄とチップを出す実験の数 (少ない一覧では表を全て見渡せるので, 欄が表を下へ押し出さないように)
const FILTER_MIN_RUNS = 6

// 判定 (ML-Quest の good, unclear, bad, unknown) を共通の良し悪しのバッジの色と印にする.
// バッジの語は ML-Quest の判定のキーのまま /api/names の level_badges から引く
const VERDICT_LEVELS: Record<Verdict['level'], VerdictLevel> = {
  good: 'good',
  unclear: 'caution',
  bad: 'bad',
  unknown: 'unknown',
}

/**
 * 判定に使う評価を記録していない実験か (異常の検知など, 比べる相手の表を書かない問題).
 * 失敗でも注意でもなく判定する物が無いだけなので, 一覧では灰のバッジを出さない
 */
function notRecorded(verdict: Verdict | null | undefined): boolean {
  return verdict?.recorded === false
}

/**
 * 実験の判定のバッジ (「学習の評価: 良い」の形. 判定の無い実験は null). 良し悪しを決めない実験は,
 * 「判定できない」と読まれないように, バッジの代わりに比べた結果の見出しを出す
 */
function RunVerdict({ verdict }: { verdict: Verdict | null | undefined }) {
  if (!verdict) return null
  if (isUndecided(verdict))
    return (
      <span className="text-xs text-ink-2">
        <span className="sr-only">学習の評価: </span>
        {verdict.title}
      </span>
    )
  return (
    <VerdictBadge
      text={`学習の評価: ${levelBadge(verdict.level)}`}
      level={VERDICT_LEVELS[verdict.level]}
    />
  )
}

/** 表の学習の評価の欄で, バッジの代わりに出す「-」と読み上げの文 */
function NoVerdict({ label }: { label: string }) {
  return (
    <>
      <span className="text-ink-3" aria-hidden>
        -
      </span>
      <span className="sr-only">{label}</span>
    </>
  )
}

/** 状態で絞り込むボタンの並び. 状態の名前は /api/names の states (バックエンドの JOB_STATE_NAMES) */
const STATUS_FILTERS: (RunStatus | 'all')[] = [
  'all',
  'completed',
  'running',
  'stopped',
  'failed',
  'unknown',
]

/** 絞り込むボタンの名前 */
function filterLabel(id: RunStatus | 'all'): string {
  return id === 'all' ? 'すべて' : stateName(id)
}

/** 並べ替えに使う値 */
function sortValue(run: RunSummary, key: SortKey): number {
  switch (key) {
    case 'started':
      return new Date(run.started_at).getTime()
    case 'best':
      if (!run.best) return Number.NaN
      return run.best.mode === 'max' ? run.best.value : -run.best.value
    case 'duration':
      return run.duration_sec ?? Number.NaN
    case 'epochs':
      return run.epochs
  }
  if (key.startsWith(EVALUATION_SORT_PREFIX)) {
    const value = findValue(run.evaluations, key.slice(EVALUATION_SORT_PREFIX.length))
    return value?.value ?? Number.NaN
  }
  return Number.NaN
}

/** 欠けた値を常に末尾に置く比較 */
function compareValues(x: number, y: number, desc: boolean): number {
  if (Number.isNaN(x) && Number.isNaN(y)) return 0
  if (Number.isNaN(x)) return 1
  if (Number.isNaN(y)) return -1
  return desc ? y - x : x - y
}

function SortHeader({
  label,
  id,
  sort,
  onSort,
  className,
}: {
  label: ReactNode
  id: SortKey
  sort: { key: SortKey; desc: boolean }
  onSort: (key: SortKey) => void
  className?: string
}) {
  const active = sort.key === id
  const Icon = sort.desc ? ArrowDown : ArrowUp
  return (
    <th
      className={clsx('px-3 py-2 font-medium', className)}
      aria-sort={active ? (sort.desc ? 'descending' : 'ascending') : 'none'}
    >
      <button
        type="button"
        onClick={() => onSort(id)}
        className={clsx(
          'inline-flex items-center gap-1 text-left hover:text-ink',
          active && 'text-ink',
        )}
      >
        {label}
        {active && <Icon className="size-3" aria-hidden />}
      </button>
    </th>
  )
}

/** プロジェクトが変わったら状態を作り直すように, プロジェクトごとに描き分ける */
export function ProjectRunsPage() {
  const { projectId = '' } = useParams()
  return <RunsPage key={projectId} projectId={projectId} />
}

function RunsPage({ projectId }: { projectId: string }) {
  const short = useShortPath()
  const { embedded, project: problemId } = useStage()
  const project = useProject(projectId)
  const runs = useRuns(projectId)
  const readiness = useReadiness(projectId)
  const nextPath = useNextPath(problemId)
  const notes = useNotes(projectId)
  const saveNote = useSaveNote(projectId)
  const navigate = useNavigate()
  const [params, setParams] = useSearchParams()

  // 絞り込みと並べ替えも URL に残し, 詳細を開いて戻っても同じ一覧にする
  // (q: 文字, status: 状態, star: 星だけ, tag: タグ, sort と desc: 並べ替え)
  const update = (patch: Record<string, string | null>) =>
    setParams(
      (current) => {
        const next = new URLSearchParams(current)
        for (const [key, value] of Object.entries(patch)) {
          if (value === null || value === '') next.delete(key)
          else next.set(key, value)
        }
        return next
      },
      { replace: true },
    )
  // 検索の文字は入力欄で持ち, 打ち終えてから URL に書く (打つたびに URL を
  // 書き換えると, 入力の位置や変換中の文字が崩れるため). 戻るなどで URL が
  // 変わった場合は入力欄を合わせる
  const urlQuery = params.get('q') ?? ''
  const [query, setQueryText] = useState(urlQuery)
  const [seenQuery, setSeenQuery] = useState(urlQuery)
  if (seenQuery !== urlQuery) {
    setSeenQuery(urlQuery)
    setQueryText(urlQuery)
  }
  const setQuery = (value: string) => setQueryText(value)
  useEffect(() => {
    if (query === urlQuery) return
    const timer = window.setTimeout(() => {
      setSeenQuery(query)
      update({ q: query })
    }, 400)
    return () => window.clearTimeout(timer)
  })
  const statusParam = params.get('status')
  const status: RunStatus | 'all' = STATUS_FILTERS.some((item) => item === statusParam)
    ? (statusParam as RunStatus)
    : 'all'
  const setStatus = (value: RunStatus | 'all') => update({ status: value === 'all' ? null : value })
  const starredOnly = params.get('star') === '1'
  const setStarredOnly = (change: (value: boolean) => boolean) =>
    update({ star: change(starredOnly) ? '1' : null })
  const tag = params.get('tag')
  const setTag = (change: (value: string | null) => string | null) => update({ tag: change(tag) })
  const guardParam = params.get('guard')
  const guardFilter = GUARD_FILTERS.find((item) => item === guardParam) ?? null
  const setGuardFilter = (value: GuardCheck['state'] | null) => update({ guard: value })

  // 比較に選んだ実験は URL に残し, 比較から戻っても選んだままにする
  // 読み込んだ後は, 一覧に無い ID と重複を除外
  const known = runs.data ? new Set(runs.data.map((run) => run.id)) : null
  const selected = [...new Set(params.getAll('sel'))].filter((id) => !known || known.has(id))
  const setSelected = (ids: string[]) => {
    // 絞り込みと並べ替えの値は残し, 選んだ実験だけを置き換える
    const next = new URLSearchParams(params)
    next.delete('sel')
    for (const id of ids) next.append('sel', id)
    setParams(next, { replace: true })
  }

  const all = useMemo(() => runs.data ?? [], [runs.data])
  // テスト用の評価の列と, 並べる列 (URL の ev. 選んでいなければ先頭の列)
  const evaluationColumns = useMemo(() => collectColumns(all.map((run) => run.evaluations)), [all])
  const requestedColumns = params.getAll('ev')
  // 問題の設定で選んだ指標 (判定が比べた指標). その列は表の左の方 (実験の名前のすぐ右) に置く.
  // 表は横に長く, 右の端の列は流さないと見えないため
  const metrics = useMemo(() => problemMetrics(all), [all])
  const shownColumns = chooseColumns(evaluationColumns, requestedColumns, MAX_LIST_COLUMNS, metrics)
  const leadColumns = shownColumns.filter((column) => metrics.has(column.column))
  const restColumns = shownColumns.filter((column) => !metrics.has(column.column))
  // 日本語の名前が同じ列は, 見出しに評価の名前を添えて見分ける
  const sameLabel = sameLabelKeys(shownColumns)
  const setShownColumns = (keys: string[]) => {
    const next = new URLSearchParams(params)
    next.delete('ev')
    // 全て外した場合は, 並べない目印を残す (先頭の列に戻さないため)
    for (const key of keys.length > 0 ? keys : [NO_COLUMNS]) next.append('ev', key)
    setParams(next, { replace: true })
  }
  // 並べている評価の列 (並べていない列の並べ替えは捨てる. 何で並んでいるか分かるように)
  // (@ の付かない古い列の名前は, 今の列の名前に読み替える)
  const findShownColumn = (key: string): EvaluationColumn | undefined =>
    key.startsWith(EVALUATION_SORT_PREFIX)
      ? findColumn(shownColumns, key.slice(EVALUATION_SORT_PREFIX.length))
      : undefined
  const hasGuard = all.some((run) => run.evaluations?.guard)
  // 使ったモデルの定義の名前 (同じ名前で中身の違う定義は sha256 の先頭で見分ける)
  const hasModel = all.some((run) => run.model)
  const labelOfModel = modelLabels(all.map((run) => run.model))
  const noticed = all.filter((run) => run.evaluations?.notice)
  // <列><比べ方><数> の語は評価の値で, 他の語は文字で絞り込む
  const { filters, words, unresolved } = parseValueFilters(query, evaluationColumns)

  const sortParam = params.get('sort') ?? ''
  const sortColumn = findShownColumn(sortParam)
  const sortKey: SortKey = SORT_KEYS.includes(sortParam as FixedSortKey)
    ? (sortParam as SortKey)
    : sortColumn
      ? `${EVALUATION_SORT_PREFIX}${sortColumn.key}`
      : 'started'
  const sortDesc = params.get('desc') !== '0'
  const sort = { key: sortKey, desc: sortDesc }
  const setSort = (
    change: (previous: { key: SortKey; desc: boolean }) => { key: SortKey; desc: boolean },
  ) => {
    const next = change(sort)
    update({ sort: next.key === 'started' ? null : next.key, desc: next.desc ? null : '0' })
  }
  // 実験の元にした default のうち一番多いもの (違う default が 2 種類以上の
  // 場合だけ. 違うものに目印を付ける)
  const commonDefault = useMemo(() => mostCommonDefault(all), [all])
  const latest = useMemo(
    () =>
      all.reduce<RunSummary | undefined>(
        (newest, run) =>
          !newest || new Date(run.started_at) > new Date(newest.started_at) ? run : newest,
        undefined,
      ),
    [all],
  )
  const best = useMemo(() => chooseBest(all, latest), [all, latest])
  const bestRun = best.run

  // 絞り込みと並べ替え (URL の値から求めるので, 毎回計算する. 軽い計算)
  const visible = (() => {
    const filtered = all.filter((run) => {
      if (status !== 'all' && run.status !== status) return false
      if (guardFilter && run.evaluations?.guard?.state !== guardFilter) return false
      if (!matchesValueFilters(run.evaluations, filters)) return false
      const note = notes.data?.[run.id]
      if (starredOnly && !note?.starred) return false
      if (tag && !note?.tags.includes(tag)) return false
      // メモとタグの文字でも絞り込めるように対象に追加
      const text = [
        run.id,
        // 項目の名前 (学習率: 0.001) とキーの形 (lr=0.001) のどちらでも探せるようにする
        ...summarizeDiff(run.diff).flatMap((item) => [item.text, item.raw]),
        otherDefault(run, commonDefault) ?? '',
        run.model ? (labelOfModel.get(modelKey(run.model)) ?? '') : '',
        note?.note ?? '',
        runTitle(run, all, note)?.text ?? '',
        ...(note?.tags ?? []),
      ]
        .join(' ')
        .toLowerCase()
      return words.every((word) => text.includes(word))
    })
    return [...filtered].sort((a, b) =>
      compareValues(sortValue(a, sortKey), sortValue(b, sortKey), sortDesc),
    )
  })()

  // 今ある実験に書かれたタグの一覧と星の数 (消えた実験のメモは数えない)
  const { allTags, starredCount } = useMemo(() => {
    const present = all.flatMap((run) => {
      const note = notes.data?.[run.id]
      return note ? [note] : []
    })
    // タグは使った実験の数が多い順 (同じなら数字を数として並べる)
    const tagCounts = new Map<string, number>()
    for (const note of present) {
      for (const item of note.tags) tagCounts.set(item, (tagCounts.get(item) ?? 0) + 1)
    }
    return {
      allTags: [...tagCounts.entries()]
        .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0], 'ja', { numeric: true }))
        .map(([item, count]) => ({ tag: item, count })),
      starredCount: present.filter((note) => note.starred).length,
    }
  }, [all, notes.data])
  // 絞り込み中のタグは, そのタグが無くなっても外せるように一覧に残す
  const [showAllTags, setShowAllTags] = useState(false)
  const TAG_LIMIT = 12
  const tagChips =
    tag && !allTags.some((item) => item.tag === tag) ? [...allTags, { tag, count: 0 }] : allTags
  const shownTags = showAllTags
    ? tagChips
    : tagChips.filter((item, index) => index < TAG_LIMIT || item.tag === tag)

  const counts = useMemo(() => {
    const result: Record<string, number> = { all: all.length }
    for (const run of all) result[run.status] = (result[run.status] ?? 0) + 1
    return result
  }, [all])
  const guardCounts = useMemo(() => {
    const result: Partial<Record<GuardCheck['state'], number>> = {}
    for (const run of all) {
      const state = run.evaluations?.guard?.state
      if (state) result[state] = (result[state] ?? 0) + 1
    }
    return result
  }, [all])

  // 絞り込みの欄とチップは, 実験が多いときか, 絞り込んでいるときだけ出す (絞り込んだまま
  // 欄を隠すと, 外せなくなるため)
  // 絞り込んでいるか (URL か入力欄に条件がある). 絞り込みは ③ にたたむので, ① の表の上にも
  // 絞り込んでいることと外すボタンを出す (たたんだまま表が欠けて見えないように)
  const filtering =
    query !== '' || status !== 'all' || guardFilter !== null || starredOnly || tag !== null
  const showFilters = all.length >= FILTER_MIN_RUNS || filtering
  // たたんだ「詳しく見る」の見出しの行に, 中に何があるかを出す
  const moreSummary = [
    showFilters ? '絞り込み' : null,
    evaluationColumns.length > 0 ? '評価の列' : null,
    'プロジェクトの場所',
    '分析と追加の依存の画面',
  ]
    .filter(Boolean)
    .join('、')
  const clearFilters = () => {
    setQueryText('')
    setSeenQuery('')
    update({ q: null, status: null, guard: null, star: null, tag: null })
  }

  if (project.error) {
    return (
      <>
        <PageHeader breadcrumb={<StageCrumbs />} title="プロジェクトを開けません" />
        <ErrorBox error={project.error} live={false}>
          <Link to="/" className="mt-1 inline-block text-accent-text hover:underline">
            プロジェクトの一覧に戻る
          </Link>
        </ErrorBox>
      </>
    )
  }

  const visibleIds = new Set(visible.map((run) => run.id))
  // 当たりとして数えたクラスは, 並んでいる名前が同じ実験の中で違うときだけ出す
  const mixed = mixedPositives(visible)
  // 値の単位も同じ. ただしベストを選ばないときは, 絞り込んで隠れた実験も入れて理由を残す
  const compared = all.filter(
    (run) => visibleIds.has(run.id) || (best.mixed && run.name === best.name),
  )
  const targets = mixedUnits(compared, 'target', all)
  const tests = mixedUnits(compared, 'test')
  const targetLabels = unitLabels(targets)
  const testLabels = unitLabels(tests)
  // 検証用の値の単位の知らせ (TargetNote) は, テスト用のずれの単位にも触れる
  const onlyTests = [...tests].filter(([name]) => !targets.has(name)).map(([, mix]) => mix)
  const hiddenSelected = selected.filter((id) => !visibleIds.has(id)).length

  const totalTime = all.reduce((sum, run) => sum + (run.duration_sec ?? 0), 0)
  const full = selected.length >= MAX_COMPARE

  // 評価の列は, 初めに押したときに良い順
  const onSort = (key: SortKey) =>
    setSort((previous) => ({
      key,
      desc: previous.key === key ? !previous.desc : initialDesc(findShownColumn(key)),
    }))

  const toggle = (id: string) =>
    setSelected(
      selected.includes(id)
        ? selected.filter((item) => item !== id)
        : full
          ? selected
          : [...selected, id],
    )

  const compare = () => {
    // 選んだ評価の列も比較に引き継ぐ
    const next = new URLSearchParams()
    for (const id of selected) next.append('run', id)
    for (const key of requestedColumns) next.append('ev', key)
    navigate(`/projects/${projectId}/compare?${next.toString()}`)
  }

  // 学習を起動する画面へのリンク. 緑にするのは, 次にすることが学習の起動のときだけ (緑のボタンは
  // 1 画面に 1 つで, 実験があれば次は結果を読むことのため). ML-Studio の下で問題を選んでいる間は
  // 進捗の次にすることがこのプロジェクトの起動の画面か, 単独では準備が済んでいて実験が無いかで決める
  const launchPrimary =
    embedded && problemId !== null
      ? nextPath === `/projects/${projectId}/launch`
      : readiness.data?.ready === true && runs.data?.length === 0
  const launchClass = launchPrimary ? PRIMARY_LINK_CLASS : LINK_CLASS

  return (
    <>
      <PageHeader
        breadcrumb={<StageCrumbs />}
        title={project.data?.name ?? projectId}
        subtitle="モデルを学習し、取っておいたデータで当たり具合を測る。"
        actions={
          <Link to={`/projects/${projectId}/launch`} className={launchClass}>
            <Play className="size-4" aria-hidden />
            学習を起動
          </Link>
        }
      />

      <div className="flex flex-wrap items-start gap-6">
        <div className="flex min-w-0 flex-[999_1_560px] flex-col gap-4">
          <RunningJobs projectId={projectId} />
          <ReadinessCard projectId={projectId} />

          <Card
            title={
              <span className="flex items-baseline gap-2">
                これまでの学習
                {all.length > 0 && (
                  <span className="tabular-nums text-[15px] font-normal text-ink-2">
                    {all.length} 件
                  </span>
                )}
              </span>
            }
            name="これまでの学習"
            actions={
              all.length > 1 && (
                <>
                  {selected.length > 0 && (
                    <Button variant="ghost" onClick={() => setSelected([])}>
                      選択を解除
                    </Button>
                  )}
                  <Button
                    icon={GitCompareArrows}
                    disabled={selected.length < 2}
                    onClick={compare}
                    title={selected.length < 2 ? '2 つ以上の実験を選んでください' : undefined}
                  >
                    比較 {selected.length > 0 && `(${selected.length})`}
                  </Button>
                </>
              )
            }
          >
            {all.length > 0 && (
              <>
                {filtering && (
                  <p className="mb-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-sm text-ink-2">
                    <span>
                      絞り込んでいます ({visible.length} / {all.length} 件)。
                    </span>
                    <Button variant="ghost" onClick={clearFilters}>
                      絞り込みを外す
                    </Button>
                  </p>
                )}
                {hiddenSelected > 0 && (
                  <p className="mb-2 text-xs text-ink-3">
                    比較に選んだ実験のうち {hiddenSelected} 件は絞り込みで隠れています。
                  </p>
                )}
                {full && (
                  <p className="mb-2 text-xs text-ink-3">
                    比較できるのは {MAX_COMPARE} つまでです。他を選ぶには選択を外してください。
                  </p>
                )}
              </>
            )}
            {runs.isPending && <Spinner />}
            {runs.error && <ErrorBox error={runs.error} live={false} />}
            {runs.data?.length === 0 && (
              <EmptyState icon={FlaskConical} title="まだ学習していません。" level={3}>
                学習を始めると、ここに並びます。
              </EmptyState>
            )}

            {mixed.size > 0 && (
              <div className="mb-2">
                <PositiveNote />
              </div>
            )}
            {targets.size > 0 && (
              <div className="mb-2 space-y-2">
                <TargetNote mixes={targets} runs={compared} best={best} />
              </div>
            )}
            {onlyTests.length > 0 && (
              <div className="mb-2">
                <UnitNote mixes={onlyTests} />
              </div>
            )}
            {visible.length > 0 && (
              // relative: 表の中の sr-only (position: absolute) の基準をこの枠にする.
              // 無いと, 中の要素が枠の外を基準に置かれて枠からはみ出し, ページの横幅を広げる
              <div className="relative overflow-x-auto rounded-xl border border-line bg-surface">
                <table
                  className="w-full text-sm"
                  style={{
                    minWidth:
                      1000 +
                      shownColumns.length * 120 +
                      (hasGuard ? 120 : 0) +
                      (hasModel ? 140 : 0),
                  }}
                >
                  <thead className="border-b border-line bg-surface-2/50 text-left text-xs text-ink-3">
                    <tr>
                      <th className="px-3 py-2 font-medium">学習の評価</th>
                      <th className="w-10 px-3 py-2">
                        <span className="sr-only">比較に選ぶ</span>
                      </th>
                      <th className="w-8 py-2">
                        <span className="sr-only">星</span>
                      </th>
                      <th className="px-3 py-2 font-medium">状態</th>
                      <SortHeader label="実験" id="started" sort={sort} onSort={onSort} />
                      {leadColumns.map((column) => (
                        <SortHeader
                          key={column.key}
                          label={
                            <ColumnLabel
                              column={column}
                              withEvaluation={sameLabel.has(column.key)}
                              note="問題の指標 (テスト用)"
                            />
                          }
                          id={`${EVALUATION_SORT_PREFIX}${column.key}`}
                          sort={sort}
                          onSort={onSort}
                          className="text-right"
                        />
                      ))}
                      {hasModel && <th className="px-3 py-2 font-medium">モデルの定義</th>}
                      <th className="px-3 py-2 font-medium">既定との違い</th>
                      <SortHeader
                        label="エポック"
                        id="epochs"
                        sort={sort}
                        onSort={onSort}
                        className="text-right"
                      />
                      <SortHeader
                        label="ベスト"
                        id="best"
                        sort={sort}
                        onSort={onSort}
                        className="text-right"
                      />
                      <SortHeader
                        label="学習時間"
                        id="duration"
                        sort={sort}
                        onSort={onSort}
                        className="text-right"
                      />
                      {hasGuard && <th className="px-3 py-2 font-medium">ガードレール指標</th>}
                      {restColumns.map((column) => (
                        <SortHeader
                          key={column.key}
                          label={
                            <ColumnLabel
                              column={column}
                              withEvaluation={sameLabel.has(column.key)}
                            />
                          }
                          id={`${EVALUATION_SORT_PREFIX}${column.key}`}
                          sort={sort}
                          onSort={onSort}
                          className="text-right"
                        />
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {visible.map((run) => (
                      <RunRow
                        key={run.id}
                        run={run}
                        commonDefault={commonDefault}
                        note={notes.data?.[run.id]}
                        title={runTitle(run, all, notes.data?.[run.id])}
                        onSaveNote={(note) => saveNote.mutate({ runId: run.id, note })}
                        projectId={projectId}
                        checked={selected.includes(run.id)}
                        disabled={!selected.includes(run.id) && full}
                        isBest={
                          bestRun?.best != null &&
                          run.name === bestRun.name &&
                          run.best?.monitor === bestRun.best.monitor &&
                          run.best.value === bestRun.best.value
                        }
                        onToggle={() => toggle(run.id)}
                        mixed={mixed.has(run.name)}
                        targetUnit={targetLabels.get(run)}
                        testUnit={testLabels.get(run)}
                        hasGuard={hasGuard}
                        modelLabel={
                          hasModel
                            ? run.model
                              ? (labelOfModel.get(modelKey(run.model)) ?? '')
                              : ''
                            : null
                        }
                        leadColumns={leadColumns}
                        columns={restColumns}
                      />
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            {all.length > 0 && visible.length === 0 && (
              <p className="py-10 text-center text-sm text-ink-3">条件に合う実験はありません。</p>
            )}
          </Card>

          {/* ③ 詳しく見る欄. 絞り込み, 評価の列の選び, 場所, 分析と追加の依存の画面は見るだけなので
              たたんで置く. URL で絞り込んでいるときは, 行き先が欄の中なので開いて始める.
              学習の設定は学習の起動の画面の「調整する」で変えるので, この画面に ② は無い.
              key は URL の絞り込みで替えない (打つたびに作り直すと入力欄の focus を失うため.
              同じ画面で絞り込みの URL に移ったときは, ① の「絞り込みを外す」で外せる) */}
          <Fold
            key={`fold:${projectId}`}
            title="詳しく見る"
            summary={moreSummary}
            defaultOpen={filtering}
          >
            <div className="flex flex-col gap-6">
              {(showFilters || evaluationColumns.length > 0 || noticed.length > 0) && (
                <section aria-labelledby={`${projectId}-filters`}>
                  <h3 id={`${projectId}-filters`} className="mb-3 text-[15px] font-bold">
                    {showFilters ? '実験の絞り込みと評価の列' : '評価の列'}
                  </h3>
                  {showFilters && (
                    <div className="mb-3 flex flex-wrap items-center gap-3">
                      <div className="relative min-w-56 flex-1">
                        <Search
                          className="absolute top-2.5 left-2.5 size-4 text-ink-3"
                          aria-hidden
                        />
                        <input
                          value={query}
                          onChange={(event) => setQuery(event.target.value)}
                          aria-label="実験を絞り込む"
                          placeholder={
                            (hasModel ? '名前、モデルの定義、' : '名前、') +
                            (evaluationColumns.length > 0
                              ? '既定との違い、評価の値で絞り込む (例: 学習率, accuracy>=0.9)'
                              : '既定との違いで絞り込む (例: 学習率)')
                          }
                          className="h-9 w-full rounded-lg border border-line bg-surface pr-3 pl-8 text-sm outline-none focus:border-accent"
                        />
                      </div>
                      <div
                        className="flex flex-wrap gap-1"
                        role="group"
                        aria-label="状態で絞り込む"
                      >
                        {/* 選んでいる状態は, 実験が無くなっても出す (何で絞り込んでいるか分かるように) */}
                        {STATUS_FILTERS.filter(
                          (item) => item === 'all' || counts[item] || item === status,
                        ).map((item) => (
                          <button
                            key={item}
                            type="button"
                            onClick={() => setStatus(item)}
                            aria-pressed={status === item}
                            className={clsx(
                              'rounded-full border px-3 py-1 text-xs font-medium transition-colors',
                              status === item
                                ? 'border-accent bg-accent-soft text-accent-text'
                                : 'border-line text-ink-2 hover:bg-surface-2',
                            )}
                          >
                            {filterLabel(item)}{' '}
                            <span className="tabular-nums">{counts[item] ?? 0}</span>
                          </button>
                        ))}
                      </div>
                    </div>
                  )}
                  {((showFilters && (hasGuard || guardFilter)) || evaluationColumns.length > 0) && (
                    <div className="mb-3 flex flex-wrap items-center gap-3">
                      {showFilters && (hasGuard || guardFilter) && (
                        <div
                          className="flex flex-wrap gap-1"
                          role="group"
                          aria-label="ガードレール指標で絞り込む"
                        >
                          <span className="self-center text-xs text-ink-3">ガードレール指標:</span>
                          {GUARD_FILTERS.filter(
                            (item) => guardCounts[item] || item === guardFilter,
                          ).map((item) => (
                            <button
                              key={item}
                              type="button"
                              onClick={() => setGuardFilter(guardFilter === item ? null : item)}
                              aria-pressed={guardFilter === item}
                              className={clsx(
                                'rounded-full border px-3 py-1 text-xs font-medium transition-colors',
                                guardFilter === item
                                  ? 'border-accent bg-accent-soft text-accent-text'
                                  : 'border-line text-ink-2 hover:bg-surface-2',
                              )}
                            >
                              {GUARD_LABELS[item]}{' '}
                              <span className="tabular-nums">{guardCounts[item] ?? 0}</span>
                            </button>
                          ))}
                        </div>
                      )}
                      {evaluationColumns.length > 0 && (
                        <div className="ml-auto">
                          <EvaluationColumnPicker
                            columns={evaluationColumns}
                            chosen={shownColumns}
                            limit={MAX_LIST_COLUMNS}
                            onChange={setShownColumns}
                          />
                        </div>
                      )}
                    </div>
                  )}
                  {unresolved.length > 0 && (
                    <p className="mb-2 text-xs text-ink-3">
                      {unresolved.join('、')} の列が無いか、2 つ以上の評価にあるので、
                      文字で絞り込んでいます。値で絞り込むには「評価の列」の名前 (評価の名前:列)
                      で書いてください。
                    </p>
                  )}
                  {noticed.length > 0 && (
                    <details className="mb-2 text-xs text-ink-3">
                      <summary className="cursor-pointer">
                        評価の一部を出せない実験が {noticed.length} 件あります
                        (開くと実験ごとの理由)
                      </summary>
                      <ul className="mt-1 space-y-0.5 pl-4">
                        {noticed.map((run) => (
                          <li key={run.id} className="break-all">
                            <span className="font-mono">{run.id}</span>: {run.evaluations?.notice}
                          </li>
                        ))}
                      </ul>
                    </details>
                  )}
                  {showFilters && (tagChips.length > 0 || starredCount > 0 || starredOnly) && (
                    <div
                      className="mb-3 flex flex-wrap items-center gap-1"
                      role="group"
                      aria-label="星とタグで絞り込む"
                    >
                      {(starredCount > 0 || starredOnly) && (
                        <button
                          type="button"
                          onClick={() => setStarredOnly((value) => !value)}
                          aria-pressed={starredOnly}
                          className={clsx(
                            'rounded-full border px-3 py-1 text-xs font-medium',
                            starredOnly
                              ? 'border-accent bg-accent-soft text-accent-text'
                              : 'border-line text-ink-2 hover:bg-surface-2',
                          )}
                        >
                          <span aria-hidden>★ </span>星付き{' '}
                          <span className="tabular-nums">{starredCount}</span>
                        </button>
                      )}
                      {shownTags.map(({ tag: item, count }) => (
                        <button
                          key={item}
                          type="button"
                          onClick={() => setTag((current) => (current === item ? null : item))}
                          aria-pressed={tag === item}
                          className={clsx(
                            'rounded-full border px-3 py-1 text-xs',
                            tag === item
                              ? 'border-accent bg-accent-soft text-accent-text'
                              : 'border-line text-ink-2 hover:bg-surface-2',
                          )}
                        >
                          <span aria-hidden># </span>
                          <span
                            className="inline-block max-w-40 truncate align-bottom"
                            title={item}
                          >
                            {item}
                          </span>{' '}
                          <span className="tabular-nums text-ink-3">{count}</span>
                        </button>
                      ))}
                      {tagChips.length > TAG_LIMIT && (
                        <button
                          type="button"
                          onClick={() => setShowAllTags((value) => !value)}
                          className="px-2 py-1 text-xs text-accent-text hover:underline"
                        >
                          {showAllTags ? 'たたむ' : `他 ${tagChips.length - shownTags.length} 個`}
                        </button>
                      )}
                    </div>
                  )}
                </section>
              )}
              <section
                aria-labelledby={`${projectId}-place`}
                className="flex flex-col gap-1.5 text-[15px]"
              >
                <h3 id={`${projectId}-place`} className="text-[15px] font-bold">
                  プロジェクトの場所
                </h3>
                {project.data ? (
                  <>
                    <p
                      className="font-mono text-[13px] break-all text-ink-3"
                      title={project.data.path}
                    >
                      {short(project.data.path)}
                    </p>
                    {project.data.output_dirs.length > 0 && (
                      <p className="text-[13px] break-all text-ink-3">
                        出力先: {project.data.output_dirs.map((dir) => short(dir)).join('、')}
                      </p>
                    )}
                  </>
                ) : (
                  <p className="text-[13px] text-ink-3">読み込み中</p>
                )}
              </section>
              <section aria-labelledby={`${projectId}-tools`} className="flex flex-col gap-2">
                <h3 id={`${projectId}-tools`} className="text-[15px] font-bold">
                  分析と追加の依存の画面
                </h3>
                <div className="flex flex-wrap gap-2">
                  <Link to={`/projects/${projectId}/analysis`} className={LINK_CLASS}>
                    <ChartScatter className="size-4" aria-hidden />
                    分析
                  </Link>
                  <Link to={`/projects/${projectId}/requirements`} className={LINK_CLASS}>
                    <PackageCheck className="size-4" aria-hidden />
                    追加の依存
                  </Link>
                </div>
              </section>
            </div>
          </Fold>
        </div>

        <aside
          aria-label="このプロジェクトの要点"
          className="flex min-w-0 flex-[1_1_260px] flex-col gap-5 text-[15px]"
        >
          <div className="flex flex-col gap-1.5">
            <h2 className="text-[15px] font-bold">これまでの結果</h2>
            {all.length === 0 ? (
              <p className="text-ink-2">まだありません。</p>
            ) : (
              <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1">
                <dt className="text-ink-2">実験</dt>
                <dd className="tabular-nums">
                  {all.length} 件 (完了 {counts.completed ?? 0})
                </dd>
                <dt className="text-ink-2">ベスト</dt>
                <dd className="min-w-0">
                  {best.mixed ? (
                    <>
                      選んでいません{' '}
                      <span className="text-[13px] text-ink-3">
                        (実験によって検証用の値の単位が違うため)
                      </span>
                    </>
                  ) : bestRun?.best ? (
                    <>
                      <span className="tabular-nums font-medium">
                        {formatMetric(bestRun.best.value)}
                      </span>{' '}
                      <span
                        className="text-[13px] text-ink-3"
                        title={`記録の名前: ${bestRun.best.monitor}`}
                      >
                        {metricText(bestRun.best.monitor)} ({bestRun.name})
                      </span>
                      {best.unknown > 0 && (
                        <span className="block text-[13px] text-ink-3">
                          検証用の値の単位が分からない実験 {best.unknown} 件を除いて選びました。
                        </span>
                      )}
                    </>
                  ) : (
                    '-'
                  )}
                </dd>
                {/* 数だけでは良いか悪いかが分からないので, その実験の判定を添える. 狭い欄で
                    バッジがはみ出さないよう, 2 つの列にまたがる行に置く */}
                {bestRun?.best && bestRun.verdict && !notRecorded(bestRun.verdict) && (
                  <>
                    <dt className="sr-only">ベストの実験の判定</dt>
                    <dd className="col-span-2">
                      <RunVerdict verdict={bestRun.verdict} />
                    </dd>
                  </>
                )}
                <dt className="text-ink-2">最新</dt>
                <dd>{latest ? formatRelative(latest.started_at) : '-'}</dd>
                <dt className="text-ink-2">学習時間の合計</dt>
                <dd className="tabular-nums">{formatDuration(totalTime)}</dd>
              </dl>
            )}
          </div>
        </aside>
      </div>
    </>
  )
}

function RunRow({
  run,
  commonDefault,
  note,
  title,
  onSaveNote,
  projectId,
  checked,
  disabled,
  isBest,
  onToggle,
  mixed,
  targetUnit,
  testUnit,
  hasGuard,
  modelLabel,
  leadColumns,
  columns,
}: {
  run: RunSummary
  /** 一覧で一番多い default (目印を付けない場合は null) */
  commonDefault: string | null
  note: RunNote | undefined
  /** 付けた名前か名前の案 (どちらも無ければ null) */
  title: { text: string; suggested: boolean } | null
  onSaveNote: (note: RunNote) => void
  projectId: string
  checked: boolean
  disabled: boolean
  isBest: boolean
  onToggle: () => void
  /** 名前が同じで, 当たりとして数えたクラスの違う実験が並んでいるか */
  mixed: boolean
  /**
   * 検証用の値の単位の名前 (分からなければ null). 名前が同じ実験の中に比べられない実験が
   * 無ければ undefined
   */
  targetUnit: string | null | undefined
  /** テスト用のずれの単位の名前 (決まりは targetUnit と同じ) */
  testUnit: string | null | undefined
  /** 守る指標の列を出すか */
  hasGuard: boolean
  /** モデルの定義の名前. 列を出さない場合は null, 記録の無い実験は空 */
  modelLabel: string | null
  /** 実験の名前のすぐ右に並べる評価の列 (問題の設定で選んだ指標) */
  leadColumns: EvaluationColumn[]
  /** 右の端に並べる評価の列 */
  columns: EvaluationColumn[]
}) {
  const diff = summarizeDiff(run.diff)
  // 一覧で一番多い default と違う default を元にした実験は, 差分の基準が
  // 違うことを示す
  const otherBase = otherDefault(run, commonDefault)
  const progress = run.progress
  return (
    <tr
      className={clsx(
        'border-b border-line last:border-b-0 hover:bg-surface-2/60',
        checked && 'bg-accent-soft/60',
      )}
    >
      <td className="px-3 py-2.5">
        {!run.verdict ? (
          // 完了していない実験は判定を求めない
          <NoVerdict label="判定なし" />
        ) : notRecorded(run.verdict) ? (
          // 判定に使う評価を書かない実験は, 灰のバッジで一覧を埋めない
          <NoVerdict label="評価の記録がありません" />
        ) : (
          <RunVerdict verdict={run.verdict} />
        )}
      </td>
      <td className="px-3 py-2.5">
        <input
          type="checkbox"
          checked={checked}
          disabled={disabled}
          onChange={onToggle}
          aria-label={`${run.id} を比較に選ぶ`}
          className="size-4 accent-[var(--accent)]"
        />
      </td>
      <td className="py-2.5">
        <StarButton
          starred={note?.starred ?? false}
          onToggle={() =>
            onSaveNote({
              title: note?.title ?? '',
              note: note?.note ?? '',
              tags: note?.tags ?? [],
              starred: !(note?.starred ?? false),
            })
          }
          label={`${run.id} に星を付ける`}
        />
      </td>
      <td className="px-3 py-2.5">
        <StatusBadge status={run.status} />
      </td>
      <td className="px-3 py-2.5">
        <Link
          to={`/projects/${projectId}/runs/${encodeRunId(run.id)}`}
          className="font-medium text-ink hover:text-accent-text"
        >
          {title?.text ?? run.name}
        </Link>
        {title?.suggested && (
          <span className="ml-1.5 text-xs text-ink-3" title="前の実験との違いから作った名前の案">
            (名前の案)
          </span>
        )}
        <div className="tabular-nums text-xs text-ink-3">
          {title && <>{run.name} · </>}
          {formatDateTime(run.started_at)}
        </div>
        {mixed && <PositiveBadge evaluations={run.evaluations} />}
        {testUnit !== undefined && <UnitBadge unit={testUnit} />}
        {note && (note.tags.length > 0 || note.note) && (
          <div className="mt-0.5 flex max-w-72 flex-wrap items-center gap-1">
            {note.tags.slice(0, 3).map((item) => (
              <span
                key={item}
                className="rounded-full bg-accent-soft px-1.5 text-[11px] text-accent-text"
              >
                <span aria-hidden># </span>
                {item}
              </span>
            ))}
            {note.tags.length > 3 && (
              <span className="text-[11px] text-ink-3" title={note.tags.slice(3).join('、')}>
                +{note.tags.length - 3}
              </span>
            )}
            {note.note && (
              <span className="truncate text-[11px] text-ink-3" title={note.note}>
                {note.note}
              </span>
            )}
          </div>
        )}
        {run.error && (
          <div className="max-w-72 truncate text-xs text-critical-text" title={run.error}>
            {run.error}
          </div>
        )}
      </td>
      {leadColumns.map((column) => (
        <td key={column.key} className="tabular-nums px-3 py-2.5 text-right whitespace-nowrap">
          <EvaluationCell value={findValue(run.evaluations, column.key)} />
        </td>
      ))}
      {modelLabel !== null && (
        <td className="max-w-48 px-3 py-2.5">
          {modelLabel ? (
            <span
              className="font-mono text-xs break-all text-ink-2"
              title={run.model ? `定義: ${run.model.path}` : undefined}
            >
              {modelLabel}
            </span>
          ) : (
            <span className="text-xs text-ink-3">-</span>
          )}
        </td>
      )}
      <td className="max-w-80 px-3 py-2.5">
        <div className="flex flex-wrap gap-1">
          {otherBase && (
            <span
              className="max-w-full truncate rounded border border-line px-1.5 py-0.5 font-mono text-[11px] text-ink-3"
              title={`既定 ${otherBase} との違い`}
            >
              既定: {otherBase.split('/').pop()}
            </span>
          )}
          {/* 項目は名前で出し, キーの形は title に入れる (起動の画面の YAML の欄で探せるように) */}
          {diff.slice(0, 4).map((item) => (
            <span
              key={item.key}
              className="max-w-full truncate rounded bg-surface-2 px-1.5 py-0.5 text-[11px] text-ink-2"
              title={`${item.text}\n${item.raw}`}
            >
              {item.text}
            </span>
          ))}
          {diff.length > 4 && (
            <span
              className="text-[11px] text-ink-3"
              title={diff
                .slice(4)
                .map((item) => `${item.text}\n${item.raw}`)
                .join('\n')}
            >
              +{diff.length - 4}
            </span>
          )}
          {diff.length === 0 && <span className="text-xs text-ink-3">-</span>}
        </div>
      </td>
      <td className="tabular-nums px-3 py-2.5 text-right whitespace-nowrap">
        {run.epochs}
        {run.planned_epochs != null && <span className="text-ink-3"> / {run.planned_epochs}</span>}
        {run.early_stopped_epoch != null && (
          <div className="text-[11px] text-ink-3">Early Stopping</div>
        )}
        {progress && (
          <div className="text-[11px] text-accent-text">エポック {progress.epoch} を学習中</div>
        )}
      </td>
      <td className="tabular-nums px-3 py-2.5 text-right whitespace-nowrap">
        {run.best ? (
          <>
            <div className="flex items-center justify-end gap-1 font-medium">
              {isBest && (
                <Trophy className="size-3.5 text-warning" aria-label="同じ名前の実験のベスト" />
              )}
              {formatMetric(run.best.value)}
            </div>
            <div className="text-[11px] text-ink-3" title={`記録の名前: ${run.best.monitor}`}>
              {metricText(run.best.monitor)} @ {run.best.epoch}
            </div>
            {targetUnit !== undefined && (
              <div className="text-[11px] text-warning-text">{targetUnit ?? '単位は不明'}</div>
            )}
          </>
        ) : (
          <span className="text-ink-3">-</span>
        )}
      </td>
      <td className="tabular-nums px-3 py-2.5 text-right whitespace-nowrap text-ink-2">
        {formatDuration(run.duration_sec)}
      </td>
      {hasGuard && (
        <td className="px-3 py-2.5">
          <GuardBadge guard={run.evaluations?.guard} />
        </td>
      )}
      {columns.map((column) => (
        <td key={column.key} className="tabular-nums px-3 py-2.5 text-right whitespace-nowrap">
          <EvaluationCell value={findValue(run.evaluations, column.key)} />
        </td>
      ))}
    </tr>
  )
}

/** パスの書き方をそろえる (区切りを / にし, 先頭の ./ を除く) */
function normalizePath(path: string): string {
  return path.replace(/\\/g, '/').replace(/^(\.\/)+/, '')
}

/** 実験の元にした default のうち一番多いもの (2 種類以上ある場合だけ) */
function mostCommonDefault(runs: RunSummary[]): string | null {
  const counts = new Map<string, number>()
  for (const run of runs) {
    if (!run.source?.default) continue
    const path = normalizePath(run.source.default)
    counts.set(path, (counts.get(path) ?? 0) + 1)
  }
  if (counts.size < 2) return null
  return [...counts.entries()].sort((a, b) => b[1] - a[1])[0]![0]
}

/** 一番多い default と違う default を元にした実験の, その default */
function otherDefault(run: RunSummary, common: string | null): string | null {
  if (!common || !run.source?.default) return null
  const path = normalizePath(run.source.default)
  return path !== common ? path : null
}
