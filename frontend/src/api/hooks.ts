import { useEffect, useRef, useState } from 'react'

import { useMutation, useQueries, useQuery, useQueryClient } from '@tanstack/react-query'

import { asStageKey, useStage, type StageKey } from '../lib/stage'
import { useDebounced } from '../lib/useDebounced'
import {
  useApi,
  type BatchInfo,
  type EnvironmentJob,
  type EnvironmentThen,
  type EstimateRequest,
  type JobInfo,
  type JobPlace,
  type RunNote,
} from './client'

export const keys = {
  projects: ['projects'] as const,
  recorded: ['problems', 'projects'] as const,
  problemTrainings: ['problems', 'training'] as const,
  problemProjects: ['problems', 'problem'] as const,
  problemProject: (problemId: string) => ['problems', 'problem', problemId] as const,
  partsProgress: (problemId: string) => ['progress', 'parts', problemId] as const,
  /** 部品の進みの読み (ML-Studio の通知の後に頭の ['progress'] で読み直す) */
  progress: (problemId: string) => ['progress', problemId] as const,
  project: (id: string) => ['projects', id] as const,
  runs: (projectId: string) => ['projects', projectId, 'runs'] as const,
  run: (projectId: string, runId: string) => ['projects', projectId, 'run', runId] as const,
  history: (projectId: string, runId: string) => ['projects', projectId, 'history', runId] as const,
  log: (projectId: string, runId: string) => ['projects', projectId, 'log', runId] as const,
  results: (projectId: string, runId: string) => ['projects', projectId, 'results', runId] as const,
  estimate: (projectId: string, runId: string, body: EstimateRequest | null) =>
    ['projects', projectId, 'estimate', runId, body] as const,
  config: (projectId: string, path: string) => ['projects', projectId, 'config', path] as const,
  carried: (projectId: string, path: string, script: string) =>
    ['projects', projectId, 'carried', path, script] as const,
  relaunch: (projectId: string, runId: string) =>
    ['projects', projectId, 'relaunch', runId] as const,
  params: (projectId: string) => ['projects', projectId, 'params'] as const,
  notes: (projectId: string) => ['projects', projectId, 'notes'] as const,
  requirements: (projectId: string) => ['projects', projectId, 'requirements'] as const,
  readiness: (projectId: string) => ['projects', projectId, 'readiness'] as const,
  environment: (projectId: string) => ['projects', projectId, 'environment'] as const,
  requires: (projectId: string, text: string, script: string, defaultConfig: string) =>
    ['projects', projectId, 'requires', script, defaultConfig, text] as const,
  publicModels: (projectId: string, text: string, script: string, defaultConfig: string) =>
    ['projects', projectId, 'public-models', script, defaultConfig, text] as const,
  colab: ['colab'] as const,
  colabPlan: (projectId: string, text: string, script: string, defaultConfig: string) =>
    ['projects', projectId, 'colab-plan', script, defaultConfig, text] as const,
  jobs: ['jobs'] as const,
  batches: ['batches'] as const,
  modelSpecs: (projectId: string, script: string, defaultConfig: string) =>
    ['projects', projectId, 'model-specs', script, defaultConfig] as const,
  job: (jobId: string) => ['jobs', jobId] as const,
  jobOutput: (jobId: string) => ['jobs', jobId, 'output'] as const,
}

// 学習中の表示を更新する間隔 (ミリ秒)
const LIVE_INTERVAL = 1500

export function useProjects() {
  const api = useApi()
  return useQuery({ queryKey: keys.projects, queryFn: api.listProjects })
}

/**
 * プロジェクトの詳細
 *
 * @param fresh - 開いたときにキャッシュが新しくても読み直すか (開いたときの config の一覧で
 *   決めることがある画面のため)
 */
export function useProject(id: string, fresh = false) {
  const api = useApi()
  return useQuery({
    queryKey: keys.project(id),
    queryFn: () => api.getProject(id),
    ...(fresh ? { refetchOnMount: 'always' as const } : {}),
  })
}

export function useRuns(projectId: string) {
  const api = useApi()
  return useQuery({
    queryKey: keys.runs(projectId),
    queryFn: () => api.listRuns(projectId),
    // 学習中の実験がある間だけ, 一定の間隔で読み直す
    refetchInterval: (query) =>
      query.state.data?.some((run) => run.status === 'running') ? LIVE_INTERVAL : false,
  })
}

export function useRun(projectId: string, runId: string, enabled = true) {
  const api = useApi()
  return useQuery({
    queryKey: keys.run(projectId, runId),
    queryFn: () => api.getRun(projectId, runId),
    enabled,
    refetchInterval: (query) => (query.state.data?.status === 'running' ? LIVE_INTERVAL : false),
  })
}

export function useHistory(projectId: string, runId: string, live = false) {
  const api = useApi()
  return useQuery({
    queryKey: keys.history(projectId, runId),
    queryFn: () => api.getHistory(projectId, runId),
    refetchInterval: live ? LIVE_INTERVAL * 2 : false,
  })
}

/** 実験の任意のファイル (task.yaml, evaluations/, samples/). 学習中は見本が増えるので読み直す */
export function useResults(projectId: string, runId: string, live = false) {
  const api = useApi()
  return useQuery({
    queryKey: keys.results(projectId, runId),
    queryFn: () => api.getResults(projectId, runId),
    refetchInterval: live ? LIVE_INTERVAL * 4 : false,
  })
}

/** 複数の実験の評価と見本をまとめて取得する */
export function useResultsList(projectId: string, runIds: string[]) {
  const api = useApi()
  return useQueries({
    queries: runIds.map((runId) => ({
      queryKey: keys.results(projectId, runId),
      queryFn: () => api.getResults(projectId, runId),
    })),
  })
}

/** 記録した軌跡からの方策の見積もり. 要求を決めた (見積もるを押した) ときだけ取得する */
export function usePolicyEstimate(projectId: string, runId: string, body: EstimateRequest | null) {
  const api = useApi()
  return useQuery({
    queryKey: keys.estimate(projectId, runId, body),
    queryFn: () => api.getPolicyEstimate(projectId, runId, body!),
    enabled: body !== null,
  })
}

/** 複数の実験の指標の推移をまとめて取得する. live に含む (学習中の) 実験は一定の間隔で読み直す */
export function useHistories(projectId: string, runIds: string[], live: Set<string> = new Set()) {
  const api = useApi()
  return useQueries({
    queries: runIds.map((runId) => ({
      queryKey: keys.history(projectId, runId),
      queryFn: () => api.getHistory(projectId, runId),
      refetchInterval: live.has(runId) ? LIVE_INTERVAL * 2 : (false as const),
    })),
  })
}

/** 複数の実験の詳細をまとめて取得する. 学習中の実験は画像の一覧なども一定の間隔で読み直す */
export function useRunDetails(projectId: string, runIds: string[]) {
  const api = useApi()
  return useQueries({
    queries: runIds.map((runId) => ({
      queryKey: keys.run(projectId, runId),
      queryFn: () => api.getRun(projectId, runId),
      refetchInterval: (query: { state: { data?: { status: string } } }) =>
        query.state.data?.status === 'running' ? LIVE_INTERVAL : false,
    })),
  })
}

export function useLog(projectId: string, runId: string, enabled: boolean) {
  const api = useApi()
  return useQuery({
    queryKey: keys.log(projectId, runId),
    queryFn: () => api.getLog(projectId, runId),
    enabled,
  })
}

export function useAddProject() {
  const api = useApi()
  const client = useQueryClient()
  const { onProgressChange } = useStage()
  return useMutation({
    mutationFn: api.addProject,
    onSuccess: () => {
      onProgressChange()
      return Promise.all([
        client.invalidateQueries({ queryKey: keys.projects }),
        // ML-Studio で選んだ問題の対応 (登録の ID) も変わる
        client.invalidateQueries({ queryKey: keys.problemProjects }),
      ])
    },
  })
}

/**
 * ML-Studio で選んだ問題が記録したプロジェクトを登録する (登録済みなら同じプロジェクトを返す).
 * 返すのは登録した後に移る先. ML-Studio の中では進捗を読み直し, 次にすることの行き先 (学習の前なら
 * 起動の画面) があればそこ, 無いか読めなければプロジェクトの画面. 単独ではプロジェクトの画面.
 * 移る先は, 問題との対応や一覧を読み直す前に onRegistered に渡す (読み直すと段階の頭がプロジェクト
 * の画面へ移すため)
 */
export function useRegisterProblemProject(
  onRegistered?: (problemId: string, path: string) => void,
) {
  const api = useApi()
  const client = useQueryClient()
  const { onProgressChange, embedded } = useStage()
  return useMutation({
    mutationFn: async (problemId: string) => {
      const project = await api.registerProblemProject(problemId)
      const fallback = `/projects/${project.id}`
      if (!embedded) return fallback
      try {
        const progress = await api.getProgress(problemId)
        return progress.next?.path ?? fallback
      } catch {
        // 進捗を読めなくても登録はできているので, プロジェクトの画面へ移る
        return fallback
      }
    },
    onSuccess: (path, problemId) => {
      onRegistered?.(problemId, path)
      onProgressChange()
      return Promise.all([
        client.invalidateQueries({ queryKey: keys.projects }),
        client.invalidateQueries({ queryKey: keys.problemProjects }),
        client.invalidateQueries({ queryKey: ['progress'] }),
      ])
    },
  })
}

export function useRemoveProject() {
  const api = useApi()
  const client = useQueryClient()
  const { onProgressChange } = useStage()
  return useMutation({
    mutationFn: api.removeProject,
    onSuccess: () => {
      onProgressChange()
      return Promise.all([
        client.invalidateQueries({ queryKey: keys.projects }),
        // ML-Studio で選んだ問題の対応 (登録の ID) も変わる
        client.invalidateQueries({ queryKey: keys.problemProjects }),
      ])
    },
  })
}

export function useMoveProject() {
  const api = useApi()
  const client = useQueryClient()
  const { onProgressChange } = useStage()
  return useMutation({
    mutationFn: ({ id, path }: { id: string; path: string }) => api.moveProject(id, path),
    onSuccess: () => {
      onProgressChange()
      return Promise.all([
        client.invalidateQueries({ queryKey: keys.projects }),
        // ML-Studio で選んだ問題の対応 (登録の ID) も変わる
        client.invalidateQueries({ queryKey: keys.problemProjects }),
      ])
    },
  })
}

/** ML-Pathfinder で書き出した, 登録していないプロジェクト (開いている間だけ読む) */
export function useRecordedProjects(enabled: boolean) {
  const api = useApi()
  return useQuery({ queryKey: keys.recorded, queryFn: api.recordedProjects, enabled })
}

/** ML-Studio で選んだ問題の段ごとの学習の進捗 (選んでいなければ読まない) */
export function usePartsProgress(problemId: string | null) {
  const api = useApi()
  return useQuery({
    queryKey: keys.partsProgress(problemId ?? ''),
    queryFn: () => api.getPartsProgress(problemId ?? ''),
    enabled: problemId !== null,
    // 学習が終わった画面を開くたびに読み直す (前に開いたときの古い進捗で案内しないため)
    refetchOnMount: 'always',
  })
}

/** ML-Studio で選んだ問題と, 記録したプロジェクトとの対応 (選んでいなければ読まない) */
export function useProblemProject(problemId: string | null) {
  const api = useApi()
  return useQuery({
    queryKey: keys.problemProject(problemId ?? ''),
    queryFn: () => api.problemProject(problemId ?? ''),
    enabled: problemId !== null,
  })
}

/**
 * ML-Studio で選んだ問題が, この学習のプロジェクトを記録したものか (判定は 1 か所. 学習の準備のカードと
 * 開いているプロジェクトの食い違いの文が使う)
 *
 * 選んでいないとき, プロジェクトの画面の外 (`projectId` が無い. 問題は読まない), 読み込み中と
 * 読めなかったとき (失敗でも前の値が残るので値は使わない) は null
 */
export function useOwnsProject(projectId: string | undefined): boolean | null {
  const { project } = useStage()
  const problem = useProblemProject(projectId === undefined ? null : project)
  if (project === null || projectId === undefined || problem.isError || !problem.data) return null
  return problem.data.project_id === projectId
}

/**
 * ML-Studio で選んだ問題の進みが blocked のときの, 戻る段階の鍵 (戻れないときは null)
 *
 * 条件と戻る段階は GET /api/progress の state と back をそのまま使う. ML-Studio が onStageChange を
 * 渡していない (単独) ときは読まない. 読めない (404, 422) ときと知らない鍵のときは null
 */
export function useBlockedBack(problemId: string | null): StageKey | null {
  const api = useApi()
  const { onStageChange } = useStage()
  const progress = useQuery({
    queryKey: keys.progress(problemId ?? ''),
    queryFn: () => api.getProgress(problemId ?? ''),
    enabled: problemId !== null && onStageChange !== undefined,
  })
  // 読み直しに失敗したら古い値でボタンを出さない
  if (onStageChange === undefined || progress.isError || progress.data?.state !== 'blocked')
    return null
  return asStageKey(progress.data.back)
}

/**
 * ML-Studio で選んだ問題の次にすることの行き先 (段階の中のパス. 読めないときと無いときは null)
 *
 * GET /api/progress の next.path をそのまま使う. ML-Studio の下でないときは読まない
 */
export function useNextPath(problemId: string | null): string | null {
  const api = useApi()
  const { embedded } = useStage()
  const progress = useQuery({
    queryKey: keys.progress(problemId ?? ''),
    queryFn: () => api.getProgress(problemId ?? ''),
    enabled: problemId !== null && embedded,
  })
  if (!embedded || progress.isError) return null
  return progress.data?.next?.path ?? null
}

/** 問題の設定ごとの学習で監視する指標と向き */
export function useProblemTrainings(enabled: boolean) {
  const api = useApi()
  return useQuery({
    queryKey: keys.problemTrainings,
    queryFn: api.problemTrainings,
    enabled,
    retry: false,
  })
}

export function useScanProjects() {
  const api = useApi()
  return useMutation({ mutationFn: api.scanProjects })
}

export function useConfig(projectId: string, path: string | null) {
  const api = useApi()
  return useQuery({
    queryKey: keys.config(projectId, path ?? ''),
    queryFn: () => api.getConfig(projectId, path ?? ''),
    enabled: path !== null,
    staleTime: 0,
  })
}

/** 前の問題から預かった設定のうち, 選んだファイルの設定に入れるもの. path が null の間は読まない */
export function useCarried(projectId: string, path: string | null, script: string) {
  const api = useApi()
  return useQuery({
    queryKey: keys.carried(projectId, path ?? '', script),
    queryFn: () => api.getCarried(projectId, path ?? '', script),
    enabled: path !== null,
    staleTime: 0,
  })
}

/** 実験と同じ設定でもう一度起動するための設定. runId が null の間は読まない */
export function useRelaunch(projectId: string, runId: string | null) {
  const api = useApi()
  return useQuery({
    queryKey: keys.relaunch(projectId, runId ?? ''),
    queryFn: () => api.getRelaunch(projectId, runId ?? ''),
    enabled: runId !== null,
    // config のファイルを書き換えたらすぐに反映するように, 開くたびに読み直す
    // (起動の画面は開いたときの結果だけを使うので, 画面に戻ったときは読まない)
    staleTime: 0,
    refetchOnWindowFocus: false,
  })
}

export function useValidateConfig(projectId: string) {
  const api = useApi()
  return useMutation({
    mutationFn: ({
      text,
      script,
      defaultConfig,
      place,
    }: {
      text: string
      script: string
      defaultConfig?: string
      place?: JobPlace
    }) => api.validateConfig(projectId, text, script, defaultConfig, place),
  })
}

/** Colab のログインと残高 (Google に問い合わせるので, Colab を選んだ間だけ読む) */
export function useColab(enabled: boolean) {
  const api = useApi()
  return useQuery({
    queryKey: keys.colab,
    queryFn: api.getColab,
    enabled,
    staleTime: 60_000,
    refetchOnWindowFocus: false,
  })
}

/** Google アカウントでのログインを始める (返る URL をユーザーが開く) */
export function useStartColabLogin() {
  const api = useApi()
  return useMutation({ mutationFn: api.startColabLogin })
}

/** Google のページに出たコードを渡してログインを終え, 残高を読み直す */
export function useFinishColabLogin() {
  const api = useApi()
  const client = useQueryClient()
  return useMutation({
    mutationFn: api.finishColabLogin,
    onSuccess: () => client.invalidateQueries({ queryKey: keys.colab }),
  })
}

/** Colab に送る物 (設定の書き換えが止まってから読む) */
export function useColabPlan(
  projectId: string,
  text: string,
  script: string,
  defaultConfig: string | undefined,
  enabled: boolean,
) {
  const api = useApi()
  const debounced = useDebounced(text, 600)
  const query = useQuery({
    queryKey: keys.colabPlan(projectId, debounced, script, defaultConfig ?? ''),
    queryFn: () => api.planColab(projectId, debounced, script, defaultConfig),
    enabled: enabled && script !== '' && debounced === text,
    staleTime: 0,
    refetchOnWindowFocus: false,
  })
  return { ...query, pending: enabled && script !== '' && (query.isPending || debounced !== text) }
}

export function useCreateJob(projectId: string) {
  const api = useApi()
  const client = useQueryClient()
  const { onProgressChange } = useStage()
  return useMutation({
    mutationFn: (body: Parameters<typeof api.createJob>[1]) => api.createJob(projectId, body),
    onSuccess: () => {
      onProgressChange()
      return client.invalidateQueries({ queryKey: keys.jobs })
    },
  })
}

export function useRerunJob() {
  const api = useApi()
  const client = useQueryClient()
  const { onProgressChange } = useStage()
  return useMutation({
    mutationFn: api.rerunJob,
    onSuccess: () => {
      onProgressChange()
      return client.invalidateQueries({ queryKey: keys.jobs })
    },
  })
}

export function useJobs() {
  const api = useApi()
  const client = useQueryClient()
  return useQuery({
    queryKey: keys.jobs,
    queryFn: api.listJobs,
    // 実行中が無い間は, サイドバーの数が大まかに合っていればよいので間隔を空ける.
    // 進めている途中の候補のまとまりがあれば, 次の候補のジョブがすぐ出るように短くする
    refetchInterval: (query) =>
      query.state.data?.some((job) => job.status === 'running') ||
      client.getQueryData<BatchInfo[]>(keys.batches)?.some((batch) => !batch.finished)
        ? LIVE_INTERVAL
        : 30_000,
  })
}

/** サイドバー用に, 実行中のジョブの数だけを取り出す */
export function useRunningJobCount() {
  const query = useJobs()
  useRefreshOnJobChange(query.data)
  return query.data?.filter((job) => job.status === 'running').length ?? 0
}

/**
 * ジョブの状態か実験が変わったら, そのプロジェクトの実験の一覧と,
 * プロジェクトの一覧 (サイドバーとプロジェクトの画面の実験の数, 最新の実験) を読み直す
 */
function useRefreshOnJobChange(jobs: JobInfo[] | undefined) {
  const client = useQueryClient()
  const previous = useRef<Map<string, string> | null>(null)
  useEffect(() => {
    if (!jobs) return
    const current = new Map(jobs.map((job) => [job.id, `${job.status}:${job.run_id ?? ''}`]))
    // 最初の読み込みは比べる相手が無いので, 記録するだけ
    const before = previous.current
    previous.current = current
    if (before === null) return
    const changed = jobs.filter((job) => before.get(job.id) !== current.get(job.id))
    if (changed.length === 0) return
    void client.invalidateQueries({ queryKey: keys.projects, exact: true })
    for (const projectId of new Set(changed.map((job) => job.project_id))) {
      void client.invalidateQueries({ queryKey: keys.runs(projectId) })
    }
  }, [client, jobs])
}

/**
 * 実行中だったジョブが終わった (完了, 失敗, 中断) と画面が知った時点で, ML-Studio に 1 度だけ知らせる
 *
 * 画面に 1 つだけ置く (サイドバーとメニューが各々ジョブの一覧を見るので, 重ねて呼ばないため).
 * 起動は起動の操作で知らせ, 止める操作もここで (状態が変わったときに) 知らせる
 */
export function useNotifyJobEnd() {
  const { onProgressChange } = useStage()
  const jobs = useJobs().data
  // 前の読み込みで見えたジョブの ID と, そのうち実行中だったもの
  const seen = useRef<{ all: Set<string>; running: Set<string> } | null>(null)
  useEffect(() => {
    if (!jobs) return
    const before = seen.current
    seen.current = {
      all: new Set(jobs.map((job) => job.id)),
      running: new Set(jobs.filter((job) => job.status === 'running').map((job) => job.id)),
    }
    // 最初の読み込みは比べる相手が無いので, 記録するだけ
    if (before === null) return
    // 実行中だったジョブが終わった, か, 読み直しの間に起動から終わりまで進んだ (前に見えず,
    // 今は終わっている) ジョブがあれば, 何件でも 1 度だけ知らせる
    const ended = jobs.some(
      (job) => job.status !== 'running' && (before.running.has(job.id) || !before.all.has(job.id)),
    )
    if (ended) onProgressChange()
  }, [jobs, onProgressChange])
}

export function useJob(jobId: string) {
  const api = useApi()
  return useQuery({
    queryKey: keys.job(jobId),
    queryFn: () => api.getJob(jobId),
    refetchInterval: (query) => (query.state.data?.status === 'running' ? LIVE_INTERVAL : false),
  })
}

export function useJobOutput(jobId: string, live: boolean) {
  const api = useApi()
  return useQuery({
    queryKey: keys.jobOutput(jobId),
    queryFn: () => api.getJobOutput(jobId),
    refetchInterval: live ? LIVE_INTERVAL : false,
  })
}

export function useStopJob() {
  const api = useApi()
  const client = useQueryClient()
  return useMutation({
    mutationFn: ({ jobId, force, now = false }: { jobId: string; force: boolean; now?: boolean }) =>
      api.stopJob(jobId, force, now),
    onSuccess: (job) => {
      // 一覧の表示もすぐに更新し, 止めるボタンを続けて押せないようにする
      client.setQueryData(keys.job(job.id), job)
      client.setQueryData<JobInfo[]>(keys.jobs, (list) =>
        list?.map((item) => (item.id === job.id ? job : item)),
      )
      void client.invalidateQueries({ queryKey: keys.jobs, exact: true })
    },
  })
}

export function useRunParams(projectId: string) {
  const api = useApi()
  return useQuery({ queryKey: keys.params(projectId), queryFn: () => api.listParams(projectId) })
}

export function useNotes(projectId: string) {
  const api = useApi()
  return useQuery({ queryKey: keys.notes(projectId), queryFn: () => api.listNotes(projectId) })
}

/** 実験のメモを保存する. 一覧の表示はすぐに変え, 失敗したら元に戻す */
export function useSaveNote(projectId: string) {
  const api = useApi()
  const client = useQueryClient()
  const key = keys.notes(projectId)
  return useMutation({
    // 保存は全体の置き換えなので, 古い保存が後に届かないように 1 つずつ実行
    scope: { id: `notes-${projectId}` },
    mutationKey: ['save-note', projectId],
    mutationFn: ({ runId, note }: { runId: string; note: RunNote }) =>
      api.saveNote(projectId, runId, note),
    onMutate: async ({ runId, note }) => {
      await client.cancelQueries({ queryKey: key })
      const previous = client.getQueryData<Record<string, RunNote>>(key)
      client.setQueryData<Record<string, RunNote>>(key, (current) => ({
        ...current,
        [runId]: note,
      }))
      return { previous }
    },
    onError: (_error, _variables, context) => {
      if (context?.previous) client.setQueryData(key, context.previous)
    },
    // 続けて保存している間は読み直さず, 最後の保存の後にだけ読み直す
    onSettled: () => {
      if (client.isMutating({ mutationKey: ['save-note', projectId] }) <= 1) {
        void client.invalidateQueries({ queryKey: key })
      }
    },
  })
}

/** プロジェクトの Python で確かめた追加の依存 (バックエンドも少しの間キャッシュする) */
export function useRequirements(projectId: string) {
  const api = useApi()
  return useQuery({
    queryKey: keys.requirements(projectId),
    queryFn: () => api.getRequirements(projectId),
    staleTime: 30_000,
    refetchOnWindowFocus: false,
  })
}

/** キャッシュした結果を使わずに確かめ直し, 結果を一覧と起動の画面の両方に反映する */
export function useRecheckRequirements(projectId: string) {
  const api = useApi()
  const client = useQueryClient()
  return useMutation({
    mutationFn: () => api.getRequirements(projectId, true),
    onSuccess: (report) => {
      client.setQueryData(keys.requirements(projectId), report)
      void client.invalidateQueries({ queryKey: ['projects', projectId, 'requires'] })
    },
  })
}

/** 書き換えのたびに問い合わせないように, 少しの間変わらなくなってからの中身を返す */
function useSettledText(text: string): string {
  const [settled, setSettled] = useState(text)
  useEffect(() => {
    const timer = window.setTimeout(() => setSettled(text), 400)
    return () => window.clearTimeout(timer)
  }, [text])
  return settled
}

/**
 * config の requires に書いた機能のうち足りないもの. 書き換えのたびに呼ばないように,
 * 中身が少しの間変わらなくなってから読む (読む間は前の結果を出し続ける)
 */
export function useRequiresStatus(
  projectId: string,
  text: string,
  script: string,
  defaultConfig: string | undefined,
  enabled: boolean,
) {
  const api = useApi()
  const settled = useSettledText(text)
  const active = enabled && script !== ''
  const queryKey = keys.requires(projectId, settled, script, defaultConfig ?? '')
  const query = useQuery({
    queryKey,
    queryFn: () => api.getRequiresStatus(projectId, settled, script, defaultConfig),
    enabled: active,
    // 前の結果を出し続けるのは, 同じプロジェクト, スクリプト, default で中身だけを
    // 書き換えた場合だけ (別のプロジェクトの結果でボタンを止めないため)
    placeholderData: (previous, previousQuery) =>
      previousQuery && sameTarget(previousQuery.queryKey, queryKey) ? previous : undefined,
    staleTime: 0,
    refetchOnWindowFocus: false,
  })
  // 書き換えた中身をまだ確かめていない間 (待つ間, 前の結果を出している間) は確認中
  const pending =
    active &&
    (settled !== text || query.isPlaceholderData || (query.isFetching && query.data === undefined))
  return { ...query, data: active ? query.data : undefined, pending }
}

/** 設定の中身を渡す問い合わせの鍵が, 中身を除いて同じか */
function sameTarget(previous: readonly unknown[], next: readonly unknown[]): boolean {
  return [0, 1, 2, 3, 4].every((index) => previous[index] === next[index])
}

/**
 * 学習で使う公開のモデルが手元にあるかと, 大きさ. 読めなくても学習は始められるので, 読む間と
 * 読めないときは何も返さない (同じプロジェクトで中身だけを書き換えた間は, 前の結果を出し続ける)
 */
export function usePublicModels(
  projectId: string,
  text: string,
  script: string,
  defaultConfig: string | undefined,
  enabled: boolean,
) {
  const api = useApi()
  const settled = useSettledText(text)
  const active = enabled && script !== ''
  const queryKey = keys.publicModels(projectId, settled, script, defaultConfig ?? '')
  const query = useQuery({
    queryKey,
    queryFn: () => api.getPublicModels(projectId, settled, script, defaultConfig),
    enabled: active,
    placeholderData: (previous, previousQuery) =>
      previousQuery && sameTarget(previousQuery.queryKey, queryKey) ? previous : undefined,
    staleTime: 0,
    refetchOnWindowFocus: false,
  })
  return active ? query.data : undefined
}

/** 学習の準備. 環境のジョブが動いている間は読み直し続ける */
export function useReadiness(projectId: string, enabled = true) {
  const api = useApi()
  return useQuery({
    queryKey: keys.readiness(projectId),
    queryFn: () => api.getReadiness(projectId),
    enabled,
    staleTime: 30_000,
    refetchOnWindowFocus: false,
  })
}

/**
 * 環境のジョブ. 動いている間は出力を読み直し, 終わったら準備と Python を読み直して,
 * ML-Studio に進みを読み直してもらう (環境の有無は次の 1 手を変えるため)
 */
export function useEnvironmentJob(projectId: string) {
  const api = useApi()
  const client = useQueryClient()
  const { onProgressChange } = useStage()
  const query = useQuery({
    queryKey: keys.environment(projectId),
    queryFn: () => api.getEnvironmentJob(projectId),
    // 動いている間と, 終わった後の学習の起動を待つ間は読み直す
    refetchInterval: (current) =>
      current.state.data?.status === 'running' ||
      (current.state.data && launchPending(current.state.data))
        ? LIVE_INTERVAL
        : false,
  })
  const status = query.data?.status
  const previous = useRef(status)
  useEffect(() => {
    // 終わったときは, サーバーがキャッシュした結果を捨てているので読み直すだけでよい.
    // 終わりは終わった状態 (succeeded, failed, interrupted) が届いたときだけ
    // (読み込みの失敗や記録が無いだけで状態が消えたときは知らせない)
    if (previous.current === 'running' && status !== undefined && status !== 'running') {
      void client.invalidateQueries({ queryKey: keys.readiness(projectId) })
      void client.invalidateQueries({ queryKey: keys.project(projectId), exact: true })
      void client.invalidateQueries({ queryKey: keys.requirements(projectId) })
      void client.invalidateQueries({ queryKey: ['projects', projectId, 'requires'] })
      onProgressChange()
    }
    previous.current = status
  }, [status, projectId, client, onProgressChange])
  // 環境ができた後にサーバーが学習を起動したら, ML-Studio に進みを読み直してもらい, ジョブの一覧も
  // 読み直す. 環境のジョブが終わった時点ではまだ学習が始まっておらず, 進みは未着手のままのため
  // 読む前は undefined (最初に読んだ値が前の起動のものなら, 進みの変化として扱わないため)
  const launched = query.data === undefined ? undefined : (query.data?.then_id ?? null)
  const previousLaunched = useRef(launched)
  useEffect(() => {
    if (previousLaunched.current === null && launched != null) {
      void client.invalidateQueries({ queryKey: keys.jobs })
      onProgressChange()
    }
    previousLaunched.current = launched
  }, [launched, client, onProgressChange])
  return query
}

/** 環境のジョブが成功し, 終わった後の学習の起動をサーバーがまだ済ませていないか */
export function launchPending(job: EnvironmentJob): boolean {
  return (
    job.status === 'succeeded' &&
    (job.then_kind ?? null) !== null &&
    (job.then_id ?? null) === null &&
    (job.then_error ?? null) === null
  )
}

/** 確かめたコマンドで環境のジョブを始める (始めたら ML-Studio に進みを読み直してもらう) */
export function useStartEnvironmentJob(projectId: string) {
  const api = useApi()
  const client = useQueryClient()
  const { onProgressChange } = useStage()
  return useMutation({
    mutationFn: (commands: string[][] | { commands: string[][]; then: EnvironmentThen }) =>
      Array.isArray(commands)
        ? api.startEnvironmentJob(projectId, commands)
        : api.startEnvironmentJob(projectId, commands.commands, commands.then),
    // 読み込み中の古いジョブの応答が, 始めたジョブを上書きしないように止める
    onMutate: () => client.cancelQueries({ queryKey: keys.environment(projectId) }),
    onSuccess: (job) => {
      client.setQueryData(keys.environment(projectId), job)
      onProgressChange()
    },
  })
}

/** キャッシュした結果を使わずに学習の準備を確かめ直す */
export function useRecheckReadiness(projectId: string) {
  const api = useApi()
  const client = useQueryClient()
  return useMutation({
    mutationFn: () => api.getReadiness(projectId, true),
    onSuccess: (readiness) => {
      client.setQueryData(keys.readiness(projectId), readiness)
      // 準備を確かめ直したら, 戻る段階の元の進みも読み直す
      return client.invalidateQueries({ queryKey: ['progress'] })
    },
  })
}

/** プロジェクトの models/ のモデルの定義の候補 */
export function useModelSpecs(projectId: string, script: string, defaultConfig?: string) {
  const api = useApi()
  return useQuery({
    queryKey: keys.modelSpecs(projectId, script, defaultConfig ?? ''),
    queryFn: () => api.getModelSpecs(projectId, script, defaultConfig),
    enabled: script !== '',
  })
}

/** 候補のまとまりの一覧. 進めている途中のまとまりがある間は一定の間隔で読み直す */
export function useBatches() {
  const api = useApi()
  const client = useQueryClient()
  return useQuery({
    queryKey: keys.batches,
    // 進めている途中のまとまりが現れたら, ジョブの一覧も読み直す
    // (ジョブの一覧の間隔は, ジョブの一覧を読み直したときにしか決め直さないため)
    queryFn: async () => {
      const before = client.getQueryData<BatchInfo[]>(keys.batches)
      const batches = await api.listBatches()
      // 進めている途中のまとまりが無いから有るに変わったときだけ (読み直しのたびに
      // ジョブの一覧を読まないため)
      const was = before?.some((batch) => !batch.finished) ?? false
      if (!was && batches.some((batch) => !batch.finished)) {
        void client.invalidateQueries({ queryKey: keys.jobs })
      }
      return batches
    },
    refetchInterval: (query) =>
      query.state.data?.some((batch) => !batch.finished) ? LIVE_INTERVAL : 30_000,
  })
}

export function useCreateBatch(projectId: string) {
  const api = useApi()
  const client = useQueryClient()
  const { onProgressChange } = useStage()
  return useMutation({
    mutationFn: (body: Parameters<typeof api.createBatch>[1]) => api.createBatch(projectId, body),
    onSuccess: () => {
      onProgressChange()
      void client.invalidateQueries({ queryKey: keys.batches })
      void client.invalidateQueries({ queryKey: keys.jobs })
    },
  })
}

export function useStopBatch() {
  const api = useApi()
  const client = useQueryClient()
  return useMutation({
    mutationFn: ({ batchId, force }: { batchId: string; force: boolean }) =>
      api.stopBatch(batchId, force),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: keys.batches })
      void client.invalidateQueries({ queryKey: keys.jobs })
    },
  })
}

export function useDeleteBatch() {
  const api = useApi()
  const client = useQueryClient()
  return useMutation({
    mutationFn: (batchId: string) => api.deleteBatch(batchId),
    onSuccess: () => {
      void client.invalidateQueries({ queryKey: keys.batches })
    },
  })
}
