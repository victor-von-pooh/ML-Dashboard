import { createContext, useContext } from 'react'

import { errorText, fetchApi } from '../components/common-utils'
import type { components } from './schema'

// API の型 (バックエンドの OpenAPI から生成)
type Schemas = components['schemas']
export type AppInfo = Schemas['AppInfo']
export type ColabStatus = Schemas['ColabStatus']
export type ColabLogin = Schemas['ColabLogin']
export type ColabPlan = Schemas['ColabPlan']
export type Names = Schemas['Names']
export type ProjectInfo = Schemas['ProjectInfo']
export type ProjectDetail = Schemas['ProjectDetail']
export type ProjectCandidate = Schemas['ProjectCandidate']
export type RecordedProject = Schemas['RecordedProject']
export type RecordedProjects = Schemas['RecordedProjects']
export type ProblemTraining = Schemas['ProblemTraining']
export type ProblemTrainings = Schemas['ProblemTrainings']
export type ProblemProject = Schemas['ProblemProject']
export type StageProgress = Schemas['StageProgress']
export type PartsProgress = Schemas['PartsProgress']
export type Verdict = Schemas['Verdict']
export type RunBrief = Schemas['RunBrief']
export type RunSummary = Schemas['RunSummary']
export type EarlyStop = Schemas['EarlyStop']
export type RunDetail = Schemas['RunDetail']
export type RunModelSpec = Schemas['RunModelSpec']
export type RunModel = Schemas['RunModel']
export type ModelSpecList = Schemas['ModelSpecList']
export type ModelSpecInfo = Schemas['ModelSpecInfo']
export type BatchInfo = Schemas['BatchInfo']
export type BatchCandidate = Schemas['BatchCandidate']
export type BatchCreate = Schemas['BatchCreate']
export type ModelParam = Schemas['ModelParam']
export type RunStatus = RunSummary['status']
export type BestValue = Schemas['BestValue']
export type History = Schemas['History']
export type HistoryRow = History['rows'][number]
export type LogEntry = Schemas['LogEntry']
export type RunFile = Schemas['RunFile']
export type Progress = Schemas['Progress']
export type RunResults = Schemas['RunResults']
export type RunTask = Schemas['RunTask']
export type Evaluation = Schemas['Evaluation']
export type RunEvaluations = Schemas['RunEvaluations']
export type ValueUnit = Schemas['ValueUnit']
export type EvaluationValue = Schemas['EvaluationValue']
export type GuardCheck = Schemas['GuardCheck']
export type Sample = Schemas['Sample']
export type SampleClass = Schemas['SampleClass']
export type SampleCloud = Schemas['SampleCloud']
export type RunPolicy = Schemas['RunPolicy']
export type PolicySpace = Schemas['PolicySpace']
export type PolicyGuards = Schemas['PolicyGuards']
export type PolicyOutcome = Schemas['PolicyOutcome']
export type PolicyEndShare = Schemas['PolicyEndShare']
export type TrajectoryInfo = Schemas['TrajectoryInfo']
export type PolicyEstimate = Schemas['PolicyEstimate']
export type TargetPolicy = PolicyEstimate['policy']

/** 方策の見積もりの要求 (軌跡の名前, 見積もる方策, ε, 割引率) */
export interface EstimateRequest {
  trajectory: string
  policy: TargetPolicy
  epsilon: number
  gamma: number
}
export type Requirement = Schemas['Requirement']
export type RequirementReport = Schemas['RequirementReport']
export type RequiresStatus = Schemas['RequiresStatus']
export type PublicModel = Schemas['PublicModel']
export type PublicModels = Schemas['PublicModels']
export type ProjectReadiness = Schemas['ProjectReadiness']
export type LibraryDifference = Schemas['LibraryDifference']
export type EnvironmentJob = Schemas['EnvironmentJob']
export type ConfigPath = Schemas['ConfigPath']
// 既定値のある項目もサーバーは必ず返すので, 全て必須として扱う
export type RunNote = Required<Schemas['RunNote']>
export type RunParams = Schemas['RunParams']
type ProjectCreate = Schemas['ProjectCreate']
export type JobInfo = Schemas['JobInfo']
/** 学習する場所 (この PC か Google Colab) */
export type JobPlace = JobInfo['place']
/** Colab で選べる GPU */
export type ColabGpu = Schemas['ColabGpuInfo']['name']
export type ValidateResult = Schemas['ValidateResult']
export type ConfigText = Schemas['ConfigText']
export type RelaunchPlan = Schemas['RelaunchPlan']
export type StartSettings = Schemas['StartSettings']
export type StartEntry = Schemas['StartEntry']
export type StartSkipped = Schemas['StartSkipped']
type JobCreate = Schemas['JobCreate']
/** 環境のジョブが終わった後に起動するもの (学習か候補のまとまり) */
export type EnvironmentThen = Pick<Schemas['EnvironmentRequest'], 'then_job' | 'then_batch'>

// ML-Found の登録簿 (describe_optimizers と describe_schedulers の形)
export type ParamSpec = Schemas['ParamSpec']
export type ClassSpec = Schemas['ClassSpec']
export type Registry = Schemas['Registry']

// 実験に写したモデルの定義を使えずに起動しなかったときの code (バックエンドの COPY_REFUSED_CODE)
export const COPY_REFUSED_CODE = 'model_spec_copy_refused'

/** API がエラーを返したときの例外 */
export class ApiError extends Error {
  readonly status: number
  // 画面が見分けるエラーの種類 (応答の code. 無ければ null)
  readonly code: string | null

  constructor(status: number, message: string, code: string | null = null) {
    super(message)
    this.status = status
    this.code = code
  }
}

/** 実験に写したモデルの定義を使えずに起動しなかったエラーか */
export function isCopyRefused(error: unknown): boolean {
  return error instanceof ApiError && error.code === COPY_REFUSED_CODE
}

/** エラーのレスポンスの code を取り出す. 無ければ null */
function readCode(body: unknown): string | null {
  if (body && typeof body === 'object' && 'code' in body) {
    const code = (body as { code: unknown }).code
    if (typeof code === 'string') return code
  }
  return null
}

/** エラーのレスポンスから表示する文と code を取り出す */
async function readError(response: Response): Promise<[string, string | null]> {
  let body: unknown
  try {
    body = await response.json()
  } catch {
    // JSON でない場合は状態の文を使う
    body = undefined
  }
  return [errorText(response.status, response.statusText, body), readCode(body)]
}

/** JSON の API を呼ぶ */
export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetchApi(path, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...init?.headers },
  })
  if (!response.ok) {
    const [message, code] = await readError(response)
    throw new ApiError(response.status, message, code)
  }
  if (response.status === 204) {
    return undefined as T
  }
  return (await response.json()) as T
}

/** 実験の ID を URL に入れる形にする (区切りの / は残す) */
export function encodeRunId(runId: string): string {
  return runId.split('/').map(encodeURIComponent).join('/')
}

/** 段に分けた問題で選んだ段の名前を送るヘッダー (URL エンコードした名前) */
export const PART_HEADER = 'x-ml-part'

/**
 * API の頭の下に呼ぶ関数のまとまりを作る (ML-Studio に載せたときは `/api/train` など, 単独では `/api`)
 *
 * @param base - API の頭 (末尾の `/` は無し)
 * @param part - ML-Studio で選んだ段の名前 (段に分けた問題のときだけ. 全ての呼び出しのヘッダーで送る)
 */
export function createApi(base: string, part: string | null = null) {
  // 段を選んでいれば全ての呼び出しに段の名前を足す (サーバーが選んだ段の問題として読む)
  const call = <T>(path: string, init?: RequestInit): Promise<T> =>
    part === null
      ? request<T>(path, init)
      : request<T>(path, {
          ...init,
          headers: { ...init?.headers, [PART_HEADER]: encodeURIComponent(part) },
        })
  return {
    /** 実験のファイルの URL */
    runFileUrl: (projectId: string, runId: string, path: string): string => {
      const file = path.split('/').map(encodeURIComponent).join('/')
      return `${base}/projects/${encodeURIComponent(projectId)}/runs/${encodeRunId(runId)}/files/${file}`
    },
    info: () => call<AppInfo>(`${base}/info`),
    // 画面に出す指標の名前の表 (signal で待つのを打ち切れる)
    names: (signal?: AbortSignal) => call<Names>(`${base}/names`, { signal }),
    listProjects: () => call<ProjectInfo[]>(`${base}/projects`),
    getProject: (id: string) => call<ProjectDetail>(`${base}/projects/${encodeURIComponent(id)}`),
    addProject: (body: ProjectCreate) =>
      call<ProjectInfo>(`${base}/projects`, { method: 'POST', body: JSON.stringify(body) }),
    moveProject: (id: string, path: string) =>
      call<ProjectInfo>(`${base}/projects/${encodeURIComponent(id)}`, {
        method: 'PATCH',
        body: JSON.stringify({ path }),
      }),
    removeProject: (id: string) =>
      call<void>(`${base}/projects/${encodeURIComponent(id)}`, { method: 'DELETE' }),
    scanProjects: (path: string) =>
      call<ProjectCandidate[]>(`${base}/projects/scan`, {
        method: 'POST',
        body: JSON.stringify({ path }),
      }),
    /** ML-Pathfinder の問題の設定に記録された, 登録していないプロジェクト */
    recordedProjects: () => call<RecordedProjects>(`${base}/problems/projects`),
    /** 識別子の問題の設定と, 記録したプロジェクトとの対応 (保存場所に無ければ 404) */
    problemProject: (problemId: string) =>
      call<ProblemProject>(`${base}/problems/${encodeURIComponent(problemId)}/project`),
    /** 問題の設定が記録したプロジェクトを登録する (登録済みならそれを返す. 開けなければ 409) */
    registerProblemProject: (problemId: string) =>
      call<ProjectInfo>(`${base}/problems/${encodeURIComponent(problemId)}/project`, {
        method: 'POST',
      }),
    /** 学習・評価の段階の進みを問題の単位で読む (問題が無ければ 404, 壊れていれば 422) */
    getProgress: (problemId: string) =>
      call<StageProgress>(`${base}/progress?problem=${encodeURIComponent(problemId)}`),
    /** 段に分けた問題の, 段ごとの学習・評価の段階の進み (選んだ段はヘッダーで送る) */
    getPartsProgress: (problemId: string) =>
      call<PartsProgress>(`${base}/progress/parts?problem=${encodeURIComponent(problemId)}`),
    /** 問題の設定ごとの学習で監視する指標と向き */
    problemTrainings: () => call<ProblemTrainings>(`${base}/problems/training`),
    listRuns: (projectId: string) =>
      call<RunSummary[]>(`${base}/projects/${encodeURIComponent(projectId)}/runs`),
    getRun: (projectId: string, runId: string) =>
      call<RunDetail>(
        `${base}/projects/${encodeURIComponent(projectId)}/runs/${encodeRunId(runId)}`,
      ),
    getHistory: (projectId: string, runId: string) =>
      call<History>(
        `${base}/projects/${encodeURIComponent(projectId)}/runs/${encodeRunId(runId)}/history`,
      ),
    getResults: (projectId: string, runId: string) =>
      call<RunResults>(
        `${base}/projects/${encodeURIComponent(projectId)}/runs/${encodeRunId(runId)}/results`,
      ),
    getSampleCloud: (projectId: string, runId: string, path: string) =>
      call<SampleCloud>(
        `${base}/projects/${encodeURIComponent(projectId)}/runs/${encodeRunId(runId)}/samples/cloud?path=${encodeURIComponent(path)}`,
      ),
    /** 記録した軌跡から, 決まった形の方策の良さを見積もる (見積もれない軌跡は 422 と理由) */
    getPolicyEstimate: (projectId: string, runId: string, body: EstimateRequest) =>
      call<PolicyEstimate>(
        `${base}/projects/${encodeURIComponent(projectId)}/runs/${encodeRunId(runId)}/trajectories/${encodeURIComponent(body.trajectory)}/estimate?${new URLSearchParams(
          { policy: body.policy, epsilon: String(body.epsilon), gamma: String(body.gamma) },
        ).toString()}`,
      ),
    getLog: (projectId: string, runId: string) =>
      call<LogEntry[]>(
        `${base}/projects/${encodeURIComponent(projectId)}/runs/${encodeRunId(runId)}/log`,
      ),
    getConfig: (projectId: string, path: string) =>
      call<ConfigText>(
        `${base}/projects/${encodeURIComponent(projectId)}/configs/${path
          .split('/')
          .map(encodeURIComponent)
          .join('/')}`,
      ),
    // 前の問題から預かった設定のうち, 選んだファイルの設定に入れるもの (預かっていなければ null)
    getCarried: (projectId: string, path: string, script: string) =>
      call<StartSettings | null>(
        `${base}/projects/${encodeURIComponent(projectId)}/carried?${new URLSearchParams({
          config_path: path,
          script,
        }).toString()}`,
      ),
    getRelaunch: (projectId: string, runId: string) =>
      call<RelaunchPlan>(
        `${base}/projects/${encodeURIComponent(projectId)}/runs/${encodeRunId(runId)}/relaunch`,
      ),
    // script は元にする default の config を選ぶのに使う (train_hf.py なら configs/default/hf.yaml)
    // defaultConfig を渡すと, スクリプトから選ばずにその default で確かめる
    // place は学習する場所 (Colab では, この PC でなく Colab で使えるかを確認する)
    validateConfig: (
      projectId: string,
      text: string,
      script?: string,
      defaultConfig?: string,
      place: JobPlace = 'local',
    ) =>
      call<ValidateResult>(`${base}/projects/${encodeURIComponent(projectId)}/validate`, {
        method: 'POST',
        body: JSON.stringify({
          text,
          script: script || undefined,
          default_config: defaultConfig || undefined,
          place,
        }),
      }),
    /** Colab にログインしているか, 残高, 選べる GPU */
    getColab: () => call<ColabStatus>(`${base}/colab`),
    /** Google アカウントでのログインを始める (返る URL をユーザーがブラウザで開く) */
    startColabLogin: () => call<ColabLogin>(`${base}/colab/login`, { method: 'POST' }),
    /** Google のページに出たコードを渡して, ログインを終える */
    finishColabLogin: (code: string) =>
      call<void>(`${base}/colab/login/code`, { method: 'POST', body: JSON.stringify({ code }) }),
    /** Colab で学習するときに送る物の数, 大きさ, プロジェクトの外の場所 */
    planColab: (projectId: string, text: string, script: string, defaultConfig?: string) =>
      call<ColabPlan>(`${base}/projects/${encodeURIComponent(projectId)}/colab-plan`, {
        method: 'POST',
        body: JSON.stringify({ text, script, default_config: defaultConfig || undefined }),
      }),
    rerunJob: (jobId: string) =>
      call<JobInfo>(`${base}/jobs/${encodeURIComponent(jobId)}/rerun`, { method: 'POST' }),
    createJob: (projectId: string, body: JobCreate) =>
      call<JobInfo>(`${base}/projects/${encodeURIComponent(projectId)}/jobs`, {
        method: 'POST',
        body: JSON.stringify(body),
      }),
    listParams: (projectId: string) =>
      call<RunParams[]>(`${base}/projects/${encodeURIComponent(projectId)}/params`),
    listNotes: (projectId: string) =>
      call<Record<string, RunNote>>(`${base}/projects/${encodeURIComponent(projectId)}/notes`),
    saveNote: (projectId: string, runId: string, note: RunNote) =>
      call<RunNote>(
        `${base}/projects/${encodeURIComponent(projectId)}/runs/${encodeRunId(runId)}/note`,
        { method: 'PUT', body: JSON.stringify(note) },
      ),
    getRegistry: () => call<Registry>(`${base}/registry`),
    // refresh はキャッシュした結果を使わずにプロジェクトの Python で確かめ直す
    getRequirements: (projectId: string, refresh = false) =>
      call<RequirementReport>(
        `${base}/projects/${encodeURIComponent(projectId)}/requirements${refresh ? '?refresh=true' : ''}`,
      ),
    // config の requires に書いた機能のうち足りないもの (開始のボタンを止めるのに使う)
    getRequiresStatus: (projectId: string, text: string, script?: string, defaultConfig?: string) =>
      call<RequiresStatus>(`${base}/projects/${encodeURIComponent(projectId)}/requires`, {
        method: 'POST',
        body: JSON.stringify({
          text,
          script: script || undefined,
          default_config: defaultConfig || undefined,
        }),
      }),
    // 学習で使う公開のモデルが手元にあるかと, 大きさ. 手元に無いモデルの大きさは Hugging Face
    // から読むので, 返るまでに何秒かかかることがある
    getPublicModels: (projectId: string, text: string, script?: string, defaultConfig?: string) =>
      call<PublicModels>(`${base}/projects/${encodeURIComponent(projectId)}/public-models`, {
        method: 'POST',
        body: JSON.stringify({
          text,
          script: script || undefined,
          default_config: defaultConfig || undefined,
        }),
      }),
    // 学習の準備 (データセット, モデルの定義, 環境). refresh は環境を確かめ直す
    getReadiness: (projectId: string, refresh = false) =>
      call<ProjectReadiness>(
        `${base}/projects/${encodeURIComponent(projectId)}/readiness${refresh ? '?refresh=true' : ''}`,
      ),
    getEnvironmentJob: (projectId: string) =>
      call<EnvironmentJob | null>(`${base}/projects/${encodeURIComponent(projectId)}/environment`),
    // ユーザーが確かめたコマンド (学習の準備の commands) で環境を作るか足りないものを入れる.
    // then を渡すと, 終わった後にサーバーがその中身で学習を起動する (画面を離れても始まる)
    startEnvironmentJob: (projectId: string, commands: string[][], then: EnvironmentThen = {}) =>
      call<EnvironmentJob>(`${base}/projects/${encodeURIComponent(projectId)}/environment`, {
        method: 'POST',
        body: JSON.stringify({ commands, ...then }),
      }),
    listJobs: () => call<JobInfo[]>(`${base}/jobs`),
    getJob: (jobId: string) => call<JobInfo>(`${base}/jobs/${encodeURIComponent(jobId)}`),
    // now はエポックの途中でも止める (ML-Found が途中のエポックを捨てる), force はプロセスに割り込む
    stopJob: (jobId: string, force: boolean, now = false) =>
      call<JobInfo>(`${base}/jobs/${encodeURIComponent(jobId)}/stop`, {
        method: 'POST',
        body: JSON.stringify({ force, now }),
      }),
    getJobOutput: (jobId: string) =>
      call<{ text: string }>(`${base}/jobs/${encodeURIComponent(jobId)}/output`),
    // script と defaultConfig は, 候補の欄を出すかを決める default の config を選ぶのに使う
    getModelSpecs: (projectId: string, script?: string, defaultConfig?: string) => {
      const query = new URLSearchParams()
      if (script) query.set('script', script)
      if (defaultConfig) query.set('default_config', defaultConfig)
      return call<ModelSpecList>(
        `${base}/projects/${encodeURIComponent(projectId)}/model-specs?${query.toString()}`,
      )
    },
    createBatch: (projectId: string, body: BatchCreate) =>
      call<BatchInfo>(`${base}/projects/${encodeURIComponent(projectId)}/batches`, {
        method: 'POST',
        body: JSON.stringify(body),
      }),
    listBatches: () => call<BatchInfo[]>(`${base}/batches`),
    // force は, 別のプロセスが持ち主で応答しないまとまりも取りやめる
    stopBatch: (batchId: string, force = false) =>
      call<BatchInfo>(
        `${base}/batches/${encodeURIComponent(batchId)}/stop${force ? '?force=true' : ''}`,
        { method: 'POST' },
      ),
    // 終わったまとまりの記録と候補の config を消す (候補のジョブと実験は残る)
    deleteBatch: (batchId: string) =>
      call<void>(`${base}/batches/${encodeURIComponent(batchId)}`, { method: 'DELETE' }),
  }
}

/** API を呼び出す関数のまとまり */
export type Api = ReturnType<typeof createApi>

/** 単独の起動の API の頭 (`/api`) の関数のまとまり. ルートの部品の外 (テストなど) の既定 */
export const api: Api = createApi('/api')

/** ルートの部品が決めた API の頭で呼ぶ関数のまとまり */
export const ApiContext = createContext<Api>(api)

/** ルートの部品が決めた API の頭で呼ぶ関数のまとまりを使う */
export function useApi(): Api {
  return useContext(ApiContext)
}
