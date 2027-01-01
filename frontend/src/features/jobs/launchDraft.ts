// 学習の起動の画面で選んだものの下書き (書き換えた設定, 学習する場所と GPU)

import type { ColabGpu, JobInfo, JobPlace } from '../../api/client'
import { readDraft, writeDraft, type Draft } from '../../lib/draft'

/** 学習の起動の画面の下書き (保存していない書き換え) */
export interface LaunchDraft {
  script: string | null
  configPath: string
  /** 書き換えた中身. 書き換えずに始めた学習から戻すときは null (今のファイルの中身を使うため) */
  text: string | null
  /** text が null のとき, 元にした実験の設定のまま始めたか (今のファイルの中身と区別するため) */
  asRun?: boolean
}

/** 書き換えた中身のある下書き */
export type EditedDraft = LaunchDraft & { text: string }

/** 段階を移って戻ったときに戻す, 選んだ場所と GPU */
export interface PlaceDraft {
  place: JobPlace
  gpu: ColabGpu
}

/** 学習を始めたときに選んでいたもの (runId は元にした実験. 無ければ null) */
interface LaunchedDraft extends LaunchDraft {
  runId: string | null
}

/** 下書きの中身の形を確かめる */
export function isLaunchDraft(value: unknown): value is LaunchDraft {
  if (!value || typeof value !== 'object') return false
  const item = value as Partial<LaunchDraft>
  return (
    (item.script === null || typeof item.script === 'string') &&
    typeof item.configPath === 'string' &&
    (item.text === null || typeof item.text === 'string')
  )
}

/** 書き換えた中身のある下書きだけを返す (選んだものだけの下書きなら null) */
export function editedDraftOf(draft: Draft<LaunchDraft> | null): Draft<EditedDraft> | null {
  if (draft === null || draft.value.text === null) return null
  return { value: { ...draft.value, text: draft.value.text }, time: draft.time }
}

/** 場所の下書きの中身の形を確認する */
export function isPlaceDraft(value: unknown): value is PlaceDraft {
  if (!value || typeof value !== 'object') return false
  const item = value as Partial<PlaceDraft>
  return (item.place === 'local' || item.place === 'colab') && typeof item.gpu === 'string'
}

/** 始めたときの下書きの中身の形を確認する */
function isLaunchedDraft(value: unknown): value is LaunchedDraft {
  if (!isLaunchDraft(value)) return false
  const { runId } = value as Partial<LaunchedDraft>
  return runId === null || typeof runId === 'string'
}

/** 学習の起動の画面の下書きの場所 (プロジェクトと元にした実験ごと) */
export function draftPlaceOf(projectId: string, runId: string | null): string {
  return `launch:${projectId}:${runId ?? ''}`
}

/** 学習する場所の下書きの場所 (プロジェクトごと) */
export function placeDraftOf(projectId: string): string {
  return `launch-place:${projectId}`
}

/** 前の問題の設定を入れずにテンプレートの値に戻したことを残す場所 (プロジェクトごと) */
export function carriedOffOf(projectId: string): string {
  return `launch-carried-off:${projectId}`
}

/** テンプレートの値に戻した記録の形を確認する */
export function isCarriedOff(value: unknown): value is true {
  return value === true
}

/** 始めたときに選んでいたものの下書きの場所 (ジョブごと) */
function launchedDraftOf(jobId: string): string {
  return `launched:${jobId}`
}

/**
 * Colab の学習を始めたときに選んでいたものを残す
 *
 * GPU を確保できないと実験ができる前に失敗し, 起動の画面を開き直しても書き換えた設定が残らない.
 * 別の GPU を選んで始め直せるように, ジョブごとに残す. 設定を書き換えていなければ, text を null に
 * する (中身を残すと, 後から変えたファイルでなく古い中身で学習してしまうため)
 */
export function rememberLaunch(jobId: string, launched: LaunchedDraft): void {
  writeDraft(launchedDraftOf(jobId), launched)
}

/** やり直したジョブが失敗したときも戻せるように, 始めたときに選んでいたものを引き継ぐ */
export function carryLaunch(fromJobId: string, toJobId: string): void {
  const launched = readDraft(launchedDraftOf(fromJobId), isLaunchedDraft)
  if (launched) writeDraft(launchedDraftOf(toJobId), launched.value)
}

/**
 * ジョブを始めたときに選んでいたものを起動の画面の下書きに戻し, その画面の URL を返す
 *
 * 実験があれば, 実験の設定を入れた状態で開くので, 場所と GPU だけを戻す. 起動の画面に別の
 * 書きかけがあれば, 上書きせずに残す
 */
export function reopenLaunch(job: JobInfo): string {
  const launched = job.run_id ? null : readDraft(launchedDraftOf(job.id), isLaunchedDraft)
  const runId = job.run_id ?? launched?.value.runId ?? null
  if (job.place === 'colab' && job.gpu) {
    writeDraft(placeDraftOf(job.project_id), { place: 'colab', gpu: job.gpu })
  }
  const place = draftPlaceOf(job.project_id, runId)
  if (launched && editedDraftOf(readDraft(place, isLaunchDraft)) === null) {
    const { runId: _runId, ...draft } = launched.value
    writeDraft(place, draft)
  }
  const query = runId ? `?${new URLSearchParams({ run: runId }).toString()}` : ''
  return `/projects/${job.project_id}/launch${query}`
}
