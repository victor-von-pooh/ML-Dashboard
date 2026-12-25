import { beforeEach, expect, it } from 'vitest'

import type { JobInfo } from '../../api/client'
import { readDraft, writeDraft } from '../../lib/draft'
import {
  carryLaunch,
  draftPlaceOf,
  editedDraftOf,
  isLaunchDraft,
  isPlaceDraft,
  placeDraftOf,
  rememberLaunch,
  reopenLaunch,
} from './launchDraft'

const job = (extra: Partial<JobInfo> = {}) =>
  ({
    id: 'job1',
    project_id: 'demo',
    place: 'colab',
    gpu: 'L4',
    run_id: null,
    ...extra,
  }) as unknown as JobInfo
const CONFIG = { script: null, configPath: 'configs/experiment/train.yaml', text: 'a: 1\n' }
const RUN = 'demo/2026-12-01/10-00-00'
const draftOf = (runId: string | null) => readDraft(draftPlaceOf('demo', runId), isLaunchDraft)

beforeEach(() => window.localStorage.clear())

it('実験ができる前に失敗したら、始めたときの設定、元にした実験、場所を戻す', () => {
  rememberLaunch('job1', { ...CONFIG, runId: RUN })
  expect(reopenLaunch(job())).toBe(`/projects/demo/launch?${new URLSearchParams({ run: RUN })}`)
  expect(draftOf(RUN)?.value).toEqual(CONFIG)
  expect(readDraft(placeDraftOf('demo'), isPlaceDraft)?.value).toEqual({
    place: 'colab',
    gpu: 'L4',
  })
})

it('やり直したジョブにも、始めたときの設定を引き継ぐ', () => {
  rememberLaunch('job1', { ...CONFIG, runId: null })
  carryLaunch('job1', 'job2')
  expect(reopenLaunch(job({ id: 'job2' }))).toBe('/projects/demo/launch')
  expect(draftOf(null)?.value).toEqual(CONFIG)
})

it('起動の画面に別の書きかけがあれば、上書きしない', () => {
  const writing = { ...CONFIG, text: 'a: 2\n' }
  rememberLaunch('job1', { ...CONFIG, runId: null })
  writeDraft(draftPlaceOf('demo', null), writing)
  reopenLaunch(job())
  expect(draftOf(null)?.value).toEqual(writing)
})

it('書き換えずに始めたら中身は残さず、選んだものだけを戻す', () => {
  const chosen = { ...CONFIG, script: 'train_b.py', text: null }
  rememberLaunch('job1', { ...chosen, runId: null })
  reopenLaunch(job())
  expect(draftOf(null)?.value).toEqual(chosen)
  expect(editedDraftOf(draftOf(null))).toBeNull()
  // 選んだものだけの下書きは書きかけではないので, 書き換えた中身で置き換える
  rememberLaunch('job2', { ...CONFIG, runId: null })
  reopenLaunch(job({ id: 'job2' }))
  expect(editedDraftOf(draftOf(null))?.value).toEqual(CONFIG)
})

it('実験があれば、その実験の設定で開き、場所と GPU だけを戻す', () => {
  rememberLaunch('job1', { ...CONFIG, runId: null })
  expect(reopenLaunch(job({ run_id: RUN }))).toContain('?run=')
  expect(draftOf(RUN)).toBeNull()
  expect(draftOf(null)).toBeNull()
  expect(readDraft(placeDraftOf('demo'), isPlaceDraft)?.value.gpu).toBe('L4')
})
