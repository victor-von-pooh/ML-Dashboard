import type { ConfigPath, EnvironmentJob, ProjectReadiness } from '../api/client'
import { stateName } from './names'
import { STAGE_NAMES, type StageKey } from './stage'

/**
 * 準備の 1 項目の状態. ok = そろっている, missing = 足りない, unknown = 分からない,
 * notice = 無いが学習は止めない (知らせるだけ)
 */
export type ReadinessState = 'ok' | 'missing' | 'unknown' | 'notice'

export type ReadinessItem = {
  label: string
  state: ReadinessState
  text: string
  // 次の一手
  hint?: string
  // 辿った先のパスか Python
  detail?: string
  // 足りない物を置く段階 (進みの戻る段階と合うときに, 戻るボタンを出す)
  stage?: StageKey
  // 直す所の文の並び (モデルの定義の形がデータセットと合わない所など)
  problems?: string[]
  // 確認していないことなどの小さな通知
  note?: string
  // 進みに関わらず stage の段階へのボタンを出すか (直す所がその段階にあるとき)
  goStage?: boolean
}

/**
 * モデルの定義の形がデータセットと合わないときの次の一手. ML-Studio の外 (単独) では,
 * どの段階かが分かるようにアプリの名前を添える
 */
export function reshapeHint(inStudio: boolean): string {
  const place = inStudio ? '' : 'ML-CreateArchitecture の'
  return `${place}${STAGE_NAMES.model}の段階で「入力と出力を作る」を押し、定義を保存し直してください。`
}

/**
 * 列の予測で, モデルの定義の形をデータセットと比べた結果を項目に足す.
 * 合わない所があれば, ある定義も不足とする (学習が必ず失敗するため)
 */
function withModelShape(
  item: ReadinessItem,
  readiness: ProjectReadiness,
  inStudio: boolean,
): ReadinessItem {
  const shape = readiness.model_shape
  if (!shape) return item
  const note = shape.note ?? undefined
  if (item.state !== 'ok' || shape.findings.length === 0) return { ...item, note }
  return {
    ...item,
    state: 'missing',
    text: 'あります。ただし、入力か出力の形がデータセットと合いません。',
    problems: shape.findings,
    hint: reshapeHint(inStudio),
    note,
    goStage: true,
  }
}

/** config に書いたパスの項目 */
function pathItem(label: string, status: ConfigPath, hint: string): ReadinessItem {
  if (status.error) return { label, state: 'unknown', text: status.error }
  if (status.value == null) {
    return {
      label,
      state: 'unknown',
      text: `既定の学習の設定に ${status.key} がありません`,
      hint: `学習のスクリプトが読む場所を ${status.key} に書くと、ここで確認できます`,
    }
  }
  if (status.exists) {
    return { label, state: 'ok', text: 'あります', detail: status.path ?? undefined }
  }
  return { label, state: 'missing', text: 'まだありません', hint, detail: status.path ?? undefined }
}

/** 環境の項目 */
function environmentItem(readiness: ProjectReadiness): ReadinessItem {
  const label = '学習の環境'
  const detail = readiness.target_python
  if (!readiness.environment_exists) {
    return readiness.managed
      ? {
          label,
          state: 'missing',
          text: 'プロジェクトの .venv がまだありません',
          hint: '「環境を作る」で .venv を作り、ML-Found と必要な機能を入れます',
          detail,
        }
      : {
          label,
          state: 'missing',
          text: '登録した Python が見つかりません',
          hint: 'プロジェクトのフォルダを付け替えるか、登録し直してください',
          detail,
        }
  }
  if (readiness.ml_found === false) {
    return {
      label,
      state: 'missing',
      text: 'ML-Found がインストールされていません',
      hint: '「足りないものを入れる」で入れます',
      detail,
    }
  }
  if (readiness.missing.length > 0) {
    // バージョンが古い機能は入っているバージョンと下限を添えて, 入っていない機能と分ける
    // (古いバージョンのダッシュボードの応答に old_versions が無くても読む)
    const old = readiness.old_versions ?? {}
    const absent = readiness.missing.filter((name) => !(name in old))
    const stale = readiness.missing
      .filter((name) => name in old)
      .map((name) => `${name} (${old[name]})`)
    const texts = [
      absent.length > 0 && `足りない機能: ${absent.join('、')}`,
      stale.length > 0 && `バージョンが古い機能: ${stale.join('、')}`,
    ].filter(Boolean)
    return {
      label,
      state: 'missing',
      text: texts.join('. '),
      hint:
        readiness.commands.length > 0
          ? '「足りないものを入れる」で pip で入るものを入れます'
          : undefined,
      detail,
    }
  }
  if (readiness.outdated.length > 0) {
    return {
      label,
      state: 'unknown',
      text: `ML-Found が古いバージョンなので ${readiness.outdated.join('、')} を確認できません`,
      hint: '「足りないものを入れる」で ML-Found を入れ直します',
      detail,
    }
  }
  if (readiness.ml_found == null) {
    return { label, state: 'unknown', text: '入っているかを確認できませんでした', detail }
  }
  if (readiness.switch_python) {
    return {
      label,
      state: 'missing',
      text: '学習に使う Python が、まだプロジェクトの .venv のものではありません',
      hint: '「.venv を使う」で付け替えます',
      detail,
    }
  }
  const names =
    readiness.requires.length > 0 ? `と必要な機能 (${readiness.requires.join('、')}) ` : ''
  return { label, state: 'ok', text: `ML-Found${names}が入っています`, detail }
}

/**
 * 学習の準備の項目 (データセット, モデルの定義, 環境の順). `inStudio` は ML-Studio の下
 * (onStageChange がある) か
 */
export function readinessItems(readiness: ProjectReadiness, inStudio = false): ReadinessItem[] {
  const items: ReadinessItem[] = [
    readiness.dataset_unused
      ? { label: 'データセット', state: 'ok', text: '書いた式だけで学習するので、使いません' }
      : {
          ...pathItem(
            'データセット',
            readiness.dataset,
            `${STAGE_NAMES.data}の段階でデータセットをこの場所に書き出します`,
          ),
          stage: 'data',
        },
  ]
  if (readiness.model_spec) {
    const hint = `${STAGE_NAMES.model}の段階で定義をこの場所に置きます`
    const item: ReadinessItem = withModelShape(
      { ...pathItem('モデルの定義', readiness.model_spec, hint), stage: 'model' },
      readiness,
      inStudio,
    )
    // 仮のモデルの目印があれば, 無くても学習は止めず知らせるだけ
    items.push(
      readiness.model_placeholder && item.state === 'missing'
        ? {
            ...item,
            state: 'notice',
            text: 'まだありません。定義を置くまでは、学習のスクリプトにある仮のモデルで学習します。',
            hint: `問題に合うモデルにするには、${hint}`,
          }
        : item,
    )
  }
  items.push(environmentItem(readiness))
  return items
}

/** 環境を作るボタンの文 */
export function environmentAction(readiness: ProjectReadiness): string | null {
  if (readiness.commands.length === 0) return readiness.switch_python ? '.venv を使う' : null
  return readiness.environment_exists ? '足りないものを入れる' : '環境を作る'
}

/**
 * 環境のジョブの状態の文. 語は学習のジョブと同じ /api/names の states (バックエンドの
 * JOB_STATE_NAMES) から作り, コピーを持たない (同じ終わり方が別の語で出ないようにするため)
 */
export function environmentJobState(status: EnvironmentJob['status']): string {
  if (status === 'running') return stateName('running')
  if (status === 'succeeded') return stateName('completed')
  if (status === 'failed') return stateName('failed')
  return `${stateName('failed')} (途中でサーバーを起動し直したため)`
}
