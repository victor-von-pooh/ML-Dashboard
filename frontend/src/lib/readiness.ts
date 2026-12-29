import type { ConfigPath, EnvironmentJob, LibraryDifference, ProjectReadiness } from '../api/client'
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

/** このアプリのバージョンに入れ直すか, 違うだけか, 分からないか (action) が同じ自前のライブラリ */
export function librariesWith(
  readiness: ProjectReadiness,
  action: LibraryDifference['action'],
): LibraryDifference[] {
  // 古いバージョンのダッシュボードの応答に libraries が無くても読む
  return (readiness.libraries ?? []).filter((item) => item.action === action)
}

/** 画面に並べる名前 (無ければ空) */
function libraryNames(readiness: ProjectReadiness, action: LibraryDifference['action']): string {
  return librariesWith(readiness, action)
    .map(({ name }) => name)
    .join('、')
}

/**
 * 入れ直すライブラリの, 入れ直す理由の文 (「。」は付けない). 入っているコミットの無いものは, 前に
 * 入れている途中で止まったもの
 */
function replaceReason(readiness: ProjectReadiness): string {
  const replaced = librariesWith(readiness, 'replace')
  const names = (items: LibraryDifference[]) => items.map(({ name }) => name).join('、')
  const different = names(replaced.filter((item) => item.installed != null))
  const halfway = names(replaced.filter((item) => item.installed == null))
  if (different === '')
    return `学習に使うライブラリ (${halfway}) が、入れている途中で止まっています`
  const text = `学習に使うライブラリ (${different}) が前に入れたバージョンのままで、このアプリのバージョンと違います`
  return halfway === '' ? text : `${text}。入れている途中で止まったもの (${halfway}) もあります`
}

/** 入れ直さなくても学習を始められるか (足りないものは無く, 違うバージョンのライブラリを入れ直すだけのとき. 入れている途中で止まったものは読み込めないので, 始めない) */
export function canStartAsIs(readiness: ProjectReadiness): boolean {
  return (
    onlyReplaces(readiness) &&
    librariesWith(readiness, 'replace').every((item) => item.installed != null)
  )
}

/** 足りないものは無く, 自前のライブラリを入れ直すだけか */
function onlyReplaces(readiness: ProjectReadiness): boolean {
  return (
    readiness.environment_exists &&
    readiness.ml_found === true &&
    readiness.missing.length === 0 &&
    readiness.outdated.length === 0 &&
    librariesWith(readiness, 'replace').length > 0
  )
}

/** 環境が無いか, ML-Found が無いか, 学習に使う Python を付け替えていないか (何を入れるかより, 環境ができていないことを先に伝える) */
export function createsEnvironment(readiness: ProjectReadiness): boolean {
  return !readiness.environment_exists || readiness.ml_found === false || readiness.switch_python
}

/**
 * 「学習を開始」を押すと何を入れてから始めるかの文 (`prepares` のときだけ使う). 何が何と違うかを
 * 書き, 古いとは書かない (アプリを前のバージョンに戻したときは, 環境の方が新しいため)
 */
export function prepareText(readiness: ProjectReadiness): string {
  if (createsEnvironment(readiness)) {
    return readiness.commands.length === 0
      ? '学習に使う Python がまだプロジェクトの .venv ではありません。「学習を開始」を押すと、.venv の Python に付け替えてから学習を始めます (何も入れません)。'
      : '学習に使う環境 (プロジェクトの .venv) がまだそろっていません。「学習を開始」を押すと、環境を作ってから学習を始めます。初回は数分かかることがあります。'
  }
  const absent = [...readiness.missing, ...readiness.outdated].join('、')
  const replaced = libraryNames(readiness, 'replace')
  if (replaced === '') {
    return `学習に使う環境に足りない機能 (${absent}) があります。「学習を開始」を押すと、入れてから学習を始めます。数分かかることがあります。`
  }
  if (absent === '') {
    return `${replaceReason(readiness)}。「学習を開始」を押すと、このアプリと同じバージョンに入れ直してから学習を始めます。数分かかることがあります。`
  }
  return `学習に使う環境に足りない機能 (${absent}) があり、ライブラリ (${replaced}) も入れ直す必要があります。「学習を開始」を押すと、どちらもこのアプリと同じバージョンのものを入れてから学習を始めます。数分かかることがあります。`
}

/**
 * アプリからは入れ直さない, 違うバージョンのライブラリがあることの文 (無ければ null). 学習は
 * 止めずに伝えるだけにする (ユーザーが用意した環境を書き換えないため)
 */
export function keptText(readiness: ProjectReadiness): string | null {
  const kept = libraryNames(readiness, 'keep')
  if (kept === '') return null
  const owner = readiness.managed
    ? 'プロジェクトで用意したライブラリなので'
    : '自分で選んだ Python の環境なので'
  return `学習に使うライブラリ (${kept}) が、このアプリのバージョンと違います。${owner}、アプリからは入れ直しません。学習が失敗するときは、このアプリと同じバージョンを入れてください。`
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
    const replaced = libraryNames(readiness, 'replace')
    return {
      label,
      state: 'missing',
      text: texts.join('. '),
      hint: readiness.prepares
        ? '「学習を開始」を押すと、入れてから学習を始めます。先に入れるときは「足りないものを入れる」を押します'
        : readiness.commands.length > 0
          ? '「足りないものを入れる」で pip で入るものを入れます'
          : undefined,
      detail,
      note:
        replaced !== ''
          ? `学習に使うライブラリ (${replaced}) も、このアプリと同じバージョンに一緒に入れ直します`
          : (keptText(readiness) ?? undefined),
    }
  }
  const replaced = libraryNames(readiness, 'replace')
  if (replaced !== '') {
    return {
      label,
      state: 'notice',
      text: replaceReason(readiness),
      hint: '「学習を開始」を押すと、このアプリと同じバージョンに入れ直してから学習を始めます。先に入れ直すときは「ライブラリを入れ直す」を押します',
      detail,
      note: keptText(readiness) ?? undefined,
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
  const text = `ML-Found${names}が入っています`
  const kept = keptText(readiness)
  if (kept !== null) return { label, state: 'notice', text, hint: kept, detail }
  const unknown = libraryNames(readiness, 'unknown')
  const note =
    unknown !== ''
      ? `${unknown} は、どのバージョンかを確認できないので、そのまま使います`
      : undefined
  return { label, state: 'ok', text, detail, note }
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
  if (!readiness.environment_exists) return '環境を作る'
  return onlyReplaces(readiness) ? 'ライブラリを入れ直す' : '足りないものを入れる'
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
