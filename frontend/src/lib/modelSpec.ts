import type { RunModelSpec } from '../api/client'

// モデルの定義を写さなかった理由 (ML-Found の source.yaml の model_spec の status).
// 起動し直すときのお知らせ (バックエンドの MODEL_SPEC_REASONS) と同じ言葉
const STATUS_REASONS: Record<string, string> = {
  missing: '定義のファイルがありません',
  outside: '定義がプロジェクトの外にあります',
  link: '定義の場所がシンボリックリンクです',
  not_file: '定義がファイルではありません (ディレクトリなどです)',
  unreadable: '定義を読めません',
  too_large: '定義が 16 MiB を超えています',
  invalid: '定義の場所を読めません',
  write_failed: 'コピーを書けませんでした',
}

/** 写したかの言葉. 写した場合は写しのファイルと sha256 の先頭を添える */
export function modelSpecStatus(spec: RunModelSpec): string {
  const status = spec.status ?? null
  if (status === 'copied') {
    const sha = spec.sha256 ? `, sha256 ${spec.sha256.slice(0, 12)}` : ''
    return `コピーした: model_spec.yaml${sha}`
  }
  // 知らない値は写していないものとして値のまま出す (ML-Found の約束)
  if (status) {
    const reason = Object.hasOwn(STATUS_REASONS, status) ? STATUS_REASONS[status] : undefined
    return `コピーしていません: ${reason ?? status}`
  }
  return 'コピーしたか分かりません'
}

/** 起動のしかたの行に出す「場所 (写したか)」の文 */
export function describeModelSpec(spec: RunModelSpec): string {
  return `${spec.path ?? '場所が分かりません'} (${modelSpecStatus(spec)})`
}
