import type { RunModelSpec } from '../api/client'
import { skipReason } from './names'

/** 写したかの言葉. 写した場合はコピーのファイルと sha256 の先頭を添える */
export function modelSpecStatus(spec: RunModelSpec): string {
  const status = spec.status ?? null
  if (status === 'copied') {
    const sha = spec.sha256 ? `, sha256 ${spec.sha256.slice(0, 12)}` : ''
    return `コピーした: model_spec.yaml${sha}`
  }
  // 写さなかった理由は ML-Found の文 (/api/names の skips) をそのまま出す. 括弧の中に
  // 入れるので末尾の「。」は外す. 知らない値は写していないものとして値のまま出す (ML-Found の約束)
  if (status) {
    const reason = skipReason(status)
    return reason ? reason.replace(/。$/, '') : `コピーしていません: ${status}`
  }
  return 'コピーしたか分かりません'
}

/** 起動のしかたの行に出す「場所 (写したか)」の文 */
export function describeModelSpec(spec: RunModelSpec): string {
  return `${spec.path ?? '場所が分かりません'} (${modelSpecStatus(spec)})`
}
