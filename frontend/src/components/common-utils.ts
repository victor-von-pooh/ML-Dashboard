/**
 * 5 つの段階の画面で共通に使う部品が呼ぶ, 部品でない関数 (ML-Studio の docs/DESIGN.md の R12).
 *
 * ML-Studio の parts/common-utils.ts が正で, 各アプリは frontend/src/components/common-utils.ts
 * にそのままコピーする (1 字でも違うと ML-Studio の CI が差を検出する). 部品と分けるのは, 部品の
 * ファイルが部品だけを書き出すようにするため (React の差し替えの決まり)
 */

/** エラーの検証の配列で, 欄の名前でない置き場所の目印 (loc の先頭だけに来る) */
const LOCATIONS = new Set(['body', 'query', 'path', 'header', 'cookie'])

/** 入力の検証のエラー (422) の 1 件を「欄: 理由」の行にする */
function validationLine(item: unknown): string {
  const record = (item && typeof item === 'object' ? item : {}) as {
    loc?: unknown
    msg?: unknown
  }
  const loc = Array.isArray(record.loc) ? record.loc : []
  // 先頭の置き場所の目印だけを除き, 欄の名前 (path という名前の欄も) は残す
  const parts = loc.length > 0 && LOCATIONS.has(String(loc[0])) ? loc.slice(1) : loc
  const field = parts.join('.')
  const message = typeof record.msg === 'string' ? record.msg : ''
  return field ? `${field}: ${message}` : message
}

/** fetch が応答を受け取れないとき (サーバーに接続できない) の画面の文 */
export const FETCH_FAILED_TEXT =
  'サーバーに接続できませんでした。サーバーが動いているかを確認してください。'

/** 本文から文を作れない 500 以上の応答 (前に置いたプロキシの応答など) の画面の文 */
function serverErrorText(status: number): string {
  return (
    `サーバーから読めない応答が返りました (ステータスコード ${status})。` +
    'サーバーを起動した端末に出ているログを確認してください。'
  )
}

/**
 * fetch を呼び, 応答を受け取れないとき (サーバーに接続できない) は英語の文の代わりに
 * FETCH_FAILED_TEXT の Error を投げる. 呼び元が取りやめたとき (AbortError) はそのまま投げる
 *
 * @param input - fetch に渡す URL か Request
 * @param init - fetch に渡す設定
 */
export async function fetchApi(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  try {
    // init が無ければ fetch にも渡さない (呼び出しの形を fetch を直に呼んだときと同じにする)
    return await (init === undefined ? fetch(input) : fetch(input, init))
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') throw error
    throw new Error(FETCH_FAILED_TEXT)
  }
}

/**
 * API のエラーの応答の本文から画面の文を作る. detail が文ならそのまま (FastAPI の
 * 既定の 404 の Not Found はエンドポイントが無いと言い換える), 画面の文 (message) を持つ
 * 形ならその文, 入力の検証のエラー (422 の配列) なら 1 件ずつ「欄: 理由」を 1 行に
 * して改行でつなぐ. 他は状態の番号と文. ただし 500 以上で文を作れないときは, 英語の状態の
 * 文ではなく, 日本語の文 (ML-Studio の docs/DESIGN.md の「想定外のエラー」) を返す
 *
 * @param status - 応答の状態の番号
 * @param statusText - 応答の状態の文
 * @param body - 応答の本文を JSON として読んだもの (読めなければ undefined)
 */
export function errorText(status: number, statusText: string, body: unknown): string {
  const fallback = status >= 500 ? serverErrorText(status) : `${status} ${statusText}`.trim()
  if (!body || typeof body !== 'object' || !('detail' in body)) return fallback
  const detail = (body as { detail: unknown }).detail
  if (typeof detail === 'string') {
    // 段階の API は見つからない物を日本語の文で返すので, 英語の既定の文はエンドポイントのエラー
    if (status === 404 && detail === 'Not Found')
      return 'API のエンドポイントが見つかりません (404)'
    return detail
  }
  if (Array.isArray(detail)) {
    const lines = detail.map(validationLine).filter((line) => line !== '')
    return lines.length > 0 ? lines.join('\n') : fallback
  }
  if (detail && typeof detail === 'object' && 'message' in detail) {
    const message = (detail as { message: unknown }).message
    if (typeof message === 'string') return message
  }
  return JSON.stringify(detail)
}

/**
 * 欄の aria-describedby の値を作る. 渡した id のうち空 (空白だけを含む) でない
 * ものを空白でつなぎ,
 * 1 つも無ければ undefined を返す (説明と欄の下のエラーと ErrorBox を, 出ている
 * ものだけ結ぶため)
 *
 * @param ids - 結ぶ要素の id (出ていない要素は undefined, null, false, 空の文)
 */
export function describedBy(...ids: (string | false | null | undefined)[]): string | undefined {
  const value = ids
    .filter((id): id is string => typeof id === 'string' && id.trim() !== '')
    .map((id) => id.trim())
    .join(' ')
  return value === '' ? undefined : value
}

/** タブの中身の要素に付ける属性 (選んだタブと結び付ける) */
export function tabPanelProps(idBase: string, value: string) {
  return {
    id: `${idBase}-panel`,
    role: 'tabpanel',
    'aria-labelledby': `${idBase}-tab-${value}`,
  } as const
}

/**
 * 長いパスを末尾の keep 個の名前だけにする. 省いたときは頭に「…」と区切りの記号を
 * 付ける. 区切りの記号は「/」と「\」のどちらでもよく, 出す記号は元のパスのまま.
 * 記号の間が空の所 (末尾の記号の後, UNC の頭の「\\」の間など) は名前に数えない
 *
 * @param path - 元のパス
 * @param keep - 残す名前の数 (既定は 3. 1 以上の整数に丸める)
 */
export function shortPath(path: string, keep = 3): string {
  const count = Number.isFinite(keep) ? Math.max(1, Math.floor(keep)) : 1
  const separator = path.includes('\\') && !path.includes('/') ? '\\' : '/'
  const parts = path.split(/[\\/]/).filter((part) => part !== '')
  if (parts.length <= count) return path
  return `…${separator}${parts.slice(-count).join(separator)}`
}

/** 2 桁にそろえる (時刻の月, 日, 時, 分) */
function pad2(value: number): string {
  return String(value).padStart(2, '0')
}

// 日付だけの値 (時刻を持たない「2026-12-12」)
const DATE_ONLY = /^\d{4}-\d{2}-\d{2}$/

/**
 * 時刻を画面の 1 つの形「2026-12-12 01:19」(手元の時刻, 分まで) にする. 日付だけの
 * 値は日付だけを返す (時差で日がずれないよう, Date に読ませない). 値が無いか
 * 読めないときは「-」. 各アプリの API が返す形 (時差付きか時差無しの ISO 8601,
 * 秒の小数が 6 桁のもの, 日付と時刻の間が空白のもの) を読む. 時差の無い値は
 * 手元の時刻として読む
 *
 * @param value - ISO 8601 の文か Date (無ければ null か undefined)
 */
export function formatDateTime(value: string | Date | null | undefined): string {
  // 型の外の値 (API が数やオブジェクトを返したときなど) も例外にせず「-」にする
  const raw: unknown = value
  let date: Date
  if (raw instanceof Date) {
    date = raw
  } else if (typeof raw !== 'string') {
    return '-'
  } else {
    const text = raw.trim()
    if (text === '') return '-'
    if (DATE_ONLY.test(text)) return text
    // 空白の区切りを T にし, 秒の小数を 3 桁までにする (ブラウザが読める形にそろえる)
    const normal = text.replace(/^(\d{4}-\d{2}-\d{2}) /, '$1T').replace(/(\.\d{3})\d+/, '$1')
    date = new Date(normal)
  }
  if (Number.isNaN(date.getTime())) return '-'
  const day = `${date.getFullYear()}-${pad2(date.getMonth() + 1)}-${pad2(date.getDate())}`
  return `${day} ${pad2(date.getHours())}:${pad2(date.getMinutes())}`
}
