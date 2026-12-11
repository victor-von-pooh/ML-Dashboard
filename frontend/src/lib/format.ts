/** 秒数を「1 時間 2 分」「3.4 秒」のように表す */
export function formatDuration(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds)) return '-'
  if (seconds < 60) return `${seconds < 10 ? seconds.toFixed(2) : seconds.toFixed(1)} 秒`
  const total = Math.round(seconds)
  const hours = Math.floor(total / 3600)
  const minutes = Math.floor((total % 3600) / 60)
  const secs = total % 60
  if (hours > 0) return `${hours} 時間 ${minutes} 分`
  return `${minutes} 分 ${secs} 秒`
}

/** 指標の値を桁に合わせて表す */
export function formatMetric(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return '-'
  if (value === 0) return '0'
  const abs = Math.abs(value)
  if (abs >= 1e5 || abs < 1e-3) return value.toExponential(3)
  // 整数 (件数など) は小数点を付けない. 548.0 と書くと, 件数か値かを見分けにくいため
  if (Number.isInteger(value)) return String(value)
  if (abs >= 100) return value.toFixed(1)
  return value.toPrecision(4).replace(/\.?0+$/, '')
}

/** グラフの軸の目盛りを, 同じ軸の中で書式がそろうように表す */
export function formatAxis(value: number): string {
  const abs = Math.abs(value)
  if (abs !== 0 && (abs >= 1e6 || abs < 1e-4)) return value.toExponential(1)
  return String(Number(value.toPrecision(6)))
}

/**
 * ISO 8601 の日時を「2026-11-08 22:00:01」の形にする. 末尾が Z の UTC の時刻 (ブラウザの
 * toISOString で書いた下書きの時刻など) は, 手元の時刻に直してから同じ形にする
 */
export function formatDateTime(iso: string): string {
  if (iso.endsWith('Z')) {
    const date = new Date(iso)
    if (!Number.isNaN(date.getTime())) {
      const pad = (value: number) => String(value).padStart(2, '0')
      const day = `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`
      return `${day} ${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`
    }
  }
  return iso.replace('T', ' ').slice(0, 19)
}

/**
 * 比較の画面の実験の見出しを作る. 名前と時刻にし, 同じ名前の実験が 2 つ以上あれば, その名前の
 * 実験には月日も足す (日をまたいだ同じ名前の実験を見分けるため. 図や共有した画面からも
 * 何の実験かが分かるように, 名前は必ず出す)
 */
export function compareLabeler(runIds: string[]): (runId: string) => string {
  const counts = new Map<string, number>()
  for (const id of runIds) {
    const name = id.split('/')[0] ?? id
    counts.set(name, (counts.get(name) ?? 0) + 1)
  }
  return (runId) => {
    const [name, date, time] = runId.split('/')
    if (!name || !date || !time) return runId
    return (counts.get(name) ?? 0) >= 2 ? `${name} ${date.slice(5)} ${time}` : `${name} ${time}`
  }
}

/** 日時が今からどれだけ前かを表す */
export function formatRelative(iso: string, now: Date = new Date()): string {
  const diff = (now.getTime() - new Date(iso).getTime()) / 1000
  if (diff < 60) return 'たった今'
  if (diff < 3600) return `${Math.floor(diff / 60)} 分前`
  if (diff < 86400) return `${Math.floor(diff / 3600)} 時間前`
  if (diff < 86400 * 30) return `${Math.floor(diff / 86400)} 日前`
  return formatDateTime(iso).slice(0, 10)
}

/** バイト数を KB, MB などで表す */
export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  const units = ['KB', 'MB', 'GB', 'TB']
  let value = bytes / 1024
  let index = 0
  while (value >= 1024 && index < units.length - 1) {
    value /= 1024
    index += 1
  }
  return `${value.toFixed(value < 10 ? 1 : 0)} ${units[index]}`
}

/** config の値を 1 行の文字列で表す */
export function formatValue(value: unknown): string {
  if (value === null || value === undefined) return 'null'
  if (typeof value === 'string') return value
  return JSON.stringify(value)
}

/** ログの時刻. 最初の記録と日付が違う場合は月日も付ける */
export function formatLogTime(
  time: string | null | undefined,
  firstDate: string | undefined,
): string {
  if (!time) return ''
  const clock = time.slice(11, 19)
  return time.slice(0, 10) === firstDate ? clock : `${time.slice(5, 10)} ${clock}`
}

/**
 * ホームの下を ~ にした短いパス (全体のパスは呼ぶ側が title などで見せる)
 *
 * ホームはサーバー (backend) が動いているユーザーのホームで, `/api/info` の `home` から受け取る.
 * まだ受け取っていないか受け取れないとき (home が無い) は, 間違って縮めないよう全体のパスのまま
 */
export function shortPath(path: string, home?: string | null): string {
  if (!home || home === '/') return path
  const root = home.endsWith('/') ? home.slice(0, -1) : home
  if (path === root) return '~'
  if (path.startsWith(`${root}/`)) return `~${path.slice(root.length)}`
  return path
}

/**
 * 文の中のホームの下のパスを ~ にした文 (理由の文など, 値を分けられない文のため)
 *
 * 文の中の, 空白や括弧の直後から始まるホームのパスだけを縮める. home が無ければそのまま返す
 */
export function shortPathsIn(text: string | null | undefined, home?: string | null): string {
  if (!text) return ''
  if (!home || home === '/') return text
  const root = (home.endsWith('/') ? home.slice(0, -1) : home).replace(
    /[.*+?^${}()|[\]\\]/g,
    '\\$&',
  )
  const pattern = new RegExp(`(^|[\\s(「"'])${root}(?=/|$|[\\s)」"'])`, 'g')
  return text.replace(pattern, (_, head: string) => `${head}~`)
}
