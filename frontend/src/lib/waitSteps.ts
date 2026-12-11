import type { EnvironmentJob, JobInfo, Progress } from '../api/client'
import { formatDuration } from './format'

/** 学習を待つ間の流れ (起動の画面からジョブの詳細までの順. ML-Studio の 5 つの段階と分けて「流れ」と呼ぶ) */
export type WaitStep = 'environment' | 'data' | 'train' | 'finish'

/** 流れの名前 (待つ間の並びに出す) */
export const WAIT_STEPS: { key: WaitStep; label: string }[] = [
  { key: 'environment', label: '環境を作る' },
  { key: 'data', label: 'データを読む' },
  { key: 'train', label: '学習する' },
  { key: 'finish', label: '結果を書き出す' },
]

/** 待った時間 (1 分までは秒の整数. 細かい桁は待つ人に要らないため) */
export function formatWait(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '0 秒'
  return seconds < 60 ? `${Math.floor(seconds)} 秒` : formatDuration(seconds)
}

/** 始めた時刻からの秒 (読めなければ null) */
export function secondsSince(startedAt: string | null | undefined, now: number): number | null {
  const started = startedAt ? Date.parse(startedAt) : Number.NaN
  return Number.isFinite(started) ? Math.max(0, (now - started) / 1000) : null
}

/** 実行中の学習のジョブが, 待つ間の流れのどこか */
export function jobWaitStep(job: Pick<JobInfo, 'state' | 'progress'>): WaitStep {
  if (job.state === 'finishing') return 'finish'
  return job.progress ? 'train' : 'data'
}

/** 学習の進み具合を言葉にした 1 文 (エポックの区切りの評価も, 使う人の言葉で書く) */
export function progressSentence(progress: Progress): string {
  const epochs = `${progress.total_epochs} エポックのうち ${progress.epoch} エポック目`
  if (progress.phase === 'valid') return `検証用のデータで評価しています (${epochs})。`
  if (progress.phase === 'train_eval') return `学習用のデータで評価しています (${epochs})。`
  return `学習しています (${epochs})。`
}

/**
 * 残り時間の量を分までで書く (「約 8 分」「約 1 時間 5 分」. 1 分未満は「1 分ほど」)
 *
 * 見積もりなので, 秒まで書くと正確そうに見えすぎる. 分は四捨五入する
 */
export function remainingAmount(seconds: number): string {
  if (seconds < 60) return '1 分ほど'
  const minutes = Math.round(seconds / 60)
  if (minutes < 60) return `約 ${minutes} 分`
  const rest = minutes % 60
  return `約 ${Math.floor(minutes / 60)} 時間${rest > 0 ? ` ${rest} 分` : ''}`
}

/**
 * 「残り」の後ろに, 早期終了なら「最大で」と量をつなぐ (数で始まる量の前は空白を入れる)
 */
export function remainingPhrase(seconds: number, mayStopEarly = false): string {
  const amount = remainingAmount(seconds)
  const head = mayStopEarly ? '最大で' : ''
  return `${head}${/^[0-9]/.test(amount) ? ' ' : ''}${amount}`
}

/**
 * 残り時間の 1 文 (1 秒より短ければ「まもなく」)
 *
 * バックエンドは最初のエポックを終えるまで残りを見積もらない. 早期終了を使う
 * 学習は予定より早く終わることがあるので, 上限として「最大で」と書く
 */
export function remainingSentence(
  seconds: number | null | undefined,
  mayStopEarly = false,
): string {
  if (seconds == null || !Number.isFinite(seconds))
    return '残り時間は、最初のエポックが終わると出ます。'
  if (seconds < 1) return 'まもなく終わります。'
  return `残りは${remainingPhrase(seconds, mayStopEarly)}です。`
}

/** 環境のジョブのコマンドを, 使う人の言葉にする (バーのラベルに使うので「。」で閉じない) */
export function describeCommand(command: string[]): string {
  const words = command.map((word) => word.split(/[\\/]/).pop() ?? word)
  if (words.includes('venv')) return 'Python の環境を作っています'
  if (words.includes('install')) {
    // 入れるもの (オプションとその値, Python の場所を除いた語)
    const rest = command.slice(command.indexOf('install') + 1)
    const packages = rest.filter(
      (word, index) => !word.startsWith('-') && !rest[index - 1]?.startsWith('--python'),
    )
    return packages.length > 0
      ? `学習に使うライブラリを入れています (${packages.length} 個)`
      : '学習に使うライブラリを入れています'
  }
  return '学習に使う環境を整えています'
}

/**
 * 環境のジョブの今の手順. サーバーはコマンドを始めるたびに「$ <コマンド>」を出力に書くので,
 * 出力の中で最も後ろに出たコマンドを今の手順にする (前のコマンドの出力が改行で終わらなくても
 * 見つかるように, 行の頭かは見ない). 出力が末尾だけで, どのコマンドも見つからなければ null
 * (誤った手順を出すより, 手順を出さない方がよいため)
 */
export function environmentStep(
  job: Pick<EnvironmentJob, 'commands' | 'output'>,
): { index: number; total: number; label: string } | null {
  const total = job.commands.length
  let index = -1
  let at = -1
  job.commands.forEach((command, i) => {
    const found = job.output.lastIndexOf(`$ ${command.join(' ')}`)
    if (found > at) {
      at = found
      index = i
    }
  })
  if (index < 0) return null
  return { index: index + 1, total, label: describeCommand(job.commands[index] ?? []) }
}
