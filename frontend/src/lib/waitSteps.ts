import type { EnvironmentJob, JobInfo, Progress } from '../api/client'
import { formatDuration } from './format'

/** 学習を待つ間の段階 (起動の画面からジョブの詳細までの順) */
export type WaitStep = 'environment' | 'data' | 'train' | 'finish'

/** 段階の名前 (待つ間の並びに出す) */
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

/** 実行中の学習のジョブが, 待つ間のどの段階か */
export function jobWaitStep(job: Pick<JobInfo, 'state' | 'progress'>): WaitStep {
  if (job.state === 'finishing') return 'finish'
  return job.progress ? 'train' : 'data'
}

/** 学習の進み具合を言葉にした 1 文 (エポックの区切りの評価も, 使う人の言葉で書く) */
export function progressSentence(progress: Progress): string {
  const epochs = `${progress.epoch} / ${progress.total_epochs} エポック`
  if (progress.phase === 'valid') return `検証用のデータで確かめています (${epochs})。`
  if (progress.phase === 'train_eval') return `学習用のデータで評価しています (${epochs})。`
  return `学習しています (${epochs})。`
}

/** 環境のジョブのコマンドを, 使う人の言葉にする */
export function describeCommand(command: string[]): string {
  const words = command.map((word) => word.split(/[\\/]/).pop() ?? word)
  if (words.includes('venv')) return 'Python の環境を作っています。'
  if (words.includes('install')) {
    // 入れるもの (オプションとその値, Python の場所を除いた語)
    const rest = command.slice(command.indexOf('install') + 1)
    const packages = rest.filter(
      (word, index) => !word.startsWith('-') && !rest[index - 1]?.startsWith('--python'),
    )
    return packages.length > 0
      ? `学習に使うパッケージを入れています (${packages.length} 個)。`
      : '学習に使うパッケージを入れています。'
  }
  return '学習に使う環境を整えています。'
}

/**
 * 環境のジョブの今の手順. サーバーはコマンドを始めるたびに「$ <コマンド>」の行を出力に書くので,
 * 最後のその行がどのコマンドかで決める (出力が末尾だけでも数えられるように, 行の数でなく中身で
 * 比べる. 見つからなければ行の数で数える)
 */
export function environmentStep(
  job: Pick<EnvironmentJob, 'commands' | 'output'>,
): { index: number; total: number; label: string } | null {
  const total = job.commands.length
  if (total === 0) return null
  const marks = job.output.split('\n').filter((line) => line.startsWith('$ '))
  const last = marks[marks.length - 1]
  const found = job.commands.findIndex((command) => `$ ${command.join(' ')}` === last)
  const index = Math.min(total, Math.max(1, found >= 0 ? found + 1 : marks.length))
  const command = job.commands[index - 1] ?? []
  return { index, total, label: describeCommand(command) }
}
