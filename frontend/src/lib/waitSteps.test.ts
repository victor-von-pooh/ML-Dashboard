import { describe, expect, it } from 'vitest'

import {
  describeCommand,
  environmentStep,
  formatWait,
  jobWaitStep,
  progressSentence,
  remainingLabel,
  remainingSentence,
} from './waitSteps'

const venv = ['/usr/bin/uv', 'venv', '--seed', '--python', '/p/python', '/w/.venv']
const install = [
  '/usr/bin/uv',
  'pip',
  'install',
  '--python',
  '/w/.venv/bin/python',
  'ml-found @ git+https://example.com/ML-Found.git',
  'ml-eda[parquet] @ git+https://example.com/ML-EDA.git',
]

describe('waitSteps', () => {
  it('環境のジョブのコマンドを使う人の言葉にする (Python の場所は数えない)', () => {
    expect(describeCommand(venv)).toBe('Python の環境を作っています')
    expect(describeCommand(install)).toBe('学習に使うライブラリを入れています (2 個)')
    // 入れ直すライブラリの名前は, 指定と二重に数えない
    const again = ['uv', 'pip', 'install', '--reinstall-package', 'ml-found', 'ml-found @ git+x']
    expect(describeCommand(again)).toBe('学習に使うライブラリを入れています (1 個)')
    expect(describeCommand(['git', 'clone'])).toBe('学習に使う環境を整えています')
  })

  it('出力の中で最も後ろに出たコマンドを, 今の手順にする', () => {
    const commands = [venv, install]
    const mark = (command: string[]) => `$ ${command.join(' ')}`
    expect(environmentStep({ commands, output: '' })).toBeNull()
    expect(environmentStep({ commands, output: `${mark(venv)}\nUsing CPython\n` })).toMatchObject({
      index: 1,
      total: 2,
      label: 'Python の環境を作っています',
    })
    // 前のコマンドの出力が改行で終わらなくても見つける
    expect(
      environmentStep({ commands, output: `${mark(venv)}\nSeeding\r${mark(install)}\n` }),
    ).toMatchObject({ index: 2, label: '学習に使うライブラリを入れています (2 個)' })
    // 出力が末尾だけでも, 中身で 2 つ目と分かる
    expect(
      environmentStep({ commands, output: `Resolved 3 packages\n${mark(install)}\n` }),
    ).toMatchObject({ index: 2 })
    // 自分の行が末尾から押し出されたら, 誤った手順を出さない
    expect(environmentStep({ commands, output: 'Updated https://example.com\n' })).toBeNull()
  })

  it('学習の進み具合を言葉にする', () => {
    const progress = {
      phase: 'train',
      epoch: 3,
      total_epochs: 50,
      batch: 1,
      total_batches: 10,
      stage: 'batch',
      elapsed_sec: 1,
      updated_at: '',
      start_epoch: 1,
    }
    expect(progressSentence(progress)).toBe('学習しています (50 エポックのうち 3 エポック目)。')
    expect(progressSentence({ ...progress, phase: 'valid' })).toBe(
      '検証用のデータで評価しています (50 エポックのうち 3 エポック目)。',
    )
  })

  it('学習のジョブの段階を, 進み具合と状態から決める', () => {
    const local = { progress: null, place: 'local', run_id: null } as const
    expect(jobWaitStep({ ...local, state: 'running' })).toBe('data')
    expect(jobWaitStep({ ...local, state: 'finishing' })).toBe('finish')
    // Colab では, 実験ができるまでは計算機の環境を作っている
    const colab = { ...local, place: 'colab', state: 'running' } as const
    expect(jobWaitStep(colab)).toBe('environment')
    expect(jobWaitStep({ ...colab, run_id: 'demo/2026-11-28/10-00-00' })).toBe('data')
  })

  it('残り時間は分までで書き, 1 秒より短ければまもなくと書く', () => {
    // 見積もりなので分まで (四捨五入). 1 分未満は「1 分ほど」
    expect(remainingSentence(59.9)).toBe('残りは 1 分ほどです。')
    expect(remainingSentence(60)).toBe('残りは約 1 分です。')
    expect(remainingSentence(89)).toBe('残りは約 1 分です。')
    expect(remainingSentence(90)).toBe('残りは約 2 分です。')
    expect(remainingSentence(483)).toBe('残りは約 8 分です。')
    expect(remainingSentence(3599)).toBe('残りは約 1 時間です。')
    expect(remainingSentence(3900)).toBe('残りは約 1 時間 5 分です。')
    expect(remainingSentence(0.4)).toBe('まもなく終わります。')
    // 早期終了を使う学習は上限として書く (「約」は付けない)
    expect(remainingSentence(483, true)).toBe('残りは長くて 8 分ほどです。')
    expect(remainingSentence(41.2, true)).toBe('残りは長くて 1 分ほどです。')
    expect(remainingSentence(3900, true)).toBe('残りは長くて 1 時間 5 分ほどです。')
    expect(remainingSentence(0.4, true)).toBe('まもなく終わります。')
    // バーの横のラベル
    expect(remainingLabel(483)).toBe('残り約 8 分')
    expect(remainingLabel(30)).toBe('残り 1 分ほど')
    expect(remainingLabel(483, true)).toBe('長くて残り 8 分ほど')
    expect(remainingLabel(30, true)).toBe('長くて残り 1 分ほど')
  })

  it('残りがまだ無いときは, いつ出るかを書き, 終わるまで出ない学習では書かない', () => {
    expect(remainingSentence(null, false, 'epoch')).toBe(
      '残り時間は、最初のエポックが終わると出ます。',
    )
    expect(remainingSentence(null, true, 'valid')).toBe('残り時間は、最初の検証が終わると出ます。')
    expect(remainingSentence(null)).toBe('')
  })

  it('待った時間は 1 分まで秒の整数で書く', () => {
    expect(formatWait(12.7)).toBe('12 秒')
    expect(formatWait(75)).toBe('1 分 15 秒')
    expect(formatWait(Number.NaN)).toBe('0 秒')
  })
})
