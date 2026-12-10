import { describe, expect, it } from 'vitest'

import { environmentFailureCause, failureCause } from './failure'

/** 学習のジョブの出力だけで原因を決める */
const fromOutput = (output: string, returnCode: number | null = 1) =>
  failureCause({ error: null, output, returnCode })

describe('failureCause', () => {
  it('pandas の列が無いエラーから, 無い列の名前を出してデータの分析の段階へ案内する', () => {
    const cause = fromOutput(
      `Traceback\n  ...\nKeyError: "['wind_speed_lag1', 'rain'] not in index"`,
    )
    expect(cause.kind).toBe('column')
    expect(cause.title).toBe('データに「wind_speed_lag1」、「rain」の列がありません。')
    expect(cause.stage).toBe('data')
  })

  it('メモリが足りないエラーはメモリの原因にする', () => {
    expect(fromOutput('RuntimeError: CUDA out of memory. Tried to allocate').kind).toBe('memory')
    expect(fromOutput('MemoryError').kind).toBe('memory')
    expect(fromOutput('numpy.core._exceptions._ArrayMemoryError: Unable to allocate').kind).toBe(
      'memory',
    )
  })

  it('出力に手がかりが無く, 外から止められた終了コードならメモリの見込みを書く', () => {
    const cause = fromOutput('epoch 3', -9)
    expect(cause.kind).toBe('killed')
    expect(cause.title).toMatch(/メモリが足りなかったのかもしれません/)
    expect(fromOutput('epoch 3', 137).kind).toBe('killed')
  })

  it('ML-Found が loss を nan で止めたエラーは, 欠損か無限大の原因にする', () => {
    const cause = failureCause({
      error: 'FloatingPointError: train の loss が nan になりました',
      output: '',
      returnCode: 1,
    })
    expect(cause.kind).toBe('nonfinite')
    expect(cause.stage).toBe('data')
  })

  it('scikit-learn の欠損のエラーも欠損の原因にする', () => {
    expect(fromOutput('ValueError: Input contains NaN.').kind).toBe('nonfinite')
  })

  it('雛形のスクリプトが学習の前に止まった文から, データセットとモデルの定義を見分ける', () => {
    expect(
      fromOutput(
        '/p/outputs/dataset がありません. README の「次にすること」の 1 で, データセットを書き出してください',
      ),
    ).toMatchObject({ kind: 'dataset', stage: 'data' })
    expect(fromOutput('データセットに検証用の分割がありません. 最も良い')).toMatchObject({
      kind: 'split',
      stage: 'data',
    })
    expect(
      fromOutput(
        '/p/models/model.yaml がありません. README の「次にすること」の 2 で, モデルの定義を置いてください',
      ),
    ).toMatchObject({ kind: 'model', stage: 'model' })
  })

  it('作り方に要る既製の重みを読むノードが無い文は, README でなく作り方を変える案内にし, 同じ設定でやり直す案内は続けない', () => {
    const cause = fromOutput(
      '/p/models/model.yaml に既製の重みを読むノードがありません. 作り方が 「既製の特徴の上に頭だけ学習」なので, README の「次にすること」の 2 で, 既製の重みを読むノードを置いてください',
    )
    expect(cause).toMatchObject({ kind: 'based', stage: 'problem', rerun: false })
    expect(cause.title).toBe('モデルに既製の重みを読む部品がありません。')
    expect(cause.fix).toBe(
      '問題の設定で、作り方を「一から学習」に変えてください。文以外の入力なら、モデルの作成・選定で既製の重みを読む部品を置く方法もあります。',
    )
    expect(`${cause.title}${cause.fix}`).not.toContain('README')
  })

  it('入っていないパッケージの名前を出す', () => {
    const cause = fromOutput("ModuleNotFoundError: No module named 'lightgbm'")
    expect(cause.kind).toBe('package')
    expect(cause.title).toContain('「lightgbm」')
  })

  it('環境のジョブでネットワークにつながらないときは, もう一度「学習を開始」を押す案内にする', () => {
    const cause = environmentFailureCause(
      'error: Failed to fetch: `https://pypi.org/simple/torch/`\n  Caused by: dns error',
    )
    expect(cause.kind).toBe('network')
    expect(cause.title).toBe('ネットワークにつながらず、学習に使う環境を作れませんでした。')
    expect(cause.fix).toContain('もう一度「学習を開始」を押してください。')
  })

  it('環境のジョブでは, ネットワークのほかの原因を決めない', () => {
    expect(environmentFailureCause("ModuleNotFoundError: No module named 'setuptools'").kind).toBe(
      'unknown',
    )
    expect(environmentFailureCause('MemoryError').kind).toBe('unknown')
  })

  it('学習の途中の警告は, 末尾から離れていれば原因にしない', () => {
    const output = [
      'WARNING: CUDA out of memory, retrying with a smaller batch',
      'Connection refused (retrying)',
      ...Array.from({ length: 20 }, (_, i) => `epoch ${i}`),
      'ValueError: 壊れた値',
    ].join('\n')
    expect(fromOutput(output).kind).toBe('unknown')
  })

  it('プロジェクトの中のモジュールが無いときは, パッケージの原因にしない', () => {
    expect(fromOutput("ModuleNotFoundError: No module named 'models.custom'").kind).toBe('unknown')
  })

  it('メモリの原因は設定を変えるので, 同じ設定でやり直す案内を続けない', () => {
    expect(fromOutput('MemoryError').rerun).toBe(false)
    expect(fromOutput(`KeyError: "['rain'] not in index"`).rerun).toBe(true)
  })

  it('列の名前が数のときも, 1 つずつ括る', () => {
    expect(fromOutput('KeyError: "[0, 1] not in index"').title).toBe(
      'データに「0」、「1」の列がありません。',
    )
  })

  it('手がかりが無ければ, 原因が分からないと書く', () => {
    const cause = fromOutput('ValueError: 壊れた値')
    expect(cause.kind).toBe('unknown')
    expect(cause.title).toBe('原因が分かりませんでした。')
    expect(cause.stage).toBeNull()
  })
})
