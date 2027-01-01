import { describe, expect, it } from 'vitest'

import { batchAdvice, environmentFailureCause, failureCause, memoryFix } from './failure'

/** 学習のジョブの出力だけで原因を決める */
const fromOutput = (output: string, returnCode: number | null = 1) =>
  failureCause({ error: null, output, returnCode })

describe('Colab の学習の failureCause', () => {
  const onColab = (output: string, returnCode = 1) =>
    failureCause({ error: null, output, returnCode, onColab: true })

  it('続けられなかった理由の行を, スクリプトの文と取り違えずに出す', () => {
    const line = '[Colab] 失敗: Colab で GPU を確保できませんでした。別の GPU を選んでください。'
    const cause = onColab(`[Colab] GPU (T4) を確保しています。\n${line}\n`)
    expect(cause).toMatchObject({ kind: 'colab', rerun: false, relaunch: true })
    expect(cause.fix).toBe('Colab で GPU を確保できませんでした。別の GPU を選んでください。')
    // この PC の学習と, 最後の行でない場合は当てはめない
    expect(fromOutput(line).kind).not.toBe('colab')
    expect(onColab(`${line}\nMemoryError`).kind).toBe('memory')
  })

  it('この PC でだけ効く直し方を出さない', () => {
    const memory = onColab('torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2 GiB')
    expect(memory.fix).toMatch(/メモリの大きい GPU を選ぶ/)
    const killed = onColab('epoch 3', -9)
    expect(killed.title).toMatch(/Colab の計算機のメモリ/)
    const missing = onColab("ModuleNotFoundError: No module named 'lightgbm'")
    expect(missing.title).toMatch(/「lightgbm」が、Colab の計算機に入っていません。$/)
    expect(missing.rerun).toBe(false)
    const disk = onColab('OSError: [Errno 28] No space left on device')
    expect(disk.title).toMatch(/^Colab の計算機のディスク/)
    // GPU か設定を変えないと同じ失敗をするものは, 起動の画面へのボタンを先に出す
    for (const cause of [memory, killed, missing, disk]) {
      expect(cause).toMatchObject({ rerun: false, relaunch: true })
    }
    expect(fromOutput('torch.OutOfMemoryError: CUDA out of memory.').relaunch).toBeFalsy()
    const network = onColab('URLError: <urlopen error timed out>')
    for (const cause of [memory, killed, missing, disk, network]) {
      expect(cause.fix).not.toMatch(/ほかのアプリ|右上|つながっているかを確認/)
    }
  })
})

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

  it('PyTorch の CUDA と MPS のメモリ不足の文もメモリの原因にする', () => {
    expect(
      fromOutput('torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB').kind,
    ).toBe('memory')
    expect(fromOutput('RuntimeError: MPS backend out of memory (MPS allocated: 9 GB)').kind).toBe(
      'memory',
    )
    expect(fromOutput('RuntimeError: CUDA error: CUBLAS_STATUS_ALLOC_FAILED').kind).toBe('memory')
  })

  it('データを読み込むワーカーが OS に止められた文は, 強制終了の原因にする', () => {
    const cause = fromOutput(
      'RuntimeError: DataLoader worker (pid 4242) is killed by signal: Killed.',
    )
    expect(cause.kind).toBe('killed')
    expect(cause.title).toMatch(/^データを読み込むワーカーが OS に強制終了されました。/)
    expect(cause.rerun).toBe(false)
  })

  it('メモリの原因の直し方に, 実験の config のバッチサイズの半分を書く', () => {
    const cause = failureCause({
      error: 'OutOfMemoryError: CUDA out of memory.',
      output: '',
      returnCode: 1,
      config: { data: { batch_size: 32 } },
    })
    expect(cause.fix).toBe(
      '学習を起動する画面の「調整する」で「バッチサイズ」を 32 から 16 に下げて、「学習を開始」を押してください。ほかのアプリを閉じてメモリを空けるのも効きます。',
    )
    const killed = failureCause({
      error: null,
      output: 'epoch 3',
      returnCode: -9,
      config: { data: { batch_size: 5 } },
    })
    expect(killed.fix).toMatch(
      /それでも止まるなら、学習を起動する画面の「調整する」で「バッチサイズ」を 5 から 2 に下げて/,
    )
  })

  it('強制終了で今の値が 1 なら, メモリを空ける案内を重ねずにモデルを小さくする', () => {
    const cause = failureCause({
      error: null,
      output: 'epoch 3',
      returnCode: -9,
      config: { data: { batch_size: 1 } },
    })
    expect(cause.fix).toBe(
      'ほかのアプリを閉じてメモリを空けてから、もう一度試してください。それでも止まるなら、バッチサイズは 1 で下げられないので、モデルを小さくしてください。',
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

  it('テンプレートのスクリプトが学習の前に止まった文から, データセットとモデルの定義を見分ける', () => {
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

  it('作り方に要る学習済みの重みを読むノードが無い文は, 作り方を変える案内にし, 同じ設定でやり直す案内は続けない', () => {
    const cause = fromOutput(
      '/p/models/model.yaml に学習済みの重みを読むノードがありません. 作り方が「学習済みの特徴の上に頭だけ学習」なので, 学習済みの重みを使わないなら, 問題の設定の段階で作り方を「一から学習」に変えてください. 使うなら, モデルの作成・選定の段階で学習済みの重みを読むノードを定義に置いてください',
    )
    expect(cause).toMatchObject({ kind: 'based', stage: 'problem', rerun: false })
    expect(cause.title).toBe('モデルに学習済みの重みを読む部品がありません。')
    expect(cause.fix).toBe(
      '問題の設定で、作り方を「一から学習」に変えてください。画像の入力なら、モデルの作成・選定で、入力の後ろに学習済みの重みを読む部品 (tv.Model。学習済みの重み weights に IMAGENET1K_V1 などを選ぶ) を置き、その後ろに頭 (nn.Linear) をつなぐ方法もあります。',
    )
    expect(`${cause.title}${cause.fix}`).not.toContain('README')
  })

  it('入っていないパッケージの名前を出す', () => {
    const cause = fromOutput("ModuleNotFoundError: No module named 'lightgbm'")
    expect(cause.kind).toBe('package')
    expect(cause.title).toContain('「lightgbm」')
  })

  it('環境のジョブでネットワークにつながらないときは, もう一度「学習を開始」を押す案内にする', () => {
    const output =
      'error: Failed to fetch: `https://pypi.org/simple/torch/`\n  Caused by: dns error'
    const cause = environmentFailureCause(output)
    expect(cause.kind).toBe('network')
    expect(cause.title).toBe('ネットワークにつながらず、学習に使う環境を作れませんでした。')
    expect(cause.fix).toContain('もう一度「学習を開始」を押してください。')
    // できている環境に入れるだけのとき
    expect(environmentFailureCause(output, false).title).toBe(
      'ネットワークにつながらず、学習に使うライブラリを入れられませんでした。',
    )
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

  it('モデルの入力か出力の形がデータセットと合わないエラーは, モデルの作成・選定の段階へ案内する', () => {
    for (const line of [
      'RuntimeError: mat1 and mat2 shapes cannot be multiplied (8x10 and 12x4)',
      'RuntimeError: The size of tensor a (3) must match the size of tensor b (2) at non-singleton dimension 1',
      'RuntimeError: Given groups=1, weight of size [8, 3, 3, 3], expected input[1, 1, 28, 28] to have 3 channels, but got 1 channels instead',
    ]) {
      const cause = fromOutput(line)
      expect(cause.kind).toBe('shape')
      expect(cause.stage).toBe('model')
      expect(cause.fix).toMatch(/「入力と出力を作る」/)
      expect(cause.rerun).toBe(true)
    }
  })

  it('重みの読み込みで形が合わないエラーは, 形の食い違いでなく学習済みの重みの原因にする', () => {
    const header = fromOutput(
      'RuntimeError: Error(s) in loading state_dict for Net:\n\tsize mismatch for fc.weight: copying a param with shape torch.Size([10, 512]) from checkpoint',
    )
    expect(header.kind).toBe('pretrained')
    expect(header.stage).toBe('model')
    expect(header.rerun).toBe(false)
    // 部品ごとの行が多く, 見出しが末尾の行から外れたときも同じ
    const lines = Array.from(
      { length: 20 },
      (_, index) =>
        `\tsize mismatch for layer${index}.weight: copying a param with shape torch.Size([4]) from checkpoint`,
    )
    expect(
      fromOutput(['RuntimeError: Error(s) in loading state_dict for Net:', ...lines].join('\n'))
        .kind,
    ).toBe('pretrained')
  })

  it('学習の途中の形の警告が末尾に残っていても, 別の理由の失敗を形の食い違いにしない', () => {
    const warning =
      'UserWarning: Using a target size (torch.Size([8])) that is different to the input size (torch.Size([8, 1])).'
    expect(fromOutput(`${warning}\nepoch 3`, -9).kind).toBe('killed')
    expect(fromOutput(`${warning}\nValueError: 壊れた値`).kind).toBe('unknown')
  })

  it('正解のクラスの番号が出力の数より大きいエラーは, 番号が 0 から始まるかの確認を先に書く', () => {
    const cause = fromOutput('IndexError: Target 5 is out of bounds.')
    expect(cause.kind).toBe('target')
    expect(cause.title).toBe('正解のクラスの番号が、モデルの出力の数の範囲に入っていません。')
    expect(cause.stage).toBe('data')
    expect(cause.fix.indexOf('0 から始まっているか')).toBeLessThan(
      cause.fix.indexOf('出力の数をクラスの数'),
    )
  })

  it('正解のクラスの番号が負の数のエラーは, 出力の数でなくデータの分析へ案内する', () => {
    const cause = fromOutput('IndexError: Target -3 is out of bounds.')
    expect(cause.kind).toBe('target')
    expect(cause.stage).toBe('data')
    expect(cause.fix).not.toMatch(/出力の数/)
  })

  it('正解の値の型が分類に合わないエラーは, 整数に変える案内にし, やり直す案内を続けない', () => {
    const cause = fromOutput(
      'RuntimeError: expected target dtype to be Long or Byte, but got Float',
    )
    expect(cause.kind).toBe('targettype')
    expect(cause.stage).toBe('data')
    expect(cause.fix).toMatch(/整数に変えて/)
    expect(cause.rerun).toBe(false)
  })

  it('埋め込みの添字の型のエラーは, 正解の値の型の原因にしない', () => {
    expect(
      fromOutput(
        "RuntimeError: Expected tensor for argument #1 'indices' to have one of the following scalar types: Long, Int; but got torch.FloatTensor instead",
      ).kind,
    ).toBe('unknown')
    expect(fromOutput('RuntimeError: expected scalar type Long but found Float').kind).toBe(
      'unknown',
    )
  })

  it('MPS で使えない計算は, デバイスを cpu にする案内にする', () => {
    for (const line of [
      "NotImplementedError: The operator 'aten::foo' is not currently implemented for the MPS device.",
      'TypeError: Cannot convert a MPS Tensor to float64 dtype as the MPS framework does not support float64.',
    ]) {
      const cause = fromOutput(line)
      expect(cause.kind).toBe('device')
      expect(cause.fix).toMatch(/device を cpu/)
      expect(cause.rerun).toBe(false)
    }
  })

  it('ディスクの空きが無いエラーは, 原因をディスクの空きにする', () => {
    expect(fromOutput('OSError: [Errno 28] No space left on device').kind).toBe('disk')
  })

  it('テンプレートが出す学習するパラメータが無い文は, 頭を置く案内にする', () => {
    const cause = fromOutput(
      '学習するパラメータがありません. 頭だけ学習するなら, 学習済みの重みを読むノードの後ろに頭 (nn.Linear など) を置いてください',
    )
    expect(cause.kind).toBe('model')
    expect(cause.title).toBe('モデルに、学習する部品がありません。')
    expect(cause.stage).toBe('model')
  })

  it('テンプレートが出す出力の数が水準の数と合わない文は, 「入力と出力を作る」へ案内する', () => {
    const cause = fromOutput(
      'モデルの出力の形 [2, 1] が, 水準の数 3 と合いません. README の「次にすること」の 2 で, 出力の大きさを水準の数にしてください',
    )
    expect(cause.kind).toBe('model')
    expect(cause.title).toBe('モデルの出力の数が、学ぶ分位点の水準の数と合いません。')
    expect(cause.fix).toMatch(/「入力と出力を作る」/)
  })

  it('メモリとパッケージの原因は, 形の食い違いの文と一緒に出ても先に決める', () => {
    expect(
      fromOutput(
        'RuntimeError: mat1 and mat2 shapes cannot be multiplied\nRuntimeError: CUDA out of memory.',
      ).kind,
    ).toBe('memory')
    expect(fromOutput("size mismatch\nModuleNotFoundError: No module named 'timm'").kind).toBe(
      'package',
    )
  })

  it('PyTorch の形の言葉を含まない文は, 新しい原因のどれにもしない', () => {
    expect(fromOutput('RuntimeError: CUDA error: device-side assert triggered').kind).toBe(
      'unknown',
    )
  })

  it('テンプレートが自分で出した文で止まったときは, その文を理由に出す', () => {
    const line =
      'config の guards を直してください (fallback_action がありません). 外れたときの動きが action なら, 番号で選ぶ行動では guards.fallback_action に決めた行動の番号を書きます'
    const cause = fromOutput(`epoch 0\n${line}`)
    expect(cause.kind).toBe('script')
    expect(cause.title).toBe('学習の前の確認で止まりました。')
    expect(cause.fix).toBe(`スクリプトの文は「${line}」です。この文のとおりに直してください。`)
    expect(cause.rerun).toBe(true)
    // 実験のエラーがある, 終了コードが 1 でない, 例外の行, 英語だけの行は当てはめない
    expect(failureCause({ error: '壊れた', output: line, returnCode: 1 }).kind).toBe('unknown')
    expect(fromOutput(line, -9).kind).toBe('killed')
    expect(fromOutput(line, 2).kind).toBe('unknown')
    expect(fromOutput('ValueError: 壊れた値').kind).toBe('unknown')
    expect(fromOutput('stopped').kind).toBe('unknown')
  })

  it('評価の一部だけができていないときの文は, 学習の前に止まったとは書かない', () => {
    const line =
      '学習は終わり, 推論パッケージは outputs/churn/2026-12-27/10-00-00/inference に出来ています. ただし, 評価のうち「今のやり方との比較」は, 途中でエラーが出たのでできていません. 学習し直す前に, エラーの内容を outputs/churn/2026-12-27/10-00-00/train.log で確かめてください'
    const cause = fromOutput(`保存先: outputs/churn/2026-12-27/10-00-00\n${line}`)
    expect(cause.kind).toBe('evaluation')
    expect(cause.title).toBe('学習は終わりましたが、学習の後の評価にできていないものがあります。')
    expect(cause.fix).toBe(`スクリプトの文は「${line}」です。`)
  })

  it('見本の環境のまま止まったら, 動くかだけを試す方法より先に, 環境の書き換えを案内する', () => {
    const output = [
      '学習を始めませんでした。env.py の step に、見本の速さの式 (self.velocity = 0.9 * self.velocity + …) が残っているからです。見本は台の上の点を真ん中に寄せるだけの動きなので、学習しても、この課題の方策にはなりません。',
      '次のどちらかをしてから、もう一度学習してください。',
      '- env.py の ProjectEnv を、この課題の環境に書き換える (step の速さの式も、この課題の動きに替える)',
      '- Gymnasium に登録した環境を使うなら、config の env.id に登録名を書く',
      '学習のコードが動くかだけを試すなら、python train.py env.try_sample=true を実行してください。結果は trial_outputs に残し、方策パッケージは作りません。',
      '',
    ].join('\n')
    const cause = fromOutput(output)
    expect(cause.title).toBe('環境 (env.py) が見本のままなので、学習を始めませんでした。')
    expect(cause.fix).toMatch(
      /^プロジェクトの env\.py にある ProjectEnv を、この課題の環境に書き換えて/,
    )
    // 画面から起動した人はコマンドを打たないので, 設定の書き換え方で伝える
    expect(cause.fix).not.toContain('python train.py')
    expect(cause.relaunch).toBe(true)
  })

  it('例外の後ろに日本語の注記が付いても, テンプレートの文にしない', () => {
    const output = [
      'Traceback (most recent call last):',
      ...Array.from({ length: 30 }, (_, i) => `  File "layer${i}.py", line ${i}, in forward`),
      'RuntimeError: 壊れた',
      'ノード fc (nn.Linear) で起きたエラー',
    ].join('\n')
    expect(fromOutput(output).kind).toBe('unknown')
  })

  it('止まる前に出た別の案内の行は, テンプレートの文に混ぜない', () => {
    const output = [
      'models/policy.yaml に観測と行動の空間から既定の定義を書きました',
      'config の guards を直してください (壊れた)',
    ].join('\n')
    expect(fromOutput(output).fix).toBe(
      'スクリプトの文は「config の guards を直してください (壊れた)」です。この文のとおりに直してください。',
    )
  })

  it('足りないものの案内は, 始まりの行から後ろをまとめて出す', () => {
    const output = [
      'epoch 0',
      '機能 rl に必要なものがインストールされていません: gymnasium',
      '次にすること: 追加の依存に gymnasium を足す',
      '説明: https://example.com/rl',
    ].join('\n')
    const cause = fromOutput(output)
    expect(cause.kind).toBe('script')
    expect(cause.fix).toBe(
      'スクリプトの文は「機能 rl に必要なものがインストールされていません: gymnasium 次にすること: 追加の依存に gymnasium を足す 説明: https://example.com/rl」です。この文のとおりに直してください。',
    )
  })

  it('直す所を並べて止まったら, 何が起きたかと直す所の全てを出す', () => {
    const output = [
      'UserWarning: The `local_dir_use_symlinks` argument is deprecated',
      '  warnings.warn(',
      'モデル Enc「madebyollin/taesd」を読み込めません。',
      '- madebyollin/taesd はこの PC に保存されていません。環境変数 HF_HUB_OFFLINE を消して再起動してください。',
      '- モデルを替えるなら、問題の設定の Enc の行を直してください',
      '',
    ].join('\n')
    const cause = fromOutput(output)
    expect(cause.kind).toBe('script')
    expect(cause.title).toBe('モデル Enc「madebyollin/taesd」を読み込めません。')
    expect(cause.fix).toBe(
      'madebyollin/taesd はこの PC に保存されていません。環境変数 HF_HUB_OFFLINE を消して再起動してください。モデルを替えるなら、問題の設定の Enc の行を直してください。',
    )
    expect(cause.rerun).toBe(true)
    // 元のエラーの文に別の原因の言葉があっても, コードが書いた理由を先に出す
    const cited = fromOutput(`モデル m を読み込めません。\n- 元のエラー: Connection refused`)
    expect(cited.title).toBe('モデル m を読み込めません。')
    // 直す所が多くても省かない
    const faults = Array.from({ length: 20 }, (_, i) => `- 列 c${i} を直してください。`)
    const many = fromOutput(['式に、直す所があります。', ...faults].join('\n'))
    expect(many.title).toBe('式に、直す所があります。')
    expect(many.fix.match(/直してください。/g)).toHaveLength(20)
  })

  it('直す所を並べた形でも, 例外で止まったときと別の出力では当てはめない', () => {
    const listed = '直す所があります。\n- 列を直してください。'
    expect(fromOutput(listed, -9).kind).toBe('killed')
    expect(failureCause({ error: '壊れた', output: listed, returnCode: 1 }).kind).toBe('unknown')
    expect(fromOutput(`Traceback (most recent call last):\n${listed}`).kind).toBe('unknown')
    // 文でない行の後の箇条書きは, 何が起きたかの文が無いので, これまでどおり最後の行を出す
    expect(fromOutput('進み具合\n- 列を直してください。').title).toBe(
      '学習の前の確認で止まりました。',
    )
    // 段階へのボタンを出せる原因は, その案内を残す
    const dataset = fromOutput(
      '/p/outputs/dataset にデータセットがありません。\n- README の「次にすること」の 1 で、データの分析から書き出してください。',
    )
    expect(dataset.stage).toBe('data')
  })

  it('手がかりが無ければ, 原因が分からないと書く', () => {
    const cause = fromOutput('ValueError: 壊れた値')
    expect(cause.kind).toBe('unknown')
    expect(cause.title).toBe('原因が分かりませんでした。')
    expect(cause.stage).toBeNull()
  })
})

describe('batchAdvice と memoryFix', () => {
  it('data.batch_size の値で, 半分に下げるか, 下げられないか, 欄が無いかを決める', () => {
    expect(batchAdvice({ data: { batch_size: 64 } })).toEqual({ kind: 'lower', from: 64, to: 32 })
    expect(batchAdvice({ data: { batch_size: 3 } })).toEqual({ kind: 'lower', from: 3, to: 1 })
    expect(batchAdvice({ data: { batch_size: 1 } })).toEqual({ kind: 'minimum' })
    expect(batchAdvice({ data: { batch_size: '${oc.env:B}' } })).toEqual({ kind: 'absent' })
    expect(batchAdvice({ data: { batch_size: 0 } })).toEqual({ kind: 'absent' })
    expect(batchAdvice({ trainer: { epochs: 3 } })).toEqual({ kind: 'absent' })
    expect(batchAdvice(undefined)).toEqual({ kind: 'unknown' })
  })

  it('実験の詳細では「この設定で再実行」から値を下げる手順にする', () => {
    expect(memoryFix({ kind: 'lower', from: 8, to: 4 }, 'run')).toMatch(
      /^「この設定で再実行」を押し、「調整する」で「バッチサイズ」を 8 から 4 に下げて/,
    )
    expect(memoryFix({ kind: 'minimum' })).toMatch(
      /^バッチサイズは 1 なので、これ以上は下げられません。/,
    )
    expect(memoryFix({ kind: 'absent' })).toMatch(/「学習の設定の中身」を開き、/)
    expect(memoryFix({ kind: 'unknown' })).toMatch(/「バッチサイズ」を小さく \(半分が目安\) して/)
  })
})
