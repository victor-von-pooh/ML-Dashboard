import { isNonfiniteLoss } from './nonfiniteLoss'
import type { StageKey } from './stage'

/** 失敗の原因の種類 (分からなければ unknown) */
export type FailureKind =
  | 'memory'
  | 'killed'
  | 'column'
  | 'nonfinite'
  | 'dataset'
  | 'split'
  | 'model'
  | 'based'
  | 'package'
  | 'network'
  | 'shape'
  | 'target'
  | 'targettype'
  | 'device'
  | 'disk'
  | 'unknown'

/** 失敗の原因を使う人の言葉で書いたもの */
export interface FailureCause {
  kind: FailureKind
  /** 何が起きたか (「。」で閉じた文) */
  title: string
  /** どうすれば直るか (「。」で閉じた文. 分からなければ空) */
  fix: string
  /** 直す場所の段階 (ML-Studio の下でその段階へのボタンを出す. 無ければ null) */
  stage: StageKey | null
  /**
   * 直した後に「同じ設定でやり直す」で学習し直せるか (設定を変える必要がある原因は false.
   * 画面は true のときだけ, やり直すボタンの案内を直し方に続ける)
   */
  rerun: boolean
}

// 原因を探す出力の末尾の行の数. 学習の途中の警告 (再試行した接続など) を, 最後のエラーの
// 原因と取り違えないため, 終わりに近い行だけを見る
const TAIL_LINES = 15

// メモリが足りないときの文 (Python, PyTorch, NumPy)
const MEMORY = [
  /\bMemoryError\b/,
  /out of memory/i,
  /Unable to allocate/,
  /Cannot allocate memory/,
  /can't allocate memory/,
  /std::bad_alloc/,
]

// 表に列が無いときの pandas の文 (「"['a', 'b'] not in index"」など)
const COLUMN = [
  /KeyError: "\[(.+?)\] not in index"/,
  /KeyError: "None of \[Index\(\[(.+?)\]/,
  /\[(.+?)\] not found in axis/,
]

// 学習に使う値に欠損か無限大が残っているときの例外の文 (ML-Found の loss の止め方は別に見る)
const NONFINITE = [/Error: Input contains (NaN|infinity)/i, /Error: .*contains NaN/]

// 雛形の学習のスクリプトが, 学習の前に止まるときの文
const DATASET = [/データセットを書き出してください/, /dataset\.yaml.*(No such file|がありません)/]
const SPLIT = /検証用の分割がありません/
const MODEL = [
  /モデルの定義を置いてください/,
  /の定義にエラーがあります/,
  /model\.spec に定義の場所/,
]
// モデルの中身が学習に合わないときの雛形の文 (学習するパラメータが無い, 出力の幅が分位点の
// 水準の数と合わない)
const MODEL_CONTENT = [/学習するパラメータがありません/, /水準の数 \d+ と合いません/]

// モデルの入力か出力の形がデータと合わないときの PyTorch の文 (線形の層の入力の幅, 重みの
// 読み込み, 出力と正解の形, 画像のチャンネルの数)
const SHAPE = [
  /shapes cannot be multiplied/,
  /size mismatch/,
  /must match the size of tensor/,
  /expected input\[.*\] to have \d+ channels/,
  /Using a target size \(.*\) that is different to the input size/,
]
// 正解のクラスの番号が, モデルの出力の数の外にあるとき
const TARGET = /Target -?\d+ is out of bounds/
// 正解の値の型が, 分類の loss に合わないとき (回帰の値を分類として学ぶなど)
const TARGET_TYPE = /expected (scalar type|target dtype to be) Long/
// GPU (Apple の MPS) で使えない計算があるとき
const DEVICE = /not (currently )?implemented for the MPS device/i
// ディスクの空きが無いとき
const DISK = /No space left on device/

// 作り方が既製の重みを元に学ぶ (頭だけ, 一部, 全体の微調整) のに, 定義に既製の重みを読む
// ノードが無いとき (ML-Quest の雛形の BASED_CHECK の文)
const BASED = /既製の重みを読むノードがありません/

// 入っていないパッケージ (「.」を含む名前はプロジェクトの中のモジュールなので除く)
const PACKAGE = /ModuleNotFoundError: No module named '([^'.]+)'/

// ネットワークにつながらないときの文 (uv, git, Python のダウンロード)
const NETWORK = [
  /Could not resolve host/i,
  /Temporary failure in name resolution/i,
  /nodename nor servname provided/i,
  /Network is unreachable/i,
  /Failed to fetch/i,
  /failed to clone/i,
  /dns error/i,
  /error sending request/i,
  /Connection (refused|reset|timed out)/i,
  /URLError/,
]

// メモリが足りないときの直し方 (設定を変えるので, 同じ設定でやり直すボタンは案内しない)
const MEMORY_FIX =
  '学習を起動する画面の「詳しく」でバッチサイズ (batch_size) を小さくして、「学習を開始」を押してください。モデルを小さくするか、ほかのアプリを閉じてメモリを空けるのも効きます。'

// OS に止められた終了コード (macOS と Linux は, メモリが足りないとき SIGKILL で止める)
const KILLED = new Set([-9, 137])

/** 列の名前の並び ('a', 'b' か 0, 1) を, 画面に出す形にする */
function quoteColumns(text: string): string {
  const quoted = [...text.matchAll(/'([^']*)'/g)].map((match) => match[1] ?? '')
  const names = quoted.length > 0 ? quoted : text.split(',').map((name) => name.trim())
  return names.map((name) => `「${name}」`).join('、')
}

/** 空の行を除いた, 末尾の count 行 */
function tailOf(output: string, count: number): string {
  return output
    .split('\n')
    .filter((line) => line.trim() !== '')
    .slice(-count)
    .join('\n')
}

/** 原因が分からないとき */
const UNKNOWN: FailureCause = {
  kind: 'unknown',
  title: '原因が分かりませんでした。',
  fix: '',
  stage: null,
  rerun: true,
}

/**
 * 環境のジョブが失敗した原因を, 出力の末尾から決める
 *
 * 決めるのはネットワークだけ (パッケージのビルドの失敗にも `No module named` が出るなど,
 * 学習の原因の表は環境の出力で取り違えるため)
 *
 * @param output - 環境のジョブの出力
 * @returns 原因と直し方 (決められなければ unknown)
 */
export function environmentFailureCause(output: string): FailureCause {
  const text = tailOf(output, TAIL_LINES)
  if (NETWORK.some((pattern) => pattern.test(text))) {
    return {
      kind: 'network',
      title: 'ネットワークにつながらず、学習に使う環境を作れませんでした。',
      fix: 'ネットワークにつながっているかを確認してから、もう一度「学習を開始」を押してください。',
      stage: null,
      rerun: false,
    }
  }
  return UNKNOWN
}

/**
 * 学習のジョブが失敗した原因を, 実験のエラーの文と標準出力の末尾から決める
 *
 * よくある原因だけを文の形で見分け, 決められなければ unknown にする (誤った原因を出すより,
 * 分からないと書く方がよいため). 学習の途中の警告と取り違えないように, 出力は末尾の行だけを
 * 見る. 先に書いた原因ほど確かな手がかりなので, 上から順に見る
 *
 * @param error - 実験に残ったエラーの文 (無ければ null)
 * @param output - 標準出力
 * @param returnCode - 終了コード (無ければ null)
 * @returns 原因と直し方
 */
export function failureCause({
  error,
  output,
  returnCode,
}: {
  error: string | null | undefined
  output: string
  returnCode: number | null | undefined
}): FailureCause {
  const text = `${error ?? ''}\n${tailOf(output, TAIL_LINES)}`

  if (MEMORY.some((pattern) => pattern.test(text))) {
    return {
      kind: 'memory',
      title: 'メモリが足りなくなって止まりました。',
      fix: MEMORY_FIX,
      stage: null,
      rerun: false,
    }
  }
  if (isNonfiniteLoss(error)) {
    return {
      kind: 'nonfinite',
      title: '学習の途中で loss が nan か無限大になって止まりました。',
      fix: '学習に使う列に欠損か無限大が残っていないかを、データの分析の段階で確認してください。残っていれば、埋める手順を足して書き出し直してください。',
      stage: 'data',
      rerun: true,
    }
  }
  for (const pattern of COLUMN) {
    const match = pattern.exec(text)
    if (match) {
      return {
        kind: 'column',
        title: `データに${quoteColumns(match[1] ?? '')}の列がありません。`,
        fix: 'データの分析の段階で、この列を作る手順が消えていないかを確認し、データセットを書き出し直してください。',
        stage: 'data',
        rerun: true,
      }
    }
  }
  if (NONFINITE.some((pattern) => pattern.test(text))) {
    return {
      kind: 'nonfinite',
      title: '学習に使うデータに欠損か無限大が残っています。',
      fix: 'データの分析の段階で、欠損を埋めるか行を消す手順を足し、データセットを書き出し直してください。',
      stage: 'data',
      rerun: true,
    }
  }
  if (DATASET.some((pattern) => pattern.test(text))) {
    return {
      kind: 'dataset',
      title: '学習に使うデータセットがまだありません。',
      fix: 'データの分析の段階で、データセットを書き出してください。',
      stage: 'data',
      rerun: true,
    }
  }
  if (SPLIT.test(text)) {
    return {
      kind: 'split',
      title: 'データセットに検証用の分割がありません。',
      fix: 'データの分析の段階で、検証用の割合を 0 より大きくして、データセットを書き出し直してください。',
      stage: 'data',
      rerun: true,
    }
  }
  if (BASED.test(text)) {
    // 文を読む既製のモデルはまだ最後まで学習できないので, 必ず通る作り方の変え方を先に書く.
    // 作り方を変えると学習のスクリプトとモデルを作り直すので, 同じ設定でやり直す案内は続けない
    return {
      kind: 'based',
      title: 'モデルに既製の重みを読む部品がありません。',
      fix: '問題の設定で、作り方を「一から学習」に変えてください。文以外の入力なら、モデルの作成・選定で既製の重みを読む部品を置く方法もあります。',
      stage: 'problem',
      rerun: false,
    }
  }
  if (MODEL_CONTENT.some((pattern) => pattern.test(text))) {
    return {
      kind: 'model',
      title: 'モデルの中身が、この学習の設定に合っていません。',
      fix: 'モデルの作成・選定の段階で、学習する部品と出力の大きさを確認して、モデルを保存し直してください。どちらが合わないかは、下の「エラーの文」を開くと分かります。',
      stage: 'model',
      rerun: true,
    }
  }
  if (MODEL.some((pattern) => pattern.test(text))) {
    return {
      kind: 'model',
      title: 'モデルの定義が無いか、定義にエラーがあります。',
      fix: 'モデルの作成・選定の段階で、モデルを組んで保存してください。',
      stage: 'model',
      rerun: true,
    }
  }
  if (DISK.test(text)) {
    return {
      kind: 'disk',
      title: 'ディスクの空きが無くなって止まりました。',
      fix: '使わないファイルや古い実験を消して、ディスクの空きを増やしてください。',
      stage: null,
      rerun: true,
    }
  }
  if (DEVICE.test(text)) {
    // デバイスを変えるので, 同じ設定でやり直す案内は続けない
    return {
      kind: 'device',
      title: 'モデルに、この PC の GPU では使えない計算があります。',
      fix: '学習を起動する画面の「詳しく」で、デバイスを cpu にして「学習を開始」を押してください。',
      stage: null,
      rerun: false,
    }
  }
  if (TARGET_TYPE.test(text)) {
    // タスクを変えると学習のスクリプトを作り直すので, 同じ設定でやり直す案内は続けない
    return {
      kind: 'targettype',
      title: '正解の列の値が、分類のタスクに合いません。',
      fix: '問題の設定で、タスク (分類か回帰か) と正解の列が合っているかを確認してください。',
      stage: 'problem',
      rerun: false,
    }
  }
  if (TARGET.test(text)) {
    return {
      kind: 'target',
      title: '正解のクラスの番号が、モデルの出力の数を超えています。',
      fix: 'モデルの作成・選定の段階で、出力の大きさをクラスの数に合わせてください。クラスの番号が 0 から始まっているかも、データの分析の段階で確認してください。',
      stage: 'model',
      rerun: true,
    }
  }
  if (SHAPE.some((pattern) => pattern.test(text))) {
    return {
      kind: 'shape',
      title: 'モデルの入力か出力の形が、データと合いません。',
      fix: 'モデルの作成・選定の段階で、入力と出力の大きさをデータセットの列やクラスの数に合わせてください。',
      stage: 'model',
      rerun: true,
    }
  }
  const missing = PACKAGE.exec(text)
  if (missing) {
    return {
      kind: 'package',
      title: `学習に使うパッケージ「${missing[1] ?? ''}」が入っていません。`,
      fix: '学習を起動する画面の右上にある「追加の依存」で、このパッケージを入れてください。',
      stage: null,
      rerun: true,
    }
  }
  if (NETWORK.some((pattern) => pattern.test(text))) {
    return {
      kind: 'network',
      title: 'ネットワークにつながらず、必要なファイルをダウンロードできませんでした。',
      fix: 'ネットワークにつながっているかを確認してください。',
      stage: null,
      rerun: true,
    }
  }
  if (returnCode != null && KILLED.has(returnCode)) {
    return {
      kind: 'killed',
      title: '学習のプロセスが OS に強制終了されました。メモリが足りなかったのかもしれません。',
      fix: `ほかのアプリを閉じてメモリを空けてから、もう一度試してください。それでも止まるなら、${MEMORY_FIX}`,
      stage: null,
      rerun: false,
    }
  }
  return UNKNOWN
}
