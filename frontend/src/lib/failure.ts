import { isNonfiniteLoss } from './nonfiniteLoss'
import type { StageKey } from './stage'

/** 失敗の原因の種類 (分からなければ unknown) */
export type FailureKind =
  | 'memory'
  | 'column'
  | 'nonfinite'
  | 'dataset'
  | 'split'
  | 'model'
  | 'package'
  | 'network'
  | 'unknown'

/** 失敗の原因を使う人の言葉で書いたもの */
export interface FailureCause {
  kind: FailureKind
  /** 何が起きたか (「。」で閉じた 1 文) */
  title: string
  /** どうすれば直るか (「。」で閉じた文. 分からなければ空) */
  fix: string
  /** 直す場所の段階 (ML-Studio の下でその段階へのボタンを出す. 無ければ null) */
  stage: StageKey | null
}

// メモリが足りないときの文 (Python, PyTorch, NumPy, macOS の GPU)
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

// 学習に使う値に欠損か無限大が残っているときの文 (ML-Found の loss の止め方は別に見る)
const NONFINITE = [/Input contains (NaN|infinity)/i, /contains NaN/, /\bnan values?\b/i]

// 雛形の学習のスクリプトが, 学習の前に止まるときの文
const DATASET = [/データセットを書き出してください/, /dataset\.yaml.*(No such file|がありません)/]
const SPLIT = /検証用の分割がありません/
const MODEL = [
  /モデルの定義を置いてください/,
  /の定義にエラーがあります/,
  /model\.spec に定義の場所/,
]

// 入っていないパッケージ
const PACKAGE = /ModuleNotFoundError: No module named '([^']+)'/

// ネットワークにつながらないときの文 (uv, git, Python, PyTorch のダウンロード)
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

// メモリが足りないときの直し方
const MEMORY_FIX =
  '学習を起動する画面の「詳しく」でバッチサイズ (batch_size) を小さくしてから、学習し直してください。モデルを小さくするか、ほかのアプリを閉じてメモリを空けるのも効きます。'

// 外から止められた (macOS と Linux はメモリが足りないとき SIGKILL で止める) 終了コード
const KILLED = new Set([-9, 137])

/** 列の名前の並び ('a', 'b') を「a」、「b」にする */
function quoteColumns(text: string): string {
  const names = [...text.matchAll(/'([^']*)'/g)].map((match) => match[1] ?? '')
  const list = names.length > 0 ? names : [text]
  return list.map((name) => `「${name}」`).join('、')
}

/**
 * 学習のジョブか環境のジョブが失敗した原因を, エラーの文と出力の末尾から決める
 *
 * よくある原因だけを文の形で見分け, 決められなければ unknown にする (誤った原因を出すより,
 * 分からないと書く方がよいため). 先に書いた原因ほど確かな手がかりなので, 上から順に見る
 *
 * @param error - 実験に残ったエラーの文 (無ければ null)
 * @param output - 標準出力の末尾
 * @param returnCode - 終了コード (無ければ null)
 * @param environment - 環境のジョブか (直し方の文が変わる)
 * @returns 原因と直し方
 */
export function failureCause({
  error,
  output,
  returnCode,
  environment = false,
}: {
  error: string | null | undefined
  output: string
  returnCode: number | null | undefined
  environment?: boolean
}): FailureCause {
  const text = `${error ?? ''}\n${output}`
  const rerun = environment
    ? 'もう一度「学習を開始」を押してください。'
    : '「同じ設定でやり直す」を押してください。'

  if (MEMORY.some((pattern) => pattern.test(text))) {
    return {
      kind: 'memory',
      title: 'メモリが足りなくなって止まりました。',
      fix: MEMORY_FIX,
      stage: null,
    }
  }
  if (!environment && isNonfiniteLoss(error)) {
    return {
      kind: 'nonfinite',
      title: '学習の途中で loss が数でなくなり (nan か無限大)、止まりました。',
      fix: '学習に使う列に欠損か無限大が残っていないかを、データの分析の段階で確認してください。残っていれば、埋める手順を足して書き出し直します。',
      stage: 'data',
    }
  }
  for (const pattern of COLUMN) {
    const match = pattern.exec(text)
    if (match) {
      return {
        kind: 'column',
        title: `データに${quoteColumns(match[1] ?? '')}の列がありません。`,
        fix: 'データの分析の段階で、この列を作る手順が残っているかを確認し、データセットを書き出し直してください。その後で、ここに戻って学習し直します。',
        stage: 'data',
      }
    }
  }
  if (NONFINITE.some((pattern) => pattern.test(text))) {
    return {
      kind: 'nonfinite',
      title: '学習に使うデータに欠損か無限大が残っています。',
      fix: 'データの分析の段階で、欠損を埋めるか行を消す手順を足し、データセットを書き出し直してください。',
      stage: 'data',
    }
  }
  if (DATASET.some((pattern) => pattern.test(text))) {
    return {
      kind: 'dataset',
      title: '学習に使うデータセットがまだありません。',
      fix: 'データの分析の段階で、データセットを書き出してください。',
      stage: 'data',
    }
  }
  if (SPLIT.test(text)) {
    return {
      kind: 'split',
      title: 'データセットに検証用の分割がありません。',
      fix: 'データの分析の段階で、検証用の割合を 0 より大きくして、データセットを書き出し直してください。',
      stage: 'data',
    }
  }
  if (MODEL.some((pattern) => pattern.test(text))) {
    return {
      kind: 'model',
      title: 'モデルの定義が無いか、定義にエラーがあります。',
      fix: 'モデルの作成・選定の段階で、モデルを組んで保存してください。',
      stage: 'model',
    }
  }
  const missing = PACKAGE.exec(text)
  if (missing) {
    return {
      kind: 'package',
      title: `学習に使うパッケージ「${missing[1] ?? ''}」が入っていません。`,
      fix: '上の「追加の依存」で入れてから、学習し直してください。',
      stage: null,
    }
  }
  if (NETWORK.some((pattern) => pattern.test(text))) {
    return {
      kind: 'network',
      title: environment
        ? 'ネットワークにつながらず、学習に使う環境を作れませんでした。'
        : 'ネットワークにつながらず、必要なファイルを取れませんでした。',
      fix: `ネットワークにつながっているかを確認してから、${rerun}`,
      stage: null,
    }
  }
  if (returnCode != null && KILLED.has(returnCode)) {
    return {
      kind: 'memory',
      title: '学習のプロセスが外から止められました。多くはメモリが足りないときに起きます。',
      fix: MEMORY_FIX,
      stage: null,
    }
  }
  return { kind: 'unknown', title: '原因が分かりませんでした。', fix: '', stage: null }
}
