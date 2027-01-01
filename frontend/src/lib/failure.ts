import memoryErrors from './memory-errors.json'
import { isNonfiniteLoss } from './nonfiniteLoss'
import { STAGE_NAMES, type StageKey } from './stage'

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
  | 'pretrained'
  | 'target'
  | 'targettype'
  | 'device'
  | 'disk'
  | 'script'
  | 'evaluation'
  | 'colab'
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
  /** 学習を起動する画面で場所や GPU を選び直すと直ることがあるか (その画面へのボタンを先に出す) */
  relaunch?: boolean
}

// 原因を探す出力の末尾の行の数. 学習の途中の警告 (再試行した接続など) を, 最後のエラーの
// 原因と取り違えないため, 終わりに近い行だけを見る. メモリの見分けはサーバーも同じ数で行う
const TAIL_LINES = memoryErrors.tail_lines

// メモリが足りないときの文 (Python, PyTorch の CUDA と MPS, NumPy). 進捗の応答の文を作る
// サーバー (core/memory.py) と同じ並びを memory-errors.json に置く
const MEMORY = memoryErrors.memory.map(({ pattern, flags }) => new RegExp(pattern, flags))
// データを読み込むワーカー (DataLoader の worker) が OS に止められたときの PyTorch の文
const KILLED_TEXT = memoryErrors.killed.map(({ pattern, flags }) => new RegExp(pattern, flags))

// 表に列が無いときの pandas の文 (「"['a', 'b'] not in index"」など)
const COLUMN = [
  /KeyError: "\[(.+?)\] not in index"/,
  /KeyError: "None of \[Index\(\[(.+?)\]/,
  /\[(.+?)\] not found in axis/,
]

// 学習に使う値に欠損か無限大が残っているときの例外の文 (ML-Found の loss の止め方は別に見る)
const NONFINITE = [/Error: Input contains (NaN|infinity)/i, /Error: .*contains NaN/]

// テンプレートの学習のスクリプトが, 学習の前に止まるときの文
const DATASET = [
  /データセットを書き出してください/,
  /dataset\.yaml.*(No such file|がありません)/,
  / にデータセットがありません。$/m,
]
const SPLIT = /検証用の分割がありません/
const MODEL = [
  /モデルの定義を置いてください/,
  /の定義にエラーがあります/,
  /model\.spec に定義の場所/,
]
// テンプレートの学習のスクリプトが, モデルの中身が学習に合わないときに出す文
// (学習するパラメータが無い, 出力の数が分位点の水準の数と合わない)
const NO_TRAINABLE = /学習するパラメータがありません/
const QUANTILE_WIDTH = /水準の数 \d+ と合いません/

// 学習済みの重みかチェックポイントを読むときに, 形が合わない部品があるときの PyTorch の文
// (読み込みのエラーの後に部品ごとの行が続き, 末尾の行に見出しが残らないこともあるので,
// 部品ごとの行も見る)
const STATE_DICT = [
  /size mismatch for \S+: copying a param/,
  /loading state_dict[\s\S]*size mismatch/,
]
// モデルの入力か出力の形がデータと合わないときの PyTorch の例外の文 (線形の層の入力の数,
// 出力と正解の形, 画像のチャンネルの数). 学習の途中に何度も出る警告 (UserWarning) の文は
// 入れない (別の理由で止まったときに, 末尾に残った警告で取り違えるため)
const SHAPE = [
  /shapes cannot be multiplied/,
  /size mismatch/,
  /must match the size of tensor/,
  /expected input\[.*\] to have \d+ channels/,
]
// 正解のクラスの番号が, モデルの出力の数の範囲に無いとき (負の番号は欠損などの値)
const TARGET = /Target (-?)\d+ is out of bounds/
// 分類の loss に渡した正解の値の型が整数でないとき (cross_entropy と nll_loss の文.
// `expected scalar type Long` は埋め込みの添字などでも出るので見ない)
const TARGET_TYPE = /expected target dtype to be Long/
// GPU (Apple の MPS) で使えない計算があるとき
const DEVICE = [
  /not (currently )?implemented for the MPS device/i,
  /MPS (framework|does not support|backend)/,
]
// ディスクの空きが無いとき
const DISK = /No space left on device/

// 作り方が学習済みの重みを元に学ぶ (頭だけ, 一部, 全体の微調整) のに, 定義に学習済みの重みを読む
// ノードが無いとき (ML-Quest のテンプレートの BASED_CHECK の文)
const BASED = /学習済みの重みを読むノードがありません/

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

/**
 * メモリが足りないときに下げるバッチサイズの様子
 *
 * - lower: 今の値 from を to (半分) に下げる
 * - minimum: 今の値が 1 で, これ以上は下げられない
 * - absent: 実験の config に `data.batch_size` が無い (起動の画面に欄が出ないスクリプト)
 * - unknown: 実験の config が分からない (実験が無いか, まだ読んでいない)
 */
export type BatchAdvice =
  | { kind: 'lower'; from: number; to: number }
  | { kind: 'minimum' }
  | { kind: 'absent' }
  | { kind: 'unknown' }

/**
 * 落ちた実験の config から, メモリが足りないときに下げるバッチサイズを決める
 *
 * 見るのは起動の画面の「バッチサイズ」の欄と同じ `data.batch_size` だけ. 要るメモリは
 * バッチサイズにおおよそ比例するが, どこまで下げれば収まるかは測らないと分からないので,
 * 半分 (切り捨て) ずつ下げて試す
 *
 * @param config - 実験の config (default と合わせたもの. 分からなければ undefined)
 * @returns 下げる値の様子
 */
export function batchAdvice(config: unknown): BatchAdvice {
  if (config === undefined || config === null || typeof config !== 'object') {
    return { kind: 'unknown' }
  }
  const data = (config as Record<string, unknown>).data
  const value =
    data !== null && typeof data === 'object'
      ? (data as Record<string, unknown>).batch_size
      : undefined
  if (typeof value !== 'number' || !Number.isInteger(value) || value < 1) {
    return { kind: 'absent' }
  }
  if (value === 1) return { kind: 'minimum' }
  return { kind: 'lower', from: value, to: Math.floor(value / 2) }
}

/** 直し方を出す画面 (ジョブの詳細か実験の詳細. 学習し直す操作の場所が違う) */
export type FailurePlace = 'job' | 'run'

// メモリを空ける案内 (どの直し方にも添える)
const FREE_MEMORY = 'ほかのアプリを閉じてメモリを空けるのも効きます。'
// Colab の計算機では, ほかのアプリの代わりに GPU を選び直せる
const BIGGER_GPU = '学習を起動する画面で、メモリの大きい GPU を選ぶのも効きます。'

// Colab の学習を見守るプロセスが, 続けられなかった理由を書く行 (core/colab_runner.py の
// FAILED_PREFIX)
const COLAB_FAILED = /^\[Colab\] 失敗: (.+)$/

/** 同じ設定でやり直すボタンの名前 (Colab では残高が減るので, 場所も書く) */
export function rerunLabel(onColab: boolean): string {
  return onColab ? '同じ設定でやり直す (Colab)' : '同じ設定でやり直す'
}

/**
 * メモリが足りないときの直し方 (設定を変えるので, 同じ設定でやり直すボタンは案内しない)
 *
 * @param advice - 下げるバッチサイズの様子
 * @param place - 直し方を出す画面
 * @param onColab - Colab で学習したか
 * @returns 「。」で閉じた直し方
 */
export function memoryFix(
  advice: BatchAdvice,
  place: FailurePlace = 'job',
  onColab = false,
): string {
  const free = onColab ? BIGGER_GPU : FREE_MEMORY
  // 実験の詳細からは, 実験の設定のまま値だけを変えて学習し直せる
  const lead =
    place === 'run'
      ? '「この設定で再実行」を押し、「調整する」で'
      : '学習を起動する画面の「調整する」で'
  switch (advice.kind) {
    case 'lower':
      return `${lead}「バッチサイズ」を ${advice.from} から ${advice.to} に下げて、「学習を開始」を押してください。${free}`
    case 'minimum':
      return onColab
        ? 'バッチサイズは 1 なので、これ以上は下げられません。モデルを小さくするか、学習を起動する画面でメモリの大きい GPU を選んでください。'
        : 'バッチサイズは 1 なので、これ以上は下げられません。モデルを小さくするか、ほかのアプリを閉じてメモリを空けてから、もう一度学習してください。'
    case 'absent':
      return `${lead}「学習の設定の中身」を開き、学習のスクリプトのバッチサイズにあたる値を小さくして、「学習を開始」を押してください。${free}`
    case 'unknown':
      return `${lead}「バッチサイズ」を小さく (半分が目安) して、「学習を開始」を押してください。モデルを小さくするか、${free}`
  }
}

// モデルの入力と出力の形をデータセットに合わせ直す直し方 (準備の確認の reshapeHint と同じボタンの名前)
const RESHAPE_FIX = `${STAGE_NAMES.model}の段階で「入力と出力を作る」を押し、定義を保存し直してください。入力と出力の形を、データセットに合わせて作り直します。`

// OS に止められた終了コード (macOS と Linux は, メモリが足りないとき SIGKILL で止める.
// シェルを挟むと 137)
const KILLED = new Set(memoryErrors.killed_codes)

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

// 日本語の文字 (ひらがな, カタカナ, 漢字)
const JAPANESE = /[\u3040-\u30ff\u4e00-\u9fff]/
// Python の例外の行 (「ValueError: …」など). テンプレートが出す文と分けるため
const EXCEPTION_LINE = /^[\w.]*(Error|Exception|Warning)\b/
// Python のトレースバックの始まり. テンプレートは print と sys.exit(1) で止まりトレースバックを出さない
// ので, これがあれば例外で止まった (例外の後ろに日本語の注記が付いても取り違えないため)
const TRACEBACK = /Traceback \(most recent call last\):/
// 何行にもわたるテンプレートの文の始まり (足りないものの案内. 2〜5 行). ほかの文は最後の 1 行だけを
// 出す (止まる前に出た別の案内の行を混ぜないため)
const SCRIPT_START = /に必要なものがインストールされていません|バージョンが足りません/
// 学習を終えて推論パッケージまで作り, 評価の一部だけができていないときのテンプレートの文. 実験の記録が
// あればジョブは「完了」になり, ここには来ない. 実験を消すか, プロジェクトの登録を外した後は, 残った
// 出力だけで見分ける
const EVALUATION_MISSING = /^学習は終わり, 推論パッケージは .+ に出来ています/
// 方策のプロジェクトの環境 (env.py) を見本から書き換えていないときのテンプレートの文. 5 行あり, 最後の行は動くか
// だけを試す方法なので, 最後の行だけを出すと, 環境を書き換えることが伝わらない
const SAMPLE_ENVIRONMENT = /学習を始めませんでした。env\.py の step に/
// 何行にもわたる文の始まりを探す末尾の行の数
const SCRIPT_LINES = 5
// 式で組み立てた学習のコードが, 直す所を 1 つずつ書く行の始まり
const LISTED = '- '

/**
 * テンプレートの学習のスクリプトが, 自分で理由の文を出して止まったときの, その文を返す
 *
 * テンプレートは学習の前の確認で止まるとき, 日本語の文を出して終了コード 1 で終わる. 実験のエラーが無く,
 * トレースバックが無く, 出力の最後の行が例外でない日本語の文なら, その行を理由として出す.
 * 足りないものと見本の環境の案内 (2〜5 行) は, 始まりの行から後ろをまとめて出す. 「原因が分かりません
 * でした」と出すより, スクリプトが書いた直し方を読めるほうがよいため
 *
 * @param error - 実験に残ったエラーの文 (無ければ null)
 * @param output - 標準出力
 * @param returnCode - 終了コード (無ければ null)
 * @returns 末尾の行をつないだ文 (当てはまらなければ null)
 */
function scriptMessage(
  error: string | null | undefined,
  output: string,
  returnCode: number | null | undefined,
): string | null {
  if (error || returnCode !== 1) return null
  // トレースバックは何十行にもなるので, 出力の全体から探す
  if (TRACEBACK.test(output)) return null
  const lines = tailOf(output, SCRIPT_LINES)
    .split('\n')
    .map((line) => line.trim())
  const last = lines[lines.length - 1] ?? ''
  if (!JAPANESE.test(last) || EXCEPTION_LINE.test(last)) return null
  // 足りないものと見本の環境の案内は, 始まりの行から後ろをまとめる
  const start = lines.findIndex((line) => SCRIPT_START.test(line) || SAMPLE_ENVIRONMENT.test(line))
  return start >= 0 ? lines.slice(start).join(' ') : last
}

/**
 * 式で組み立てた学習のコードが, 直す所を並べて止まったときの文を返す
 *
 * コードは, 何が起きたかを 1 行目に, 直す所を「- 」で始まる行に 1 つずつ書いて, 終了コード 1 で
 * 終わる. 最後の行だけを出すと何が起きたかが分からないので, 全ての行を返す
 *
 * @param error - 実験に残ったエラーの文 (無ければ null)
 * @param output - 標準出力
 * @param returnCode - 終了コード (無ければ null)
 * @returns 何が起きたかの文と, 直す所をつないだ文 (当てはまらなければ null)
 */
function listedMessage(
  error: string | null | undefined,
  output: string,
  returnCode: number | null | undefined,
): { title: string; fix: string } | null {
  if (error || returnCode !== 1 || TRACEBACK.test(output)) return null
  const lines = output.split('\n').filter((line) => line.trim() !== '')
  const head = lines.findLastIndex((line) => !line.startsWith(LISTED))
  const title = lines[head]?.trim() ?? ''
  const listed = lines.slice(head + 1).map((line) => line.slice(LISTED.length).trim())
  if (listed.length === 0 || !JAPANESE.test(title) || !title.endsWith('。')) return null
  const fix = listed.map((line) => (line.endsWith('。') ? line : `${line}。`)).join('')
  return { title, fix }
}

/**
 * 環境のジョブが失敗した原因を, 出力の末尾から決める
 *
 * 決めるのはネットワークだけ (パッケージのビルドの失敗にも `No module named` が出るなど,
 * 学習の原因の表は環境の出力で取り違えるため)
 *
 * @param output - 環境のジョブの出力
 * @param creates - 環境を作るジョブか (false なら, できている環境に入れるだけ)
 * @returns 原因と直し方 (決められなければ unknown)
 */
export function environmentFailureCause(output: string, creates = true): FailureCause {
  const text = tailOf(output, TAIL_LINES)
  if (NETWORK.some((pattern) => pattern.test(text))) {
    return {
      kind: 'network',
      title: creates
        ? 'ネットワークにつながらず、学習に使う環境を作れませんでした。'
        : 'ネットワークにつながらず、学習に使うライブラリを入れられませんでした。',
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
 * @param config - 実験の config (メモリが足りないときの下げる値に使う. 分からなければ undefined)
 * @param place - 直し方を出す画面 (既定はジョブの詳細)
 * @param onColab - Colab で学習したか (既定はこの PC)
 * @returns 原因と直し方
 */
export function failureCause({
  error,
  output,
  returnCode,
  config,
  place = 'job',
  onColab = false,
}: {
  error: string | null | undefined
  output: string
  returnCode: number | null | undefined
  config?: unknown
  place?: FailurePlace
  onColab?: boolean
}): FailureCause {
  // Colab で続けられなかった理由は, 必ず最後の行に出る. 学習の出力から決める原因より確か
  const colabReason = onColab ? COLAB_FAILED.exec(tailOf(output, 1))?.[1] : undefined
  if (colabReason) {
    return {
      kind: 'colab',
      title: 'Colab で学習を続けられませんでした。',
      fix: colabReason,
      stage: null,
      rerun: false,
      relaunch: true,
    }
  }
  const text = `${error ?? ''}\n${tailOf(output, TAIL_LINES)}`
  const advice = batchAdvice(config)
  const fixMemory = memoryFix(advice, place, onColab)
  // 強制終了は, メモリを空けて試した後にバッチサイズを下げる (値が 1 なら下げられないので,
  // メモリを空ける案内を重ねずにモデルを小さくする)
  const fixKilled = onColab
    ? fixMemory
    : 'ほかのアプリを閉じてメモリを空けてから、もう一度試してください。' +
      (advice.kind === 'minimum'
        ? 'それでも止まるなら、バッチサイズは 1 で下げられないので、モデルを小さくしてください。'
        : `それでも止まるなら、${fixMemory}`)
  if (MEMORY.some((pattern) => pattern.test(text))) {
    return {
      kind: 'memory',
      title: 'メモリが足りなくなって止まりました。',
      fix: fixMemory,
      stage: null,
      rerun: false,
      relaunch: onColab,
    }
  }
  if (KILLED_TEXT.some((pattern) => pattern.test(text))) {
    return {
      kind: 'killed',
      title:
        'データを読み込むワーカーが OS に強制終了されました。メモリが足りなかったのかもしれません。',
      fix: fixKilled,
      stage: null,
      rerun: false,
      relaunch: onColab,
    }
  }
  if (isNonfiniteLoss(error)) {
    return {
      kind: 'nonfinite',
      title: '学習の途中で loss が nan か無限大になって止まりました。',
      fix: `学習に使う列に欠損か無限大が残っていないかを、${STAGE_NAMES.data}の段階で確認してください。残っていれば、埋める手順を足して書き出し直してください。`,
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
        fix: `${STAGE_NAMES.data}の段階で、この列を作る手順が消えていないかを確認し、データセットを書き出し直してください。`,
        stage: 'data',
        rerun: true,
      }
    }
  }
  if (NONFINITE.some((pattern) => pattern.test(text))) {
    return {
      kind: 'nonfinite',
      title: '学習に使うデータに欠損か無限大が残っています。',
      fix: `${STAGE_NAMES.data}の段階で、欠損を埋めるか行を消す手順を足し、データセットを書き出し直してください。`,
      stage: 'data',
      rerun: true,
    }
  }
  if (DATASET.some((pattern) => pattern.test(text))) {
    return {
      kind: 'dataset',
      title: '学習に使うデータセットがまだありません。',
      fix: `${STAGE_NAMES.data}の段階で、データセットを書き出してください。`,
      stage: 'data',
      rerun: true,
    }
  }
  if (SPLIT.test(text)) {
    return {
      kind: 'split',
      title: 'データセットに検証用の分割がありません。',
      fix: `${STAGE_NAMES.data}の段階で、検証用の割合を 0 より大きくして、データセットを書き出し直してください。`,
      stage: 'data',
      rerun: true,
    }
  }
  if (BASED.test(text)) {
    // 文を読む学習済みのモデルはまだ最後まで学習できないので, 必ず通る作り方の変え方を先に書く.
    // 作り方を変えると学習のスクリプトとモデルを作り直すので, 同じ設定でやり直す案内は続けない
    return {
      kind: 'based',
      title: 'モデルに学習済みの重みを読む部品がありません。',
      fix: `${STAGE_NAMES.problem}で、作り方を「一から学習」に変えてください。画像の入力なら、${STAGE_NAMES.model}で、入力の後ろに学習済みの重みを読む部品 (tv.Model。学習済みの重み weights に IMAGENET1K_V1 などを選ぶ) を置き、その後ろに頭 (nn.Linear) をつなぐ方法もあります。`,
      stage: 'problem',
      rerun: false,
    }
  }
  if (NO_TRAINABLE.test(text)) {
    return {
      kind: 'model',
      title: 'モデルに、学習する部品がありません。',
      fix: `${STAGE_NAMES.model}の段階で、学習済みの重みを読むノードの後ろに頭 (全結合の層など) を置き、定義を保存し直してください。`,
      stage: 'model',
      rerun: true,
    }
  }
  if (QUANTILE_WIDTH.test(text)) {
    return {
      kind: 'model',
      title: 'モデルの出力の数が、学ぶ分位点の水準の数と合いません。',
      fix: RESHAPE_FIX,
      stage: 'model',
      rerun: true,
    }
  }
  if (MODEL.some((pattern) => pattern.test(text))) {
    return {
      kind: 'model',
      title: 'モデルの定義が無いか、定義にエラーがあります。',
      fix: `${STAGE_NAMES.model}の段階で、モデルを組んで保存してください。`,
      stage: 'model',
      rerun: true,
    }
  }
  // 直す所を並べた文には元のエラーの文も入るので, 文の一部から決める下の原因より先に見る
  const listed = listedMessage(error, output, returnCode)
  if (listed) {
    return { kind: 'script', ...listed, stage: null, rerun: true }
  }
  const missing = PACKAGE.exec(text)
  if (missing && onColab) {
    // 「追加の依存」はこの PC の環境に入れるので, Colab では案内しない
    return {
      kind: 'package',
      title: `学習に使うパッケージ「${missing[1] ?? ''}」が、Colab の計算機に入っていません。`,
      fix: 'Colab に入れるのは ML-Found と、学習の設定の requires に書いた追加の依存だけです。ほかのパッケージを使う学習は、学習を起動する画面で、学習する場所を「この PC」にしてください。',
      stage: null,
      rerun: false,
      relaunch: true,
    }
  }
  if (missing) {
    return {
      kind: 'package',
      title: `学習に使うパッケージ「${missing[1] ?? ''}」が入っていません。`,
      fix: '学習を起動する画面の右上にある「追加の依存」で、このパッケージを入れてください。',
      stage: null,
      rerun: true,
    }
  }
  if (DISK.test(text) && onColab) {
    return {
      kind: 'disk',
      title: 'Colab の計算機のディスクの空きが無くなって止まりました。',
      fix: '学習に使わない大きいファイルがプロジェクトにあれば、別のフォルダに移してください。それでも足りなければ、学習を起動する画面で、学習する場所を「この PC」にしてください。',
      stage: null,
      rerun: false,
      relaunch: true,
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
  if (DEVICE.some((pattern) => pattern.test(text))) {
    // デバイスを変えるので, 同じ設定でやり直す案内は続けない
    return {
      kind: 'device',
      title: 'モデルに、この PC の GPU では使えない計算があります。',
      fix: '学習を起動する画面の「調整する」にある「学習の設定の中身」で、experiment の device を cpu にして、「学習を開始」を押してください。',
      stage: null,
      rerun: false,
    }
  }
  if (TARGET_TYPE.test(text)) {
    // タスクを変えると学習のスクリプトを作り直すので, 同じ設定でやり直す案内は続けない
    return {
      kind: 'targettype',
      title: '正解の列の値が、分類の正解に使える整数になっていません。',
      fix: `正解の列が 0.0 や 1.0 のような小数で保存されているなら、${STAGE_NAMES.data}の段階で整数に変えて、データセットを書き出し直してください。回帰の値を分類として学んでいるなら、${STAGE_NAMES.problem}でタスクを確認してください。`,
      stage: 'data',
      rerun: false,
    }
  }
  const target = TARGET.exec(text)
  if (target?.[1] === '-') {
    return {
      kind: 'target',
      title: '正解のクラスの番号に、負の数があります。',
      fix: `${STAGE_NAMES.data}の段階で、正解の列の欠損 (-1 などで埋めた値) を埋め直すか、その行を消して、データセットを書き出し直してください。`,
      stage: 'data',
      rerun: true,
    }
  }
  if (target) {
    // 1 から始まる番号で出力の数を増やすと, 番号がずれたまま学習が通って結果が誤るので,
    // データの確認を先に書く
    return {
      kind: 'target',
      title: '正解のクラスの番号が、モデルの出力の数の範囲に入っていません。',
      fix: `クラスの番号が 0 から始まっているか (1 から始まっていないか) を、${STAGE_NAMES.data}の段階で先に確認してください。0 から始まっていれば、${STAGE_NAMES.model}の段階で、出力の数をクラスの数に合わせてください。`,
      stage: 'data',
      rerun: true,
    }
  }
  if (STATE_DICT.some((pattern) => pattern.test(text))) {
    return {
      kind: 'pretrained',
      title: '読み込んだ重みと形が合わない部品が、モデルにあります。',
      fix: `${STAGE_NAMES.model}の段階で、学習済みの重みを読むノードの設定と、その後ろに置いた頭の大きさを確認してください。学習の設定で「再開するチェックポイント」を指定しているなら、モデルを直す前のチェックポイントでないかも確認してください。`,
      stage: 'model',
      rerun: false,
    }
  }
  if (SHAPE.some((pattern) => pattern.test(text))) {
    return {
      kind: 'shape',
      title: 'モデルの入力か出力の形が、データセットと合いません。',
      fix: RESHAPE_FIX,
      stage: 'model',
      rerun: true,
    }
  }
  if (NETWORK.some((pattern) => pattern.test(text))) {
    return {
      kind: 'network',
      title: 'ネットワークにつながらず、必要なファイルをダウンロードできませんでした。',
      fix: onColab
        ? `Colab の計算機からの接続なので、この PC のネットワークは関係しません。少し待ってから「${rerunLabel(true)}」を押してください。`
        : 'ネットワークにつながっているかを確認してください。',
      stage: null,
      rerun: !onColab,
    }
  }
  if (returnCode != null && KILLED.has(returnCode)) {
    return {
      kind: 'killed',
      title: onColab
        ? '学習のプロセスが強制終了されました。Colab の計算機のメモリが足りなかったのかもしれません。'
        : '学習のプロセスが OS に強制終了されました。メモリが足りなかったのかもしれません。',
      fix: fixKilled,
      stage: null,
      rerun: false,
      relaunch: onColab,
    }
  }
  const message = scriptMessage(error, output, returnCode)
  if (message && EVALUATION_MISSING.test(message)) {
    return {
      kind: 'evaluation',
      title: '学習は終わりましたが、学習の後の評価にできていないものがあります。',
      fix: `スクリプトの文は「${message}」です。`,
      stage: null,
      rerun: true,
    }
  }
  if (message && SAMPLE_ENVIRONMENT.test(message)) {
    return {
      kind: 'script',
      title: '環境 (env.py) が見本のままなので、学習を始めませんでした。',
      fix: 'プロジェクトの env.py にある ProjectEnv を、この課題の環境に書き換えてから、学習し直してください。Gymnasium に登録した環境を使うなら、学習を起動する画面の「調整する」にある「学習の設定の中身」で、env の id に登録名を書きます。学習のコードが動くかだけを試すなら、同じ所で env の try_sample を true にします。試した記録はプロジェクトの trial_outputs に残り、実験の一覧には出ません。',
      stage: null,
      rerun: false,
      relaunch: true,
    }
  }
  if (message) {
    return {
      kind: 'script',
      title: '学習の前の確認で止まりました。',
      fix: `スクリプトの文は「${message}」です。この文のとおりに直してください。`,
      stage: null,
      rerun: true,
    }
  }
  return UNKNOWN
}
