/**
 * 学習の設定 (config) の項目に付ける日本語の名前
 *
 * 使う人は config を自分で書いていないので, キー (optimizer.params.lr など) では何の条件かが
 * 分からない. よく出る項目に名前を付けて, config を出す画面 (実験の一覧, 実験の詳細の config のタブ,
 * 学習の起動の画面の確認の結果, 比較の画面) に出す.
 * ML-Found の項目の名前は, ML-Found の config の型 (config/schema.py) のコメントに合わせる.
 * Optimizer と Scheduler の引数の名前は, ML-Found のレジストリの説明 (PARAM_NOTES と
 * CLASS_PARAM_NOTES) をもとにし, 分かりやすさのためと名前の重なりを避けるために一部を言い換える.
 * プロジェクト固有の項目は, ML-Quest の雛形がどの課題でも
 * 書くものだけに名前を付ける.
 * 違う項目に同じ名前を付けない (表で同じ名前の行が並ぶと見分けられないため)
 */
// 真偽値の項目は「する」「しない」で値を出すので, 名前を名詞にする (「Early Stopping を「する」にした」)
export const CONFIG_NAMES: Readonly<Record<string, string>> = {
  'experiment.name': '実験の名前',
  'experiment.output_dir': '出力先',
  'experiment.seed': '乱数シード',
  'experiment.deterministic': '再現性の優先',
  'experiment.device': 'デバイス',
  'experiment.log_format': 'ログの書式',
  'optimizer.name': 'Optimizer の種類',
  'scheduler.name': 'Scheduler の種類',
  'scheduler.interval': '学習率を変える単位',
  'scheduler.warmup_steps': 'Warmup の長さ',
  'scheduler.warmup_ratio': 'Warmup の割合',
  'scheduler.warmup_start_factor': 'Warmup の始めの学習率の倍率',
  'trainer.epochs': 'エポック数',
  'trainer.monitor': '監視する指標',
  'trainer.mode': '監視する指標の良い向き',
  'trainer.monitor_tiebreak': '同じ値のときに比べる指標',
  'trainer.monitor_tiebreak_mode': '同じ値のときに比べる指標の良い向き',
  'trainer.grad_clip_norm': '勾配クリッピングの上限',
  'trainer.log_grad_norm': '勾配のノルムの記録',
  'trainer.restore_best': 'ベストモデルの復元',
  'trainer.select_best': 'ベストモデルの選択',
  'trainer.valid_grad': '検証での勾配の計算',
  'trainer.valid_seed': '検証の乱数シード',
  'trainer.valid_every_n_epochs': '検証の間隔',
  'trainer.eval_train': '学習後の学習データの再評価',
  'trainer.manual_optimization': '手動の最適化',
  'trainer.accumulate_grad_batches': '勾配の蓄積回数',
  'trainer.precision': '計算の精度',
  'trainer.resume_from': '再開するチェックポイント',
  'trainer.resume_scheduler': '再開での Scheduler の作り方',
  'trainer.progress_bar': '進捗バーの表示',
  'trainer.progress_bar_batches': 'バッチごとの進捗バーの表示',
  'trainer.early_stopping.use': 'Early Stopping',
  // patience は検証の回数で数える (検証の間隔が 1 でなければエポック数と違う)
  'trainer.early_stopping.patience': 'Early Stopping の猶予回数',
  'trainer.early_stopping.min_delta': 'Early Stopping の改善とみなす最小の幅',
  'trainer.checkpoint.save_best': 'ベストモデルの保存',
  'trainer.checkpoint.save_last': '最後のモデルの保存',
  'trainer.checkpoint.every_n_epochs': '最後のモデルを保存する間隔',
  'trainer.checkpoint.best_weights_only': 'ベストモデルの重みだけの保存',
  'trainer.checkpoint.last_with_best': 'last.pt へのベストの重みの同梱',
  'trainer.checkpoint.trainable_only': '学習する重みだけの保存',
  'trainer.ema.decay': 'EMA の減衰率',
  'trainer.ema.use_buffers': 'EMA でのバッファの平均',
  'trainer.init_weights.path': '最初に読む重みのファイル',
  'trainer.init_weights.source_prefix': '重みのファイルから外す前置き',
  'trainer.init_weights.target_prefix': 'モデルの側に足す前置き',
  'trainer.init_weights.strict': '重みのキーの厳密な照合',
  'data.dataset': 'データセット',
  'data.batch_size': 'バッチサイズ',
  'model.spec': 'モデルの定義',
  'model.placeholder': '仮のモデル',
  'model.width': '仮のモデルの幅',
  // 雛形には無いが, モデルの項目としてよく使う名前
  'model.hidden_dim': '隠れ層の幅',
  'model.dropout': 'Dropout の割合',
}

/**
 * Optimizer の引数の名前 (ML-Found の PARAM_NOTES の説明と, PyTorch の引数の説明)
 *
 * Optimizer によって意味が違う引数 (alpha) は, それぞれの意味を「か」でつないだ共通の名前にする.
 * 比較の画面では種類の違う Optimizer の実験が同じ行に並ぶ. 種類で名前を変えると 1 つの行に
 * 2 つの名前が要るため. 実装の都合の引数 (foreach, fused など. ML-Found の ADVANCED) には名前を付けない
 */
export const OPTIMIZER_PARAM_NAMES: Readonly<Record<string, string>> = {
  lr: '学習率',
  weight_decay: '重み減衰の強さ',
  momentum: 'モメンタム',
  dampening: 'モメンタムの減衰',
  nesterov: 'Nesterov モメンタム',
  betas: 'Adam のモーメントの減衰率 (beta1, beta2)',
  amsgrad: 'AMSGrad',
  eps: '0 除算を避ける小さな値',
  // RMSprop では勾配の 2 乗の移動平均の係数, ASGD では学習率を下げる式の指数
  alpha: '移動平均の係数か減衰の指数 (alpha)',
  centered: '勾配の中心化',
  rho: '勾配の 2 乗の移動平均の係数 (rho)',
  lr_decay: '学習率の減衰',
  max_iter: '1 ステップの最大の反復回数',
  history_size: '保存する過去の勾配の数',
  max_eval: '1 ステップの関数評価の最大回数',
  tolerance_grad: '勾配による停止の閾値',
  tolerance_change: '変化量による停止の閾値',
  line_search_fn: '直線探索の方法',
  initial_accumulator_value: '勾配の 2 乗の和の初期値',
  momentum_decay: 'NAdam のモメンタムの減衰率 (momentum_decay)',
  decoupled_weight_decay: '重み減衰の切り離し',
  // ASGD
  lambd: '重みと学習率の減衰の係数 (lambd)',
  t0: '重みの平均を取り始めるステップ',
  // Rprop
  etas: 'ステップ幅を縮める倍率と伸ばす倍率 (etas)',
  step_sizes: 'ステップ幅の下限と上限',
  // Adafactor
  beta2_decay: '2 次モーメントの減衰の指数 (beta2_decay)',
  d: '更新のクリッピングの閾値 (d)',
}

/**
 * Scheduler の引数の名前 (ML-Found の PARAM_NOTES と CLASS_PARAM_NOTES の説明)
 *
 * gamma と factor, eta_min と min_lr のように似た意味の引数も, 種類の違う Scheduler の実験を
 * 比べたときに見分けられる名前にする. Scheduler によって意味が違う引数 (mode, gamma) は, それぞれの意味を
 * 「か」でつないだ共通の名前にする (Optimizer の alpha と同じ理由). 実装の都合の引数 (last_epoch など)
 * と, YAML に書けない関数の引数 (scale_fn) には名前を付けない
 */
export const SCHEDULER_PARAM_NAMES: Readonly<Record<string, string>> = {
  // StepLR などでは学習率に掛ける倍率, CyclicLR の exp_range では周期ごとに振幅に掛ける倍率
  gamma: '学習率か周期の振幅に掛ける倍率 (gamma)',
  factor: '学習率に掛ける倍率',
  step_size: '学習率を下げる間隔',
  milestones: '学習率を下げるエポック',
  // interval が step ならステップ数, epoch ならエポック数
  T_max: '学習率が最小になるまでの回数',
  eta_min: '学習率の最小値 (コサイン)',
  T_0: '最初に学習率を戻すまでのエポック数',
  T_mult: '学習率を戻す周期に掛ける倍率',
  patience: '改善しなくても待つ回数',
  min_lr: '学習率の下限',
  threshold: '改善とみなす最小の変化',
  cooldown: '学習率を下げた後に待つ回数',
  eps: '無視する学習率の変化の大きさ',
  max_lr: '学習率の最大値',
  base_lr: '周期の下端の学習率',
  step_size_up: '学習率を上げるステップ数',
  total_steps: '全ステップ数',
  epochs: '全体のエポック数',
  steps_per_epoch: '1 エポックのステップ数',
  pct_start: '学習率を上げる期間の割合',
  div_factor: '最初の学習率の除数 (最大の学習率をこの値で割る)',
  final_div_factor: '最後の学習率の除数 (最初の学習率をこの値で割る)',
  total_iters: '学習率を変える回数',
  start_factor: '最初の学習率の倍率',
  end_factor: '最後の学習率の倍率',
  power: '学習率を下げる多項式の次数',
  // ReduceLROnPlateau では監視する指標の良い向き (min, max), CyclicLR では周期の形 (triangular など)
  mode: '改善の向きか周期の形 (mode)',
  threshold_mode: '改善とみなす変化の測り方',
  step_size_down: '学習率を下げるステップ数',
  scale_mode: '周期の倍率を計算する単位',
  cycle_momentum: 'モメンタムの周期的な変化',
  base_momentum: 'モメンタムの下限',
  max_momentum: 'モメンタムの上限',
  anneal_strategy: '学習率を変える曲線の形 (anneal_strategy)',
  // True なら, 学習率を上げて初めの値に戻した後の 3 段目で下げきる (False なら 2 段目で下げきる)
  three_phase: '3 段目での学習率の下げきり (three_phase)',
}

/** 名前付きの複数の Optimizer (optimizers.<名前>.…) だけにある項目の名前 */
const NAMED_OPTIMIZER_NAMES: Readonly<Record<string, string>> = {
  modules: '担当するモデルの部分',
}

/**
 * 項目に付けた日本語の名前を返す (名前の無い項目は null)
 *
 * 引数は optimizer.params.<引数> と scheduler.params.<引数> の形で引く.
 * 名前付きの複数の Optimizer (optimizers.<名前>.…) には, 末尾に名前を添える
 */
export function configName(key: string): string | null {
  if (Object.hasOwn(CONFIG_NAMES, key)) return CONFIG_NAMES[key]!
  const named = /^optimizers\.([^.]+)\.(.+)$/.exec(key)
  if (named) {
    const [, name, rest] = named
    if (Object.hasOwn(NAMED_OPTIMIZER_NAMES, rest!))
      return `${NAMED_OPTIMIZER_NAMES[rest!]!} (${name!})`
    const inner = rest!.startsWith('scheduler.') ? rest! : `optimizer.${rest!}`
    const found = configName(inner)
    return found ? `${found} (${name!})` : null
  }
  const param = /^(optimizer|scheduler)\.params\.([^.]+)$/.exec(key)
  if (param) {
    const table = param[1] === 'optimizer' ? OPTIMIZER_PARAM_NAMES : SCHEDULER_PARAM_NAMES
    return Object.hasOwn(table, param[2]!) ? table[param[2]!]! : null
  }
  return null
}

/** 画面に出す項目の名前 (名前の無い項目はキーのまま) */
export function configLabel(key: string): string {
  return configName(key) ?? key
}

// 数として読める文字列 (整数, 小数, 指数の形, 16 進と 8 進と 2 進の整数)
const NUMBER_LIKE = /^[-+]?((\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?|0x[0-9a-f]+|0o[0-7]+|0b[01]+)$/i

// 他の型の値と同じ見た目になる語 (YAML が真偽値か null と読む語, 無限と非数, 真偽値の表示の「する」「しない」)
const VALUE_LIKE = new Set([
  'true',
  'false',
  'yes',
  'no',
  'on',
  'off',
  'null',
  '~',
  'nan',
  '.nan',
  'inf',
  '+inf',
  '-inf',
  '.inf',
  '+.inf',
  '-.inf',
  'infinity',
  '+infinity',
  '-infinity',
  'する',
  'しない',
])

/** 文字列が, 他の型の値の表示と同じ見た目になるか (引用符で囲んで見分ける) */
function looksLikeValue(value: string): boolean {
  // 空の文字列と, 前後に空白がある文字列 (画面では空白が見えないため)
  if (value === '' || value !== value.trim()) return true
  if (NUMBER_LIKE.test(value) || VALUE_LIKE.has(value.toLowerCase())) return true
  // 配列と辞書の表示 (JSON) と同じ形の文字列 ("[0.9,0.999]" など)
  if (/^[[{]/.test(value)) {
    try {
      JSON.parse(value)
      return true
    } catch {
      return false
    }
  }
  return false
}

/**
 * 設定の値の表示 (真偽値は「する」「しない」, 文字列は原則そのまま, 他の値は JSON)
 *
 * true と false では, config を書いていない人に意味が伝わらないため. 他の型の値と同じ見た目になる
 * 文字列 (空の文字列, "1", "true", "する", "[0.9,0.999]" など) は引用符で囲む (文字列の "1" と数の 1 を
 * 見分けるため)
 */
export function configValueText(value: unknown): string {
  if (typeof value === 'boolean') return value ? 'する' : 'しない'
  if (value === null || value === undefined) return 'null'
  if (typeof value === 'string') return looksLikeValue(value) ? JSON.stringify(value) : value
  return JSON.stringify(value)
}
