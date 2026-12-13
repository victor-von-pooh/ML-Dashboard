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
 * Optimizer の引数の名前 (ML-Found の PARAM_NOTES と CLASS_PARAM_NOTES の説明)
 *
 * ML-Found で選べる種類のうち 1 つの種類だけが持つ引数は, 括弧で種類の名前を添える. 2 つ以上の
 * 種類が持つ引数には添えない. 種類によって意味が違う引数 (alpha) は, 引数の名前の後ろの括弧に
 * 種類ごとの意味を書く. 括弧は種類の名前を添えるときだけに使い, 引数の名前は括弧に入れない
 */
export const OPTIMIZER_PARAM_NAMES: Readonly<Record<string, string>> = {
  lr: '学習率',
  weight_decay: '重み減衰の強さ',
  momentum: 'モメンタム',
  dampening: 'モメンタムの減衰 (SGD)',
  nesterov: 'Nesterov モメンタム (SGD)',
  betas: '1 次と 2 次のモーメントの減衰率',
  amsgrad: 'AMSGrad',
  eps: '0 除算を避ける小さな値',
  alpha: 'alpha (RMSprop は勾配の 2 乗の移動平均の係数、ASGD は学習率を下げる指数)',
  centered: '勾配の中心化 (RMSprop)',
  rho: '勾配の 2 乗の移動平均の係数 (Adadelta)',
  lr_decay: '学習率の減衰 (Adagrad)',
  max_iter: '1 ステップの最大の反復回数 (LBFGS)',
  history_size: '保存する過去の勾配の数 (LBFGS)',
  beta2_decay: '2 次モーメントの減衰の指数 (Adafactor)',
  d: '更新の大きさを抑える閾値 (Adafactor)',
  // ASGD は lambd を, 重みを縮める項と学習率を下げる式の両方に使う
  lambd: '重みと学習率の減衰の係数 (ASGD)',
  t0: '平均を取り始めるステップ (ASGD)',
  etas: '更新の幅を減らす倍率と増やす倍率 (Rprop)',
  step_sizes: '更新の幅の下限と上限 (Rprop)',
  initial_accumulator_value: '勾配の 2 乗の和の初期値 (Adagrad)',
  momentum_decay: 'モメンタムの減衰の速さ (NAdam)',
  decoupled_weight_decay: '勾配から切り離した重み減衰',
  max_eval: '1 ステップの関数評価の最大回数 (LBFGS)',
  tolerance_grad: '止める勾配の大きさ (LBFGS)',
  tolerance_change: '止める値の変化の大きさ (LBFGS)',
  line_search_fn: '直線探索のやり方 (LBFGS)',
  // 学習の結果ではなく実装の都合で使う引数
  maximize: '目的の最大化',
  foreach: 'まとめて計算する実装',
  fused: '1 つにまとめた計算の実装',
  capturable: 'CUDA グラフでの記録への対応',
  differentiable: 'Optimizer の更新を通した微分',
}

/**
 * Scheduler の引数の名前 (ML-Found の PARAM_NOTES と CLASS_PARAM_NOTES の説明)
 *
 * 種類の名前の添え方は Optimizer の引数と同じ. gamma と factor, eta_min と min_lr のように似た
 * 意味の引数も, 種類の違う Scheduler の実験を比べたときに見分けられる名前にする
 */
export const SCHEDULER_PARAM_NAMES: Readonly<Record<string, string>> = {
  // CyclicLR の exp_range では, 周期の振幅に反復ごとに gamma を掛ける
  gamma: 'gamma (StepLR などは学習率を下げる倍率、CyclicLR は exp_range で振幅に掛ける倍率)',
  factor: '学習率に掛ける倍率',
  step_size: '学習率を下げる間隔 (StepLR)',
  milestones: '学習率を下げるエポック (MultiStepLR)',
  // interval が step ならステップ数, epoch ならエポック数
  T_max: '学習率が最小になるまでの回数 (CosineAnnealingLR)',
  eta_min: 'コサインで下げる学習率の最小値',
  T_0: '最初に学習率を戻すまでのエポック数 (CosineAnnealingWarmRestarts)',
  T_mult: '学習率を戻す周期に掛ける倍率 (CosineAnnealingWarmRestarts)',
  patience: '改善しなくても待つ回数 (ReduceLROnPlateau)',
  min_lr: '学習率の下限 (ReduceLROnPlateau)',
  threshold: '改善とみなす最小の変化 (ReduceLROnPlateau)',
  cooldown: '学習率を下げた後に待つ回数 (ReduceLROnPlateau)',
  eps: '無視する学習率の変化の大きさ (ReduceLROnPlateau)',
  threshold_mode: '改善の測り方 (ReduceLROnPlateau)',
  mode: 'mode (ReduceLROnPlateau は監視する指標の向き、CyclicLR は周期の形)',
  max_lr: '学習率の最大値',
  base_lr: '周期の下端の学習率 (CyclicLR)',
  step_size_up: '学習率を上げるステップ数 (CyclicLR)',
  step_size_down: '学習率を下げるステップ数 (CyclicLR)',
  scale_mode: '周期の形を変える単位 (CyclicLR)',
  cycle_momentum: 'モメンタムの周期での変化',
  base_momentum: 'モメンタムの下限',
  max_momentum: 'モメンタムの上限',
  total_steps: '全ステップ数 (OneCycleLR)',
  epochs: '全体のエポック数 (OneCycleLR)',
  steps_per_epoch: '1 エポックのステップ数 (OneCycleLR)',
  pct_start: '学習率を上げる期間の割合 (OneCycleLR)',
  div_factor: '最初の学習率を決める除数 (OneCycleLR)',
  final_div_factor: '最後の学習率を決める除数 (OneCycleLR)',
  anneal_strategy: '学習率の変え方 (OneCycleLR)',
  // 真偽値なので「する」「しない」で読める名前にする. する: 上げた後に最初の学習率へ戻し, 3 段目で
  // 下げきる. しない: 2 段目で下げきる
  three_phase: '3 段目での学習率の下げきり (OneCycleLR)',
  total_iters: '学習率を変える回数',
  start_factor: '最初の学習率の倍率 (LinearLR)',
  end_factor: '最後の学習率の倍率 (LinearLR)',
  power: '学習率を下げる多項式の次数 (PolynomialLR)',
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
    // この Optimizer が担当するモデルの部分
    if (rest === 'modules') return `担当するモデルの部分 (${name!})`
    const inner = rest!.startsWith('scheduler.') ? rest! : `optimizer.${rest!}`
    const found = configName(inner)
    if (!found) return null
    // 括弧が続かないように, 種類の名前の括弧があれば同じ括弧に Optimizer の名前を足す
    return found.endsWith(')') ? `${found.slice(0, -1)}、${name!})` : `${found} (${name!})`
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
