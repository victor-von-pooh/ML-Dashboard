import { getNames } from './names'

/**
 * 学習の設定 (config) の項目に付ける日本語の名前
 *
 * 使う人は config を自分で書いていないので, キー (optimizer.params.lr など) では何の条件かが
 * 分からない. よく出る項目に名前を付けて, config を出す画面 (実験の一覧, 実験の詳細の config のタブ,
 * 学習の起動の画面の確認の結果, 比較の画面) に出す.
 * ML-Found の項目の名前は, ML-Found の config の型 (config/schema.py) のコメントに合わせる.
 * Optimizer と Scheduler の引数の名前は, この画面では持たず, ML-Found の名前の表
 * (OPTIMIZER_PARAM_NAMES と SCHEDULER_PARAM_NAMES) を /api/names から読んで使う.
 * プロジェクト固有の項目は, ML-Quest のテンプレートがどの課題でも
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
  // テンプレートには無いが, モデルの項目としてよく使う名前
  'model.hidden_dim': '隠れ層の幅',
  'model.dropout': 'Dropout の割合',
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
    const names = getNames()
    const table = param[1] === 'optimizer' ? names.optimizer_params : names.scheduler_params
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
