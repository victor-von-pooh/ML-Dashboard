import { describe, expect, it } from 'vitest'

// ML-Found の config の型 (submodule). 名前の表のキーが実在するかを確かめる
import schema from '../../../ML-Found/src/ml_found/config/schema.py?raw'
import {
  CONFIG_NAMES,
  OPTIMIZER_PARAM_NAMES,
  SCHEDULER_PARAM_NAMES,
  configName,
  configValueText,
} from './configNames'

/**
 * schema.py の dataclass から, ML-Found の項目のキー (trainer.early_stopping.use など) を集める
 *
 * 項目は「名前: 型 = 値」の行で, 値が field(default_factory=<クラス>) で同じファイルのクラスを
 * 指せば, その下の項目に広げる
 */
function schemaKeys(source: string): Set<string> {
  const classes = new Map<string, [string, string | null][]>()
  let current: [string, string | null][] | null = null
  // 「field(」の後で折り返した行はつなげる
  for (const line of source.replace(/\(\s*\n\s*/g, '(').split('\n')) {
    const head = /^class (\w+):/.exec(line)
    if (head) {
      current = []
      classes.set(head[1]!, current)
      continue
    }
    const item = /^ {4}(\w+): [^=]+=(.*)$/.exec(line)
    if (item && current) {
      const nested = /default_factory=(\w+)/.exec(item[2]!)
      current.push([item[1]!, nested ? nested[1]! : null])
    }
  }
  const keys = new Set<string>()
  const walk = (name: string, prefix: string) => {
    for (const [field, nested] of classes.get(name) ?? []) {
      const key = prefix ? `${prefix}.${field}` : field
      if (nested && classes.has(nested)) walk(nested, key)
      else keys.add(key)
    }
  }
  walk('Config', '')
  return keys
}

describe('configName', () => {
  it('ML-Found の項目と雛形の項目に日本語の名前を付ける', () => {
    expect(configName('experiment.name')).toBe('実験の名前')
    expect(configName('trainer.epochs')).toBe('エポック数')
    expect(configName('data.batch_size')).toBe('バッチサイズ')
  })

  it('Optimizer と Scheduler の引数は, ML-Found のレジストリの説明から名前を付ける', () => {
    expect(configName('optimizer.params.lr')).toBe('学習率')
    expect(configName('scheduler.params.min_lr')).toBe('学習率の下限')
    // Optimizer の引数の名前を Scheduler の引数に使わない
    expect(configName('scheduler.params.lr')).toBeNull()
  })

  it('名前付きの複数の Optimizer は名前を添える', () => {
    expect(configName('optimizers.generator.params.lr')).toBe('学習率 (generator)')
    expect(configName('optimizers.generator.name')).toBe('Optimizer の種類 (generator)')
    expect(configName('optimizers.generator.scheduler.name')).toBe('Scheduler の種類 (generator)')
    expect(configName('optimizers.generator.scheduler.params.gamma')).toBe(
      '学習率か周期の振幅に掛ける倍率 (gamma) (generator)',
    )
    expect(configName('optimizers.generator.modules')).toBe('担当するモデルの部分 (generator)')
  })

  it('Optimizer と Scheduler によって意味が違う引数は, 意味を「か」でつないだ共通の名前にする', () => {
    expect(configName('scheduler.params.mode')).toBe('改善の向きか周期の形 (mode)')
    expect(configName('optimizers.generator.scheduler.params.mode')).toBe(
      '改善の向きか周期の形 (mode) (generator)',
    )
    expect(configName('optimizer.params.alpha')).toBe('移動平均の係数か減衰の指数 (alpha)')
  })

  it('Adafactor, ASGD, Rprop などに固有の引数にも名前を付ける', () => {
    expect(configName('optimizer.params.beta2_decay')).toBe(
      '2 次モーメントの減衰の指数 (beta2_decay)',
    )
    expect(configName('optimizer.params.lambd')).toBe('重みと学習率の減衰の係数 (lambd)')
    expect(configName('optimizer.params.etas')).toBe('ステップ幅を縮める倍率と伸ばす倍率 (etas)')
    expect(configName('optimizer.params.step_sizes')).toBe('ステップ幅の下限と上限')
    expect(configName('scheduler.params.anneal_strategy')).toBe(
      '学習率を変える曲線の形 (anneal_strategy)',
    )
    // 実装の都合の引数には名前を付けない
    expect(configName('optimizer.params.foreach')).toBeNull()
    expect(configName('scheduler.params.last_epoch')).toBeNull()
  })

  it('名前の表の全ての引数で, 表の名前を返す', () => {
    for (const [param, name] of Object.entries(OPTIMIZER_PARAM_NAMES)) {
      expect(configName(`optimizer.params.${param}`)).toBe(name)
    }
    for (const [param, name] of Object.entries(SCHEDULER_PARAM_NAMES)) {
      expect(configName(`scheduler.params.${param}`)).toBe(name)
    }
    // 実装の都合の引数 (ML-Found の ADVANCED) と関数の引数は名前を付けずキーのまま
    for (const param of ['foreach', 'capturable', 'differentiable', 'fused', 'maximize']) {
      expect(configName(`optimizer.params.${param}`)).toBeNull()
    }
    for (const param of ['last_epoch', 'verbose', 'scale_fn']) {
      expect(configName(`scheduler.params.${param}`)).toBeNull()
    }
  })

  it('ML-Found の項目の名前は, schema.py にあるキーだけに付ける', () => {
    const keys = schemaKeys(schema)
    // 読み方が崩れて空になっていないか
    expect(keys.has('trainer.early_stopping.use')).toBe(true)
    const found = Object.keys(CONFIG_NAMES).filter((key) =>
      /^(experiment|optimizer|scheduler|trainer)\./.test(key),
    )
    expect(found.filter((key) => !keys.has(key))).toEqual([])
  })

  it('違う項目に同じ名前を付けない', () => {
    const names = [
      ...Object.values(CONFIG_NAMES),
      ...Object.values(OPTIMIZER_PARAM_NAMES),
      ...Object.values(SCHEDULER_PARAM_NAMES),
      '担当するモデルの部分',
    ]
    expect(names.filter((name, index) => names.indexOf(name) !== index)).toEqual([])
  })

  it('名前の無い項目は null', () => {
    expect(configName('model.depth')).toBeNull()
    // オブジェクトの元からある名前 (toString など) を名前にしない
    expect(configName('toString')).toBeNull()
  })
})

describe('configValueText', () => {
  it('真偽値は「する」「しない」で, 他は文字列か JSON で出す', () => {
    expect(configValueText(true)).toBe('する')
    expect(configValueText(false)).toBe('しない')
    expect(configValueText('SGD')).toBe('SGD')
    expect(configValueText('')).toBe('""')
    expect(configValueText(0.1)).toBe('0.1')
    expect(configValueText([0.9, 0.999])).toBe('[0.9,0.999]')
  })

  it('他の型の値と同じ見た目になる文字列は, 引用符で囲んで見分けられるようにする', () => {
    // 数と文字列の 1 が同じ「1」に見えないように
    expect(configValueText(1)).toBe('1')
    for (const text of ['1', '-1', '0.5', '.5', '1e-3', '0x10', '0o17']) {
      expect(configValueText(text)).toBe(`"${text}"`)
    }
    // YAML が真偽値か null と読む語, 無限と非数, 真偽値の表示と同じ語
    for (const text of ['true', 'Off', 'yes', 'null', '~', 'inf', '+inf', '-.inf', 'NaN', 'する']) {
      expect(configValueText(text)).toBe(`"${text}"`)
    }
    // 配列の表示と同じ形の文字列 (配列の値は [0.9,0.999] と出る)
    expect(configValueText([0.9, 0.999])).toBe('[0.9,0.999]')
    expect(configValueText('[0.9,0.999]')).toBe('"[0.9,0.999]"')
    // 空の文字列と, 前後に空白がある文字列 (空白が画面で見えないため)
    expect(configValueText('')).toBe('""')
    expect(configValueText(' ')).toBe('" "')
    expect(configValueText(' abc')).toBe('" abc"')
    // 普通の文字列は囲まない (数字や括弧を含んでも, 他の値と同じ見た目でなければそのまま)
    expect(configValueText('resnet18')).toBe('resnet18')
    expect(configValueText('1.0.0')).toBe('1.0.0')
    expect(configValueText('[train]')).toBe('[train]')
    expect(configValueText('cosine')).toBe('cosine')
  })
})
