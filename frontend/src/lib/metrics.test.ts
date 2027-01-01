import { afterEach, describe, expect, it } from 'vitest'

import {
  axisAt,
  axisLabel,
  axisOptions,
  axisStart,
  columnDirection,
  curveColumns,
  diffConfigs,
  flattenConfig,
  groupMetrics,
  directionOf,
  nameDirection,
  wordDirection,
  evaluationKind,
  evaluationTitle,
  isAnomalyEvaluation,
  isDemandEvaluation,
  isPriceEvaluation,
  isUpliftEvaluation,
  metricLabel,
  knownMetricText,
  metricNote,
  metricText,
  hasAxis,
  identicalSeries,
  integerAxis,
  judgedOnly,
  pointStyle,
  summarizeDiff,
  toPoints,
  validInterval,
} from './metrics'
import { getNames, setNames } from './names'
import names from '../test/names.json'

/** /api/names の共通の意味の文 (ML-Quest の metric_note. テストでは names.json の写し) */
function commonNote(metric: string): string {
  return getNames().metric_notes[metric]!
}

describe('groupMetrics', () => {
  it('学習用と検証用を同じ指標にまとめ, loss を先頭, 学習率を末尾にする', () => {
    const groups = groupMetrics([
      'epoch',
      'train/acc',
      'train/loss',
      'valid/acc',
      'valid/loss',
      'lr',
    ])
    expect(groups).toEqual([
      { name: 'loss', keys: ['train/loss', 'valid/loss'] },
      { name: 'acc', keys: ['train/acc', 'valid/acc'] },
      { name: 'lr', keys: ['lr'] },
    ])
  })

  it('train と valid 以外の接頭辞はそのままの名前で扱う', () => {
    expect(groupMetrics(['epoch', 'grad/norm', 'valid/loss_random'])).toEqual([
      { name: 'grad/norm', keys: ['grad/norm'] },
      { name: 'loss_random', keys: ['valid/loss_random'] },
    ])
  })
})

describe('groupMetrics の train_eval', () => {
  it('学習用データを評価し直した値も同じ指標にまとめる', () => {
    expect(groupMetrics(['epoch', 'train/loss', 'train_eval/loss', 'valid/loss'])).toEqual([
      { name: 'loss', keys: ['train/loss', 'train_eval/loss', 'valid/loss'] },
    ])
  })
})

describe('flattenConfig', () => {
  it('入れ子の辞書を点区切りの項目にし, 配列と空の辞書は値として残す', () => {
    expect(
      flattenConfig({ trainer: { epochs: 10, early: { use: true } }, ms: [1, 2], params: {} }),
    ).toEqual({ 'trainer.epochs': 10, 'trainer.early.use': true, ms: [1, 2], params: {} })
  })
})

describe('diffConfigs', () => {
  it('値が違う項目と, 片方にしか無い項目を返す', () => {
    const keys = diffConfigs([
      { optimizer: { lr: 0.1, name: 'Adam' }, seed: 1 },
      { optimizer: { lr: 0.01, name: 'Adam' }, seed: 1, extra: true },
    ])
    expect(keys).toEqual(['extra', 'optimizer.lr'])
  })
})

describe('summarizeDiff', () => {
  it('diff.yaml の形を項目の名前と値にし, キーの形も残す', () => {
    expect(
      summarizeDiff({
        'optimizer.params.lr': { default: 0.01, experiment: 0.001 },
        'experiment.device': { default: 'auto', experiment: 'cpu' },
      }),
    ).toEqual([
      { key: 'optimizer.params.lr', text: '学習率: 0.001', raw: 'optimizer.params.lr=0.001' },
      { key: 'experiment.device', text: 'デバイス: cpu', raw: 'experiment.device=cpu' },
    ])
  })

  it('名前の無い項目はキーで出し, 真偽値は「する」「しない」にする', () => {
    expect(
      summarizeDiff({
        'train.amp': { default: false, experiment: true },
        'trainer.early_stopping.use': { default: true, experiment: false },
      }).map((item) => [item.text, item.raw]),
    ).toEqual([
      ['train.amp: する', 'train.amp=true'],
      ['Early Stopping: しない', 'trainer.early_stopping.use=false'],
    ])
  })

  it('実験の値が無い項目は, 名前の形もキーの形も null と出す', () => {
    expect(summarizeDiff({ 'model.depth': { default: 3, experiment: undefined } })).toEqual([
      { key: 'model.depth', text: 'model.depth: null', raw: 'model.depth=null' },
    ])
  })
})

describe('toPoints', () => {
  it('エポックの列が無い場合は行の番号を使う', () => {
    const history = {
      columns: ['loss'],
      rows: [{ loss: 1 }, { loss: null }],
      lr_steps: [],
      named_lr_steps: {},
      x_columns: [],
    }
    expect(toPoints(history, 'loss')).toEqual([
      [1, 1],
      [2, null],
    ])
  })
})

describe('横軸の列', () => {
  // 強化学習のエポックごとの環境のステップ数 (step の extra の env_steps)
  const rl = {
    columns: ['epoch', 'train/reward', 'env_steps'],
    rows: [
      { epoch: 1, 'train/reward': 10, env_steps: 200 },
      { epoch: 2, 'train/reward': null, env_steps: null },
      { epoch: 3, 'train/reward': 30, env_steps: 700 },
    ],
    lr_steps: [],
    named_lr_steps: {},
    x_columns: ['epoch', 'env_steps'],
  }
  const plain = { ...rl, columns: ['epoch', 'train/reward'], x_columns: ['epoch'] }

  it('選んだ列を横軸にし, その列の値の無い行を除く', () => {
    expect(toPoints(rl, 'train/reward', 'env_steps')).toEqual([
      [200, 10],
      [700, 30],
    ])
    expect(toPoints(rl, 'train/reward')).toEqual([
      [1, 10],
      [2, null],
      [3, 30],
    ])
  })

  it('候補はエポックを先頭に重ねずに並べ, 候補に無い実験は横軸に使えない', () => {
    expect(axisOptions([plain, rl, rl])).toEqual(['epoch', 'env_steps'])
    expect(axisOptions([{ ...plain, x_columns: [] }])).toEqual(['epoch'])
    expect(hasAxis(rl, 'env_steps')).toBe(true)
    expect(hasAxis(plain, 'env_steps')).toBe(false)
    expect(hasAxis(plain, 'epoch')).toBe(true)
  })

  it('エポックの位置を横軸の上の位置にし, 値が整数かを見る', () => {
    expect(axisAt(rl, 'env_steps', 3)).toBe(700)
    expect(axisAt(rl, 'env_steps', 2)).toBeNull()
    expect(axisAt(rl, 'env_steps', 9)).toBeNull()
    expect(axisAt(rl, 'epoch', 9)).toBe(9)
    // 再開で同じエポックが重なる場合は最後の行
    const resumed = { ...rl, rows: [...rl.rows, { epoch: 3, env_steps: 800 }] }
    expect(axisAt(resumed, 'env_steps', 3)).toBe(800)
    expect(axisLabel('epoch')).toBe('エポック')
    expect(axisLabel('env_steps')).toBe('env_steps')
    expect(integerAxis([rl], 'env_steps')).toBe(true)
    const halves = { ...rl, rows: [{ epoch: 1, env_steps: 0.5 }] }
    expect(integerAxis([rl, halves], 'env_steps')).toBe(false)
    // 数え上げる列は 0 から描き, 負の値のある列とエポックは最初の値から
    expect(axisStart([rl], 'env_steps')).toBe(0)
    expect(axisStart([{ ...rl, rows: [{ epoch: 1, env_steps: -5 }] }], 'env_steps')).toBeUndefined()
    expect(axisStart([rl], 'epoch')).toBeUndefined()
  })
})

describe('identicalSeries', () => {
  it('全ての点が同じ値の系列を, 名前の組にまとめる', () => {
    const a: [number, number | null][] = [
      [1, 0.5],
      [2, 0.25],
    ]
    expect(
      identicalSeries([
        { name: 'a', points: a },
        { name: 'b', points: [...a] },
        {
          name: 'c',
          points: [
            [1, 0.5],
            [2, 0.3],
          ],
        },
        { name: 'd', points: [[1, null]] },
        { name: 'e', points: [[1, null]] },
        { name: 'f', points: [[1, 0.5]] },
        {
          name: 'g',
          points: [
            [1, null],
            [2, 0.25],
          ],
        },
      ]),
    ).toEqual([['a', 'b']])
  })
})

describe('pointStyle', () => {
  it('毎エポックの系列は孤立した点が無く, 値の無い点で途切れさせる', () => {
    const style = pointStyle([
      [1, 0.9],
      [2, 0.5],
      [3, 0.3],
    ])
    expect([...style.isolated]).toEqual([])
    expect(style.sparse).toBe(false)
  })

  it('何エポックかおきに記録する系列は, 全ての点を孤立した点としてつなぐ', () => {
    const points: [number, number | null][] = Array.from({ length: 30 }, (_, index) => {
      const epoch = index + 1
      return [epoch, epoch % 10 === 0 ? 80 - epoch : null]
    })
    const style = pointStyle(points)
    expect([...style.isolated]).toEqual([9, 19, 29])
    expect(style.sparse).toBe(true)
  })

  it('途中の欠けで孤立した点だけに記号を付け, 線はつながない', () => {
    const style = pointStyle([
      [1, 0.9],
      [2, 0.8],
      [3, null],
      [4, 0.6],
      [5, null],
    ])
    expect([...style.isolated]).toEqual([3])
    expect(style.sparse).toBe(false)
  })

  it('値のある点が 1 つだけの系列は記号で描き, つなぐ相手は無い', () => {
    const style = pointStyle([
      [1, null],
      [2, 0.5],
    ])
    expect([...style.isolated]).toEqual([1])
    expect(style.sparse).toBe(false)
  })
})

describe('検証の間隔', () => {
  it('config の trainer.valid_every_n_epochs を読み, 無いか読めなければ 1', () => {
    expect(validInterval({ trainer: { valid_every_n_epochs: 3 } })).toBe(3)
    expect(validInterval({ trainer: { epochs: 7 } })).toBe(1)
    expect(validInterval({ trainer: { valid_every_n_epochs: '3' } })).toBe(1)
    expect(validInterval({ trainer: [1, 2] })).toBe(1)
    expect(validInterval(null)).toBe(1)
  })

  it('間隔が 2 以上の実験の valid/ と train_eval/ だけを, 検証したエポックだけの指標とする', () => {
    expect(judgedOnly('valid/loss', 3)).toBe(true)
    expect(judgedOnly('train_eval/acc', 2)).toBe(true)
    expect(judgedOnly('train/loss', 3)).toBe(false)
    expect(judgedOnly('lr', 3)).toBe(false)
    expect(judgedOnly('valid/loss', 1)).toBe(false)
  })

  it('毎エポック検証する実験の途中の欠け (nan) は, 点の並びからは何エポックかおきとしない', () => {
    // 間隔 3 で 7 エポック (3, 6, 7) と同じ並びに見えても, 推測ではつながない
    const style = pointStyle([
      [1, 0.9],
      [2, null],
      [3, 0.7],
      [4, 0.6],
    ])
    expect(style.sparse).toBe(false)
  })
})

describe('指標の良い向き', () => {
  it('名前から推測し, FID と Chamfer 距離は小さいほど良い', () => {
    expect(directionOf('valid/fid')).toBe('min')
    expect(directionOf('valid/chamfer')).toBe('min')
    expect(directionOf('valid/loss')).toBe('min')
    expect(directionOf('valid/acc')).toBe('max')
  })

  it('指標の表 (ML-Quest の METRICS) にある指標は, 名前の語より表の向きを使う', () => {
    // 報酬と CER は名前の語では決まらないが, 表では向きが決まっている
    expect(wordDirection('valid/reward')).toBeNull()
    expect(nameDirection('valid/reward')).toEqual({ direction: 'max', source: 'table' })
    expect(wordDirection('valid/cer')).toBeNull()
    expect(nameDirection('valid/cer')).toEqual({ direction: 'min', source: 'table' })
    // 雑音の除去の SI-SDR も, 名前の語では決まらず, 表では大きいほど良い
    expect(wordDirection('valid/si_sdr')).toBeNull()
    expect(nameDirection('valid/si_sdr')).toEqual({ direction: 'max', source: 'table' })
    expect(metricLabel('valid/si_sdr')?.label).toBe('SI-SDR')
    // 別名 (acc は accuracy) も表から引く
    expect(nameDirection('train/acc')).toEqual({ direction: 'max', source: 'table' })
    // 問題の設定で選べない指標 (上位 K 割の効果の差) も表から引く
    expect(wordDirection('valid/uplift_at_k')).toBeNull()
    expect(nameDirection('valid/uplift_at_k')).toEqual({ direction: 'max', source: 'table' })
    // 表に無い名前 (RMSE を監視する valid/mse, f1) は名前の語から推測する
    expect(nameDirection('valid/mse')).toEqual({ direction: 'min', source: 'name' })
    expect(nameDirection('valid/f1')).toEqual({ direction: 'max', source: 'name' })
    // 監視する指標は学習の設定の向きが先 (表と食い違っても, 実験が最良を選んだ向き)
    expect(columnDirection('valid/reward', [{ monitor: 'valid/reward', mode: 'max' }])).toEqual({
      direction: 'max',
      source: 'monitor',
    })
    expect(
      columnDirection('valid/column_distance', [{ monitor: 'valid/column_distance', mode: 'max' }]),
    ).toEqual({ direction: 'max', source: 'monitor' })
  })

  it('名前の表を読めなかったときは, 名前の語から推測する', () => {
    const loaded = getNames()
    setNames({ ...loaded, metric_better: {} })
    try {
      expect(nameDirection('valid/reward')).toBeNull()
      expect(nameDirection('valid/loss')).toEqual({ direction: 'min', source: 'name' })
    } finally {
      setNames(loaded)
    }
  })

  it('fid と chamfer は語として現れる場合だけ小さいほど良い', () => {
    expect(directionOf('fid')).toBe('min')
    expect(directionOf('valid/fid_inception')).toBe('min')
    expect(directionOf('valid/chamfer_l2')).toBe('min')
    // 部分一致の名前 (大きいほど良い指標) は小さいほど良いにしない
    expect(directionOf('valid/confidence')).not.toBe('min')
    expect(directionOf('valid/fidelity')).not.toBe('min')
    expect(directionOf('valid/chamfered')).not.toBe('min')
  })

  it('表を作る課題の列ごとの分布の近さ (column_distance) は小さいほど良い', () => {
    expect(directionOf('valid/column_distance')).toBe('min')
    expect(directionOf('distance')).toBe('min')
    // 監視する指標なら ML-Found の向き, 監視が loss の実験でも表から小さいほど良い
    expect(
      columnDirection('valid/column_distance', [{ monitor: 'valid/column_distance', mode: 'min' }]),
    ).toEqual({ direction: 'min', source: 'monitor' })
    expect(
      columnDirection('valid/column_distance', [{ monitor: 'valid/loss', mode: 'min' }]),
    ).toEqual({ direction: 'min', source: 'table' })
    // 部分一致の名前は小さいほど良いにしない
    expect(directionOf('valid/distances_kept')).toBeNull()
  })

  it('並べる課題の Recall@K と NDCG は大きいほど良い', () => {
    expect(directionOf('valid/recall_at_k')).toBe('max')
    expect(directionOf('valid/ndcg')).toBe('max')
    expect(directionOf('valid/mrr')).toBe('max')
    // 監視が loss の実験でも指標の表から大きいほど良い
    for (const key of ['valid/recall_at_k', 'valid/ndcg']) {
      expect(columnDirection(key, [{ monitor: 'valid/loss', mode: 'min' }])).toEqual({
        direction: 'max',
        source: 'table',
      })
    }
  })

  it('群分けのシルエット係数と調整ランド指数は大きいほど良い', () => {
    expect(directionOf('valid/silhouette')).toBe('max')
    expect(directionOf('ari')).toBe('max')
    expect(directionOf('ari_min_diff')).toBe('max')
    // 問題の設定で選べない ari_min も, 名前の語でなく指標の表 (METRIC_EXTRA_BETTER) の向き
    expect(nameDirection('ari_min')).toEqual({ direction: 'max', source: 'table' })
    // ari は語として現れる場合だけ (variance などを含めない)
    expect(directionOf('valid/variance')).toBeNull()
    expect(columnDirection('valid/silhouette', [{ monitor: 'valid/loss', mode: 'min' }])).toEqual({
      direction: 'max',
      source: 'table',
    })
  })

  it('群分けの指標と列に日本語の説明を添える', () => {
    expect(metricNote('valid/silhouette')).toBe(
      'シルエット係数 (グループのまとまりの良さ。-1 から 1)',
    )
    // テンプレートが評価に書くだけの指標の説明も ML-Quest の文 (METRIC_EXTRA_NOTES)
    expect(metricNote('ari_min')).toBe(
      `調整ランド指数 (ARI) の最も低い値 (${commonNote('ari_min').replace(/。$/, '')})`,
    )
    expect(metricNote('ari_diff')).toBe('調整ランド指数 (ARI) の平均 (比べる相手との差)')
    expect(metricNote('silhouette_baseline')).toBe('シルエット係数 (比べる相手の値)')
    // 評価に固有の列は, その評価の名前を渡したときだけ
    expect(metricNote('k', 'group_stability')).toBe('グループの数')
    expect(metricNote('stability', 'group_summary')).toMatch(/^安定性 \(/)
    // 表の見出しは日本語の名前を主にし, 説明は別に持つ
    expect(metricLabel('rows', 'group_summary')).toEqual({ label: '行の数', note: null })
    expect(metricLabel('group', 'group_summary')).toEqual({
      label: 'グループ',
      note: 'グループの番号。「全体」は全ての行。',
    })
    expect(metricLabel('ari_diff')).toEqual({
      label: '調整ランド指数 (ARI) の平均 (比べる相手との差)',
      note: null,
    })
    expect(metricNote('k', 'ranking_test')).toBe('上位の件数 K')
    expect(metricNote('rows')).toBeNull()
    expect(metricNote('valid/loss')).toBe(`loss (${commonNote('loss').replace(/。$/, '')})`)
    expect(metricNote('valid/accuracy')).toBe(
      `accuracy (${commonNote('accuracy').replace(/。$/, '')})`,
    )
    expect(metricNote('valid/f1')).toBeNull()
    // 実験の役割に合う文 (/results の metric_notes) を渡すと, 共通の文より先に使う
    expect(metricLabel('valid/loss', undefined, { loss: '実験の役割の文。' })?.note).toBe(
      '実験の役割の文。',
    )
    expect(metricNote('valid/loss', undefined, { loss: '実験の役割の文。' })).toBe(
      'loss (実験の役割の文)',
    )
    expect(metricNote('constructor')).toBeNull()
    expect(metricNote('k', 'constructor')).toBeNull()
  })

  it('比べる相手との差の表の列は, ML-Quest の名前の表の名前と指標の説明で出す', () => {
    // 名前の表に名前があっても, 評価の説明が無い指標は指標の説明を添える
    expect(metricLabel('ari', 'group_stability')).toEqual({
      label: '調整ランド指数 (ARI) の平均',
      note: commonNote('ari'),
    })
    expect(metricLabel('accuracy', 'baseline_test')).toEqual({
      label: 'accuracy',
      note: commonNote('accuracy'),
    })
    // 今のやり方との比べの loss も, ML-Quest の意味の文
    expect(metricLabel('loss', 'baseline_test')).toEqual({
      label: 'loss',
      note: commonNote('loss'),
    })
    expect(metricLabel('ari_diff', 'group_stability')?.note).toBeNull()
    expect(metricLabel('rows', 'baseline_valid')?.label).toBe('今のやり方と比べた行の数')
    expect(metricLabel('mae_diff', 'baseline_test')).toEqual({
      label: 'MAE (比べる相手との差)',
      note: null,
    })
    // 意味の文の無い指標の差の列も, 日本語の名前で出す
    expect(evaluationTitle('ranking_test')).toBe('Recall@K と NDCG')
    expect(metricLabel('ndcg_diff', 'ranking_test')?.label).toBe('NDCG (比べる相手との差)')
    expect(metricLabel('presentation_auc_baseline', 'ranking_valid')?.label).toBe(
      'AUC (比べる相手の値)',
    )
    expect(metricLabel('ndcg_at_k_diff', 'search_valid')?.label).toBe('NDCG@K (比べる相手との差)')
    expect(metricLabel('order_cost_diff', 'demand_test')).toEqual({
      label: '発注の損 (比べる相手との差)',
      note: '選んだ発注の数での損から、前の期間と同じ数を発注した場合の損を引いた値。負なら比べる相手より損が小さくなります。',
    })
  })

  it('判定の表 (trivial_<分割>) の accuracy は, ガードレール指標の表と同じく accuracy と呼ぶ', () => {
    expect(metricLabel('accuracy', 'trivial_test')?.label).toBe('accuracy')
    expect(metricLabel('correct', 'trivial_test')?.label).toBe('モデルが当てた数')
  })

  it('今のやり方と比べなかったことの表 (current_untested) に日本語の題と列の名前を付ける', () => {
    expect(evaluationTitle('current_untested')).toBe(
      '問題の設定で答えた比べる相手と比べなかった理由',
    )
    expect(metricLabel('name', 'current_untested')?.label).toBe('問題の設定で答えた比べる相手')
    expect(metricLabel('question', 'current_untested')?.label).toBe('答えると比べられる問い')
    expect(metricLabel('reason', 'current_untested')?.label).toBe('比べなかった理由')
    // 名前の前後に別の文字が付いたものは引かない
    expect(evaluationTitle('current_untested_test')).toBeNull()
  })

  it('テンプレートが書く追加の評価の表 (区間の秒, 文の例, 列の分布の近さなど) にも日本語の題と列の名前を付ける', () => {
    expect(evaluationTitle('segment_errors_test')).toBe('クラスごとの区間の秒')
    expect(metricLabel('label', 'segment_errors_test')?.label).toBe('クラス')
    expect(metricLabel('missed_seconds', 'segment_errors_valid')?.label).toBe('見逃した秒')
    expect(metricLabel('error_rate', 'segment_errors_test')?.label).toBe(
      getNames().metrics.segment_error,
    )
    expect(evaluationTitle('text_examples_valid')).toBe('正解の文とモデルが出した文の例')
    expect(metricLabel('prediction', 'text_examples_test')?.label).toBe('モデルが出した文')
    // 言語モデルの調整の, 学習の前と後の文
    expect(evaluationTitle('written_test')).toBe('学習の前と後に、モデルが実際に書いた文')
    expect(metricLabel('before', 'written_test')?.label).toBe('学習する前に書いた文')
    expect(evaluationTitle('column_distance_valid')).toBe(getNames().metrics.column_distance)
    expect(metricLabel('train_distance', 'column_distance_test')?.label).toBe(
      '学習用の本物との分布の距離',
    )
    // 分割の付かない名前の表は, 名前そのもので引く
    expect(metricLabel('iou', 'test_iou')?.label).toBe(getNames().metrics.iou)
    expect(metricLabel('answer', 'test_chamfer')?.label).toBe('答え')
    expect(metricLabel('rows', 'test_loss')?.label).toBe('数えた件の数')
    expect(evaluationTitle('test_loss_valid')).toBeNull()
  })

  it('異常の検知の評価は, 名前の形 (anomaly_<分割> など) で列の日本語の名前を引く', () => {
    expect(metricLabel('k', 'anomaly_test')?.label).toBe('上位の件数 K')
    expect(metricLabel('anomalies', 'anomaly_unlabeled')?.label).toBe('異常の行の数')
    expect(metricNote('precision_at_k', 'anomaly_valid')).toMatch(/異常の割合が小さいと低く出ます/)
    expect(metricLabel('average_precision', 'anomaly_test')?.label).toBe('PR-AUC')
    // 度合いの分布と上位の行の要約の score は異常の度合い
    expect(metricLabel('quantile', 'anomaly_scores_test')?.label).toBe('分位')
    expect(metricLabel('score', 'anomaly_scores_test')?.label).toBe('異常スコア')
    expect(metricLabel('column', 'anomaly_top_unlabeled')?.label).toBe('最も外れた列')
    expect(metricLabel('column_share', 'anomaly_top_test')?.label).toBe('その列が占める割合')
    // anomaly_scores_test を anomaly_<分割> と取り違えない
    expect(metricLabel('k', 'anomaly_scores_test')).toBeNull()
    expect(metricLabel('score', 'anomaly_test')).toBeNull()
    // 分割の後ろに _ が続く名前と, 別の頭の名前は引かない
    expect(metricLabel('k', 'anomaly_test_extra')).toBeNull()
    expect(metricLabel('k', 'my_anomaly_test')).toBeNull()
    // 学習曲線の指標は評価の名前なしでも引く
    expect(metricLabel('valid/precision_at_k')?.label).toBe('Precision@K')
    expect(evaluationTitle('anomaly_test')).toBe('Precision@K と PR-AUC')
    expect(evaluationTitle('anomaly_scores_unlabeled')).toBe('異常スコアの分布')
    expect(evaluationTitle('anomaly_top_valid')).toBe('上位の行の要約')
    expect(evaluationTitle('group_stability')).toBeNull()
    expect(isAnomalyEvaluation('anomaly_valid')).toBe(true)
    expect(isAnomalyEvaluation('baseline_test')).toBe(false)
  })

  it('異常の検知の指標は名前から大きいほど良いと推測する', () => {
    expect(directionOf('valid/precision_at_k')).toBe('max')
    expect(directionOf('valid/average_precision')).toBe('max')
  })

  it('効果を見積もるの評価は, 名前の形 (uplift_<分割>, qini_curve_<分割>) で列の日本語の名前を引く', () => {
    expect(metricLabel('treated', 'uplift_test')?.label).toBe('処置群の行の数')
    expect(metricLabel('control', 'uplift_valid')?.label).toBe('対照群の行の数')
    expect(metricLabel('k', 'uplift_test')?.label).toBe('上位の割合 K')
    expect(metricNote('qini', 'uplift_test')).toMatch(
      /^Qini 係数 \(.*0 はランダムに割り当てた場合と同じ/,
    )
    expect(metricLabel('uplift_at_k', 'uplift_test')?.label).toBe('上位 K 割の効果の差')
    expect(metricLabel('effect', 'uplift_test')?.label).toBe('全体の効果の差')
    // Qini の曲線の qini は係数でなく曲線の値
    expect(metricLabel('qini', 'qini_curve_test')?.label).toBe('Qini の値')
    expect(metricLabel('random', 'qini_curve_test')?.label).toBe('ランダムに割り当てた場合の線')
    expect(metricLabel('fraction', 'qini_curve_valid')?.label).toBe('上位の行の割合')
    // qini_curve_test を uplift_<分割> と, uplift_test_extra を uplift_<分割> と取り違えない
    expect(metricLabel('treated', 'qini_curve_test')).toBeNull()
    expect(metricLabel('treated', 'uplift_test_extra')).toBeNull()
    // 学習曲線の指標は評価の名前なしでも引く
    expect(metricLabel('valid/qini')?.label).toBe('Qini 係数')
    expect(evaluationTitle('uplift_test')).toBe('Qini 係数と上位 K 割の効果の差')
    expect(evaluationTitle('qini_curve_valid')).toBe('Qini の曲線')
    expect(isUpliftEvaluation('qini_curve_test')).toBe(true)
    expect(isUpliftEvaluation('anomaly_test')).toBe(false)
    expect(isAnomalyEvaluation('uplift_test')).toBe(false)
    // 曲線に描く列 (Qini の曲線は上位の行の数を描かない)
    expect(curveColumns('qini_curve_test')).toEqual(['qini', 'random'])
    expect(curveColumns('anomaly_scores_test')).toBeNull()
  })

  it('価格の最適化の評価は, 名前の形 (price_<分割>) で列の日本語の名前を引く', () => {
    expect(metricLabel('mae', 'price_test')?.label).toBe('販売数の MAE')
    expect(metricLabel('rmse', 'price_valid')?.label).toBe('販売数の RMSE')
    expect(metricNote('elasticity', 'price_test')).toMatch(
      /1 % 上げたとき.*良し悪しの向きはありません/,
    )
    expect(metricLabel('profit_gain', 'price_test')?.label).toBe('見込みの利益の差')
    expect(metricLabel('profit_ratio', 'price_test')?.label).toBe('見込みの利益の比')
    expect(metricLabel('max_change', 'price_test')?.label).toBe('値段を変える幅の上限')
    expect(metricLabel('products', 'price_test')?.label).toBe('商品の数')
    // price_items_test のような形の違う評価は引かない. 学習曲線の valid/mae と他の評価の mae は,
    // 販売数の名前でなく指標の表の MAE の名前と意味の文
    expect(metricLabel('profit', 'price_items_test')).toBeNull()
    expect(metricLabel('valid/mae')).toEqual({ label: 'MAE', note: commonNote('mae') })
    expect(metricLabel('mae', 'uplift_test')?.label).toBe('MAE')
    expect(evaluationTitle('price_test')).toBe('販売数の予測の誤差と見込みの利益')
    expect(isPriceEvaluation('price_valid')).toBe(true)
    expect(isPriceEvaluation('uplift_test')).toBe(false)
    expect(isUpliftEvaluation('price_test')).toBe(false)
    // 監視する指標の valid/mae は ML-Found の向き, 監視しなくても指標の表から小さいほど良い
    expect(columnDirection('valid/mae', [{ monitor: 'valid/mae', mode: 'min' }])).toEqual({
      direction: 'min',
      source: 'monitor',
    })
    expect(directionOf('valid/mae')).toBe('min')
  })

  it('需要の予測と発注の評価は, 名前の形 (demand_<分割>, demand_levels_<分割>) で列の日本語の名前を引く', () => {
    expect(metricLabel('mae', 'demand_test')?.label).toBe('需要の MAE')
    expect(metricLabel('pinball_loss', 'demand_valid')?.label).toBe('pinball loss の平均')
    expect(metricLabel('order_cost', 'demand_test')?.label).toBe('発注の損')
    expect(metricLabel('order_cost_baseline', 'demand_test')?.label).toBe(
      '発注の損 (比べる相手の値)',
    )
    expect(metricNote('order_cost_ratio', 'demand_test')).toMatch(/100 % は変化なし/)
    expect(metricLabel('capped', 'demand_test')?.label).toBe('上限に当たった行の数')
    expect(metricLabel('loss', 'demand_levels_test')?.label).toBe('pinball loss')
    // demand_levels_test は demand_<分割> の列の名前を引かない (指標の表の MAE の名前)
    expect(metricLabel('mae', 'demand_levels_test')?.label).toBe('MAE')
    expect(metricLabel('mae', 'demand_items_test')?.label).toBe('MAE')
    expect(evaluationTitle('demand_test')).toBe('需要の予測の誤差と発注の損')
    expect(evaluationTitle('demand_levels_valid')).toBe('水準ごとの pinball loss')
    expect(isDemandEvaluation('demand_levels_test')).toBe(true)
    expect(isDemandEvaluation('price_test')).toBe(false)
    expect(isPriceEvaluation('demand_test')).toBe(false)
    // 学習曲線の valid/pinball_loss は名前から小さいほど良い
    expect(directionOf('valid/pinball_loss')).toBe('min')
  })

  it('効果を見積もるの Qini 係数は指標の表から大きいほど良い', () => {
    expect(directionOf('valid/qini')).toBe('max')
    expect(columnDirection('valid/qini', [{ monitor: 'valid/qini', mode: 'max' }])).toEqual({
      direction: 'max',
      source: 'monitor',
    })
  })

  it('監視する指標は ML-Found の向き, 他は指標の表か推測, 学習率と向きの分からない列は null', () => {
    const best = { monitor: 'valid/fid', mode: 'min' as const }
    expect(columnDirection('valid/fid', [best])).toEqual({ direction: 'min', source: 'monitor' })
    expect(columnDirection('valid/loss', [best])).toEqual({ direction: 'min', source: 'table' })
    expect(columnDirection('valid/mse', [best])).toEqual({ direction: 'min', source: 'name' })
    expect(columnDirection('lr', [best])).toBeNull()
    expect(columnDirection('lr_generator')).toBeNull()
    expect(columnDirection('valid/length')).toBeNull()
  })

  it('比べる実験で監視する指標の向きが食い違う場合は推測に任せる', () => {
    const bests = [
      { monitor: 'valid/score', mode: 'min' as const },
      { monitor: 'valid/score', mode: 'max' as const },
      null,
    ]
    expect(columnDirection('valid/score', bests)).toEqual({ direction: 'max', source: 'name' })
  })
})

describe('metricText', () => {
  it('指標の列の名前を, 段階の言葉と名前の表の名前にする', () => {
    expect(metricText('valid/qini')).toBe('検証用の Qini 係数')
    expect(metricText('valid/loss')).toBe('検証用の loss')
    expect(metricText('train/acc')).toBe('学習用の accuracy')
    // 日本語で始まる名前の前には空白を置かない
    expect(metricText('valid/silhouette')).toBe('検証用のシルエット係数')
    expect(metricText('ari')).toBe('調整ランド指数 (ARI) の平均')
    // 説明の無い指標も, 名前の表にあれば名前で出す
    expect(metricText('valid/mae')).toBe('検証用の MAE')
    expect(metricText('valid/column_distance')).toBe(
      '検証用の作った表と本物の表の列ごとの分布の近さ',
    )
    // 段階の名前は分割の名前 (ML-Inference の SPLIT_NAMES) をそのまま使う. train_eval はこのアプリの名前
    expect(metricText('test/loss')).toBe('テスト用の loss')
    expect(metricText('train_eval/loss')).toBe('評価し直した学習用の loss')
  })

  afterEach(() => {
    setNames(names)
  })

  it('名前の表を読めなかったときは, 記録の名前のまま出す', () => {
    setNames({})
    // 意味の文も名前の表と一緒に読むので, 名前の分かる指標は無い
    expect(metricText('valid/qini')).toBe('valid/qini')
    expect(metricText('valid/mae')).toBe('valid/mae')
  })

  it('名前の分からない指標は記録の名前のまま出す', () => {
    expect(metricText('valid/f1')).toBe('valid/f1')
    expect(metricText('my_metric')).toBe('my_metric')
    // 名前がキーと同じ指標 (loss) も, 名前の分かる指標として扱う
    expect(knownMetricText('loss')).toBe('loss')
    expect(knownMetricText('valid/f1')).toBeNull()
  })
})

describe('評価の種類と名前', () => {
  afterEach(() => {
    setNames(names)
  })

  it('評価の名前から, ML-Quest の evaluation_kind と同じく評価の種類を引く', () => {
    expect(evaluationKind('group_summary')).toBe('group_summary')
    expect(evaluationKind('current_untested')).toBe('current_untested')
    expect(evaluationKind('anomaly_scores_test')).toBe('anomaly_scores')
    expect(evaluationKind('anomaly_test')).toBe('anomaly')
    expect(evaluationKind('demand_levels_valid')).toBe('demand_levels')
    expect(evaluationKind('trivial_test')).toBe('trivial')
    expect(evaluationKind('anomaly_')).toBeNull()
    expect(evaluationKind('group_summary_test')).toBeNull()
    expect(evaluationKind('my_eval')).toBeNull()
  })

  it('見出しと列の名前は ML-Quest の表から引き, 説明は画面の文を添える', () => {
    expect(evaluationTitle('anomaly_test')).toBe('Precision@K と PR-AUC')
    expect(evaluationTitle('demand_test')).toBe('需要の予測の誤差と発注の損')
    expect(evaluationTitle('group_summary')).toBeNull()
    expect(metricLabel('max_change', 'price_test')).toEqual({
      label: '値段を変える幅の上限',
      note: '値段を変える割合の絶対値の上限 (ガードレール指標)。超える候補は選びません。',
    })
    expect(metricLabel('k', 'anomaly_test')).toEqual({
      label: '上位の件数 K',
      note: 'Precision@K の K',
    })
  })

  it('名前の表を読めなかったときは, 見出しを出さず, 列はキーのまま説明を添える', () => {
    setNames({})
    expect(evaluationTitle('anomaly_test')).toBeNull()
    expect(metricLabel('rows', 'demand_test')).toEqual({
      label: 'rows',
      note: '発注を決める日の行 (商品と日) の数',
    })
    expect(metricLabel('products', 'demand_test')).toEqual({ label: 'products', note: null })
  })
})
