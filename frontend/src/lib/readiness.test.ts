import { describe, expect, it } from 'vitest'

import type { ProjectReadiness } from '../api/client'
import {
  canStartAsIs,
  environmentAction,
  environmentJobState,
  keptText,
  prepareText,
  readinessItems,
  reshapeHint,
} from './readiness'

/** 確かめた結果の例 (.venv が無いプロジェクト) */
function sample(patch: Partial<ProjectReadiness> = {}): ProjectReadiness {
  return {
    dataset: {
      key: 'data.dataset',
      value: 'outputs/dataset',
      path: '/p/outputs/dataset',
      exists: false,
    },
    model_spec: null,
    model_placeholder: false,
    dataset_unused: false,
    python: '/usr/bin/python3',
    target_python: '/p/.venv/bin/python',
    managed: true,
    environment_exists: false,
    ml_found: null,
    requires: ['eda'],
    missing: ['eda'],
    old_versions: {},
    manual: [],
    unknown: [],
    outdated: [],
    libraries: [],
    installer: 'uv',
    commands: [
      ['uv', 'venv'],
      ['uv', 'pip', 'install'],
    ],
    switch_python: true,
    prepares: true,
    ready: false,
    ...patch,
  }
}

describe('readinessItems', () => {
  it('無いデータセットと .venv を足りないものとして並べる', () => {
    const items = readinessItems(sample())
    expect(items.map((item) => [item.label, item.state])).toEqual([
      ['データセット', 'missing'],
      ['学習の環境', 'missing'],
    ])
    expect(items[1]?.text).toContain('.venv')
    expect(environmentAction(sample())).toBe('環境を作る')
  })

  it('モデルの定義を書いたときだけ出し, 書いていないパスは分からないとする', () => {
    const items = readinessItems(
      sample({
        dataset: { key: 'data.dataset' },
        model_spec: { key: 'model.spec', value: 'models/model.yaml', path: '/p/m', exists: true },
      }),
    )
    expect(items.map((item) => [item.label, item.state])).toEqual([
      ['データセット', 'unknown'],
      ['モデルの定義', 'ok'],
      ['学習の環境', 'missing'],
    ])
  })

  it('データを使わない問題では, データセットの設定が無いことを足りないものとしない', () => {
    const [dataset] = readinessItems(
      sample({ dataset: { key: 'data.dataset' }, dataset_unused: true }),
    )
    expect(dataset?.state).toBe('ok')
    expect(dataset?.text).toBe('書いた式だけで学習するので、使いません')
    expect(dataset?.hint).toBeUndefined()
    expect(dataset?.stage).toBeUndefined()
  })

  it('仮のモデルの目印があれば, 無い定義を知らせるだけにする', () => {
    const spec = { key: 'model.spec', value: 'models/model.yaml', path: '/p/m', exists: false }
    const notice = readinessItems(sample({ model_spec: spec, model_placeholder: true }))
    expect(notice[1]?.state).toBe('notice')
    expect(notice[1]?.text).toContain('仮のモデル')
    expect(notice[1]?.hint).toContain('モデルの作成・選定の段階')

    // 目印が無ければ足りない. 目印があっても, 置けばそろっている
    expect(readinessItems(sample({ model_spec: spec }))[1]?.state).toBe('missing')
    const placed = { ...spec, exists: true }
    expect(readinessItems(sample({ model_spec: placed, model_placeholder: true }))[1]?.state).toBe(
      'ok',
    )
  })

  it('定義の形がデータセットと合わなければ, ある定義も不足とし直す所を並べる', () => {
    const spec = { key: 'model.spec', value: 'models/model.yaml', path: '/p/m', exists: true }
    const findings = [
      '入力 x の形をデータセットの形 [バッチ, 6] にしてください (今は [8, 16]).',
      '出力 logits の最後の次元の大きさを クラスの数 2 にしてください (今は 3).',
    ]
    const item = readinessItems(
      sample({ model_spec: spec, model_shape: { checked: true, findings, note: null } }),
    )[1]
    expect(item?.state).toBe('missing')
    expect(item?.text).toContain('形がデータセットと合いません')
    expect(item?.problems).toEqual(findings)
    expect(item?.hint).toBe(reshapeHint(false))
    expect(item?.hint).toMatch(/^ML-CreateArchitecture のモデルの作成・選定の段階で/)
    // ML-Studio の下では, 段階の名前だけで分かる
    const inStudio = readinessItems(
      sample({ model_spec: spec, model_shape: { checked: true, findings, note: null } }),
      true,
    )[1]
    expect(inStudio?.hint).toMatch(/^モデルの作成・選定の段階で/)
    expect(item?.goStage).toBe(true)

    // 合っていればそろっている. 確認していなければ, その理由を小さく添える
    const ok = readinessItems(
      sample({ model_spec: spec, model_shape: { checked: true, findings: [] } }),
    )[1]
    expect(ok?.state).toBe('ok')
    expect(ok?.goStage).toBeUndefined()
    const unchecked = readinessItems(
      sample({
        model_spec: spec,
        model_shape: { checked: false, findings: [], note: '形は確認していません.' },
      }),
    )[1]
    expect(unchecked?.state).toBe('ok')
    expect(unchecked?.note).toBe('形は確認していません.')
  })

  it('入っていれば揃っているとし, ボタンを出さない', () => {
    const ready = sample({
      dataset: { key: 'data.dataset', value: 'd', path: '/p/d', exists: true },
      environment_exists: true,
      ml_found: true,
      missing: [],
      commands: [],
      switch_python: false,
      ready: true,
    })
    const items = readinessItems(ready)
    expect(items.every((item) => item.state === 'ok')).toBe(true)
    expect(items[1]?.text).toContain('eda')
    expect(environmentAction(ready)).toBeNull()
  })

  it('足りない機能は入れるボタン, Python の付け替えだけは .venv を使うボタン', () => {
    const missing = sample({ environment_exists: true, ml_found: true })
    expect(readinessItems(missing)[1]?.text).toBe('足りない機能: eda')
    // バージョンが古い機能は, 入っているバージョンと下限を添えて入っていない機能と分ける
    const old = sample({
      environment_exists: true,
      ml_found: true,
      requires: ['eda', 'rl'],
      missing: ['eda', 'rl'],
      old_versions: { rl: 'gymnasium 0.29.1, 1.0 以上が必要です' },
    })
    expect(readinessItems(old)[1]?.text).toBe(
      '足りない機能: eda. バージョンが古い機能: rl (gymnasium 0.29.1, 1.0 以上が必要です)',
    )
    const onlyOld = { ...old, missing: ['rl'], requires: ['rl'] }
    expect(readinessItems(onlyOld)[1]?.text).toBe(
      'バージョンが古い機能: rl (gymnasium 0.29.1, 1.0 以上が必要です)',
    )
    expect(environmentAction(missing)).toBe('足りないものを入れる')
    const switchOnly = sample({
      environment_exists: true,
      ml_found: true,
      missing: [],
      commands: [],
    })
    expect(readinessItems(switchOnly)[1]?.state).toBe('missing')
    expect(environmentAction(switchOnly)).toBe('.venv を使う')
  })
})

describe('違うバージョンのライブラリ', () => {
  const library = (name: string, action: 'replace' | 'keep' | 'unknown') => ({
    name,
    installed: action === 'unknown' ? null : '2e7c0a2',
    wanted: '01b4a91',
    action,
  })
  const made = (patch: Partial<ProjectReadiness> = {}) =>
    sample({
      environment_exists: true,
      ml_found: true,
      missing: [],
      switch_python: false,
      commands: [['uv', 'pip', 'install']],
      libraries: [library('ML-Found', 'replace')],
      ...patch,
    })

  it('入れ直すものは注意として出し, 学習を開始でも入れ直すことを書く', () => {
    const item = readinessItems(made())[1]
    expect(item?.state).toBe('notice')
    expect(item?.text).toBe(
      '学習に使うライブラリ (ML-Found) が前に入れたバージョンのままで、このアプリのバージョンと違います',
    )
    expect(item?.hint).toContain('「学習を開始」を押すと、このアプリと同じバージョンに入れ直して')
    expect(environmentAction(made())).toBe('ライブラリを入れ直す')
    expect(prepareText(made())).toContain('ML-Found')
  })

  it('足りない機能と一緒なら, 両方を 1 回で入れることを書く', () => {
    const both = made({ missing: ['inference'] })
    const item = readinessItems(both)[1]
    expect(item?.text).toBe('足りない機能: inference')
    expect(item?.note).toContain('ML-Found')
    expect(environmentAction(both)).toBe('足りないものを入れる')
    expect(prepareText(both)).toMatch(
      /足りない機能 \(inference\) があり、ライブラリ \(ML-Found\) も/,
    )

    // 入れている途中で止まったものも, 前のバージョンのままとは書かない
    const halfway = made({ libraries: [{ ...library('ML-EDA', 'replace'), installed: null }] })
    expect(prepareText(halfway)).toContain(
      '学習に使うライブラリ (ML-EDA) が、入れている途中で止まっています。',
    )
    expect(prepareText(halfway)).not.toContain('前に入れたバージョン')
    expect(canStartAsIs(halfway)).toBe(false)
    expect(canStartAsIs(made())).toBe(true)
    expect(canStartAsIs(both)).toBe(false)

    // 足りない機能だけのときと, 環境が無いとき
    const absent = prepareText(made({ missing: ['inference'], libraries: [] }))
    expect(absent).toContain('足りない機能 (inference) があります。')
    expect(absent).not.toContain('ライブラリ')
    expect(prepareText(sample())).toContain('環境を作ってから学習を始めます')
  })

  it('入れ直さないものは, 誰の環境かを添えて違うことだけを伝える', () => {
    const own = made({
      managed: false,
      commands: [],
      libraries: [library('ML-Found', 'keep')],
      prepares: false,
    })
    const item = readinessItems(own)[1]
    expect(item?.state).toBe('notice')
    expect(item?.hint).toContain('自分で選んだ Python の環境なので、アプリからは入れ直しません')
    expect(environmentAction(own)).toBeNull()
    expect(keptText({ ...own, managed: true })).toContain('プロジェクトで用意したライブラリなので')
    expect(keptText(made())).toBeNull()
  })

  it('どのバージョンかが分からないものは, 学習の準備ができていることを変えずに小さく添える', () => {
    const item = readinessItems(
      made({ commands: [], libraries: [library('ML-EDA', 'unknown')], prepares: false }),
    )[1]
    expect(item?.state).toBe('ok')
    expect(item?.note).toBe('ML-EDA は、どのバージョンかを確認できないので、そのまま使います')
  })
})

describe('environmentJobState', () => {
  it('環境のジョブの状態を, 学習のジョブと同じ状態の名前 (/api/names の states) で出す', () => {
    expect(environmentJobState('running')).toBe('実行中')
    expect(environmentJobState('succeeded')).toBe('完了')
    expect(environmentJobState('failed')).toBe('失敗')
    // サーバーの起動し直しで途切れたものは, ユーザーが止めた「中断」でなく失敗に理由を添える
    expect(environmentJobState('interrupted')).toBe('失敗 (途中でサーバーを起動し直したため)')
  })
})
