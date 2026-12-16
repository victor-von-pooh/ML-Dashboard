import path from 'node:path'

import { expect, test } from '@playwright/test'

import { cards, openMoreDetails, openRunDetails } from './details.ts'

// e2e/serve.sh がコピーし, ML-Quest の異常の検知の骨組みと同じ形の評価を
// e2e/make_anomaly.py で書いた確認用のプロジェクト (自己符号化器の実験と,
// モデルの定義の記録が無く推論パッケージを持つ, 学習するパラメータの無い距離に基づく
// 度合いの 2 つの形の実験. ML-Found の fit で残した形と, run.json と history.csv
// の無い形)
const ANOMALY_DIR = path.resolve(import.meta.dirname, '.work', 'anomaly')
const AUTOENCODER = 'anomaly_autoencoder/2026-11-25/10-00-00'
const DISTANCE = 'anomaly_distance/2026-11-25/10-10-00'
const FITTED = 'anomaly_distance/2026-11-25/10-20-00'

let projectId = ''

test.beforeAll(async ({ request }) => {
  const listed = await request.get('/api/projects')
  const projects = (await listed.json()) as { id: string; path: string }[]
  const found = projects.find((project) => project.path === ANOMALY_DIR)
  if (found) {
    projectId = found.id
    return
  }
  const created = await request.post('/api/projects', { data: { path: ANOMALY_DIR } })
  expect(created.status()).toBe(201)
  projectId = ((await created.json()) as { id: string }).id
})

test('評価のタブで, K と回せる件数の上限と, 度合いの分布と上位の行の要約を出す', async ({
  page,
}) => {
  await page.goto(`/projects/${projectId}/runs/${DISTANCE}`)
  await openRunDetails(page)
  // 学習の記録が無い実験は, 学習曲線の代わりに評価のタブへ案内する
  await expect(
    page.getByText(/学習の記録 \(run\.json と history\.csv\) が無い実験です/),
  ).toBeVisible()
  await page.getByRole('tab', { name: /評価/ }).click()

  const note = page.getByRole('region', { name: '異常の検知の評価の読み方' })
  await expect(note.getByText('学習用の正常の行の中心からの距離')).toBeVisible()
  await expect(note.getByText('上位の件数 K', { exact: true })).toBeVisible()
  await expect(note.getByText('10 件')).toBeVisible()
  await expect(
    note.getByText('回せる件数の上限 (人が 1 回に確認する件数)', { exact: true }),
  ).toBeVisible()
  await expect(note.getByText('20 件')).toBeVisible()

  // 異常の行のある分割: Precision@K と PR-AUC (大きいほど良い)
  const test_ = cards(page).filter({ hasText: 'anomaly_test' })
  await expect(test_.getByText('Precision@K と PR-AUC')).toBeVisible()
  await expect(
    test_.getByRole('columnheader', {
      name: /^Precision@K\s*precision_at_k \(大きいほど良い\)$/,
    }),
  ).toBeVisible()
  await expect(
    test_.getByRole('columnheader', { name: /^PR-AUC\s*average_precision \(大きいほど良い\)$/ }),
  ).toBeVisible()
  await expect(test_.getByRole('columnheader', { name: /^上位の件数 K\s*k$/ })).toBeVisible()

  // 異常の正解の無い分割: 度合いの分布の曲線と, 上位 K 行の要約
  const scores = cards(page).filter({ hasText: 'anomaly_scores_unlabeled' })
  await expect(scores.getByText('異常スコアの分布')).toBeVisible()
  await expect(scores.getByRole('img', { name: /anomaly_scores_unlabeled の曲線/ })).toBeVisible()
  const top = cards(page).filter({ hasText: 'anomaly_top_unlabeled' })
  await expect(top.getByText('上位の行の要約')).toBeVisible()
  await expect(top.getByRole('columnheader', { name: /^最も外れた列\s*column$/ })).toBeVisible()
  await expect(
    top.getByRole('columnheader', { name: /^その列が占める割合\s*column_share$/ }),
  ).toBeVisible()
  await expect(top.getByRole('row')).toHaveCount(11)
})

test('自己符号化器と距離に基づく度合いを, 一覧と比較でPrecision@K と PR-AUC で並べる', async ({
  page,
}) => {
  await page.goto(`/projects/${projectId}`)
  // 向きの分かる列 (Precision@K と PR-AUC) を, 行の数や K より先に並べる
  const headers = page.getByRole('columnheader', { name: /anomaly_test/ })
  await expect(headers).toHaveCount(3)
  await expect(headers.nth(0)).toContainText('Precision@K')
  await expect(headers.nth(1)).toContainText('PR-AUC')
  await expect(page.getByRole('row', { name: DISTANCE })).toContainText('0.741')
  await expect(page.getByRole('row', { name: AUTOENCODER })).toContainText('0.664')

  await expect(page.getByRole('row', { name: FITTED })).toContainText('0.741')

  const checkboxes = page.getByRole('checkbox', { name: /を比較に選ぶ/ })
  await expect(checkboxes).toHaveCount(3)
  for (const index of [0, 1, 2]) {
    await checkboxes.nth(index).click()
    await expect(checkboxes.nth(index)).toBeChecked()
  }
  await page.getByRole('button', { name: /^比較/ }).click()
  await expect(page.getByRole('heading', { name: '実験の比較' })).toBeVisible()
  const evaluations = page.getByRole('region', { name: /^テスト用の評価/ })
  await expect(evaluations.getByRole('columnheader', { name: /Precision@K/ })).toBeVisible()
  await expect(evaluations.locator('[title*="異常の割合が小さいと低く出ます"]')).toBeVisible()
  await expect(evaluations.getByRole('columnheader', { name: /上位の件数 K/ })).toBeVisible()
})

test('モデルの定義が無く推論パッケージがある実験に, 実験の一覧から登録する案内だけを出す', async ({
  page,
}) => {
  await page.goto(`/projects/${projectId}/runs/${DISTANCE}`)
  await page.getByText('この実験を推論の段階で使うには').click()
  await expect(
    page.getByText(
      /推論の段階の「推論パッケージを足す」→「実験の一覧から登録」で、この実験を選びます/,
    ),
  ).toBeVisible()
  await expect(page.getByText(/学習の結果から作る/)).toHaveCount(0)
  await expect(page.getByText(/model\.spec は変わりません/)).toHaveCount(0)
  await expect(page.getByRole('button', { name: /実験のフォルダの場所/ })).toBeVisible()
  await expect(page.locator('code').filter({ hasText: new RegExp(`${DISTANCE}$`) })).toBeVisible()
})

test('ML-Found の fit で残したパラメータの無いモデルの実験を, 他の実験と同じ完了した実験として出す', async ({
  page,
}) => {
  // 一覧: 状態は完了で「完了」の絞り込みに入り, エポックとベストが出る
  await page.goto(`/projects/${projectId}`)
  const row = page.getByRole('row', { name: FITTED })
  await expect(row).toContainText('完了')
  await expect(row).toContainText('1 / 1')
  await expect(row).toContainText('0.7302')
  // 実験が 3 件なので絞り込みの欄は出ない. URL で状態を絞り込むと, 外せるように欄が出る
  await openMoreDetails(page)
  await expect(page.getByRole('heading', { name: '評価の列', exact: true })).toBeVisible()
  await expect(page.getByRole('group', { name: '状態で絞り込む' })).toHaveCount(0)
  await page.goto(`/projects/${projectId}?status=completed`)
  await expect(page.getByRole('button', { name: /^完了/ })).toHaveAttribute('aria-pressed', 'true')
  await expect(page.getByRole('row', { name: FITTED })).toBeVisible()
  await expect(page.getByRole('row', { name: DISTANCE })).toHaveCount(0)

  // 詳細: 学習曲線は検証の指標だけで, 学習の記録が無い旨は出さない
  await page.goto(`/projects/${projectId}/runs/${FITTED}`)
  await openRunDetails(page)
  await expect(page.getByRole('img', { name: '状態: 完了' })).toBeVisible()
  await expect(page.getByRole('heading', { name: /^Precision@K/ })).toBeVisible()
  await expect(page.getByRole('heading', { name: /^PR-AUC/ })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'lr' })).toHaveCount(0)
  await expect(
    page.getByText(/学習の記録 \(run\.json と history\.csv\) が無い実験です/),
  ).toHaveCount(0)

  // 次の段階への案内は「実験の一覧から登録」だけ
  await page.getByText('この実験を推論の段階で使うには').click()
  await expect(
    page.getByText(
      /推論の段階の「推論パッケージを足す」→「実験の一覧から登録」で、この実験を選びます/,
    ),
  ).toBeVisible()
  await expect(page.getByText(/学習の結果から作る/)).toHaveCount(0)

  // モデルのタブ: Optimizer と Scheduler は使わない旨
  await page.getByRole('tab', { name: /モデル/ }).click()
  await expect(
    page.getByText(
      'このモデルは学習で更新する重みが無いので、Optimizer と Scheduler は使いません。',
    ),
  ).toHaveCount(2)
  await expect(
    page
      .getByText('このモデルは学習で更新する重みが無いので、Optimizer と Scheduler は使いません。')
      .first(),
  ).toBeVisible()
})
