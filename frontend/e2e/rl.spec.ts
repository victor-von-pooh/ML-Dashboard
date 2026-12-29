import path from 'node:path'

import { type APIRequestContext, expect, test } from '@playwright/test'

import { openLaunchDetails, openMoreDetails, openRunDetails } from './details.ts'

// e2e/serve.sh が写した強化学習の確認用のプロジェクト (学習せずに置いた実験を持つ)
// CI には Gymnasium を入れないので, config の requires: [rl] は足りない
const RL_DIR = path.resolve(import.meta.dirname, '.work', 'rl')
// そのコピーと, ユーザーが自分で選んだことにする, プロジェクトの外の Python
const RL_OWN_DIR = path.resolve(import.meta.dirname, '.work', 'rl_own')
const OWN_PYTHON = path.resolve(import.meta.dirname, '.work', 'own_python', 'bin', 'python')
const RUN_ID = 'cartpole/2026-11-20/10-00-00'

let projectId = ''

/** プロジェクトを登録して ID を返す (やり直したときなど, 登録してあればその ID) */
async function register(request: APIRequestContext, data: { path: string; python?: string }) {
  const listed = await request.get('/api/projects')
  const projects = (await listed.json()) as { id: string; path: string }[]
  const found = projects.find((project) => project.path === data.path)
  if (found) return found.id
  const created = await request.post('/api/projects', { data })
  expect(created.status()).toBe(201)
  return ((await created.json()) as { id: string }).id
}

test.beforeAll(async ({ request }) => {
  projectId = await register(request, { path: RL_DIR })
})

test('強化学習の指標を学習曲線で見て, 方策の守りを確かめる', async ({ page, request }) => {
  await page.goto(`/projects/${projectId}/runs/${RUN_ID}`)
  await openRunDetails(page)
  // source.yaml の無い実験は, 再実行の理由に条件だけを出す
  await expect(page.getByText(/source\.yaml\) が記録されていない実験です。$/)).toBeVisible()

  // 報酬, 歩数, 違反, 成功はただの指標として曲線に並び, valid/reward を監視する
  for (const metric of ['reward', 'length', 'violations', 'success']) {
    await expect(page.getByRole('img', { name: `${metric} のエポックごとの推移` })).toBeVisible()
  }
  await expect(page.getByText('監視する指標').first()).toBeVisible()

  // 方策のタブ: 人が承認する旨, 外れたときの動き, 止める条件, 重みの sha256
  await page.getByRole('tab', { name: '方策' }).click()
  await expect(page).toHaveURL(/tab=policy/)
  await expect(page.getByRole('note')).toContainText('実機での実行はこのアプリの範囲外')
  await expect(page.getByRole('note')).toContainText('人が承認')
  await expect(page.getByText('元の制御に戻す (行動を返さない)')).toBeVisible()
  const observation = page.getByRole('table', { name: '観測の要素ごとの範囲と止める条件' })
  await expect(observation.getByRole('row')).toHaveCount(5)
  await expect(observation.getByRole('row').nth(1)).toContainText('-2.4')
  await expect(page.getByText('一致', { exact: true })).toBeVisible()
  await expect(page.locator('pre').filter({ hasText: 'CartPole-v1' })).toBeVisible()

  // 守り付きの評価の割合 (evaluations/guarded_episodes.json の 20 エピソード) と,
  // 学習の成功の割合 (valid/success) のベストと最後のエポック
  const outcome = page.getByRole('region', { name: '安全上の制約を付けた評価 guarded_episodes' })
  await expect(outcome).toContainText('分割 simulator · エポック 3 · 20 エピソード')
  await expect(
    outcome.getByText(/安全上の制約によって止めたか元の制御に戻した: 20\.0%/),
  ).toContainText('(4 / 20)')
  const ends = outcome.getByRole('table', { name: 'guarded_episodes の終わり方ごとの割合' })
  await expect(ends.getByRole('row')).toHaveCount(6)
  await expect(ends.getByRole('row').nth(1)).toContainText('20.0%')
  await expect(ends.getByRole('row').nth(2)).toContainText('60.0%')
  await expect(ends.getByRole('row').nth(4)).toContainText('5.0%')
  await expect(ends.getByRole('row').nth(5)).toContainText('15.0%')
  const success = page.getByRole('region', { name: '学習の成功の割合' })
  await expect(success.getByText('ベストのエポック (3)')).toBeVisible()
  await expect(success.getByText('60.0%')).toHaveCount(2)

  // 重みは配らない: ファイルの一覧にダウンロードのリンクが無く, API も返さない
  await page.getByRole('tab', { name: /ファイル/ }).click()
  await expect(page.getByText('policy/policy.pt は配布しません')).toBeAttached()
  await expect(page.getByRole('link', { name: 'policy/policy.pt をダウンロード' })).toHaveCount(0)
  await expect(page.getByRole('link', { name: 'policy/policy.json をダウンロード' })).toBeVisible()
  const weights = await request.get(
    `/api/projects/${projectId}/runs/${RUN_ID}/files/policy/policy.pt`,
  )
  expect(weights.status()).toBe(403)
})

test('記録した軌跡から方策の良さを見積もり, 当てにならない見積もりを知らせる', async ({ page }) => {
  // 軌跡のタブ: 確率の列のある CartPole の検証の軌跡 (12 エピソード) を先に選ぶ
  await page.goto(`/projects/${projectId}/runs/${RUN_ID}`)
  await openRunDetails(page)
  await page.getByRole('tab', { name: /軌跡/ }).click()
  await expect(page).toHaveURL(/tab=trajectories/)
  const picker = page.getByLabel('軌跡', { exact: true })
  await expect(picker).toHaveValue('valid_best')
  await expect(page.getByText('12 (48 行)')).toBeVisible()
  await expect(page.getByText('0 から 1 の 2 個')).toBeVisible()

  // 一様: 重み付きの重点サンプリング, 3 つの見積もりと記録の方策の平均, 有効なサンプルの数
  await page.getByRole('button', { name: '見積もる' }).click()
  const result = page.getByRole('region', { name: '見積もり valid_best' })
  const table = result.getByRole('table', { name: 'valid_best の見積もりの比べ' })
  await expect(table.getByRole('row').nth(1)).toContainText('2.121')
  await expect(table.getByRole('row').nth(2)).toContainText('2.134')
  await expect(table.getByRole('row').nth(3)).toContainText('2.186')
  await expect(table.getByRole('row').nth(4)).toContainText('2.667')
  await expect(result.getByText('7.429 / 12')).toBeVisible()
  await expect(result.getByText('ありません。')).toBeVisible()

  // ε = 0 の ε-greedy: 行動 1 の他をとった 11 エピソードの重みが 0 で, 有効なサンプルの数も少ない
  await page.getByLabel('記録で最も多い行動の ε-greedy').check()
  await page.getByLabel('ε (0 以上 1 以下)').fill('0')
  await expect(page.getByText(/^ε = 0 では、記録で最も多い行動以外/)).toBeVisible()
  await page.getByRole('button', { name: '見積もる' }).click()
  await expect(
    result.getByText(/記録で最も多い行動 \(1\) 以外をとったエピソードの重みが 0/),
  ).toContainText('(11 / 12 エピソード)')
  await expect(
    result.getByText(/有効なサンプルの数 1 がエピソードの数 12 に比べて少ない/),
  ).toBeVisible()
  await expect(result.getByText('11 / 12', { exact: true })).toBeVisible()
  await expect(result.getByRole('listitem')).toHaveCount(2)

  // 確率の列の無い軌跡と, 説明の無い表は理由を出して断る
  await picker.selectOption('greedy')
  await expect(page.getByText(/この軌跡は見積もれません: .*確率の列/)).toBeVisible()
  await expect(page.getByRole('button', { name: '見積もる' })).toBeDisabled()
  await picker.selectOption('handmade')
  await expect(page.getByText(/この軌跡は見積もれません: 説明/)).toBeVisible()
  await expect(page.getByRole('button', { name: '見積もる' })).toBeDisabled()
})

test('学習曲線の横軸を環境のステップ数にし, 比較でも選ぶ', async ({ page }) => {
  // 実験の詳細: step の extra で記録した env_steps を横軸に選べる
  await page.goto(`/projects/${projectId}/runs/${RUN_ID}`)
  await openRunDetails(page)
  const axis = page.getByLabel('横軸')
  await expect(axis.getByRole('option')).toHaveText(['エポック', 'env_steps'])
  await axis.selectOption('env_steps')
  await expect(page.getByRole('img', { name: 'reward の env_steps に対する推移' })).toBeVisible()
  // 横軸の列そのもののグラフは出さない
  await expect(page.getByRole('img', { name: /^env_steps / })).toHaveCount(0)

  // 比較: env_steps を記録していない実験は, そうと出してグラフに描かない
  const other = 'cartpole/2026-11-20/10-30-00'
  await page.goto(`/projects/${projectId}/compare?run=${RUN_ID}&run=${other}`)
  await page.getByLabel('横軸').selectOption('env_steps')
  await expect(
    page.getByRole('img', { name: 'valid/reward の実験ごとの env_steps に対する推移' }),
  ).toBeVisible()
  await expect(
    page.getByText(/横軸の env_steps が無い.*出していない実験: cartpole 11-20 10-30-00/),
  ).toBeVisible()
  await expect(page.getByText(/一番短い実験/)).toHaveCount(0)

  // エポックに戻すと, 両方の実験を描く
  await page.getByLabel('横軸').selectOption('epoch')
  await expect(page.getByText(/出していない実験/)).toHaveCount(0)
})

test('アプリの .venv に足りない機能は, 何を入れるかを見せて, 学習の開始を止めない', async ({
  page,
}) => {
  await page.goto(`/projects/${projectId}/launch`)
  // 確認はプロジェクトの Python を動かすので, 他の e2e の後では時間がかかることがある
  await expect(
    page.getByText(/足りない機能 \(rl\) があります。「学習を開始」を押すと、入れてから/),
  ).toBeVisible({ timeout: 30_000 })
  // 押すとネットワークから取得するので, 押せることと入れるものの確認だけにする
  await expect(page.getByRole('button', { name: '学習を開始' })).toBeEnabled()
  await expect(page.getByRole('region', { name: '追加の依存 rl' })).toHaveCount(0)
  await page.getByText('詳しく見る (入れるもの)').click()
  await expect(page.getByText(/pip install .*gymnasium>=1\.0/)).toBeVisible()

  // 書き換えた設定だけにある機能は一緒に入らないので, 足りなければ止める
  await openLaunchDetails(page)
  await page.getByRole('textbox', { name: '学習の設定の中身' }).fill('requires: [rl, mujoco]\n')
  await expect(page.getByRole('region', { name: '追加の依存 mujoco' })).toBeVisible()
  await expect(page.getByRole('button', { name: '学習を開始' })).toBeDisabled()
})

test('自分で選んだ Python に足りない追加の依存は, カードで入れ方を見せて学習の開始を止める', async ({
  page,
  request,
}) => {
  const ownId = await register(request, { path: RL_OWN_DIR, python: OWN_PYTHON })
  // 実験の一覧から追加の依存の一覧を開く
  await page.goto(`/projects/${ownId}`)
  // 追加の依存へのリンクは「詳しく見る」にたたんである
  await openMoreDetails(page)
  await page.getByRole('link', { name: '追加の依存' }).click()
  await expect(page).toHaveURL(new RegExp(`/projects/${ownId}/requirements$`))
  // 確認はプロジェクトの Python を動かすので, 他の e2e の後では時間がかかることがある
  for (const name of ['rl', 'mujoco', 'ros2', 'cuda']) {
    await expect(page.getByRole('region', { name: `追加の依存 ${name}` })).toBeVisible({
      timeout: 30_000,
    })
  }
  const ros2 = page.getByRole('region', { name: '追加の依存 ros2' })
  await expect(ros2.getByRole('link', { name: /公式の手順/ })).toHaveAttribute(
    'href',
    'https://docs.ros.org/',
  )
  await page.getByRole('button', { name: '再確認' }).click()
  await expect(page.getByRole('button', { name: '再確認' })).toBeEnabled({ timeout: 30_000 })

  // 学習の起動: requires: [rl] が足りないので, カードと次の一手が出て開始できない
  await page.getByRole('link', { name: '学習を起動' }).click()
  // 追加の依存の一覧にも同じカードがあるので, 起動の画面に移ってから見る
  await expect(page).toHaveURL(new RegExp(`/projects/${ownId}/launch$`))
  const rl = page.getByRole('region', { name: '追加の依存 rl' })
  await expect(rl).toBeVisible({ timeout: 30_000 })
  await expect(page.getByText('足りない追加の依存があるので開始できません')).toBeVisible()
  await expect(rl.getByText('pip install "gymnasium>=1.0"')).toBeVisible()
  await expect(rl.getByRole('button', { name: 'rl の pip のコマンド をコピー' })).toBeVisible()
  await expect(page.getByRole('button', { name: '学習を開始' })).toBeDisabled()

  // experiment の config で requires を空にすれば開始できる
  await openLaunchDetails(page)
  await page.getByRole('textbox', { name: '学習の設定の中身' }).fill('requires: []\n')
  await expect(page.getByRole('button', { name: '学習を開始' })).toBeEnabled()
  await expect(rl).toHaveCount(0)

  // 戻すと再び止まり, 確認のボタンも次の一手をエラーとして出す
  await page.getByRole('textbox', { name: '学習の設定の中身' }).fill('requires: [rl]\n')
  await expect(page.getByRole('button', { name: '学習を開始' })).toBeDisabled()
  await page.getByRole('button', { name: '学習の設定を確認する' }).click()
  await expect(page.getByRole('alert').filter({ hasText: 'pip install' })).toBeVisible()
  expect((await request.delete(`/api/projects/${ownId}`)).ok()).toBe(true)
})
