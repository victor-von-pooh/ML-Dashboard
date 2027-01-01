import path from 'node:path'

import { expect, test } from '@playwright/test'

import { openLaunchDetails } from './details.ts'

// e2e/serve.sh が ML-Pathfinder の保存場所に記録した, まだ登録していないプロジェクト
const EXPORTED_DIR = path.resolve(import.meta.dirname, '.work', 'exported')
// 問題の設定に記録の無い, 監視する指標を書かない default の config を持つプロジェクト
const OWN_DIR = path.resolve(import.meta.dirname, '.work', 'own')

test('問題の設定の段階で書き出したプロジェクトを, 場所を打たずに一覧から登録する', async ({
  page,
}) => {
  await page.goto('/')
  const opener = page.getByRole('button', { name: 'プロジェクトを登録' }).first()
  await opener.click()
  const dialog = page.getByRole('dialog', { name: 'プロジェクトを登録' })

  // 開くと場所の欄に focus があり, Esc で閉じて開いたボタンに戻る
  await expect(dialog.getByLabel('探すフォルダのパス')).toBeFocused()
  await page.keyboard.press('Escape')
  await expect(dialog).toBeHidden()
  await expect(opener).toBeFocused()
  await opener.click()

  // 記録のあるプロジェクトだけが並ぶ (記録の無い問題の設定は出ない)
  const list = dialog.getByRole('list', { name: '登録していない書き出したプロジェクト' })
  await expect(list.getByRole('listitem')).toHaveCount(1)
  await expect(list).toContainText(EXPORTED_DIR)
  await expect(list).toContainText('問題: e2e の売上')
  await expect(dialog).not.toContainText('e2e の下書き')

  // 場所を打つ欄も残る
  await expect(dialog.getByLabel('探すフォルダのパス')).toBeVisible()

  // 登録すると知らせ, 一覧から外れる
  await list.getByRole('button', { name: 'exported を登録' }).click()
  await expect(dialog.getByRole('status')).toHaveText('exported を登録しました')
  await expect(dialog).toContainText(
    '書き出したプロジェクトのうち、まだ登録していないものはありません',
  )

  // 閉じるとプロジェクトの一覧にある
  await dialog.getByRole('button', { name: '閉じる' }).click()
  await expect(page.getByRole('main').getByRole('link', { name: /^exported/ })).toBeVisible()
})

test('記録した問題の監視する指標と向きが, 学習の起動の欄に初めから入る', async ({
  page,
  request,
}) => {
  // 上の試しで登録した exported (default の config は監視する指標を書いていない)
  const projects = (await (await request.get('/api/projects')).json()) as {
    id: string
    path: string
  }[]
  const exported = projects.find((item) => item.path === EXPORTED_DIR)
  expect(exported).toBeDefined()
  await page.goto(`/projects/${exported!.id}/launch`)
  await openLaunchDetails(page)

  // ML-Quest の受け渡しの値 (総菜を作る量の見本は MAE) と出どころ
  const monitor = page.getByLabel('監視する指標', { exact: true })
  await expect(monitor).toHaveValue('valid/mae')
  await expect(page.getByLabel('向き', { exact: true })).toHaveValue('min')
  await expect(monitor).toHaveAccessibleDescription(
    /問題「e2e の売上」で選んだ指標から決めた、監視する指標と向きです/,
  )
  const editor = page.getByRole('textbox', { name: '学習の設定の中身' })
  await expect(editor).toHaveValue(/monitor: valid\/mae/)
  // 自動で入れただけなら, 要約は書き換えたとは言わず, 入れた指標を出す
  const summary = page.getByRole('region', { name: '学習するもの' })
  await expect(summary).toContainText('問題「e2e の売上」の設定から valid/mae を入れました')
  await expect(summary).not.toContainText('画面で書き換えています')

  // 変えると, 問題の設定の値から変えたことが出る
  await page.getByLabel('向き', { exact: true }).selectOption('max')
  await expect(editor).toHaveValue(/mode: max/)
  await expect(monitor).toHaveAccessibleDescription(
    /「e2e の売上」の値 \(valid\/mae, min\) から変えています/,
  )
})

test('骨組みの外のプロジェクトで, 問題を選んで監視する指標と向きを入れる', async ({
  page,
  request,
}) => {
  const created = await request.post('/api/projects', { data: { path: OWN_DIR } })
  expect(created.ok()).toBeTruthy()
  const { id } = (await created.json()) as { id: string }
  await page.goto(`/projects/${id}/launch`)
  await openLaunchDetails(page)

  // 記録が無いので初めは入れず, 選べなくなった作り方の答えが残った問題の設定は選べない
  const monitor = page.getByLabel('監視する指標', { exact: true })
  const picker = page.getByLabel('問題から')
  await expect(picker).toHaveValue('')
  await expect(monitor).toHaveValue('')
  await expect(picker.getByRole('option', { name: 'e2e の写真 (使えません)' })).toBeDisabled()
  await expect(
    page.getByText(/e2e の写真: .*作り方の「学習済みのモデルをそのまま」は選べなくなりました/),
  ).toBeVisible()

  // 選ぶと入り, ML-Found の確認で差分になる
  await picker.selectOption({ label: 'e2e の解約 (valid/accuracy, max)' })
  await expect(monitor).toHaveValue('valid/accuracy')
  await expect(page.getByLabel('向き', { exact: true })).toHaveValue('max')
  await page.getByRole('button', { name: '学習の設定を確認する' }).click()
  await expect(page.getByText(/読み込めました/)).toBeVisible()
  // 項目は名前で出し, 横の YAML の欄で探せるようにキーを添える
  await expect(
    page.getByText('監視する指標 (trainer.monitor): null → valid/accuracy'),
  ).toBeVisible()
  await expect(page.getByText('監視する指標の良い向き (trainer.mode): min → max')).toBeVisible()
})
