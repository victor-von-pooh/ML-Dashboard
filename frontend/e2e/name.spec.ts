import { existsSync, readFileSync } from 'node:fs'
import path from 'node:path'

import { expect, test } from '@playwright/test'

// e2e/serve.sh が作ったデモのプロジェクト
const DEMO_DIR = path.resolve(import.meta.dirname, '.work', 'demo')

test('名前を付けると実験のディレクトリにも書き, 一覧と詳細に出す', async ({ page, request }) => {
  // デモのプロジェクトを登録し (登録済みならそのまま), 一覧を開く
  const listed = (await (await request.get('/api/projects')).json()) as {
    id: string
    path: string
  }[]
  let projectId = listed.find((project) => project.path === DEMO_DIR)?.id
  if (!projectId) {
    const created = await request.post('/api/projects', { data: { path: DEMO_DIR } })
    expect(created.status()).toBe(201)
    projectId = ((await created.json()) as { id: string }).id
  }
  await page.goto(`/projects/${projectId}`)

  // 実験の詳細で名前を付ける
  await page
    .getByRole('link', { name: /spiral/ })
    .first()
    .click()
  const runPath = new URL(page.url()).pathname.split('/runs/')[1]
  await page.getByRole('button', { name: /^名前を(付ける|変える)$/ }).click()
  await page.getByRole('textbox', { name: '名前' }).fill('rain の列を足した')
  await page.getByRole('button', { name: '保存' }).click()
  await expect(page.getByText('rain の列を足した', { exact: true }).first()).toBeVisible()

  // 実験のディレクトリに name.yaml ができる (推論の段階も同じ名前を読むため)
  const nameFile = path.join(DEMO_DIR, 'outputs', decodeURIComponent(runPath), 'name.yaml')
  expect(readFileSync(nameFile, 'utf-8')).toContain('title: rain の列を足した')

  // 一覧にも同じ名前が出る
  await page.goto(`/projects/${projectId}`)
  await expect(page.getByText('rain の列を足した', { exact: true }).first()).toBeVisible()

  // 名前を消すと name.yaml も消える (他のテストの名前の案を変えないため)
  const saved = await request.put(`/api/projects/${projectId}/runs/${runPath}/note`, {
    data: { title: '' },
  })
  expect(saved.ok()).toBe(true)
  expect(existsSync(nameFile)).toBe(false)
})
