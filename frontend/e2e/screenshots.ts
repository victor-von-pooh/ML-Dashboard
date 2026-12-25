// README の画面の図 7 枚 (1600x900 のウィンドウ) を撮る.
// e2e/screenshots.sh がデモの実験を作ってダッシュボードを起動してから, node で動かす
import os from 'node:os'
import path from 'node:path'

import { chromium, type APIRequestContext, type Page } from '@playwright/test'

import { openLaunchDetails } from './details.ts'

const baseURL = process.env.SHOTS_URL ?? 'http://127.0.0.1:8792'
const token = process.env.SHOTS_TOKEN ?? 'shots-token'
const demoDir = process.env.SHOTS_DEMO ?? ''
const rlDir = process.env.SHOTS_RL ?? ''
const imagesDir = path.resolve(import.meta.dirname, '..', '..', 'docs', 'images')
// 図に出すプロジェクトの場所 (作業用のディレクトリの場所を図にコピーしないため)
const shownDirs: [string, string][] = [
  [demoDir, '~/ML-Dashboard/demo'],
  [rlDir, '~/ML-Dashboard/rl'],
  // 学習に使う Python (ダッシュボードの .venv) の場所
  [path.resolve(import.meta.dirname, '..', '..'), '~/ML-Dashboard'],
  // 残りのホームの下の場所 (問題の設定の段階の保存場所など)
  [os.homedir(), '~'],
]
// README の図のウィンドウの大きさ
const WIDTH = 1600
const HEIGHT = 900
// 写ってはいけない注意 (評価を読めない実験. 図の例として誤解を招くため)
const NOTICE_PATTERN = /出していません|読んでいません|出せない実験/

interface Run {
  id: string
  name: string
}

/** 作業用のディレクトリの場所を, 図に出す場所に置き換える */
async function hidePaths(page: Page): Promise<void> {
  // 絶対パスと ~ からのパスの両方を置き換える
  const pairs = shownDirs.flatMap(([dir, shown]) => [
    [dir, shown],
    [dir.replace(os.homedir(), '~'), shown],
  ])
  // ブラウザの中で動かす文 (e2e の型検査は DOM の型を持たないので文字で渡す)
  await page.evaluate(`(() => {
    const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT)
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
      for (const [item, shown] of ${JSON.stringify(pairs)}) {
        if (node.textContent.includes(item))
          node.textContent = node.textContent.replaceAll(item, shown)
      }
    }
  })()`)
}

/** 描き終わるまで (2 回の描画の区切りまで) 待つ */
async function settle(page: Page): Promise<void> {
  await page.evaluate(
    `new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)))`,
  )
}

/** README の図の大きさのウィンドウで, 見えている範囲を撮る */
async function shoot(page: Page, name: string): Promise<void> {
  await assertNoNotice(page)
  await hidePaths(page)
  await settle(page)
  await page.screenshot({ path: path.join(imagesDir, name) })
}

/** 実験の詳細のタブの並びをウィンドウの上端まで流し, タブの中身を見せる */
async function showTabs(page: Page): Promise<void> {
  await page.evaluate(`document.querySelector('[role=tablist]').scrollIntoView({ block: 'start' })`)
}

/** プロジェクトを登録し (登録済みならそのまま), id を返す */
async function register(request: APIRequestContext, dir: string): Promise<string> {
  const listed = (await (await request.get('/api/projects')).json()) as {
    id: string
    path: string
  }[]
  const found = listed.find((project) => project.path === dir)
  if (found) return found.id
  const created = await request.post('/api/projects', { data: { path: dir } })
  return ((await created.json()) as { id: string }).id
}

/** 写ってはいけない注意があれば止める */
async function assertNoNotice(page: Page): Promise<void> {
  const count = await page.getByText(NOTICE_PATTERN).count()
  if (count > 0) throw new Error('評価を読めない注意が出ているので, 図を撮りません')
}

const browser = await chromium.launch({ channel: process.env.CI ? undefined : 'chrome' })
try {
  const context = await browser.newContext({
    baseURL,
    viewport: { width: WIDTH, height: HEIGHT },
    colorScheme: 'light',
    extraHTTPHeaders: { 'x-dashboard-token': token },
  })
  const page = await context.newPage()

  const projectId = await register(context.request, demoDir)
  const rlId = await register(context.request, rlDir)
  const runs = (await (
    await context.request.get(`/api/projects/${projectId}/runs`)
  ).json()) as Run[]
  const spiral = runs.find((run) => run.name === 'spiral')
  if (!spiral) throw new Error('spiral の実験がありません')

  // 比較 (spiral, spiral_sgd, spiral_small の最新の実験)
  const picked = ['spiral', 'spiral_sgd', 'spiral_small'].map(
    (name) => runs.find((run) => run.name === name)?.id,
  )
  if (picked.some((id) => !id))
    throw new Error('spiral, spiral_sgd, spiral_small の実験がありません')
  const query = new URLSearchParams(picked.map((id): [string, string] => ['run', id!]))
  await page.goto(`/projects/${projectId}/compare?${query.toString()}`)
  await page
    .getByRole('heading', { name: 'テスト用の評価 (グループ分けは全ての行で求めた値)' })
    .waitFor()
  await page
    .getByRole('img', { name: /boundary/ })
    .first()
    .waitFor()
  await shoot(page, 'compare.png')

  // 実験の詳細の評価と見本のタブ (spiral)
  await page.goto(`/projects/${projectId}/runs/${spiral.id}?tab=evaluations`)
  await page.getByRole('img', { name: /threshold の曲線/ }).waitFor()
  await showTabs(page)
  await shoot(page, 'evaluations.png')
  await page.goto(`/projects/${projectId}/runs/${spiral.id}?tab=samples`)
  await page.getByRole('img', { name: 'points の点群を上から見た図' }).waitFor()
  await showTabs(page)
  await shoot(page, 'samples.png')

  // 学習の起動 (T_max: auto と warmup を書いて確かめ, 補う値の通知を出す)
  await page.goto(`/projects/${projectId}/launch`)
  // 慣れた人向けの欄を入れた「調整する」を開いて撮る
  await openLaunchDetails(page)
  await page.getByLabel('実験用の学習の設定').selectOption('configs/experiment/examples/quick.yaml')
  const editor = page.getByRole('textbox', { name: '学習の設定の中身' })
  // 選んだ config を読み終える前に書くと, 後から届いた中身とつながるので待つ
  await page.getByLabel('学習の設定の中身').and(page.getByText('動作の確認用に')).waitFor()
  await editor.fill(
    'trainer:\n  epochs: 3\nscheduler:\n  name: CosineAnnealingLR\n  interval: step\n' +
      '  params:\n    T_max: auto\n  warmup_ratio: 0.1\n',
  )
  await page.getByRole('button', { name: '学習の設定を確認する' }).click()
  await page.getByText(/読み込めました/).waitFor()
  // ボタンを押すときに流れた画面を戻し, 題から写す
  await page.evaluate("document.querySelector('main').scrollTo(0, 0)")
  await shoot(page, 'launch.png')

  // 実行中のジョブ (長い学習を起動し, 数エポック進んだところを撮ってすぐに止める)
  const created = await context.request.post(`/api/projects/${projectId}/jobs`, {
    data: {
      script: 'train.py',
      config_text:
        'experiment:\n  name: spiral_long\ntrainer:\n  epochs: 200\n' +
        'data:\n  train_size: 60000\n',
    },
  })
  if (!created.ok()) throw new Error(`学習を起動できません: ${await created.text()}`)
  const job = (await created.json()) as { id: string }
  try {
    await page.goto(`/jobs/${job.id}`)
    await page
      .getByText(/200 エポックのうち [3-9] エポック目/)
      .first()
      .waitFor({ timeout: 120_000 })
    await shoot(page, 'jobs.png')
  } finally {
    await context.request.post(`/api/jobs/${job.id}/stop`, {
      data: { force: true },
    })
  }
  // 止める API は学習のプロセスが終わるのを待たずに返る. 動いたまま次の画面を撮ると,
  // 左の「ジョブ」に実行中の数が写るので, 終わるまで待つ
  let running = true
  for (let tries = 0; tries < 60 && running; tries += 1) {
    const response = await context.request.get(`/api/jobs/${job.id}`)
    running = ((await response.json()) as { status: string }).status === 'running'
    if (running) await page.waitForTimeout(500)
  }
  if (running) throw new Error('止めた学習が 30 秒たっても終わりません')

  // 強化学習の実験の方策のタブと, 追加の依存
  const rlRun = 'cartpole/2026-11-20/10-00-00'
  await page.goto(`/projects/${rlId}/runs/${rlRun}?tab=policy`)
  await page.getByText('一致', { exact: true }).waitFor()
  await page.getByRole('region', { name: '安全上の制約を付けた評価 guarded_episodes' }).waitFor()
  // 守り付きの評価の割合のカードまで写るように, タブの並びを上端へ
  await showTabs(page)
  await shoot(page, 'policy.png')
  await page.goto(`/projects/${rlId}/requirements`)
  await page.getByRole('region', { name: '追加の依存 cuda' }).waitFor()
  await shoot(page, 'requirements.png')

  console.log(`撮った図: ${imagesDir}`)
} finally {
  await browser.close()
}
