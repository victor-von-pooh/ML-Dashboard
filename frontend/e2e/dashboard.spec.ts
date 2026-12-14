import { cpSync, readdirSync, rmSync } from 'node:fs'
import path from 'node:path'

import { expect, test, type APIRequestContext } from '@playwright/test'

import { openLaunchDetails, openMoreDetails, openRunDetails } from './details.ts'

// e2e/serve.sh が作ったデモのプロジェクト
const DEMO_DIR = path.resolve(import.meta.dirname, '.work', 'demo')
// .venv を持たないデモのコピー (環境を作る前の確認用)
const BARE_DIR = path.resolve(import.meta.dirname, '.work', 'bare')

// 絞り込みの確認のために足す, デモの実験のコピーの置き場所 (絞り込みの欄は実験が 6 件以上で出る)
const COPIES_DIR = path.join(DEMO_DIR, 'outputs', 'spiral', '2000-01-01')

/**
 * デモの実験 (2 つ) を 2 回ずつコピーして 6 件にする. コピーは古い日付に置き, 一覧では
 * 元の 2 つの後に並ぶ
 */
function addCopies() {
  const outputs = path.join(DEMO_DIR, 'outputs', 'spiral')
  const runs = readdirSync(outputs)
    .filter((day) => day !== '2000-01-01')
    .flatMap((day) =>
      readdirSync(path.join(outputs, day)).map((time) => path.join(outputs, day, time)),
    )
  runs.forEach((run, index) => {
    for (const copy of [0, 1])
      cpSync(run, path.join(COPIES_DIR, `0${index}-0${copy}-00`), { recursive: true })
  })
}

/** デモのプロジェクトを登録し (登録済みならそのまま), id を返す */
async function registerDemo(request: APIRequestContext): Promise<string> {
  const listed = await request.get('/api/projects')
  const projects = (await listed.json()) as { id: string; path: string }[]
  const found = projects.find((project) => project.path === DEMO_DIR)
  if (found) return found.id
  const created = await request.post('/api/projects', { data: { path: DEMO_DIR } })
  expect(created.status()).toBe(201)
  return ((await created.json()) as { id: string }).id
}

// 3 つ目のテストは実験を 1 つ足すので, 書いた順に実行
test.describe.configure({ mode: 'serial' })

let projectId = ''

test.beforeAll(async ({ request }) => {
  projectId = await registerDemo(request)
})

test.afterAll(() => rmSync(COPIES_DIR, { recursive: true, force: true }))

test('プロジェクトから実験の一覧と詳細を開く', async ({ page }) => {
  // 絞り込みを確かめる間だけ, 実験を 6 件にする
  addCopies()
  await page.goto('/')
  await page.getByRole('main').getByRole('link', { name: /^demo/ }).first().click()
  await expect(page).toHaveURL(new RegExp(`/projects/${projectId}$`))

  // デモの 2 つの実験と, そのコピーの 4 つが並ぶ
  const rows = page.getByRole('checkbox', { name: /を比較に選ぶ/ })
  await expect(rows).toHaveCount(6)
  // 表の左端の学習の評価の列に, 良し悪しのバッジが出る
  await expect(page.getByRole('columnheader').first()).toHaveText('学習の評価')
  await expect(page.getByText(/^学習の評価: /).first()).toBeVisible()

  // テスト用の評価の列と守る指標の状態の表示. 3 エポックの実験は, どちらも比べる相手
  // (先頭 20 点の最近傍の規則) よりクラスの accuracy が落ちる
  await expect(page.getByRole('columnheader', { name: 'ガードレール指標' })).toBeVisible()
  // 見出しは画面の名前だけで, 列の名前 (accuracy_diff など) は出さない
  await expect(
    page.getByRole('columnheader', { name: /^accuracy \(比べる相手との差\)/ }),
  ).toBeVisible()
  // (括弧に添える評価の名前 baseline_test などは除く)
  await expect(
    page.getByRole('columnheader', { name: /(?<!\(\s*)\b[a-z]+(?:_[a-z]+)+\b/ }),
  ).toHaveCount(0)
  await expect(page.getByRole('row').filter({ hasText: '低下' })).toHaveCount(6)
  // 状態の表示を押すと, 落ちた指標の説明が開く
  const badge = page.getByRole('button', { name: 'ガードレール指標: 低下' }).first()
  await badge.click()
  await expect(badge).toHaveAttribute('aria-expanded', 'true')
  await expect(page.getByText(/^低下: by_class_test/)).toBeVisible()
  // 説明の文を押しても (文を選ぶため) 閉じない
  await page.getByText(/^低下: by_class_test/).click()
  await expect(badge).toHaveAttribute('aria-expanded', 'true')
  await page.keyboard.press('Escape')
  await expect(badge).toHaveAttribute('aria-expanded', 'false')
  // 守る指標の状態の表示と評価の値で絞り込む. 絞り込みはたたんだ「詳しく見る」の中にある
  await expect(page.getByPlaceholder(/絞り込/)).toHaveCount(0)
  await openMoreDetails(page)
  await page.getByRole('button', { name: /^低下/ }).click()
  await expect(page).toHaveURL(/guard=dropped/)
  await expect(rows).toHaveCount(6)
  // 絞り込んでいる間は, 表の上に件数と外すボタンが出る
  await expect(page.getByText(/^絞り込んでいます \(6 \/ 6 件\)/)).toBeVisible()
  await page.getByRole('button', { name: /^低下/ }).click()
  const search = page.getByPlaceholder(/絞り込/).first()
  await search.fill('accuracy_diff>1')
  await expect(page.getByText('条件に合う実験はありません。')).toBeVisible()
  await search.fill('')
  await expect(rows).toHaveCount(6)
  // 既定との違いは項目の名前で出し, 名前でもキーの形でも絞り込める
  await expect(page.getByText('Optimizer の種類: SGD', { exact: true }).first()).toBeVisible()
  await search.fill('Optimizer の種類: SGD')
  await expect(rows).toHaveCount(3)
  await search.fill('optimizer.name=SGD')
  await expect(rows).toHaveCount(3)
  await search.fill('')
  await expect(rows).toHaveCount(6)

  // 絞り込みの文字は URL に残り, 詳細を開いて戻っても同じ
  await page
    .getByRole('searchbox')
    .or(page.getByPlaceholder(/絞り込/))
    .first()
    .fill('sgd')
  await expect(page).toHaveURL(/q=sgd/)
  await page.goBack()
  await page.goForward()
  await expect(
    page
      .getByRole('searchbox')
      .or(page.getByPlaceholder(/絞り込/))
      .first(),
  ).toHaveValue('sgd')
  await page
    .getByRole('searchbox')
    .or(page.getByPlaceholder(/絞り込/))
    .first()
    .fill('')
  await expect(page.getByRole('img', { name: '状態: 完了' }).first()).toBeVisible()

  // コピーを消して元の 2 つに戻す. 5 件以下では絞り込みの欄を出さない (消した文字が URL から
  // 消えるのを待ってから読み直す)
  await expect(page).not.toHaveURL(/q=/)
  rmSync(COPIES_DIR, { recursive: true, force: true })
  await page.reload()
  await expect(rows).toHaveCount(2)
  await openMoreDetails(page)
  await expect(page.getByRole('heading', { name: '評価の列', exact: true })).toBeVisible()
  await expect(page.getByPlaceholder(/絞り込/)).toHaveCount(0)

  // 実験の詳細では学習曲線と, エポックごとの決定境界の画像を見られる
  await page
    .getByRole('link', { name: /spiral/ })
    .first()
    .click()
  await openRunDetails(page)
  await expect(page.getByRole('tab', { name: /学習曲線/ })).toBeVisible()
  await page.getByRole('tab', { name: /画像の推移/ }).click()
  await expect(page.getByRole('img', { name: /boundary の epoch 3/ })).toBeVisible()
  await page.getByRole('button', { name: '前の画像' }).click()
  await expect(page.getByRole('img', { name: /boundary の epoch 2/ })).toBeVisible()

  // ファイルのタブの画像はダイアログで大きく見せ, Esc で閉じて押したボタンに戻る
  await page.getByRole('tab', { name: /ファイル/ }).click()
  const opener = page.getByRole('button', { name: /を大きく表示$/ }).first()
  const name = (await opener.getAttribute('aria-label'))!.replace(/ を大きく表示$/, '')
  await opener.click()
  const preview = page.getByRole('dialog', { name })
  await expect(preview.getByRole('img', { name })).toBeVisible()
  await page.keyboard.press('Escape')
  await expect(preview).toBeHidden()
  await expect(opener).toBeFocused()
})

test('画面ごとに h1 が 1 つで, 知らないパスは段階の名前の見出しと一覧へのリンクを出す', async ({
  page,
}) => {
  await page.goto('/')
  await expect(page.getByRole('heading', { level: 1 })).toHaveText(/^学習・評価$/)
  await page.goto(`/projects/${projectId}`)
  await expect(page.getByRole('heading', { level: 1 })).toHaveText(/^demo/)
  await expect(page.getByRole('navigation', { name: 'パンくず' })).toHaveText(/^学習・評価$/)

  await page.goto('/nothing/here')
  await expect(page.getByRole('heading', { level: 1 })).toHaveText(/^学習・評価$/)
  await expect(
    page.getByRole('heading', { level: 2, name: 'ページが見つかりません' }),
  ).toBeVisible()
  await page.getByRole('link', { name: 'プロジェクトの一覧へ戻る' }).click()
  await expect(page.getByRole('heading', { level: 1 })).toHaveText(/^学習・評価$/)

  // 開けない実験は「実験を開けません」の見出しと, API の文を出す
  await page.goto(`/projects/${projectId}/runs/demo/2026-01-01/00-00-00`)
  await expect(page.getByRole('heading', { level: 1 })).toHaveText(/^実験を開けません$/)
  await expect(page.getByText('実験 demo/2026-01-01/00-00-00 が見つかりません')).toBeVisible()
})

test('学習の準備のカードで, 環境を作る前に動かすコマンドを確かめる', async ({ page, request }) => {
  // .venv を持たないデモのコピーを登録し, 終わったら外す
  const created = await request.post('/api/projects', { data: { path: BARE_DIR } })
  expect(created.status()).toBe(201)
  const bareId = ((await created.json()) as { id: string }).id
  await page.goto(`/projects/${bareId}`)
  const card = page.getByRole('region', { name: '学習の準備' })
  // .venv が無いので, 作るボタンが出る (入れるのはネットワークを使うので確認だけ)
  const items = page.getByRole('list', { name: '学習の準備の項目' })
  await expect(items.getByText('プロジェクトの .venv がまだありません')).toBeVisible()
  await expect(items.getByText(/既定の学習の設定に data.dataset がありません/)).toBeVisible()
  await page.getByRole('button', { name: '環境を作る' }).click()
  const confirm = page.getByRole('region', { name: '入れる内容の確認' })
  await expect(confirm.getByText(/ml-found @ git\+https/)).toBeVisible()
  await expect(confirm.getByText(/学習に使う Python を/)).toBeVisible()
  await confirm.getByRole('button', { name: 'やめる' }).click()
  await expect(confirm).toBeHidden()
  await expect(card.getByRole('button', { name: '環境を作る' })).toBeVisible()

  // 起動の画面では, 「学習を開始」が環境を作ってから始めることを知らせる (押すと取得するので押さない)
  await page.goto(`/projects/${bareId}/launch`)
  await openLaunchDetails(page)
  await expect(
    page.getByText(/「学習を開始」を押すと、\s*環境を作ってから学習を始めます/),
  ).toBeVisible()
  await expect(page.getByRole('button', { name: '学習を開始' })).toBeEnabled()
  expect((await request.delete(`/api/projects/${bareId}`)).ok()).toBe(true)
})

test('何の実験か, データ全体の評価, 見本を見る', async ({ page, request }) => {
  // デモの学習は, 学習の後に task.yaml, evaluations/, samples/ を書く
  const listed = await request.get(`/api/projects/${projectId}/runs`)
  const runs = (await listed.json()) as { id: string }[]
  await page.goto(`/projects/${projectId}/runs/${runs[0]!.id}`)
  await openRunDetails(page)

  await expect(page.getByRole('heading', { name: '何の実験か' })).toBeVisible()
  await expect(page.getByText('予測する (predict)')).toBeVisible()
  await expect(page.getByText('作った正確な正解 (synthetic)')).toBeVisible()

  // 結果の良し悪しの判定: デモはテスト用の点で一番多いクラスと比べる数 (trivial_test) を書く
  await expect(
    page.getByRole('heading', {
      name: /比べる相手を上回りました|比べる相手と差があるとは言えません/,
    }),
  ).toBeVisible()
  await expect(page.getByText(/常に「[01]」を返すモデル/)).toBeVisible()

  // 評価: 守る指標の表を先頭に, しきい値の曲線
  await page.getByRole('tab', { name: /評価/ }).click()
  await expect(page.getByText('ガードレール指標').first()).toBeVisible()
  await expect(page.getByRole('columnheader', { name: /^accuracy/ }).first()).toBeVisible()
  await expect(page.getByRole('img', { name: /threshold の曲線/ })).toBeVisible()

  // 見本: 点群を上から見た図と, 学習の後の要約の文
  await page.getByRole('tab', { name: /見本/ }).click()
  await expect(page.getByRole('img', { name: 'points の点群を上から見た図' })).toBeVisible()
  await expect(page.getByText(/を正しく分けた/)).toBeVisible()
  await expect(page.getByText('学習の後の予測の要約')).toBeVisible()
  // 直下の番号付きの画像の置き場所は, 今の形の名前で案内する
  await expect(page.getByText(/samples\/ の直下の番号付きの画像/)).toBeVisible()
})

test('2 つの実験を比べ, 設定の違いと同じエポックの画像を並べる', async ({ page }) => {
  await page.goto(`/projects/${projectId}`)
  const checkboxes = page.getByRole('checkbox', { name: /を比較に選ぶ/ })
  await expect(checkboxes).toHaveCount(2)
  // 選んだ実験は URL に残すので, 状態は描き直しの後に変わる
  for (const index of [0, 1]) {
    await checkboxes.nth(index).click()
    await expect(checkboxes.nth(index)).toBeChecked()
  }
  await page.getByRole('button', { name: /^比較/ }).click()

  await expect(page.getByRole('heading', { name: '実験の比較' })).toBeVisible()
  // 設定の違いの項目は日本語の名前で, 下に元のキーを添える
  const settings = page.getByRole('region', { name: '設定の違い' })
  await expect(settings.getByText('Optimizer の種類', { exact: true })).toBeVisible()
  await expect(settings.getByText('optimizer.name', { exact: true })).toBeVisible()
  // 何が違うかの文も項目の名前で書く (名前の案にも同じ文が出るので, 矢印の後の文で探す)
  await expect(
    page
      .getByRole('region', { name: '何が違うか' })
      .getByText(/→ .*: Optimizer の種類を SGD にした/),
  ).toBeVisible()
  // テスト用の評価の値と守る指標の状態の表示も並ぶ
  const evaluations = page.getByRole('region', {
    name: 'テスト用の評価 (グループ分けは全ての行で求めた値)',
  })
  await expect(evaluations.getByRole('row').filter({ hasText: '低下' })).toHaveCount(2)
  // 評価の列の並べ替えは URL に残り, 読み直しても同じ
  // 同じ行で測った accuracy の列は 1 つだけ並び, 判定の表の当てた数は日本語の名前で出す
  await expect(evaluations.getByRole('columnheader', { name: /accuracy/ })).toHaveCount(2)
  await expect(
    evaluations.getByRole('columnheader', { name: /^比べる相手が当てた数/ }),
  ).toBeVisible()
  const header = evaluations.getByRole('columnheader', {
    name: /^accuracy \(比べる相手との差\)/,
  })
  await header.getByRole('button').click()
  await expect(page).toHaveURL(/sort=ev%3A/)
  await expect(header).not.toHaveAttribute('aria-sort', 'none')
  await page.reload()
  await expect(header).not.toHaveAttribute('aria-sort', 'none')
  await expect(page.getByRole('heading', { name: '画像の比較' })).toBeVisible()
  await expect(page.getByRole('img', { name: /boundary \(epoch 3\)/ })).toHaveCount(2)
})

test('実験の詳細から, 同じ設定を入れた学習の起動の画面を開く', async ({ page, request }) => {
  // quick_sgd.yaml で流した実験 (ML-Found の source.yaml から探す)
  const listed = await request.get(`/api/projects/${projectId}/runs`)
  const runs = (await listed.json()) as { id: string; source: { experiment?: string } | null }[]
  const run = runs.find((item) => item.source?.experiment?.endsWith('quick_sgd.yaml'))
  expect(run).toBeDefined()
  await page.goto(`/projects/${projectId}/runs/${run!.id}`)
  await page.getByRole('link', { name: 'この設定で再実行' }).click()

  // スクリプトと config を選んだ状態で開き, URL に実験を残す
  await expect(page).toHaveURL(/\/launch\?run=/)
  await expect(page.getByText(/のスクリプトと実験用の学習の設定を入れました/)).toBeVisible()
  // 「調整する」はたたんで始め, たたんだ行で既定と違うことが分かる
  const adjust = page.getByRole('button', { name: /^調整する/ })
  await expect(adjust).toHaveAttribute('aria-expanded', 'false')
  await expect(adjust).toHaveAccessibleName(/\d+ 項目を変えた$/)
  await openLaunchDetails(page)
  await expect(page.getByLabel('実験用の学習の設定')).toHaveValue(
    'configs/experiment/examples/quick_sgd.yaml',
  )
  await expect(page.getByRole('textbox', { name: '学習の設定の中身' })).toHaveValue(/name: SGD/)

  // 起動の前の確認は, 実験が元にした default で行う
  await page.getByRole('button', { name: '学習の設定を確認する' }).click()
  await expect(page.getByText(/読み込めました/)).toBeVisible()
  await expect(page.getByText('既定: configs/default/train.yaml')).toBeVisible()
})

test('フォームで config を変え, 学習を起動して完了まで見届ける', async ({ page, request }) => {
  // 学習のプロセスの起動 (PyTorch の読み込み) を含むので長めに待機
  test.setTimeout(90_000)
  await page.goto(`/projects/${projectId}/launch`)
  await openLaunchDetails(page)
  await page.getByLabel('実験用の学習の設定').selectOption('configs/experiment/examples/quick.yaml')

  // フォームで Optimizer を変えると YAML の欄に書き込まれる
  const editor = page.getByRole('textbox', { name: '学習の設定の中身' })
  await expect(editor).toHaveValue(/epochs: 3/)
  await page.getByRole('combobox', { name: 'Optimizer' }).selectOption('SGD')
  await expect(editor).toHaveValue(/name: SGD/)

  // 範囲の外の値は書き込まず, 理由を表示
  const lr = page.getByLabel('lr', { exact: true })
  await lr.fill('-1')
  await lr.press('Enter')
  await expect(page.getByText('0 以上の値にしてください')).toBeVisible()
  await expect(editor).not.toHaveValue(/lr: -1/)
  // エラーのある欄が残っている間は開始せず, その欄に移る
  await page.getByRole('button', { name: '学習を開始' }).click()
  await expect(page.getByText('フォームにエラーのある欄があります')).toBeVisible()
  await expect(lr).toBeFocused()
  await expect(page).toHaveURL(/\/launch/)
  await lr.fill('0.05')
  await lr.press('Enter')
  await expect(editor).toHaveValue(/lr: 0.05/)

  // ML-Found で確かめてから起動し, ジョブの画面で完了を待つ
  await page.getByRole('button', { name: '学習の設定を確認する' }).click()
  await expect(page.getByText(/読み込めました/)).toBeVisible()
  await page.getByRole('button', { name: '学習を開始' }).click()
  await expect(page).toHaveURL(/\/jobs\//)
  // ML-Studio の E2E テストと同じく, ジョブの状態の表示を役割と名前で待つ
  await expect(page.getByRole('main').getByRole('img', { name: '状態: 完了' })).toBeVisible({
    timeout: 45_000,
  })
  // 終わったジョブには進んだエポックと, 同じ設定でもう一度起動するボタン
  await expect(page.getByText(/3 \/ 3 エポック/).first()).toBeVisible()
  await expect(page.getByRole('button', { name: '同じ設定でやり直す' })).toBeVisible()
  // 標準出力はたたんだ「詳しく見る」の中にあり, 開くまで描かない
  await expect(page.getByLabel('学習の標準出力')).toHaveCount(0)
  await openMoreDetails(page)
  const stdout = page.getByLabel('学習の標準出力')
  await expect(stdout).toBeVisible()
  // 開いたときは末尾まで送ってある
  await expect
    .poll(() =>
      stdout.evaluate((element) => element.scrollHeight - element.scrollTop - element.clientHeight),
    )
    .toBeLessThan(40)

  // 起動した学習が実験の一覧に加わり, フォームで変えた Optimizer で学習している
  await page.goto(`/projects/${projectId}`)
  await expect(page.getByRole('checkbox', { name: /を比較に選ぶ/ })).toHaveCount(3)
  const runs = (await (await request.get(`/api/projects/${projectId}/runs`)).json()) as {
    id: string
    started_at: string
  }[]
  const newest = runs.toSorted((a, b) => b.started_at.localeCompare(a.started_at))[0]!
  const detail = (await (
    await request.get(`/api/projects/${projectId}/runs/${newest.id}`)
  ).json()) as { config: { optimizer: { name: string } } }
  expect(detail.config.optimizer.name).toBe('SGD')
})

test('混合精度と勾配の蓄積をフォームで変えて起動する', async ({ page, request }) => {
  // 学習のプロセスの起動 (PyTorch の読み込み) を含むので長めに待機
  test.setTimeout(90_000)
  await page.goto(`/projects/${projectId}/launch`)
  await openLaunchDetails(page)
  await page.getByLabel('実験用の学習の設定').selectOption('configs/experiment/examples/quick.yaml')
  const editor = page.getByRole('textbox', { name: '学習の設定の中身' })
  await expect(editor).toHaveValue(/epochs: 3/)

  // 既定は fp32 で毎バッチ更新. 説明に mps でメモリを減らす方を添える
  const precision = page.getByLabel('計算の精度')
  await expect(precision).toHaveValue('fp32')
  await expect(precision).toHaveAccessibleDescription(/メモリを減らすのは勾配の蓄積の方/)
  await precision.selectOption('bf16')
  await expect(editor).toHaveValue(/precision: bf16/)
  const accumulate = page.getByLabel('勾配の蓄積回数')
  await expect(accumulate).toHaveValue('1')
  await accumulate.fill('0')
  await accumulate.press('Enter')
  await expect(page.getByText('1 以上の整数にしてください')).toBeVisible()
  await expect(editor).not.toHaveValue(/accumulate_grad_batches/)
  await accumulate.fill('4')
  await accumulate.press('Enter')
  await expect(editor).toHaveValue(/accumulate_grad_batches: 4/)

  // 組み合わせのエラー (closure を使う Optimizer) は ML-Found の確認で分かる
  await page.getByRole('combobox', { name: 'Optimizer' }).selectOption('LBFGS')
  await expect(editor).toHaveValue(/name: LBFGS/)
  await page.getByRole('button', { name: '学習の設定を確認する' }).click()
  await expect(page.getByText(/accumulate_grad_batches/).first()).toBeVisible()
  await page.getByRole('combobox', { name: 'Optimizer' }).selectOption('Adam')
  await expect(editor).toHaveValue(/name: Adam/)

  await page.getByRole('button', { name: '学習の設定を確認する' }).click()
  await expect(page.getByText(/読み込めました/)).toBeVisible()
  await page.getByRole('button', { name: '学習を開始' }).click()
  await expect(page).toHaveURL(/\/jobs\//)
  // ML-Studio の E2E テストと同じく, ジョブの状態の表示を役割と名前で待つ
  await expect(page.getByRole('main').getByRole('img', { name: '状態: 完了' })).toBeVisible({
    timeout: 45_000,
  })

  // 起動した学習の config に 2 つの項目が入る
  const runs = (await (await request.get(`/api/projects/${projectId}/runs`)).json()) as {
    id: string
    started_at: string
  }[]
  const newest = runs.toSorted((a, b) => b.started_at.localeCompare(a.started_at))[0]!
  const detail = (await (
    await request.get(`/api/projects/${projectId}/runs/${newest.id}`)
  ).json()) as { config: { trainer: { precision: string; accumulate_grad_batches: number } } }
  expect(detail.config.trainer.precision).toBe('bf16')
  expect(detail.config.trainer.accumulate_grad_batches).toBe(4)
})

test('検証の間隔をフォームで変え, 検証したエポックだけを点で描く', async ({ page, request }) => {
  // 学習のプロセスの起動 (PyTorch の読み込み) を含むので長めに待機
  test.setTimeout(90_000)
  await page.goto(`/projects/${projectId}/launch`)
  await openLaunchDetails(page)
  await page.getByLabel('実験用の学習の設定').selectOption('configs/experiment/examples/quick.yaml')
  const editor = page.getByRole('textbox', { name: '学習の設定の中身' })
  await expect(editor).toHaveValue(/epochs: 3/)

  // 5 エポックで間隔 2 (エポック 2, 4, 5 を検証). 説明も欄に付く
  const epochs = page.getByLabel('エポック数')
  await epochs.fill('5')
  await epochs.press('Enter')
  await expect(editor).toHaveValue(/epochs: 5/)
  const interval = page.getByLabel('検証の間隔')
  await expect(interval).toHaveValue('1')
  await expect(interval).toHaveAccessibleDescription(/patience は検証の回数/)

  // 1 以上の整数でない値は書き込まず, 理由を表示
  await interval.fill('0')
  await interval.press('Enter')
  await expect(page.getByText('1 以上の整数にしてください')).toBeVisible()
  await expect(editor).not.toHaveValue(/valid_every_n_epochs/)
  await interval.fill('2')
  await interval.press('Enter')
  await expect(editor).toHaveValue(/valid_every_n_epochs: 2/)

  // YAML の欄で書き換えた値もフォームに戻る
  await editor.fill(
    (await editor.inputValue()).replace('valid_every_n_epochs: 2', 'valid_every_n_epochs: 3'),
  )
  await expect(interval).toHaveValue('3')
  await editor.fill(
    (await editor.inputValue()).replace('valid_every_n_epochs: 3', 'valid_every_n_epochs: 2'),
  )
  await expect(interval).toHaveValue('2')

  await page.getByRole('button', { name: '学習の設定を確認する' }).click()
  await expect(page.getByText(/読み込めました/)).toBeVisible()
  await page.getByRole('button', { name: '学習を開始' }).click()
  await expect(page).toHaveURL(/\/jobs\//)
  // ML-Studio の E2E テストと同じく, ジョブの状態の表示を役割と名前で待つ
  await expect(page.getByRole('main').getByRole('img', { name: '状態: 完了' })).toBeVisible({
    timeout: 45_000,
  })
  await expect(page.getByText(/5 \/ 5 エポック/).first()).toBeVisible()

  // 検証の値は検証したエポックだけにあり, ベストもその中から選ばれる
  const runs = (await (await request.get(`/api/projects/${projectId}/runs`)).json()) as {
    id: string
    started_at: string
  }[]
  const newest = runs.toSorted((a, b) => b.started_at.localeCompare(a.started_at))[0]!
  const base = `/api/projects/${projectId}/runs/${newest.id}`
  const detail = (await (await request.get(base)).json()) as {
    best: { epoch: number }
    final_metrics: Record<string, number | null>
  }
  const history = (await (await request.get(`${base}/history`)).json()) as {
    rows: Record<string, number | null>[]
  }
  const validated = history.rows.filter((row) => row['valid/acc'] != null).map((row) => row.epoch)
  expect(validated).toEqual([2, 4, 5])
  expect([2, 4, 5]).toContain(detail.best.epoch)
  expect(detail.final_metrics['valid/acc']).not.toBeNull()

  // 学習曲線には, 検証の値を点で描いた旨を添える
  await page.goto(`/projects/${projectId}/runs/${newest.id}`)
  await openRunDetails(page)
  await expect(page.getByRole('tab', { name: /学習曲線/ })).toBeVisible()
  await expect(
    page.getByText(/valid\/acc は記録のあるエポック .* を点で示し、\s*間を線でつないでいます/),
  ).toBeVisible()
  await expect(page.getByText(`エポック ${detail.best.epoch} (max)`)).toBeVisible()
})

test('エポック数を書き換えた直後に「学習を開始」を 1 回押すと起動する', async ({
  page,
  request,
}) => {
  test.setTimeout(90_000)
  const countJobs = async () =>
    ((await (await request.get('/api/jobs')).json()) as { project_id: string }[]).filter(
      (job) => job.project_id === projectId,
    ).length
  const before = await countJobs()

  await page.goto(`/projects/${projectId}/launch`)

  await openLaunchDetails(page)
  await page.getByLabel('実験用の学習の設定').selectOption('configs/experiment/examples/quick.yaml')
  const editor = page.getByRole('textbox', { name: '学習の設定の中身' })
  await expect(editor).toHaveValue(/epochs: 3/)
  // 前の確認が落ち着いてから書き換える (書き換えた直後の状態を作るため)
  const start = page.getByRole('button', { name: '学習を開始' })
  await expect(start).toBeEnabled()

  // 欄に打った直後, Enter も Tab も使わず, 再確認の待ち (400ms) の間に押す.
  // force は押せるまで待たない. 止まっているボタンを押しても何も起きないので,
  // ボタンを止める作りだとここで起動しない
  await page.getByLabel('エポック数').fill('2')
  await start.click({ force: true })
  await expect(page).toHaveURL(/\/jobs\//)
  expect(await countJobs()).toBe(before + 1)
})

test('エポック数を書き換えた直後に「候補を順に学習する」を 1 回押すと起動を頼む', async ({
  page,
}) => {
  // 候補の定義は demo に無いので一覧を差し替え, まとまりの作成は頼みが届くかだけを見る
  await page.route('**/model-specs*', (route) =>
    route.fulfill({
      json: {
        default_spec: 'models/a.yaml',
        specs: ['a', 'b'].map((name) => ({
          name,
          path: `models/${name}.yaml`,
          size: 10,
          reason: null,
        })),
      },
    }),
  )
  let asked = 0
  await page.route('**/api/projects/*/batches', (route) => {
    if (route.request().method() !== 'POST') return route.fallback()
    asked += 1
    return route.fulfill({ status: 422, json: { detail: 'テスト' } })
  })
  await page.goto(`/projects/${projectId}/launch`)
  await openLaunchDetails(page)
  await page.getByLabel('実験用の学習の設定').selectOption('configs/experiment/examples/quick.yaml')
  const group = page.getByRole('list', { name: 'モデルの定義の候補' })
  await group.getByRole('checkbox').first().check()
  await group.getByRole('checkbox').nth(1).check()
  const start = page.getByRole('button', { name: /個の候補を順に学習する/ })
  await expect(start).toBeEnabled()

  await page.getByLabel('エポック数').fill('2')
  await start.click({ force: true })
  await expect.poll(() => asked).toBe(1)
})
