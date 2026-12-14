import { expect, type Locator, type Page } from '@playwright/test'

/** たたんだ欄 (共通の部品 Fold) を, 見出しの行のボタンで開く. 開いていればそのままにする */
async function openFold(page: Page, title: RegExp): Promise<void> {
  const toggle = page.getByRole('button', { name: title })
  await expect(toggle).toBeVisible()
  if ((await toggle.getAttribute('aria-expanded')) === 'false') await toggle.click()
  await expect(toggle).toHaveAttribute('aria-expanded', 'true')
}

/**
 * 学習の起動の画面で, 慣れた人向けの欄 (スクリプト, config, フォームなど) を入れた
 * 「調整する」を開く
 */
export async function openLaunchDetails(page: Page): Promise<void> {
  // ボタンの名前は「調整する、既定のまま」. Chrome は見出しと要約の間に空白を挟んで読む
  await openFold(page, /^調整する/)
}

/** 実験の詳細の画面で, 何の実験か, メモ, 詳細のタブを入れた「詳しく見る」を開く */
export async function openRunDetails(page: Page): Promise<void> {
  await openFold(page, /^詳しく見る$/)
}

/**
 * 実験の一覧, ジョブ, 追加の依存の画面で, 絞り込みや標準出力などを入れた「詳しく見る」を開く
 */
export async function openMoreDetails(page: Page): Promise<void> {
  // ボタンの名前は「詳しく見る、標準出力の末尾」のように中身の要約が続くので, 前方一致で探す
  await openFold(page, /^詳しく見る/)
}

/**
 * 画面の中の欄 (section). 「詳しく見る」の欄は中の全てのカードを含むので除く
 * (文字や図で欄を絞るときに, 外側の欄も当たらないように)
 */
export function cards(page: Page): Locator {
  return page
    .locator('section')
    .filter({ hasNot: page.getByRole('button', { name: /^詳しく見る/ }) })
}
