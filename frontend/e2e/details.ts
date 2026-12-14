import { expect, type Page } from '@playwright/test'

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
  await openFold(page, /^調整する、/)
}

/** 実験の詳細の画面で, 何の実験か, メモ, 詳細のタブを入れた「詳しく見る」を開く */
export async function openRunDetails(page: Page): Promise<void> {
  await openFold(page, /^詳しく見る$/)
}
