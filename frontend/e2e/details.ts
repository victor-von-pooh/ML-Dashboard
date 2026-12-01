import { expect, type Page } from '@playwright/test'

/**
 * 学習の起動の画面で, 慣れた人向けの欄 (スクリプト, config, フォームなど) を入れた
 * 「詳しく」を開く. 実験から開いた場合などは初めから開いているので, そのままにする
 */
export async function openLaunchDetails(page: Page): Promise<void> {
  const summary = page.locator('summary', { hasText: /^詳しく \(スクリプト/ })
  const details = page.locator('details', { has: summary })
  await expect(summary).toBeVisible()
  if ((await details.getAttribute('open')) === null) await summary.click()
  await expect(details).toHaveAttribute('open', '')
}
