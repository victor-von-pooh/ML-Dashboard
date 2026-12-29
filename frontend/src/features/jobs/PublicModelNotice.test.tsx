import { fireEvent, render, screen } from '@testing-library/react'
import { useState } from 'react'
import { describe, expect, it } from 'vitest'
import { parse } from 'yaml'

import type { PublicModels } from '../../api/client'
import { PublicModelNotice } from './PublicModelNotice'

const SMALL = {
  name: 'owner/small',
  kept: false,
  size_bytes: 270 * 1024 * 1024,
  error: null,
  gated: false,
}
const BUNDLE = { wanted: true, size_bytes: 270 * 1024 * 1024 }

function show(found: Partial<PublicModels>, { onColab = false, text = '' } = {}) {
  function Page() {
    const [value, setValue] = useState(text)
    return (
      <>
        <PublicModelNotice
          found={{ models: [], bundle: null, ...found }}
          onColab={onColab}
          text={value}
          onChange={setValue}
        />
        <pre data-testid="config">{value}</pre>
      </>
    )
  }
  return render(<Page />)
}

const notice = () => screen.queryByRole('region', { name: '公開のモデル' })
const checkbox = () => screen.getByRole('checkbox', { name: '学習の終わりに推論パッケージを作る' })
const config = () => parse(screen.getByTestId('config').textContent ?? '') as unknown

describe('PublicModelNotice のダウンロード', () => {
  it('この PC に無いモデルの名前と大きさを出し、あるモデルは出さない', () => {
    show({ models: [SMALL, { ...SMALL, name: 'owner/kept', kept: true }] })
    expect(notice()).toHaveTextContent(
      'owner/small がこの PC に無いので、学習の始めに Hugging Face からダウンロードします (約 270 MB)。ダウンロードが終わるまで、学習は進みません。',
    )
    expect(notice()).not.toHaveTextContent('owner/kept')
  })

  it('全てこの PC にあり、推論パッケージも作らない学習では、何も出さない', () => {
    show({ models: [{ ...SMALL, kept: true }] })
    expect(notice()).toBeNull()
  })

  it('大きさが分からなければ、そう書く', () => {
    show({ models: [{ ...SMALL, size_bytes: null }] })
    expect(notice()).toHaveTextContent(
      'ダウンロードします。大きさは分かりません。ダウンロードが終わるまで',
    )
  })

  it('Hugging Face から読めなければ、理由と確認することを出す', () => {
    show({ models: [{ ...SMALL, size_bytes: null, error: 'ネットワークのエラー' }] })
    expect(notice()).toHaveTextContent(
      'owner/small がこの PC にありません。Hugging Face からも読めないので、大きさは分かりません (理由: ネットワークのエラー)。このまま始めると、ダウンロードできずに学習が止まることがあります。モデルの名前と、ネットワークにつながっているかを確認してください。',
    )
  })

  it('利用の申請が要るモデルでは、始める前にすることを出す', () => {
    show({ models: [{ ...SMALL, gated: true }] })
    expect(notice()).toHaveTextContent(/利用の申請が要るモデルです。.*HF_TOKEN に設定/)
  })

  it('Colab では、この PC にあるモデルも Colab がダウンロードする', () => {
    show(
      {
        models: [
          { ...SMALL, kept: true },
          { ...SMALL, name: 'owner/far', size_bytes: null, error: 'x' },
        ],
      },
      { onColab: true },
    )
    expect(notice()).toHaveTextContent(
      '学習の始めに、Colab の計算機が owner/small を Hugging Face からダウンロードします (約 270 MB)。',
    )
    // この PC から読めなくても, Colab の学習が止まるとは限らない
    expect(notice()).not.toHaveTextContent('学習が止まる')
  })
})

describe('PublicModelNotice の推論パッケージ', () => {
  it('学習のたびに使う容量を出し、チェックを外すと作らない設定にする', () => {
    show({ bundle: BUNDLE }, { text: 'trainer:\n  epochs: 3\n' })
    expect(checkbox()).toBeChecked()
    expect(checkbox()).toHaveAccessibleDescription(
      /学習を 1 回終えるごとに、約 270 MB の容量を使います。/,
    )
    fireEvent.click(checkbox())
    expect(config()).toEqual({ trainer: { epochs: 3 }, language: { inference: false } })
    expect(checkbox()).not.toBeChecked()
    expect(checkbox()).toHaveAccessibleDescription(/推論の段階で新しい文を渡せません。/)
    fireEvent.click(checkbox())
    expect(config()).toEqual({ trainer: { epochs: 3 }, language: { inference: true } })
  })

  it('既定で作らない設定なら、チェックを外して出す', () => {
    show({ bundle: { wanted: false, size_bytes: null } })
    expect(checkbox()).not.toBeChecked()
    fireEvent.click(checkbox())
    expect(checkbox()).toHaveAccessibleDescription(/モデルの重みと同じくらいの容量を使います。/)
  })

  it('書きかけで読めない設定は書き換えない', () => {
    show({ bundle: BUNDLE }, { text: 'a: [' })
    fireEvent.click(checkbox())
    expect(screen.getByTestId('config')).toHaveTextContent('a: [')
  })
})
