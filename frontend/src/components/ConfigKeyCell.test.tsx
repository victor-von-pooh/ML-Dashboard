import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { ConfigKeyCell, ConfigKeyName } from './ConfigKeyCell'

/** 表の中に置いて描く (th は tr の中にしか置けないため) */
function renderCell(configKey: string) {
  render(
    <table>
      <tbody>
        <tr>
          <ConfigKeyCell configKey={configKey} />
        </tr>
      </tbody>
    </table>,
  )
  return screen.getByRole('rowheader')
}

describe('ConfigKeyCell', () => {
  it('日本語の名前の下に元のキーを出し, title にもキーを入れる', () => {
    const cell = renderCell('optimizer.params.lr')
    expect(cell).toHaveTextContent('学習率optimizer.params.lr')
    expect(cell).toHaveAttribute('title', 'optimizer.params.lr')
    expect(screen.getByText('学習率')).toBeInTheDocument()
    expect(screen.getByText('optimizer.params.lr')).toBeInTheDocument()
  })

  it('名前の無い項目はキーだけを出す', () => {
    const cell = renderCell('model.depth')
    expect(cell).toHaveTextContent(/^model\.depth$/)
    expect(cell).toHaveAttribute('title', 'model.depth')
  })
})

describe('ConfigKeyName', () => {
  it('日本語の名前の後ろに元のキーを括弧で添える', () => {
    const { container } = render(<ConfigKeyName configKey="trainer.mode" />)
    expect(container).toHaveTextContent(/^監視する指標の良い向き \(trainer\.mode\)$/)
  })

  it('名前の無い項目はキーだけを出す', () => {
    const { container } = render(<ConfigKeyName configKey="model.depth" />)
    expect(container).toHaveTextContent(/^model\.depth$/)
  })
})
