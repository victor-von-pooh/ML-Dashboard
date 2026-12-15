import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import type { EnvironmentJob } from '../../api/client'
import { JobLog } from './ReadinessCard'

afterEach(cleanup)

describe('JobLog', () => {
  it('サーバーの起動し直しで途切れた環境のジョブを, 理由を添えた失敗として出す', () => {
    const job: EnvironmentJob = {
      project_id: 'p1',
      status: 'interrupted',
      started_at: '2026-01-01T00:00:00',
      finished_at: null,
      return_code: null,
      commands: [['pip', 'install', 'torch']],
      output: '',
    }
    render(<JobLog job={job} />)
    expect(screen.getByRole('status')).toHaveTextContent(
      '環境のジョブ: 失敗 (途中でサーバーを起動し直したため)',
    )
    // 失敗と同じく, 出力を開いて原因を見られるようにする
    expect(screen.getByRole('log', { name: '環境のジョブの出力' })).toBeVisible()
  })
})
