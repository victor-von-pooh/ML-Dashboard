import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { ProjectInfo } from '../../api/client'
import { ProjectsPage } from './ProjectsPage'

const hooks = vi.hoisted(() => ({ projects: [] as ProjectInfo[] }))

vi.mock('../../api/hooks', () => {
  const mutation = { mutate: vi.fn(), isPending: false, error: null }
  return {
    useProjects: () => ({ data: hooks.projects, isPending: false, error: null }),
    useProblemProject: () => ({ data: undefined }),
    useMoveProject: () => mutation,
    useRemoveProject: () => mutation,
    useAddProject: () => mutation,
    useBlockedBack: () => null,
  }
})

function project(id: string, error: string | null): ProjectInfo {
  return {
    id,
    name: id,
    path: `/work/${id}`,
    python: '/usr/bin/python3',
    created_at: '2026-01-01T00:00:00',
    run_count: 0,
    latest_run: null,
    output_dirs: [],
    scripts: ['train.py'],
    experiment_configs: [],
    error,
  } as unknown as ProjectInfo
}

afterEach(cleanup)

describe('ProjectsPage', () => {
  it('フォルダが見つからないプロジェクトにだけ「場所を変える」を出す', () => {
    hooks.projects = [
      project('moved', 'フォルダ /work/moved が見つかりません。'),
      project('broken', 'config を読めません: configs/default/train.yaml'),
      project('ok', null),
    ]
    render(
      <QueryClientProvider client={new QueryClient()}>
        <MemoryRouter>
          <ProjectsPage />
        </MemoryRouter>
      </QueryClientProvider>,
    )
    // 見つからない文のプロジェクトは, 文と場所を変えるボタンを出す
    const moved = screen.getByText('フォルダ /work/moved が見つかりません。').closest('div')!
    expect(within(moved).getByRole('button', { name: 'moved の場所を変える' })).toBeVisible()
    // 他のエラーメッセージとエラーの無いプロジェクトには出さない
    expect(screen.getByText('config を読めません: configs/default/train.yaml')).toBeVisible()
    expect(screen.queryByRole('button', { name: 'broken の場所を変える' })).toBeNull()
    expect(screen.queryByRole('button', { name: 'ok の場所を変える' })).toBeNull()
    expect(screen.getAllByRole('button', { name: /の場所を変える$/ })).toHaveLength(1)
  })
})
