import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { createBrowserRouter, RouterProvider } from 'react-router'

import { ApiContext, ApiError, createApi } from './api/client'
import { useNotifyJobEnd } from './api/hooks'
import { Layout } from './components/Layout'
import { NotFound, RouteError } from './components/RouteError'
import { AnalysisPage } from './features/analysis/AnalysisPage'
import { ComparePage } from './features/compare/ComparePage'
import { JobDetailPage, JobsPage } from './features/jobs/JobsPage'
import { LaunchPage } from './features/jobs/LaunchPage'
import { ProjectsPage } from './features/projects/ProjectsPage'
import { RequirementsPage } from './features/requirements/RequirementsPage'
import { RunDetailPage } from './features/run/RunDetailPage'
import { ProjectRunsPage } from './features/runs/RunsPage'
import { setNames } from './lib/names'
import { StageContext, type StageKey, type StageValue } from './lib/stage'
import { ThemeProvider } from './lib/theme'

/** 指標の名前の表を待つ時間の上限 (ミリ秒). 過ぎたら空の表で画面を描き始める */
export const NAMES_TIMEOUT_MS = 3000

/** 学習・評価の段階の画面のルートの部品の props (ML-Studio と単独で同じ形) */
export interface StageAppProps {
  /** 画面のパスの頭 (例 `/train`). 単独では `""` */
  basename: string
  /** API の頭 (例 `/api/train`). 単独では `/api` */
  apiBase: string
  /** ML-Studio で選んだ問題の識別子. null は選んでいない (今まで通り) */
  project: string | null
  /** 保存場所の問題の設定に記録されたプロジェクトを登録したときに, その識別子で呼ぶ */
  onProjectChange: (project: string | null) => void
  /** 問題の設定の一覧が変わったときに呼ぶ (このアプリは一覧を変えないので呼ばない) */
  onProjectsChange: () => void
  /** ML-Studio に載せたか (アプリの名前とライトモードとダークモードの切り替えを出さず, ライトモードかダークモードかは読むだけにする) */
  embedded: boolean
  /** 段階をまたいで移ってほしいときに呼ぶ (単独では無い) */
  onStageChange?: (stage: StageKey) => void
  /** 次の段階の行き先 (null は後ろに要る段階が無い. 単独では無い) */
  nextStage?: StageKey | null
  /** 段階の物が変わったとき (学習を起動した, ジョブが終わった, プロジェクトを登録した, 外したなど) に呼ぶ. 単独では何もしない */
  onProgressChange?: () => void
  /**
   * ML-Studio で選んだ段の名前 (段に分けた問題のときだけ). 全ての API の呼び出しで送り, サーバーが
   * その段の問題として読む. ML-Studio は段を替えると部品を作り直す. 単独では渡さない
   */
  part?: string | null
}

/** 部品ごとの TanStack Query の client */
function makeQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: {
        staleTime: 10_000,
        refetchOnWindowFocus: true,
        // 見つからないなどのユーザー側のエラーは繰り返さない
        retry: (count, error) => !(error instanceof ApiError && error.status < 500) && count < 1,
      },
    },
  })
}

/**
 * ML-Studio が project を替えたら, 段階の最初の画面に移す
 *
 * 最初に受け取った値と, 部品が知らせた値が返ってきたときは移さない (開いた URL と,
 * 登録した後の画面に留まるため). 既に最初の画面にいれば移さない (履歴を増やさないため).
 * ルーターの画面の外 (StageApp) で見張り, ルーターを直に動かす. 名前の表を読み込む間は
 * ルーターの画面を描かないので, 画面の中で見張ると, その間に替わった値を最初の値と取り違えるため
 *
 * @param router - 部品のルーター
 * @param project - ML-Studio で選んだ問題
 * @param reportedBack - 部品が知らせた値が返ってきたかを聞く関数
 */
function useFollowProject(
  router: StageRouter,
  project: string | null,
  reportedBack: (project: string | null) => boolean,
) {
  // 前に合わせた値 (undefined はまだ合わせていない. StrictMode の 2 度の実行でも 1 度だけ移す)
  const followed = useRef<string | null | undefined>(undefined)
  useEffect(() => {
    if (followed.current === project) return
    const first = followed.current === undefined
    followed.current = project
    const own = reportedBack(project)
    if (first || own || router.state.location.pathname === '/') return
    // ML-Studio での選択に合わせた移動なので, 戻るで同じ画面に戻らないよう履歴を増やさない
    void router.navigate('/', { replace: true })
  }, [project, reportedBack, router])
}

/** パスの一番外の要素 (サイドバーと本文の枠) */
function StageRoot() {
  useNotifyJobEnd()
  return <Layout />
}

/** 部品の中のパス (basename の下) */
function makeRouter(basename: string) {
  return createBrowserRouter(
    [
      {
        element: <StageRoot />,
        errorElement: <RouteError />,
        children: [
          { path: '/', element: <ProjectsPage /> },
          { path: '/projects/:projectId', element: <ProjectRunsPage /> },
          { path: '/projects/:projectId/compare', element: <ComparePage /> },
          { path: '/projects/:projectId/analysis', element: <AnalysisPage /> },
          { path: '/projects/:projectId/launch', element: <LaunchPage /> },
          { path: '/projects/:projectId/requirements', element: <RequirementsPage /> },
          { path: '/jobs', element: <JobsPage /> },
          { path: '/jobs/:jobId', element: <JobDetailPage /> },
          { path: '/projects/:projectId/runs/*', element: <RunDetailPage /> },
          { path: '*', element: <NotFound /> },
        ],
      },
    ],
    { basename: basename || undefined },
  )
}

/** 部品の中のルーター */
type StageRouter = ReturnType<typeof makeRouter>

/** 部品ごとのルーターの入れ物 (生きているルーターを 1 つだけ持つ) */
class RouterHolder {
  /** 生きているルーター (捨てた後は null) */
  private router: StageRouter | null = null

  /** 画面のパスの頭 */
  private readonly basename: string

  /** @param basename - 画面のパスの頭 */
  constructor(basename: string) {
    this.basename = basename
  }

  /** 生きているルーターがあるか */
  get alive(): boolean {
    return this.router !== null
  }

  /** 生きているルーター (無ければ作る) */
  get(): StageRouter {
    this.router ??= makeRouter(this.basename)
    return this.router
  }

  /** 生きているルーターを捨てる */
  dispose(): void {
    this.router?.dispose()
    this.router = null
  }
}

/**
 * 付けている間だけ生きるルーターを持つ (描画のときに作り, 外すときに捨てる)
 *
 * `createBrowserRouter` は作るときに戻ると進むの見張り (`popstate`) を付けるので, 2 度
 * 走る `useState` の初期化では作らず (初期化で作るのは空の入れ物だけ), 描画で入れ物に
 * 作る. 確定しなかった描画 (Suspense の中断や, 割り込む更新での描き直し) で作った
 * ルーターは捨てない (StageApp の下では描画が中断せず, 割り込みで描き直されるのは稀で,
 * 残るのは使われないルーターの見張りだけで画面に影響しないため). 外すとき (layout
 * effect の後始末) に捨て, 付け直されたとき (StrictMode の 2 度目の付け) だけ作り直して
 * 塗る前に描き直す. 使うときの起動では付け直しが無いので, 最初の描画からルーターを出し,
 * 描き直しも無い. パスの頭は最初の値を使う
 *
 * @param basename - 画面のパスの頭
 * @returns 生きているルーター
 */
function useMountedRouter(basename: string): StageRouter {
  const [holder] = useState(() => new RouterHolder(basename))
  // 付け直したときに作り直したルーター (描き直すため)
  const [, setRemade] = useState<StageRouter | null>(null)
  useLayoutEffect(() => {
    if (!holder.alive) {
      // StrictMode の付け直しのときだけ走る (使うときの起動では付け直しが無い)
      // oxlint-disable-next-line react/set-state-in-effect -- StrictMode の付け直しのときだけ走るため
      setRemade(holder.get())
    }
    return () => holder.dispose()
  }, [holder])
  return holder.get()
}

/**
 * 学習・評価の段階の画面のルートの部品
 *
 * 自分のルーター (basename の下) と TanStack Query の client を持つ. 単独では main.tsx が
 * 既定の値 (basename `""`, apiBase `/api`, project null, embedded false) で描く
 */
export function StageApp({
  basename,
  apiBase,
  project,
  onProjectChange,
  embedded,
  onStageChange,
  nextStage,
  onProgressChange,
  part = null,
}: StageAppProps) {
  const [queryClient] = useState(makeQueryClient)
  // ルーターは部品ごとに 1 つ (ML-Studio は段階を移るたびに部品を作り直す). パスの頭は最初の値を使う
  const router = useMountedRouter(basename)
  const api = useMemo(() => createApi(apiBase, part), [apiBase, part])
  // 指標の名前の表は起動のときに 1 回読み, 読み終えてから画面を描く. ルーターの画面は描き直しても
  // 同じ部品を返すので, 読んだ後に名前だけを描き直せないからだ. 読めないときと NAMES_TIMEOUT_MS
  // を過ぎても返事が無いときは, 空の表 (キーのまま出す) で描き始める (白い画面で止めないため)
  const [namesRead, setNamesRead] = useState(false)
  // 名前の表を読めなかったか (読めなかったときは, 画面の上に 1 か所だけ通知を出す)
  const [namesFailed, setNamesFailed] = useState(false)
  useEffect(() => {
    let alive = true
    const controller = new AbortController()
    const timer = setTimeout(() => controller.abort(), NAMES_TIMEOUT_MS)
    api
      .names(controller.signal)
      .then((names) => {
        if (alive) setNames(names)
      })
      .catch((error: unknown) => {
        if (!alive) return
        console.warn('名前の表を読めないので、キーのまま出します:', error)
        setNamesFailed(true)
      })
      .finally(() => {
        clearTimeout(timer)
        if (alive) setNamesRead(true)
      })
    return () => {
      alive = false
      clearTimeout(timer)
      controller.abort()
    }
  }, [api])
  // 部品が ML-Studio の画面に知らせた値 (返ってきたときにプロジェクトの画面へ移さないため)
  const reported = useRef<string | null | undefined>(undefined)
  const report = useCallback(
    (next: string | null) => {
      reported.current = next
      onProjectChange(next)
    },
    [onProjectChange],
  )
  const reportedBack = useCallback((next: string | null) => {
    const own = reported.current === next
    reported.current = undefined
    return own
  }, [])
  useFollowProject(router, project, reportedBack)
  // 段階の物が変わったら, 部品の進みの読みを古くしてから (単独でも) ML-Studio の画面に知らせる
  const progressChange = useCallback(() => {
    void queryClient.invalidateQueries({ queryKey: ['progress'] })
    onProgressChange?.()
  }, [queryClient, onProgressChange])
  const stage = useMemo<StageValue>(
    () => ({
      project,
      onProjectChange: report,
      embedded,
      onStageChange,
      nextStage,
      onProgressChange: progressChange,
      part,
    }),
    [project, report, embedded, onStageChange, nextStage, progressChange, part],
  )
  return (
    <ThemeProvider readOnly={embedded}>
      <QueryClientProvider client={queryClient}>
        <ApiContext.Provider value={api}>
          <StageContext.Provider value={stage}>
            {/* 部品の範囲の目印 (ML-Studio の画面で押したキーを拾わないため. 箱は作らない) */}
            <div data-stage-root className="contents">
              {namesFailed && (
                <p role="status" className="px-4 py-2 text-xs text-ink-2">
                  名前の表を読めませんでした。英字の名前で出しています。
                </p>
              )}
              {namesRead && <RouterProvider router={router} />}
            </div>
          </StageContext.Provider>
        </ApiContext.Provider>
      </QueryClientProvider>
    </ThemeProvider>
  )
}
