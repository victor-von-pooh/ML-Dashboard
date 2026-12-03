import { ClipboardList, FlaskConical, ListFilter, Play, Plus, TriangleAlert } from 'lucide-react'
import { useCallback, useEffect, useId, useRef } from 'react'
import { Link, useNavigate } from 'react-router'

import { ApiError } from '../../api/client'
import { useBlockedBack, useProblemProject, useRegisterProblemProject } from '../../api/hooks'
import { Button, Card, ErrorBox, Spinner } from '../../components/ui'
import { STAGE_NAMES, useStage } from '../../lib/stage'
import { useShortPath, useShortPathsIn } from '../../lib/useShortPath'

// リンクをボタンと同じ見た目にする
const linkClass =
  'inline-flex h-8 items-center gap-1.5 rounded-lg border border-line bg-surface px-3 text-sm font-medium hover:bg-surface-2'

/**
 * ML-Studio で選んだ問題の欄. 記録したプロジェクトを登録していれば開く先を出す. 登録して
 * いなければ, 開いたときに自動で登録し, 次にすることの画面 (起動の画面など) へ移る. 登録できな
 * ければ理由と「登録して開く」(やり直し) を, 開けなければ理由を出す. 一覧の絞りを切り替える
 * ボタンも置く
 */
export function SelectedProblem({
  problemId,
  narrowed,
  onNarrow,
}: {
  /** ML-Studio で選んだ問題の識別子 */
  problemId: string
  /** 一覧を記録したプロジェクトに絞っているか (絞れない問題の設定では null) */
  narrowed: boolean | null
  /** 絞りを切り替える */
  onNarrow: (narrow: boolean) => void
}) {
  const short = useShortPath()
  const shortIn = useShortPathsIn()
  const problem = useProblemProject(problemId)
  const add = useRegisterProblemProject()
  // 自動の登録は問題ごとに 1 度だけ (失敗したら利用者がボタンでやり直す)
  const tried = useRef<string | null>(null)
  const { onStageChange } = useStage()
  const back = useBlockedBack(problemId)
  const navigate = useNavigate()
  const pathLabelId = useId()
  const data = problem.data
  // 保存場所に無い識別子 (ML-Studio での選択が古いなど) は, エラーの箱でなく文で出す
  const missing = problem.error instanceof ApiError && problem.error.status === 404

  // 登録したら, 進捗の次にすること (起動の画面など) へ移る. 読めなければ実験の一覧へ
  const { mutate } = add
  // 今の問題 (応答の前に ML-Studio が選び直したら, 前の問題の行き先へ移らないため)
  const latest = useRef(problemId)
  useEffect(() => {
    latest.current = problemId
  }, [problemId])
  const register = useCallback(
    () =>
      mutate(problemId, {
        onSuccess: ({ project, next }) => {
          if (latest.current === problemId) void navigate(next ?? `/projects/${project.id}`)
        },
      }),
    [mutate, problemId, navigate],
  )
  // 記録したプロジェクトを開けて, まだ登録していなければ, 押さずに登録する (登録は利用者の
  // 判断ではないため). 登録済みの場所なら API は同じプロジェクトを返すので二重にならない
  const pending = data?.project_path != null && data.project_id == null
  useEffect(() => {
    if (!pending || tried.current === problemId) return
    tried.current = problemId
    register()
  }, [pending, problemId, register])

  return (
    <Card
      className="mb-6"
      title={
        <span className="flex items-center gap-2">
          <ClipboardList className="size-4 text-accent" aria-hidden />
          選んだ問題
        </span>
      }
      actions={
        narrowed !== null && (
          <Button variant="secondary" icon={ListFilter} onClick={() => onNarrow(!narrowed)}>
            {narrowed ? '全てのプロジェクトを出す' : 'このプロジェクトだけを出す'}
          </Button>
        )
      }
    >
      <div className="space-y-3 text-sm">
        {problem.isPending && <Spinner />}
        {missing && (
          <p className="flex items-start gap-1.5 text-warning-text">
            <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
            {/* 見つからない物の文は API が「問題 <識別子> が見つかりません」で返す */}
            <span className="break-all">{problem.error?.message}</span>
          </p>
        )}
        {problem.error && !missing && <ErrorBox error={problem.error} live={false} />}
        {data && (
          <>
            <div>
              <div className="font-medium">{data.problem}</div>
              <div className="font-mono text-xs text-ink-3">{data.id}</div>
              {/* 場所は「記録したプロジェクト」を名前にした組 (group) で読み上げる. Playwright の名前の
                  計算は ARIA 1.3 に従い, term と definition の名前を計算しないため */}
              {data.project_path && (
                <div role="group" aria-labelledby={pathLabelId} className="mt-1 text-xs text-ink-2">
                  <span id={pathLabelId}>記録したプロジェクト</span>
                  <span aria-hidden>:</span>{' '}
                  <span className="font-mono break-all" title={data.project_path}>
                    {short(data.project_path)}
                  </span>
                </div>
              )}
            </div>
            {data.reason && (
              <p className="flex items-start gap-1.5 text-warning-text">
                <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
                <span className="break-all" title={data.reason}>
                  {shortIn(data.reason)}
                </span>
              </p>
            )}
            {/* 記録が無いか記録の場所に無いとき (進みの back が problem) は問題の設定の段階へ戻す */}
            {back === 'problem' && onStageChange && (
              <Button variant="primary" onClick={() => onStageChange('problem')}>
                {STAGE_NAMES.problem}の段階へ
              </Button>
            )}
            {data.project_id && (
              <div className="flex flex-wrap gap-2">
                <Link to={`/projects/${data.project_id}`} className={linkClass}>
                  <FlaskConical className="size-4" aria-hidden />
                  実験の一覧を開く
                </Link>
                <Link to={`/projects/${data.project_id}/launch`} className={linkClass}>
                  <Play className="size-4" aria-hidden />
                  学習を起動
                </Link>
              </div>
            )}
            {pending && add.isPending && <Spinner label="学習のプロジェクトを登録しています" />}
            {pending && !add.isPending && (
              <div className="space-y-2">
                <p className="text-ink-2">
                  {add.isError
                    ? 'このプロジェクトを登録できませんでした. 原因を直してから「登録して開く」を押してください.'
                    : 'このプロジェクトはまだ登録していません.'}
                </p>
                <Button variant="primary" icon={Plus} onClick={register} disabled={add.isPending}>
                  登録して開く
                </Button>
              </div>
            )}
            {add.error && <ErrorBox error={add.error} />}
          </>
        )}
      </div>
    </Card>
  )
}
