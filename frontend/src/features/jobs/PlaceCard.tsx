import clsx from 'clsx'
import { ExternalLink, Info, LogIn, RefreshCw, TriangleAlert } from 'lucide-react'
import { useEffect, useId, useRef, useState } from 'react'

import type { ColabGpu, ColabStatus, JobPlace } from '../../api/client'
import { Button, Card, ErrorBox, Spinner } from '../../components/ui'
import { formatBytes, formatDuration } from '../../lib/format'
import type { ColabPlaceState } from './useColabPlace'

/** 選べる場所の名前と説明 */
const PLACES: { value: JobPlace; label: string; text: string }[] = [
  { value: 'local', label: 'この PC', text: 'プロジェクトの Python で学習します。' },
  {
    value: 'colab',
    label: 'Google Colab の GPU',
    text: 'Google の計算機を借りて学習します。結果はこの PC に届きます。',
  },
]

// 送るのにかかる時間を書く秒の下限 (短ければ, 待つことを気にしなくてよいため)
const LONG_SEND = 20

/** 学習する場所を選ぶカード. Colab を選ぶと, ログイン, GPU, 送るものの確認を続けて出す */
export function PlaceCard({ state, starting }: { state: ColabPlaceState; starting: boolean }) {
  const name = useId()
  const { colab, plan } = state
  // ログインが終わると押したボタンごと欄が消えるので, 続きの GPU の欄に移る
  const [loggedInHere, setLoggedInHere] = useState(false)
  return (
    <Card title="学習する場所" className="mb-4">
      {/* 学習を始めている途中で選び直すと, 押したときと違う場所が画面に残るので止める */}
      <fieldset disabled={starting}>
        <legend className="sr-only">学習する場所</legend>
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
          {PLACES.map((item) => (
            <label
              key={item.value}
              className="flex cursor-pointer items-start gap-2 rounded-lg border border-line px-3 py-2 text-sm has-checked:border-accent has-checked:bg-accent-soft"
            >
              <input
                type="radio"
                name={name}
                value={item.value}
                checked={state.place === item.value}
                onChange={() => state.setPlace(item.value)}
                aria-describedby={`${name}-${item.value}`}
                aria-label={item.label}
                className="mt-1"
              />
              <span className="min-w-0">
                <span className="block font-medium text-ink">{item.label}</span>
                <span id={`${name}-${item.value}`} className="block text-xs text-ink-2">
                  {item.text}
                </span>
              </span>
            </label>
          ))}
        </div>
      </fieldset>
      {state.onColab && (
        <fieldset disabled={starting} className="mt-4 min-w-0 space-y-4 text-sm">
          <legend className="sr-only">Google Colab の設定</legend>
          {colab.isPending ? (
            <Spinner label="Colab を使えるかを確認しています" />
          ) : colab.error || colab.data?.logged_in == null ? (
            <ErrorBox error={colab.error ?? colab.data?.error ?? null}>
              <Button
                icon={RefreshCw}
                className="mt-2"
                disabled={colab.isFetching}
                onClick={() => void colab.refetch()}
              >
                再確認
              </Button>
            </ErrorBox>
          ) : colab.data.logged_in ? (
            <>
              <GpuField
                status={colab.data}
                gpu={state.gpu}
                onChange={state.setGpu}
                warnings={plan.data?.warnings ?? []}
                focus={loggedInHere}
              />
              {state.planned && (
                <SendCheck plan={plan} checked={state.sendOk} onChange={state.setSendOk} />
              )}
            </>
          ) : (
            <ColabLoginSteps login={state.login} onDone={() => setLoggedInHere(true)} />
          )}
        </fieldset>
      )}
    </Card>
  )
}

/** Google アカウントでログインする手順 (ページを開いて許可し, 出たコードを貼り付ける) */
function ColabLoginSteps({
  login,
  onDone,
}: {
  login: ColabPlaceState['login']
  /** ログインできたとき */
  onDone: () => void
}) {
  const { start, finish, code, setCode } = login
  const codeId = useId()
  const startId = useId()
  const page = useRef<HTMLAnchorElement>(null)
  const started = start.data !== undefined
  const failed = finish.error !== null
  useEffect(() => {
    // 始めると押したボタンごと手順に替わるので, 初めの手順に移る
    if (started && document.activeElement === document.body) page.current?.focus()
  }, [started])
  useEffect(() => {
    // 失敗すると押したボタンごとコードの欄が消えるので, 初めのボタンに移る (ほかの所を
    // 操作している途中なら動かさない)
    if (failed && document.activeElement === document.body) {
      document.getElementById(startId)?.focus()
    }
  }, [failed, startId])
  return (
    <div className="space-y-3">
      <p className="text-ink-2">
        Colab を使うには、Google アカウントでのログインが必要です。ログインの情報は、Google の Colab
        CLI がこの PC に保存します。次からはログインせずに使えます。
      </p>
      {start.data === undefined ? (
        <Button
          id={startId}
          icon={LogIn}
          disabled={start.isPending}
          onClick={() => {
            // 前に失敗した理由は, 押し直したら出さない
            finish.reset()
            start.mutate()
          }}
        >
          {start.isPending ? '準備しています' : 'Google アカウントでログイン'}
        </Button>
      ) : (
        <ol className="list-decimal space-y-3 pl-5">
          <li>
            Google のページで、Colab を使うアカウントを選んで許可してください。
            <a
              href={start.data.url}
              ref={page}
              target="_blank"
              rel="noreferrer"
              className="mt-1 flex w-fit items-center gap-1.5 text-accent-text hover:underline"
            >
              <ExternalLink className="size-4" aria-hidden />
              Google のページを開く
            </a>
          </li>
          <li>
            <label htmlFor={codeId}>ページに出たコードを貼り付けてください。</label>
            <form
              className="mt-1 flex flex-wrap items-center gap-2"
              onSubmit={(event) => {
                event.preventDefault()
                finish.mutate(code, {
                  onSuccess: onDone,
                  // 1 つのページのコードは 1 回しか使えないので, 次は初めからやり直してもらう
                  onSettled: () => {
                    setCode('')
                    start.reset()
                  },
                })
              }}
            >
              <input
                id={codeId}
                value={code}
                onChange={(event) => setCode(event.target.value)}
                autoComplete="off"
                spellCheck={false}
                // 狭い画面では 1 行に広げ, 写したコードの全体を見やすくする
                className="h-9 min-w-0 grow basis-60 rounded-lg border border-line bg-bg px-2 font-mono text-sm"
              />
              <Button type="submit" disabled={code.trim() === '' || finish.isPending}>
                {finish.isPending ? '確認しています' : 'このコードでログイン'}
              </Button>
            </form>
          </li>
        </ol>
      )}
      {(start.error ?? finish.error) && <ErrorBox error={start.error ?? finish.error} />}
    </div>
  )
}

/** GPU の選択と残高 */
function GpuField({
  status,
  gpu,
  onChange,
  warnings,
  focus,
}: {
  status: ColabStatus
  gpu: ColabGpu
  onChange: (gpu: ColabGpu) => void
  /** 学習の設定が GPU を使わないなど, 選ぶ前に知ってほしいこと */
  warnings: string[]
  /** 開いたときにこの欄へ移るか (ログインした直後) */
  focus: boolean
}) {
  const id = useId()
  const select = useRef<HTMLSelectElement>(null)
  useEffect(() => {
    if (focus && document.activeElement === document.body) select.current?.focus()
  }, [focus])
  const balance = status.balance
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-end gap-x-6 gap-y-2">
        <div>
          <label htmlFor={id} className="mb-1 block text-xs font-medium text-ink-2">
            GPU
          </label>
          <select
            id={id}
            ref={select}
            value={gpu}
            onChange={(event) => onChange(event.target.value as ColabGpu)}
            className="h-9 rounded-lg border border-line bg-bg px-2 text-sm"
          >
            {status.gpus.map((item) => (
              <option key={item.name} value={item.name}>
                {item.name} (メモリ {item.memory_gb} GB)
              </option>
            ))}
          </select>
        </div>
        {balance != null && (
          <p className="text-ink-2">
            Colab の残高{' '}
            <span className="font-medium text-ink tabular-nums">
              {balance.toFixed(2)} コンピューティング ユニット
            </span>
          </p>
        )}
      </div>
      <p className="text-xs text-ink-3">
        GPU を確保してから解放するまで、Colab の残高が減ります。性能の高い GPU
        ほど早く減ります。学習の結果を受け取ると、このアプリが GPU を解放します。PC
        がスリープしていて受け取れないときは、学習が終わってから 1 時間後に自動で解放します。
      </p>
      {warnings.map((warning) => (
        <p key={warning} className="flex items-start gap-1.5 text-xs text-warning-text">
          <TriangleAlert className="mt-0.5 size-3.5 shrink-0" aria-hidden />
          {warning}
        </p>
      ))}
      {balance != null && balance <= 0 && (
        <p className="flex items-start gap-1.5 text-xs text-warning-text">
          <TriangleAlert className="mt-0.5 size-3.5 shrink-0" aria-hidden />
          残高がありません。無料の枠では、Colab
          のページを開かない使い方が制限されることがあります。始められないときは、Colab
          のページで残高を足すか、学習する場所を「この PC」にしてください。
        </p>
      )}
    </div>
  )
}

/** 送るものと, 送ってよいかの確認 */
function SendCheck({
  plan: { data: plan, error, isFetching, refetch },
  checked,
  onChange,
}: {
  plan: ColabPlaceState['plan']
  checked: boolean
  onChange: (checked: boolean) => void
}) {
  return (
    <div className={clsx('space-y-2', !error && 'rounded-lg border border-line p-3')}>
      {error ? (
        <ErrorBox error={error}>
          <Button
            icon={RefreshCw}
            className="mt-2"
            disabled={isFetching}
            onClick={() => void refetch()}
          >
            再確認
          </Button>
        </ErrorBox>
      ) : plan ? (
        <p className="text-ink">
          全部で{' '}
          <span className="tabular-nums">
            {plan.files} ファイル ({formatBytes(plan.size)})
          </span>{' '}
          を Google
          の計算機に送ります。プロジェクトのフォルダにある学習のスクリプト、設定、データのほか、フォルダに置いたメモなども含みます。
          {plan.seconds >= LONG_SEND && `送るのに ${formatDuration(plan.seconds)}ほどかかります。`}
        </p>
      ) : (
        <Spinner label="送るファイルを確認しています" />
      )}
      {/* 設定を書き換えて送る場所が増えたときに読み上げでも伝わるように, 調べ直す間も残す */}
      <div role="status" className="space-y-2 text-warning-text empty:hidden">
        <PlaceList
          text="プロジェクトの外にある次のファイルとフォルダも含みます。学習の設定か、プロジェクトの中のリンクが指しているものです。"
          paths={(!error && plan?.outside) || []}
        />
        <PlaceList
          text="前の実験の記録も含みます。学習の設定で、再開元などに指定しているものです。"
          paths={(!error && plan?.runs) || []}
        />
      </div>
      {!error && plan && (
        <>
          <p className="flex items-start gap-1.5 text-xs text-ink-3">
            <Info className="mt-0.5 size-3.5 shrink-0" aria-hidden />
            名前が「.」で始まるファイル (.env など)、Python の環境、この PC
            の環境変数は送りません。前の実験の記録は、学習の設定で指定しているものだけを送ります。
          </p>
          <label className="flex items-start gap-2 font-medium text-ink">
            <input
              type="checkbox"
              checked={checked}
              onChange={(event) => onChange(event.target.checked)}
              className="mt-1"
            />
            送るものを確認しました。Google の計算機に送ってかまいません
          </label>
        </>
      )}
    </div>
  )
}

/** 送る場所の一覧 (無ければ何も出さない) */
function PlaceList({ text, paths }: { text: string; paths: string[] }) {
  if (paths.length === 0) return null
  return (
    <div>
      <p className="flex items-start gap-1.5">
        <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
        {text}
      </p>
      <ul className="mt-1 list-disc pl-9 font-mono text-xs break-all">
        {paths.map((path) => (
          <li key={path}>{path}</li>
        ))}
      </ul>
    </div>
  )
}
