import { ExternalLink, Info, LogIn, RefreshCw, TriangleAlert } from 'lucide-react'
import { useId, useState } from 'react'

import type { ColabGpu, ColabPlan, ColabStatus, JobPlace } from '../../api/client'
import { useFinishColabLogin, useStartColabLogin } from '../../api/hooks'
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
export function PlaceCard({ state }: { state: ColabPlaceState }) {
  const name = useId()
  const { colab, plan } = state
  return (
    <Card title="学習する場所" className="mb-4">
      <fieldset>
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
        <div className="mt-4 space-y-4 text-sm">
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
              <GpuField status={colab.data} gpu={state.gpu} onChange={state.setGpu} />
              {plan.error ? (
                <ErrorBox error={plan.error} />
              ) : plan.data ? (
                <SendCheck plan={plan.data} checked={state.sendOk} onChange={state.setSendOk} />
              ) : (
                <Spinner label="送るファイルを確認しています" />
              )}
            </>
          ) : (
            <ColabLoginSteps />
          )}
        </div>
      )}
    </Card>
  )
}

/** Google アカウントでログインする手順 (ページを開いて許可し, 出たコードを貼り付ける) */
function ColabLoginSteps() {
  const start = useStartColabLogin()
  const finish = useFinishColabLogin()
  const [code, setCode] = useState('')
  const codeId = useId()
  return (
    <div className="space-y-3">
      <p className="text-ink-2">
        Colab を使うには、Google アカウントでのログインが必要です。ログインの情報は、Google の Colab
        CLI がこの PC に保存します。次からはログインせずに使えます。
      </p>
      {start.data === undefined ? (
        <Button icon={LogIn} disabled={start.isPending} onClick={() => start.mutate()}>
          {start.isPending ? '準備しています' : 'Google アカウントでログイン'}
        </Button>
      ) : (
        <ol className="list-decimal space-y-3 pl-5">
          <li>
            Google のページで、Colab を使うアカウントを選んで許可してください。
            <a
              href={start.data.url}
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
                  onError: () => {
                    // 1 つのページのコードは 1 回しか使えないので, 初めからやり直してもらう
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
                className="h-9 min-w-0 flex-1 rounded-lg border border-line bg-bg px-2 font-mono text-sm"
              />
              <Button type="submit" disabled={code.trim() === '' || finish.isPending}>
                {finish.isPending ? '確認しています' : 'ログインを終える'}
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
}: {
  status: ColabStatus
  gpu: ColabGpu
  onChange: (gpu: ColabGpu) => void
}) {
  const id = useId()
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
            残高{' '}
            <span className="font-medium text-ink tabular-nums">{balance.toFixed(2)} ユニット</span>
          </p>
        )}
      </div>
      <p className="text-xs text-ink-3">
        GPU を確保している間だけ残高が減ります。性能の高い GPU
        ほど早く減ります。学習が終わると、このアプリが GPU を解放します。
      </p>
      {balance != null && balance <= 0 && (
        <p className="flex items-start gap-1.5 text-xs text-warning-text">
          <TriangleAlert className="mt-0.5 size-3.5 shrink-0" aria-hidden />
          残高がありません。無料の枠では、Colab のページを開かない使い方が制限されることがあります。
        </p>
      )}
    </div>
  )
}

/** 送るものと, 送ってよいかの確認 */
function SendCheck({
  plan,
  checked,
  onChange,
}: {
  plan: ColabPlan
  checked: boolean
  onChange: (checked: boolean) => void
}) {
  return (
    <div className="space-y-2 rounded-lg border border-line p-3">
      <p className="text-ink">
        プロジェクトの学習のスクリプト、設定、データ (
        <span className="tabular-nums">
          {plan.files} ファイル、{formatBytes(plan.size)}
        </span>
        ) を Google の計算機に送ります。
        {plan.seconds >= LONG_SEND && `送るのに ${formatDuration(plan.seconds)}ほどかかります。`}
      </p>
      {plan.outside.length > 0 && (
        <div className="text-warning-text">
          <p className="flex items-start gap-1.5">
            <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
            学習の設定が指す、プロジェクトの外の次の場所も送ります。
          </p>
          <ul className="mt-1 list-disc pl-9 font-mono text-xs break-all">
            {plan.outside.map((path) => (
              <li key={path}>{path}</li>
            ))}
          </ul>
        </div>
      )}
      <p className="flex items-start gap-1.5 text-xs text-ink-3">
        <Info className="mt-0.5 size-3.5 shrink-0" aria-hidden />
        名前が「.」で始まるファイル (.env など)、Python の環境、前の実験の記録、この PC
        の環境変数は送りません。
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
    </div>
  )
}
