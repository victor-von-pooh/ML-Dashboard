import { RotateCcw } from 'lucide-react'
import { parse } from 'yaml'

import type { StartSettings, StartSkipped } from '../../api/client'
import { ConfigKeyName } from '../../components/ConfigKeyCell'
import { Button, Card, ErrorBox } from '../../components/ui'
import { configValueText } from '../../lib/configNames'
import { valueIn } from './carriedText'

/** 文の途中に置く設定の値 (null は書いていないのと同じ). after は後に日本語の文字が続くか */
function Value({ value, after = false }: { value: unknown; after?: boolean }) {
  if (value === null || value === undefined) return '指定なし'
  return (
    <>
      {' '}
      <span className="font-mono break-all">{configValueText(value)}</span>
      {after && ' '}
    </>
  )
}

/** 画面の設定の中身を読む (書きかけで読めなければ null) */
function readConfig(text: string): unknown {
  try {
    return parse(text) as unknown
  } catch {
    return null
  }
}

/** 引き継いでいない設定 1 つ. 前の値と今の値, 理由を出す */
function SkippedItem({ item }: { item: StartSkipped }) {
  const known = item.value !== null && item.value !== undefined
  return (
    <li className="break-words">
      <ConfigKeyName configKey={item.key} />:{' '}
      {known && (
        <>
          前の問題は
          <Value value={item.value} />
          、今は
          <Value value={item.template} after />
          です。
        </>
      )}
      {item.reason}。
    </li>
  )
}

/**
 * 前の問題で選んだモデルを学習した設定のうち, どれを入れたかと, どれを入れていないかを出す.
 * 前と同じ条件だと思い込まないように, 1 つも入れていないときも一部だけのときも, そうと分かる文にする
 */
export function CarriedCard({
  settings,
  error,
  text,
  off,
  onToggle,
}: {
  settings: StartSettings | null
  /** 前の問題の設定を読めなかったときのエラー */
  error: Error | null
  /** 今の画面の設定の中身 (入れた後に書き換えた項目を見分けるため) */
  text: string
  /** ユーザーがテンプレートの値に戻したか */
  off: boolean
  onToggle: () => void
}) {
  if (error) {
    return (
      <div className="mb-4">
        <ErrorBox error={error}>
          <p className="mt-1">
            前の問題の設定は入れていません。このまま始めると、テンプレートの値で学習します。
          </p>
        </ErrorBox>
      </div>
    )
  }
  const entries = settings?.entries ?? []
  const skipped = settings?.skipped ?? []
  // 前の問題でもテンプレートの値のままなら, 知らせることは無い
  if (settings === null || (settings.reason == null && entries.length + skipped.length === 0)) {
    return null
  }
  const config = readConfig(text)
  const items = entries.map((item) => {
    const now = valueIn(config, item.key)
    return { ...item, now, kept: JSON.stringify(now) === JSON.stringify(item.value) }
  })
  const kept = items.filter((item) => item.kept).length
  const from = `前の問題「${settings.name}」で選んだモデルを学習したときの設定`
  const none = entries.length === 0
  return (
    <Card
      title="前の問題の学習の設定"
      className="mb-4"
      actions={
        none ? undefined : (
          <Button variant="secondary" icon={RotateCcw} onClick={onToggle}>
            {off ? '前の問題の設定を入れる' : 'テンプレートの値に戻す'}
          </Button>
        )
      }
    >
      <div className="space-y-2 text-sm text-ink-2">
        <p role="status">
          {none
            ? `${from}は、1 つも引き継いでいません。${settings.reason ?? ''}`
            : off
              ? `テンプレートの値に戻しました。${from}は、1 つも入れていません。`
              : skipped.length === 0
                ? `${from}を入れました。`
                : `${from}のうち、${entries.length} 個を入れました。次の ${skipped.length} 個は引き継いでいません。`}
        </p>
        {!none && !off && (
          <ul aria-label="前の問題から入れた設定" className="space-y-0.5 text-xs">
            {items.map((item) => (
              <li key={item.key} className="break-words">
                <ConfigKeyName configKey={item.key} />:
                {item.kept ? (
                  <>
                    <Value value={item.value} />
                    （テンプレートは
                    <Value value={item.template} />）
                  </>
                ) : (
                  <>
                    画面で書き換えています（前の問題は
                    <Value value={item.value} />）
                  </>
                )}
              </li>
            ))}
          </ul>
        )}
        {!off && skipped.length > 0 && (
          <div className="text-xs">
            <p className="font-medium text-warning-text">引き継いでいない設定</p>
            <ul aria-label="前の問題から引き継いでいない設定" className="space-y-0.5">
              {skipped.map((item) => (
                <SkippedItem key={item.key} item={item} />
              ))}
            </ul>
          </div>
        )}
        {!off && (none || skipped.length > 0 || kept < items.length) && (
          <p className="text-xs text-ink-3">
            前の問題と同じ条件で比べるときは、下の「調整する」で設定をそろえてください。
          </p>
        )}
      </div>
    </Card>
  )
}
