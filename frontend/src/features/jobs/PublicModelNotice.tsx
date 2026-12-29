import { Download, TriangleAlert } from 'lucide-react'
import { useId } from 'react'

import type { PublicModel, PublicModels } from '../../api/client'
import { formatBytes } from '../../lib/format'
import { getYamlValue, setYamlValue } from '../../lib/yamlEdit'

// 言語モデルの推論パッケージを作るかを決める設定の項目
const BUNDLE_KEY = 'language.inference'

/** ダウンロードの大きさか, 分からないこと (「。」で閉じた文の終わり) */
function sizeText(size: number | null | undefined): string {
  return size == null ? '。大きさは分かりません。' : ` (約 ${formatBytes(size)})。`
}

/** この PC に無い公開のモデル 1 つ. 学習の始めにダウンロードすることと, できないときの直し方 */
function DownloadItem({ model, onColab }: { model: PublicModel; onColab: boolean }) {
  // Colab は Colab の計算機がダウンロードするので, この PC から読めなくても学習は止まらない
  const unread = !onColab && model.error != null
  const Icon = unread ? TriangleAlert : Download
  const name = <span className="font-mono break-all">{model.name}</span>
  return (
    <li className="flex items-start gap-1.5 rounded-md bg-surface-2 px-2 py-1.5 text-xs text-ink-2">
      <Icon
        className={`mt-0.5 size-3.5 shrink-0 ${unread ? 'text-warning-text' : ''}`}
        aria-hidden
      />
      <span className="min-w-0">
        {unread ? (
          <>
            {name} がこの PC にありません。Hugging Face からも読めないので、大きさは分かりません
            (理由: {model.error}
            )。このまま始めると、ダウンロードできずに学習が止まることがあります。モデルの名前と、ネットワークにつながっているかを確認してください。
          </>
        ) : (
          <>
            {onColab ? (
              <>学習の始めに、Colab の計算機が {name} を Hugging Face からダウンロードします</>
            ) : (
              <>{name} がこの PC に無いので、学習の始めに Hugging Face からダウンロードします</>
            )}
            {sizeText(model.size_bytes)}ダウンロードが終わるまで、学習は進みません。
          </>
        )}
        {model.gated &&
          '利用の申請が要るモデルです。まだなら、配布元のページで申請し、承認されたアカウントのトークンを環境変数 HF_TOKEN に設定してください。'}
      </span>
    </li>
  )
}

/**
 * 学習で使う公開のモデルのうち, これからダウンロードするものと, 学習を 1 回終えるごとに推論
 * パッケージが使う容量を出す. ダウンロードの間は学習が止まったように見え, 推論パッケージは
 * 学習のたびに増えるので, 始める前に伝える. どれも開始は止めない
 */
export function PublicModelNotice({
  found,
  onColab,
  text,
  onChange,
}: {
  found: PublicModels
  onColab: boolean
  /** 今の画面の設定の中身 */
  text: string
  onChange: (text: string) => void
}) {
  const sizeId = useId()
  const downloads = (found.models ?? []).filter((model) => onColab || !model.kept)
  const bundle = found.bundle ?? null
  if (downloads.length === 0 && bundle === null) return null
  // 応答は少し遅れて届くので, 押した直後は画面の設定の値を先に見る
  const written = getYamlValue(text, BUNDLE_KEY)
  const wanted = typeof written === 'boolean' ? written : bundle?.wanted === true
  const toggle = () => {
    try {
      onChange(setYamlValue(text, BUNDLE_KEY, !wanted))
    } catch {
      // 書きかけで読めない設定は書き換えない (読めない理由は起動の前の確認が出す)
    }
  }
  return (
    <section aria-label="公開のモデル" className="space-y-1">
      {downloads.length > 0 && (
        <ul className="space-y-1">
          {downloads.map((model) => (
            <DownloadItem key={model.name} model={model} onColab={onColab} />
          ))}
        </ul>
      )}
      {bundle && (
        <div className="rounded-md bg-surface-2 px-2 py-1.5 text-xs text-ink-2">
          <label className="flex w-fit cursor-pointer items-center gap-1.5 font-medium text-ink">
            <input type="checkbox" checked={wanted} onChange={toggle} aria-describedby={sizeId} />
            学習の終わりに推論パッケージを作る
          </label>
          <p id={sizeId} className="mt-1">
            {wanted
              ? `推論の段階で、調整した言語モデルに新しい文を渡すのに使います。学習を 1 回終えるごとに、${
                  bundle.size_bytes == null
                    ? 'モデルの重みと同じくらいの容量'
                    : `約 ${formatBytes(bundle.size_bytes)} の容量`
                }を使います。要らなければ、チェックを外してください。`
              : 'この学習の結果には、推論の段階で新しい文を渡せません。'}
          </p>
        </div>
      )}
    </section>
  )
}
