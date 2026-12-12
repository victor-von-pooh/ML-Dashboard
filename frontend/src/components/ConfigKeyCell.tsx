import { configName } from '../lib/configNames'

/**
 * 学習の設定 (config) の表の項目の欄. 日本語の名前の下に元のキーを小さく添える (名前の無い項目はキーだけ)
 *
 * 比較の画面の「設定の違い」と, 実験の詳細の config のタブで使う.
 * キーは起動の画面の YAML の欄や ML-Found の文書で探すために残す
 */
export function ConfigKeyCell({ configKey }: { configKey: string }) {
  const name = configName(configKey)
  return (
    <th
      scope="row"
      title={configKey}
      className="px-4 py-1.5 text-left align-top text-xs font-normal"
    >
      {name ? (
        <>
          <span className="text-sm text-ink">{name}</span>
          <span className="block font-mono text-[11px] break-all text-ink-3">{configKey}</span>
        </>
      ) : (
        <span className="font-mono break-all text-ink-2">{configKey}</span>
      )}
    </th>
  )
}

/**
 * 文の並びに置く項目の名前. 名前の後ろに元のキーを小さく添える (名前の無い項目はキーだけ)
 *
 * 学習の起動の画面の確認の結果で使う. すぐ横の YAML の欄でキーを探せるように残す
 */
export function ConfigKeyName({ configKey }: { configKey: string }) {
  const name = configName(configKey)
  return name ? (
    <>
      <span className="text-ink">{name}</span>{' '}
      <span className="font-mono text-[11px] break-all text-ink-3">({configKey})</span>
    </>
  ) : (
    <span className="font-mono break-all">{configKey}</span>
  )
}
