import { configName } from '../../lib/configNames'

/**
 * 設定の違いの表の項目の欄. 日本語の名前の下に元のキーを小さく添える (名前の無い項目はキーだけ)
 *
 * キーは起動の画面の YAML の欄や ML-Found の文書で探すために残す
 */
export function ConfigKeyCell({ configKey }: { configKey: string }) {
  const name = configName(configKey)
  return (
    <th scope="row" title={configKey} className="px-4 py-1.5 text-left text-xs font-normal">
      {name ? (
        <>
          <span className="text-sm text-ink">{name}</span>
          <span className="block font-mono text-[11px] text-ink-3">{configKey}</span>
        </>
      ) : (
        <span className="font-mono text-ink-2">{configKey}</span>
      )}
    </th>
  )
}
