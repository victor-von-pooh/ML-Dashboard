import { TriangleAlert } from 'lucide-react'
import type { ReactNode } from 'react'

import { Badge } from '../../components/common'
import type { NamedRun } from '../../lib/evaluations'
import { type BestChoice, targetNote, type UnitMix, unknownAdvice } from '../../lib/units'

/**
 * テスト用のずれを比べられない実験が並んでいることの知らせ. 対数などをかけた値で数えたずれは
 * 元の単位のずれより小さく見えやすいので, 数の大小だけで選ばないように表の上に出す
 */
export function UnitNote({ mixes }: { mixes: UnitMix[] }) {
  return (
    <Note>
      {mixes.some((mix) => mix.groups.length > 1)
        ? 'テスト用のずれを数えた値の単位が違う実験が混ざっています。ずれの大きさは、同じ単位で数えた実験どうしで比べてください。'
        : 'テスト用のずれの単位が分からない実験が混ざっています。その実験のずれは、ほかの実験と大小を比べられません。'}
      {unknownAdvice(Math.max(...mixes.map((mix) => mix.unknown.length)))}
    </Note>
  )
}

/**
 * 検証用の値を比べられない実験が並んでいることの知らせと, 代わりの比べ方. 今のテンプレートで学習した実験
 * どうしでも出る. mixes は runs の検証用の値の単位の分かれ方 (mixedUnits) で, best はベストを選ぶ
 * 画面で, runs の中から選んだ結果. 文が名前で違うときは, 名前を添えて分ける
 */
export function TargetNote({
  mixes,
  runs,
  best,
}: {
  mixes: Map<string, UnitMix>
  runs: NamedRun[]
  best?: BestChoice
}) {
  const notes = new Map<string, string[]>()
  for (const [name, mix] of mixes) {
    const same = runs.filter((run) => run.name === name)
    const text = targetNote(mix, same, best?.name === name ? best : undefined)
    notes.set(text, [...(notes.get(text) ?? []), name])
  }
  return [...notes].map(([text, names]) => (
    <Note key={text}>
      {notes.size > 1 && `「${names.join('」と「')}」の実験: `}
      {text}
    </Note>
  ))
}

function Note({ children }: { children: ReactNode }) {
  return (
    <p className="flex items-start gap-1.5 text-sm text-warning-text">
      <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
      <span>{children}</span>
    </p>
  )
}

/** 実験がテスト用のずれを数えた値の単位のバッジ (unit は unitLabels の名前で, 分からなければ null) */
export function UnitBadge({ unit }: { unit: string | null }) {
  return (
    <Badge tone="warn" mark={false}>
      {unit === null ? 'テスト用のずれの単位は不明' : `テスト用のずれは${unit}`}
    </Badge>
  )
}
