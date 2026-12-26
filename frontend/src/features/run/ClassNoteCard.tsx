import { TriangleAlert } from 'lucide-react'
import { useId } from 'react'
import type { RunResults } from '../../api/client'

type ClassNote = NonNullable<RunResults['class_note']>

/**
 * 問題の答えと違うクラスを当たりとして数えた実験の知らせ. 判定と要点の数の読み方が変わるので,
 * 判定のカードより先に置く. 見出しと文はバックエンドの文をそのまま出す
 */
export function ClassNoteCard({ note }: { note: ClassNote }) {
  const titleId = useId()
  return (
    <section
      aria-labelledby={titleId}
      className="mb-4 rounded-xl border border-l-4 border-line border-l-warning bg-surface p-4"
    >
      <h2 id={titleId} className="flex items-center gap-2 font-semibold text-warning-text">
        <TriangleAlert className="size-5 shrink-0" aria-hidden />
        {note.title}
      </h2>
      {note.lines.map((line) => (
        <p key={line} className="mt-1.5 text-sm text-ink">
          {line}
        </p>
      ))}
    </section>
  )
}
