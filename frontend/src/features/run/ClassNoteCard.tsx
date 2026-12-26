import { TriangleAlert } from 'lucide-react'
import { useId } from 'react'
import type { RunResults } from '../../api/client'

type ClassNote = NonNullable<RunResults['class_note']>

/**
 * 問題の答えと違うクラスを当たりとして数えた実験の知らせ. 判定と要点の数の読み方が変わるので,
 * 判定のカードより先に置く. 自分がどちらの場合かを見出しで選べるように, 次にすることは当たりに
 * したいクラスごとに分ける. 文はバックエンドの文をそのまま出す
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
      <p className="mt-1.5 text-sm text-ink">{note.reason}</p>
      <dl className="mt-3 grid gap-3 border-t border-line pt-3 text-sm">
        {note.choices.map((choice) => (
          <div key={choice.title}>
            <dt className="font-semibold text-ink">{choice.title}</dt>
            <dd className="mt-0.5 text-ink">{choice.text}</dd>
          </div>
        ))}
      </dl>
    </section>
  )
}
