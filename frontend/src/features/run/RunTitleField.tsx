import { Pencil } from 'lucide-react'
import { useId, useState } from 'react'

import type { RunNote, RunSummary } from '../../api/client'
import { useNotes, useRuns, useSaveNote } from '../../api/hooks'
import { Button, ErrorBox } from '../../components/ui'
import { suggestedTitle, TITLE_LIMIT } from '../../lib/runChanges'

const EMPTY: RunNote = { title: '', note: '', tags: [], starred: false }

/**
 * 実験に名前 (例: rain の列を足した) を付ける欄
 *
 * 条件を変えた実験を, 一覧と比較で何を変えたかの名前で見分けるため. 付けていなければ,
 * experiment.name が同じ前の実験との違いから作った名前の案を出し, 押せばそのまま付けられる.
 * 実験を移るときは呼ぶ側で key を変え, 書きかけの名前を別の実験に持ち込まない
 */
export function RunTitleField({ projectId, run }: { projectId: string; run: RunSummary }) {
  const notes = useNotes(projectId)
  const runs = useRuns(projectId)
  const save = useSaveNote(projectId)
  const inputId = useId()
  const saved = notes.data?.[run.id] ?? EMPTY
  const suggestion = runs.data ? suggestedTitle(run, runs.data) : null
  const [editing, setEditing] = useState(false)
  const [text, setText] = useState('')

  const store = (title: string) => {
    // 保存できてから閉じる (失敗したら書いた名前を残して, もう一度保存できるように)
    save.mutate(
      { runId: run.id, note: { ...saved, title: title.replace(/\s+/g, ' ').trim() } },
      { onSuccess: () => setEditing(false) },
    )
  }

  if (!notes.data) return null
  if (editing) {
    return (
      <form
        className="-mt-2 mb-4 flex flex-wrap items-center gap-2 text-sm"
        onSubmit={(event) => {
          event.preventDefault()
          if (!save.isPending) store(text)
        }}
      >
        <label htmlFor={inputId} className="text-ink-3">
          名前
        </label>
        <input
          id={inputId}
          value={text}
          maxLength={TITLE_LIMIT}
          onChange={(event) => setText(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === 'Escape') {
              save.reset()
              setEditing(false)
            }
          }}
          placeholder={suggestion ?? '例: rain の列を足した'}
          className="w-72 rounded-md border border-line bg-surface px-2 py-1 text-sm"
          autoFocus
        />
        <Button type="submit" disabled={save.isPending}>
          保存
        </Button>
        <Button
          type="button"
          onClick={() => {
            save.reset()
            setEditing(false)
          }}
        >
          やめる
        </Button>
        {save.error && <ErrorBox error={save.error} />}
      </form>
    )
  }
  return (
    <div className="-mt-2 mb-4 flex flex-wrap items-center gap-2 text-sm">
      <span className="text-ink-3">名前:</span>
      {saved.title ? (
        <span className="font-medium">{saved.title}</span>
      ) : suggestion ? (
        <>
          <span className="text-ink-2">{suggestion}</span>
          <span className="text-xs text-ink-3">(前の実験との違いから作った案)</span>
          <Button type="button" onClick={() => store(suggestion)} disabled={save.isPending}>
            この名前にする
          </Button>
        </>
      ) : (
        <span className="text-ink-3">まだ付けていません</span>
      )}
      <button
        type="button"
        onClick={() => {
          setText(saved.title || suggestion || '')
          setEditing(true)
        }}
        className="inline-flex items-center gap-1 text-accent-text hover:underline"
      >
        <Pencil className="size-3.5" aria-hidden />
        {saved.title ? '名前を変える' : '名前を付ける'}
      </button>
      {save.error && <ErrorBox error={save.error} />}
    </div>
  )
}
