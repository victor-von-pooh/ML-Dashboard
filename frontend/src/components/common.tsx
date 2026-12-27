/**
 * 5 つの段階の画面で共通に使う部品.
 *
 * ML-Studio の parts/common.tsx が正で, 各アプリは frontend/src/components/common.tsx に
 * そのままコピーする (1 字でも違うと ML-Studio の CI が差を検出する). 部品でない関数は
 * common-utils.ts に置く. 直すときは ML-Studio の parts/common.tsx を直してからコピーする. 段階に固有の部品は
 * 各アプリの components/ui.tsx に置き, そこから common を書き出す
 */
import clsx from 'clsx'
import {
  AlertTriangle,
  Check,
  ChevronRight,
  Circle,
  CircleCheck,
  CircleMinus,
  CircleX,
  Copy,
  Ellipsis,
  Loader2,
  type LucideIcon,
} from 'lucide-react'
import {
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type ButtonHTMLAttributes,
  type KeyboardEvent,
  type MouseEvent,
  type ReactNode,
  type Ref,
  type RefObject,
} from 'react'

import { shortPath } from './common-utils'

/**
 * 欄の枠の色の形. accent は通知の欄, warning は決めてほしいことなどの注意を促す
 * 欄, highlight は並びの中で 1 つを目立たせる欄, danger は当てにならない結果など
 * 悪い状態を見せる欄 (highlight と danger は色だけで違いを表さず, 見出しやバッジの
 * 文と併せて使う)
 */
export type CardTone = 'default' | 'accent' | 'warning' | 'highlight' | 'danger'

/**
 * 枠で囲んだ欄. 見出し (title) を持つときは, 見出しを名前にした区域 (region) として
 * 読み上げる (欄を見出しの名前で探せるように). 見出しの無い欄は名前を持たない.
 * 見出しにボタンや件数などを含むときは name で変わらない区域の名前を渡す. 数の
 * 決まらない欄は landmark={false} で区域にしない (区域が並び過ぎないように). 枠の
 * 色は tone で決め, className は置き場所と大きさ (余白, 格子の幅など) だけに使う
 */
export function Card({
  title,
  actions,
  children,
  className,
  padded = true,
  name,
  landmark = true,
  tone = 'default',
}: {
  title?: ReactNode
  actions?: ReactNode
  children: ReactNode
  className?: string
  padded?: boolean
  /** 区域の名前 (省くと見出しを名前にする) */
  name?: string
  /** 区域 (region) にするか. false なら見出しは h2 のままで名前を持たない */
  landmark?: boolean
  /** 枠の色の形 (既定は default) */
  tone?: CardTone
}) {
  const titleId = useId()
  const region = landmark && Boolean(name || title)
  return (
    <section
      aria-label={region && name ? name : undefined}
      aria-labelledby={region && !name ? titleId : undefined}
      className={clsx(
        'rounded-xl',
        tone === 'default' && 'border border-line bg-surface',
        tone === 'accent' && 'border border-accent/30 bg-accent-soft',
        tone === 'warning' && 'border border-warning/60 bg-surface',
        tone === 'highlight' && 'border-2 border-accent bg-surface',
        tone === 'danger' && 'border-2 border-critical bg-surface',
        className,
      )}
    >
      {(title || actions) && (
        <header
          className={clsx(
            'flex flex-wrap items-center justify-between gap-3 border-b px-6 py-3',
            tone === 'accent' ? 'border-accent/30' : 'border-line',
          )}
        >
          <h2 id={titleId} className="text-[20px] leading-tight font-bold text-ink">
            {title}
          </h2>
          {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
        </header>
      )}
      <div className={clsx(padded && 'p-6')}>{children}</div>
    </section>
  )
}

export type ButtonVariant = 'primary' | 'secondary' | 'ghost' | 'danger'

/**
 * ボタン (既定は type="button"). アイコンだけのボタンには aria-label で名前.
 * primary は次にすることの緑の太字のボタンで, 1 つの画面に 1 つだけ. ほかの操作は
 * secondary, 消す操作は danger
 */
export function Button({
  variant = 'secondary',
  icon: Icon,
  className,
  children,
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: ButtonVariant
  icon?: LucideIcon
  ref?: Ref<HTMLButtonElement>
}) {
  return (
    <button
      type="button"
      className={clsx(
        'inline-flex h-8 items-center justify-center gap-1.5 rounded-lg px-3 text-[15px] transition-colors',
        'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent',
        'disabled:cursor-not-allowed disabled:opacity-50',
        variant === 'primary'
          ? 'border border-primary-border bg-primary-bg font-bold text-primary-text hover:brightness-90'
          : 'font-medium',
        variant === 'secondary' && 'border border-line bg-surface-2 text-ink hover:bg-line/40',
        variant === 'ghost' && 'text-ink-2 hover:bg-surface-2 hover:text-ink',
        variant === 'danger' &&
          'border border-line bg-surface text-critical-text hover:bg-critical/10',
        className,
      )}
      {...props}
    >
      {Icon && <Icon className="size-4" aria-hidden />}
      {children}
    </button>
  )
}

/**
 * 状態のバッジの意味. done は済んだ, running は動いている, warn は手を入れる (注意),
 * fail は止まっている (悪い), todo は関係しない (分からない)
 */
export type BadgeTone = 'done' | 'running' | 'warn' | 'fail' | 'todo'

// 意味ごとの地, 文字, 枠の色 (Tailwind が class を見つけられるよう, class の全文で記述).
// 済み (done) は灰の地にして目を引かないようにし, 緑は印だけに使う (塗りの緑を次に
// 押すボタンだけにするため)
const BADGE_TONES: Record<BadgeTone, string> = {
  done: 'border-line bg-surface-2 font-medium text-ink-2',
  running: 'border-label-running-border bg-label-running-bg font-semibold text-label-running-text',
  warn: 'border-label-warn-border bg-label-warn-bg font-semibold text-label-warn-text',
  fail: 'border-label-fail-border bg-label-fail-bg font-semibold text-label-fail-text',
  todo: 'border-label-todo-border bg-label-todo-bg font-medium text-label-todo-text',
}

// 意味ごとの印 (形でも意味を見分けられるように). 済みの印だけ緑にする
const BADGE_MARKS: Record<BadgeTone, { icon: LucideIcon; className?: string }> = {
  done: { icon: CircleCheck, className: 'text-label-done-text' },
  running: { icon: Circle, className: 'fill-current' },
  warn: { icon: AlertTriangle },
  fail: { icon: CircleX },
  todo: { icon: CircleMinus },
}

/** 印と文字を並べたバッジの形 (Badge と VerdictBadge で共通) */
const BADGE_SHAPE =
  'inline-flex shrink-0 items-center gap-1 rounded-full border px-2.5 py-0.5 text-[13px] whitespace-nowrap'

/**
 * バッジの頭の印 (読み上げない. 隣の文字で状態が伝わるため). data-mark に意味を
 * 持たせ, テストは印の絵の名前でなくこの値で確かめる
 */
function BadgeMark({ tone }: { tone: BadgeTone }) {
  const { icon: Icon, className } = BADGE_MARKS[tone]
  return <Icon data-mark={tone} className={clsx('size-3.5 shrink-0', className)} aria-hidden />
}

/**
 * 作業の進みなどの状態を見せるバッジ. 印, 色, 文字を組にし, children には状態の
 * 語を書く (色だけで違いを表さないため). 出た結果が使えるか (良し悪し) は
 * VerdictBadge で見せる. 状態でないラベル (種類や出どころの名前など) は
 * mark={false} で印を出さない (済んだ印などと読み違えないため)
 */
export function Badge({
  tone,
  children,
  mark = true,
}: {
  tone: BadgeTone
  children: ReactNode
  /** 頭に状態の印を出すか (既定 true. 状態でないラベルは false) */
  mark?: boolean
}) {
  return (
    <span className={clsx(BADGE_SHAPE, BADGE_TONES[tone])}>
      {mark && <BadgeMark tone={tone} />}
      {children}
    </span>
  )
}

/**
 * 文字を出さずに済んだことだけを見せる印 (答えた問いや節など, 済みが多く並ぶ所).
 * 見た目は「済み」のバッジと同じ灰の地に緑のチェックで, label は読み上げだけに使う
 * (「回答済み」など)
 */
export function DoneMark({ label }: { label: string }) {
  return (
    <span className="inline-flex shrink-0 items-center rounded-full border border-line bg-surface-2 p-0.5">
      <CircleCheck data-mark="done" className="size-3.5 text-label-done-text" aria-hidden />
      <span className="sr-only">{label}</span>
    </span>
  )
}

/** 良し悪しの判定. good は良い, caution は注意, bad は失敗, unknown は判定できない */
export type VerdictLevel = 'good' | 'caution' | 'bad' | 'unknown'

// 判定ごとの印と色. 良いは緑の地にする (済みの灰と分けるため)
const VERDICTS: Record<VerdictLevel, { tone: BadgeTone; className: string }> = {
  good: {
    tone: 'done',
    className: 'border-label-done-border bg-label-done-bg font-semibold text-label-done-text',
  },
  caution: { tone: 'warn', className: BADGE_TONES.warn },
  bad: { tone: 'fail', className: BADGE_TONES.fail },
  unknown: { tone: 'todo', className: BADGE_TONES.todo },
}

/**
 * 出た結果が使えるか (良し悪し) を「何の: 良い」の短い形で見せるバッジ. text は名前の
 * 持ち主から受け取ったラベル (「この結果: 良い」など), level は色と印を決める.
 * 理由の文はバッジに入れず, バッジの外に普通の文字で添える (バッジを短く保ち,
 * 色と印が文に埋もれないため)
 */
export function VerdictBadge({ text, level }: { text: string; level: VerdictLevel }) {
  const verdict = VERDICTS[level]
  return (
    <span className={clsx(BADGE_SHAPE, verdict.className)}>
      <BadgeMark tone={verdict.tone} />
      {text}
    </span>
  )
}

/** 読み込み中の表示 (status として読み上げる) */
export function Spinner({ label = '読み込み中' }: { label?: string }) {
  return (
    <div role="status" className="flex items-center justify-center gap-2 py-12 text-sm text-ink-3">
      <Loader2 className="size-4 animate-spin motion-reduce:animate-none" aria-hidden />
      {label}
    </div>
  )
}

/**
 * エラーの表示 (API のエラー). 操作の結果のエラーだけ読み上げ (live) の対象にする. 文の
 * 改行はそのまま出す (複数のエラーを 1 行ずつ読めるように). id を渡すと, 欄の
 * aria-describedby から結べる (結ぶときは live={false} にする. 二度読まれるため)
 */
export function ErrorBox({
  error,
  children,
  live = true,
  id,
}: {
  error: unknown
  children?: ReactNode
  live?: boolean
  /** 要素の id (欄の aria-describedby から結ぶため) */
  id?: string
}) {
  const message = error instanceof Error ? error.message : String(error)
  return (
    <div
      id={id}
      role={live ? 'alert' : undefined}
      className="flex items-start gap-2 rounded-lg border border-critical/30 bg-critical/5 px-4 py-3 text-sm text-ink"
    >
      <AlertTriangle className="mt-0.5 size-4 shrink-0 text-critical-text" aria-hidden />
      <div className="min-w-0">
        <p className="break-words whitespace-pre-line">{message}</p>
        {children}
      </div>
    </div>
  )
}

/**
 * 欄の下の短いエラー (入力の確認のエラー). 読み上げ (role) は持たず, 欄の
 * aria-describedby から id で結び, 欄に aria-invalid を付ける
 */
export function FieldError({ id, children }: { id: string; children: ReactNode }) {
  return (
    <p id={id} className="mt-1 text-xs text-critical-text">
      {children}
    </p>
  )
}

/**
 * 何も無いときの表示 (見出しと, 次にすることの説明). 見出しの段は level で決める.
 * 画面の h1 の直下と見出しの無い Card の中は既定の 2, 見出しのある Card と Dialog
 * の中は 3 にする (見出しの段を飛ばさないため)
 */
export function EmptyState({
  icon: Icon,
  title,
  children,
  level = 2,
}: {
  icon: LucideIcon
  title: string
  children?: ReactNode
  /** 見出しの段 (既定は 2) */
  level?: 2 | 3
}) {
  const Heading = level === 3 ? 'h3' : 'h2'
  return (
    <div className="flex flex-col items-center justify-center gap-3 rounded-xl border border-dashed border-line px-6 py-14 text-center">
      <div className="rounded-full bg-accent-soft p-3 text-accent-text">
        <Icon className="size-6" aria-hidden />
      </div>
      <Heading className="text-base font-semibold">{title}</Heading>
      {children && <div className="max-w-md text-sm text-ink-2">{children}</div>}
    </div>
  )
}

/** 大きな数値で 1 つの値を見せるタイル */
export function StatTile({
  label,
  value,
  hint,
}: {
  label: string
  value: ReactNode
  hint?: string
}) {
  return (
    <div className="min-w-0 rounded-xl border border-line bg-surface px-4 py-3">
      <div className="truncate text-xs font-medium text-ink-3" title={label}>
        {label}
      </div>
      <div className="tabular-nums mt-1 truncate text-xl font-semibold text-ink">{value}</div>
      {hint && (
        <div className="mt-0.5 truncate text-xs text-ink-3" title={hint}>
          {hint}
        </div>
      )}
    </div>
  )
}

export interface TabItem<T extends string> {
  id: T
  label: string
  count?: number
}

/**
 * タブ. 左右の矢印キーと Home, End で移り, 中身は common-utils の tabPanelProps で
 * 結び付ける
 */
export function Tabs<T extends string>({
  items,
  value,
  onChange,
  idBase,
  label,
}: {
  items: TabItem<T>[]
  value: T
  onChange: (id: T) => void
  idBase: string
  label: string
}) {
  const refs = useRef<Record<string, HTMLButtonElement | null>>({})

  // 狭い画面でも選んだタブが見えるように, 選び直したら横に送る
  useEffect(() => {
    refs.current[value]?.scrollIntoView({ block: 'nearest', inline: 'nearest' })
  }, [value])

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const index = items.findIndex((item) => item.id === value)
    const targets: Record<string, number> = {
      ArrowRight: (index + 1) % items.length,
      ArrowLeft: (index - 1 + items.length) % items.length,
      Home: 0,
      End: items.length - 1,
    }
    const target = targets[event.key]
    if (target === undefined) return
    event.preventDefault()
    const next = items[target]
    if (next) {
      onChange(next.id)
      refs.current[next.id]?.focus()
    }
  }

  // 狭い画面で右に続きがあることが分かるように, 右端を薄くぼかす
  return (
    <div className="relative">
      <div
        role="tablist"
        aria-label={label}
        onKeyDown={onKeyDown}
        className="flex gap-1 overflow-x-auto border-b border-line pr-6 md:pr-0"
      >
        {items.map((item) => (
          <button
            key={item.id}
            ref={(element) => {
              refs.current[item.id] = element
            }}
            id={`${idBase}-tab-${item.id}`}
            type="button"
            role="tab"
            aria-selected={item.id === value}
            aria-controls={`${idBase}-panel`}
            tabIndex={item.id === value ? 0 : -1}
            onClick={() => onChange(item.id)}
            className={clsx(
              '-mb-px flex shrink-0 items-center gap-1.5 border-b-2 px-3 py-2 text-sm font-medium transition-colors',
              item.id === value
                ? 'border-accent text-ink'
                : 'border-transparent text-ink-3 hover:text-ink-2',
            )}
          >
            {item.label}
            {item.count !== undefined && (
              <span className="tabular-nums rounded-full bg-surface-2 px-1.5 text-xs text-ink-2">
                {item.count}
              </span>
            )}
          </button>
        ))}
      </div>
      <div
        aria-hidden
        className="pointer-events-none absolute top-0 right-0 bottom-px w-8 bg-gradient-to-l from-bg md:hidden"
      />
    </div>
  )
}

/**
 * 画面の頭の見出し (h1). 段階の頭の画面は段階の名前を title にし, 下の画面は
 * 物の名前を title にして, breadcrumb の頭に段階の頭の画面へのリンクを置く.
 * 読み込み中 (物の名前が分からない間は段階の名前), 開けないとき (「<物>を
 * 開けません」), 知らないパス (段階の名前) の画面にも置く
 */
export function PageHeader({
  title,
  subtitle,
  actions,
  breadcrumb,
}: {
  title: ReactNode
  subtitle?: ReactNode
  actions?: ReactNode
  breadcrumb?: ReactNode
}) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div className="min-w-0">
        {breadcrumb && (
          <nav aria-label="パンくず" className="mb-1 text-xs text-ink-3">
            {breadcrumb}
          </nav>
        )}
        <h1 className="truncate text-[28px] leading-tight font-bold">{title}</h1>
        {subtitle && <div className="mt-1 truncate text-[15px] text-ink-2">{subtitle}</div>}
      </div>
      {actions && <div className="flex items-center gap-2">{actions}</div>}
    </div>
  )
}

/**
 * 画面の上に重ねるダイアログ. ブラウザの dialog を showModal で開き, 見出しを名前に
 * する. Esc, 外 (背景), 閉じるのボタンで閉じ, 閉じたら開く前の所へ focus を戻す.
 * busy の間は閉じない (処理の結果を見せるため). 最初の focus は initialFocus の
 * 要素, 無ければブラウザの決まり (autoFocus の要素, 無ければ最初の focus できる
 * 要素). 部品の木の中に置き, portal に出さない (段階の画面は data-stage-root の中のキーしか
 * 扱わないので, 外に出すとダイアログの中のキーも扱えなくなるため)
 */
export function Dialog({
  title,
  onClose,
  children,
  busy = false,
  initialFocus,
  wide = false,
}: {
  title: string
  onClose: () => void
  children: ReactNode
  /** 処理の途中か (途中は閉じない) */
  busy?: boolean
  /** 横に長い表を見せる広いダイアログか (CSV の行を並べる「読み方を決める」など) */
  wide?: boolean
  /** 開いたときに focus を置く要素 */
  initialFocus?: RefObject<HTMLElement | null>
}) {
  const ref = useRef<HTMLDialogElement>(null)
  // 押し始めが背景だったか (枠の中で押し始めて外で離したときに閉じないため)
  const downOnBackdrop = useRef(false)
  const titleId = useId()
  // 開く前に操作していた所 (最初の描画のときに記録し, 開発時の 2 回の実行でも
  // 枠の中は記録しない)
  const [before] = useState(() => document.activeElement)
  // 最初の focus の先 (開いたときだけ読む)
  const [focusTarget] = useState(() => initialFocus)
  useEffect(() => {
    ref.current?.showModal()
    focusTarget?.current?.focus()
    return () => {
      // 閉じたら (枠を外したら) そこに戻す. 開いた所を作り直した場合は, 同じ目印
      // (data-return) の新しい要素に戻す
      const mark = before instanceof HTMLElement ? before.dataset.return : undefined
      window.requestAnimationFrame(() => {
        if (before instanceof HTMLElement && before.isConnected) before.focus()
        else if (mark) document.querySelector<HTMLElement>(`[data-return="${mark}"]`)?.focus()
      })
    }
  }, [before, focusTarget])
  // 押した位置が枠の矩形の外か
  const outside = (event: MouseEvent<HTMLDialogElement>) => {
    const rect = event.currentTarget.getBoundingClientRect()
    return (
      event.clientX < rect.left ||
      event.clientX > rect.right ||
      event.clientY < rect.top ||
      event.clientY > rect.bottom
    )
  }
  return (
    <dialog
      ref={ref}
      aria-labelledby={titleId}
      // 途中の Esc はブラウザに閉じさせない. 中のダイアログの通知は見ない
      onCancel={(event) => {
        if (event.target === ref.current && busy) event.preventDefault()
      }}
      // 中のダイアログ (ファイルを選ぶなど) の閉じる通知は, 外の枠を閉じない. 途中に
      // ブラウザが閉じた場合 (Esc を続けて押したなど) は開き直す
      onClose={(event) => {
        if (event.target !== ref.current) return
        if (busy) ref.current.showModal()
        else onClose()
      }}
      onPointerDown={(event) => {
        downOnBackdrop.current = event.target === ref.current
      }}
      // 背景で押し始めて背景で離したときだけ閉じる
      onClick={(event) => {
        const fromBackdrop = downOnBackdrop.current
        downOnBackdrop.current = false
        if (event.target === ref.current && fromBackdrop && outside(event) && !busy) onClose()
      }}
      className={clsx(
        'm-auto rounded-lg border border-line bg-surface p-0 text-ink backdrop:bg-black/40',
        wide ? 'w-[min(72rem,96vw)]' : 'w-[min(48rem,92vw)]',
      )}
    >
      <div className="flex items-center justify-between border-b border-line px-4 py-2">
        <h2 id={titleId} className="text-sm font-semibold">
          {title}
        </h2>
        <Button variant="ghost" onClick={onClose} disabled={busy}>
          閉じる
        </Button>
      </div>
      <div className={clsx('overflow-auto p-4', wide ? 'max-h-[80vh]' : 'max-h-[70vh]')}>
        {children}
      </div>
    </dialog>
  )
}

/**
 * 見えない文字の欄を作って文字を選び, ブラウザのコピー (`execCommand`) でコピーする.
 * クリップボードの API が無い http のときと, API が失敗したときに使う. 欄は押した
 * ボタンの親に置く (showModal のダイアログの中では, ダイアログの外が操作できなく
 * なり, body の直下の欄を選べないため). 終わったら欄を消し, 前の focus に戻す
 */
function copyWithSelection(text: string, anchor: HTMLElement | null): boolean {
  const before = document.activeElement
  const area = document.createElement('textarea')
  area.value = text
  area.setAttribute('readonly', '')
  area.setAttribute('aria-hidden', 'true')
  area.tabIndex = -1
  area.style.position = 'fixed'
  area.style.top = '0'
  area.style.left = '0'
  area.style.opacity = '0'
  ;(anchor?.parentElement ?? document.body).append(area)
  try {
    area.focus()
    area.select()
    area.setSelectionRange(0, text.length)
    return document.execCommand('copy')
  } catch {
    return false
  } finally {
    area.remove()
    if (before instanceof HTMLElement) before.focus()
  }
}

/** パスのコピーの状態ごとの印と, ボタンのホバーの文 (コピーする前の文はパスから作る) */
const COPY_STATES = {
  idle: { icon: Copy, className: undefined, title: '' },
  done: { icon: Check, className: 'text-label-done-text', title: 'コピーしました' },
  failed: { icon: CircleX, className: 'text-critical-text', title: 'コピーできませんでした' },
} as const

/**
 * 長いパスを末尾の名前だけで見せる. 全体はホバー (title) とコピーのボタンで出す.
 * 読み上げは全体のパスを 1 度だけ読む. コピーのボタンには短いパスを含めた名前を
 * 付け, どのパスのボタンかを区別できるようにする. keep は残す名前の数 (既定は 3).
 * ホバーの文は短いラベルなので「。」で閉じない
 */
export function ShortPath({ path, keep = 3 }: { path: string; keep?: number }) {
  const [copied, setCopied] = useState<'idle' | 'done' | 'failed'>('idle')
  const buttonRef = useRef<HTMLButtonElement>(null)
  // コピーした印を少し後に戻す (続けてもう一度コピーできると分かるように)
  useEffect(() => {
    if (copied === 'idle') return
    const timer = window.setTimeout(() => setCopied('idle'), 3000)
    return () => window.clearTimeout(timer)
  }, [copied])
  const copy = () => {
    const clipboard = typeof navigator === 'undefined' ? undefined : navigator.clipboard
    if (!clipboard) {
      setCopied(copyWithSelection(path, buttonRef.current) ? 'done' : 'failed')
      return
    }
    clipboard.writeText(path).then(
      () => setCopied('done'),
      () => setCopied(copyWithSelection(path, buttonRef.current) ? 'done' : 'failed'),
    )
  }
  const short = shortPath(path, keep)
  const state = COPY_STATES[copied]
  const Icon = state.icon
  return (
    <span className="inline-flex max-w-full min-w-0 items-center gap-1 align-middle">
      <span className="sr-only">{path}</span>
      <span aria-hidden title={path} className="truncate font-mono text-[13px] text-ink-2">
        {short}
      </span>
      <button
        ref={buttonRef}
        type="button"
        onClick={copy}
        aria-label={`${short} をコピーする`}
        title={copied === 'idle' ? `${short} をコピーする` : state.title}
        className="inline-flex size-6 shrink-0 items-center justify-center rounded text-ink-3 hover:bg-surface-2 hover:text-ink focus-visible:outline-2 focus-visible:outline-accent"
      >
        <Icon data-mark={copied} className={clsx('size-3.5', state.className)} aria-hidden />
      </button>
      <span role="status" className="sr-only">
        {copied === 'done' && 'パスをコピーしました。'}
        {copied === 'failed' &&
          'パスをコピーできませんでした。パスにマウスを重ねると、全体が表示されます。'}
      </span>
    </span>
  )
}

/** 「…」のメニューの 1 つの操作 */
export interface MenuAction {
  label: string
  onSelect: () => void
  /** 消すなど取り消せない操作か (赤の文字にする) */
  danger?: boolean
  disabled?: boolean
}

/** メニューの開き方. side は「…」のボタンの右端と左端のどちらにそろえるか, up は上に開くか (false なら下) */
interface MenuAlign {
  side: 'right' | 'left'
  up: boolean
}

/** メニューの中の選べる操作 (押せない操作は飛ばす. 並びは描いた要素の順) */
function menuItems(menu: HTMLElement | null): HTMLButtonElement[] {
  return Array.from(
    menu?.querySelectorAll<HTMLButtonElement>('[role="menuitem"]:not(:disabled)') ?? [],
  )
}

/** 「…」のボタンとメニューの間 (px. mt-1 と mb-1) */
const MENU_GAP = 4

/**
 * 画面に収まるそろえ方を選ぶ. 既定は右端をそろえて下に開く. はみ出すときは
 * 反対の側にし, どちらもはみ出すときは空きの広い側にする
 *
 * @param trigger - 「…」のボタンの矩形
 * @param width - メニューの幅
 * @param height - メニューの高さ
 */
function menuAlign(trigger: DOMRect, width: number, height: number): MenuAlign {
  const viewWidth = document.documentElement.clientWidth || window.innerWidth
  const viewHeight = document.documentElement.clientHeight || window.innerHeight
  const rightFits = trigger.right - width >= 0
  const leftFits = trigger.left + width <= viewWidth
  const side =
    rightFits || (!leftFits && trigger.right > viewWidth - trigger.left) ? 'right' : 'left'
  const below = viewHeight - trigger.bottom - MENU_GAP
  const above = trigger.top - MENU_GAP
  const up = height > below && (height <= above || above > below)
  return { side, up }
}

/**
 * 「消す」など, たまにしか使わない操作をまとめる「…」のメニュー. ボタンを押すか
 * 下の矢印で開き, 上下の矢印と Home, End で移り, Enter で選ぶ. Esc, 外を押す,
 * もう一度「…」を押す, Tab で離れる, のどれでも閉じる. 閉じるときは「…」の
 * ボタンへ focus を戻し, 選んだときはその後に操作を呼ぶ (操作が開くダイアログが,
 * 閉じた後にそこへ戻せるように). 画面からはみ出すときは反対の端と向きに開く.
 * 部品の木の中に置き, portal に出さない (段階の画面は data-stage-root の中のキーしか扱わないため)
 */
export function MoreMenu({
  actions,
  label = 'その他の操作',
}: {
  actions: MenuAction[]
  /** 「…」のボタンとメニューの名前 */
  label?: string
}) {
  const [open, setOpen] = useState(false)
  const [align, setAlign] = useState<MenuAlign>({ side: 'right', up: false })
  const menuId = useId()
  const rootRef = useRef<HTMLDivElement>(null)
  const triggerRef = useRef<HTMLButtonElement>(null)
  const menuRef = useRef<HTMLDivElement>(null)

  // 開いた瞬間だけ, 最初の選べる操作へ focus を移す. 1 つも無ければメニューに置く
  // (Esc で閉じられるように)
  useEffect(() => {
    if (!open) return
    const first = menuItems(menuRef.current)[0]
    if (first) first.focus()
    else menuRef.current?.focus()
  }, [open])

  // 開いている間, 外を押したら閉じる
  useEffect(() => {
    if (!open) return
    const onPointerDown = (event: PointerEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) setOpen(false)
    }
    document.addEventListener('pointerdown', onPointerDown)
    return () => document.removeEventListener('pointerdown', onPointerDown)
  }, [open])

  // 開いている間, 画面に収まるそろえ方を測る. 測るのはメニューの大きさが決まった
  // 後 (描く前) と, メニューや画面の大きさが変わったとき
  useLayoutEffect(() => {
    const menu = menuRef.current
    const trigger = triggerRef.current
    if (!open || !menu || !trigger) return
    const measure = () => {
      const { width, height } = menu.getBoundingClientRect()
      const next = menuAlign(trigger.getBoundingClientRect(), width, height)
      setAlign((now) => (now.side === next.side && now.up === next.up ? now : next))
    }
    // 最初の 1 度は描く前に測る (ResizeObserver の通知を待つと, 下に開いた形が一瞬見えるため)
    measure()
    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(measure)
    observer?.observe(menu)
    window.addEventListener('resize', measure)
    return () => {
      observer?.disconnect()
      window.removeEventListener('resize', measure)
    }
  }, [open])

  const close = () => {
    triggerRef.current?.focus()
    setOpen(false)
  }

  const choose = (action: MenuAction) => {
    if (action.disabled) return
    close()
    action.onSelect()
  }

  const onMenuKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key === 'Escape') {
      // 外のダイアログなどに Esc を渡さない (メニューだけを閉じるため)
      event.preventDefault()
      event.stopPropagation()
      close()
      return
    }
    if (event.key === 'Tab') {
      // focus を「…」に戻してから閉じ, Tab の移動は「…」から続ける
      close()
      return
    }
    const list = menuItems(menuRef.current)
    if (list.length === 0) return
    const current = list.findIndex((item) => item === document.activeElement)
    const targets: Record<string, number> = {
      ArrowDown: current < 0 ? 0 : (current + 1) % list.length,
      ArrowUp: current < 0 ? list.length - 1 : (current - 1 + list.length) % list.length,
      Home: 0,
      End: list.length - 1,
    }
    const target = targets[event.key]
    if (target === undefined) return
    event.preventDefault()
    list[target]?.focus()
  }

  return (
    <div ref={rootRef} className="relative inline-block">
      <button
        ref={triggerRef}
        type="button"
        aria-label={label}
        title={label}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-controls={open ? menuId : undefined}
        onClick={() => (open ? close() : setOpen(true))}
        onKeyDown={(event) => {
          if (event.key === 'ArrowDown' && !open) {
            event.preventDefault()
            setOpen(true)
          }
        }}
        className={clsx(
          // 見た目は他のボタンと同じ 32px 角にし (見出しの帯を高くしないため), 押せる範囲は
          // `after:` の擬似要素で四方に 6px 広げて 44px 角にする
          'relative inline-flex size-8 items-center justify-center rounded-lg text-ink-2 transition-colors hover:bg-surface-2 hover:text-ink',
          'after:absolute after:-inset-1.5 after:rounded-lg',
          'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent',
        )}
      >
        <Ellipsis className="size-5" aria-hidden />
      </button>
      {open && (
        <div
          ref={menuRef}
          id={menuId}
          role="menu"
          aria-label={label}
          tabIndex={-1}
          data-side={align.side}
          data-up={align.up}
          onKeyDown={onMenuKeyDown}
          className={clsx(
            'absolute z-20 min-w-40 rounded-lg border border-line bg-surface py-1 shadow-md outline-none',
            align.side === 'right' ? 'right-0' : 'left-0',
            align.up ? 'bottom-full mb-1' : 'top-full mt-1',
          )}
        >
          {actions.map((action, index) => (
            <button
              key={index}
              type="button"
              role="menuitem"
              tabIndex={-1}
              disabled={action.disabled}
              onClick={() => choose(action)}
              className={clsx(
                'flex w-full items-center px-3 py-1.5 text-left text-[15px] whitespace-nowrap outline-none',
                'hover:bg-surface-2 focus:bg-surface-2 disabled:cursor-not-allowed disabled:opacity-50',
                action.danger ? 'text-critical-text' : 'text-ink',
              )}
            >
              {action.label}
            </button>
          ))}
        </div>
      )}
    </div>
  )
}

/**
 * 見出しの行を押して開け閉めする欄 (段階の画面の ② 調整する欄と ③ 詳しく見る欄). 初めは
 * たたみ, 見出しの行のボタン (aria-expanded, aria-controls) を押すか Enter, Space で
 * 開け閉めする. 見出しの行には, たたんでいても読める短い要約 (summary) を出す
 * (ボタンの名前は「見出し、要約」, 区域の名前は見出しだけ).
 * 開いたかは部品の中だけで持ち, 画面を開き直すと初めの形に戻す. 中身は初めて開くまで
 * 描かない. 一度開いた後は, たたんでも描いたまま隠す (開くまで重い中身を描かず, 一度
 * 開いた後は中の入力やタブの選びを残すため)
 */
export function Fold({
  title,
  summary,
  children,
  level = 2,
  defaultOpen = false,
  openCount = 0,
}: {
  title: string
  /** 見出しの行に出す短い要約 (「既定のまま」「3 項目を変えた」など) */
  summary?: string
  children: ReactNode
  /** 見出しの段 (既定は 2) */
  level?: 2 | 3
  /** 開いた形で始めるか (行き先が欄の中を指すときだけ true. 初めの値だけを使い, 後から替えても開け閉めしない) */
  defaultOpen?: boolean
  /** 欄の外のボタンから開くための数 (増えるたびに開く. 中の書きかけの入力は残る) */
  openCount?: number
}) {
  const [open, setOpen] = useState(defaultOpen)
  const [drawn, setDrawn] = useState(defaultOpen)
  const [seenCount, setSeenCount] = useState(openCount)
  if (openCount !== seenCount) {
    setSeenCount(openCount)
    setOpen(true)
    setDrawn(true)
  }
  const titleId = useId()
  const panelId = useId()
  const Heading = level === 3 ? 'h3' : 'h2'

  const toggle = () => {
    setOpen((now) => !now)
    setDrawn(true)
  }

  return (
    <section aria-labelledby={titleId} className="rounded-xl border border-line bg-surface">
      <Heading className="m-0">
        <button
          type="button"
          aria-expanded={open}
          aria-controls={panelId}
          onClick={toggle}
          className={clsx(
            'flex w-full flex-wrap items-center gap-x-3 gap-y-1 px-6 py-3 text-left transition-colors hover:bg-surface-2',
            open ? 'rounded-t-xl' : 'rounded-xl',
            'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent',
          )}
        >
          <ChevronRight
            aria-hidden
            className={clsx(
              'size-5 shrink-0 text-ink-2 motion-safe:transition-transform',
              open && 'rotate-90',
            )}
          />
          <span
            id={titleId}
            className={clsx(
              'leading-tight font-bold text-ink',
              level === 3 ? 'text-[17px]' : 'text-[20px]',
            )}
          >
            {title}
          </span>
          {summary && (
            <span className="text-sm font-normal text-ink-2">
              {/* 読み上げで見出しと要約を区切る (見た目は flex の間で区切る) */}
              <span className="sr-only">、</span>
              {summary}
            </span>
          )}
        </button>
      </Heading>
      <div id={panelId} hidden={!open} className="border-t border-line p-6">
        {drawn && children}
      </div>
    </section>
  )
}
