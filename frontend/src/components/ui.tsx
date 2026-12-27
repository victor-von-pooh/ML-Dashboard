/**
 * 学習・評価の段階に固有の部品. 共通の部品 (ML-Studio の common.tsx (正) のコピー) も
 * ここから書き出す (部品の import の先を ui のままにできるため)
 */
import clsx from 'clsx'
import {
  ArrowDown,
  ArrowUp,
  CheckCircle2,
  CircleHelp,
  Loader2,
  PauseCircle,
  XCircle,
  type LucideIcon,
} from 'lucide-react'
import { Fragment, type ReactNode } from 'react'
import { Link } from 'react-router'

import { useMetricNotes } from '../lib/metricNotesContext'
import {
  curveNote,
  directionLabel,
  knownMetricText,
  metricLabel,
  type ColumnDirection,
} from '../lib/metrics'
import { stateName } from '../lib/names'
import type { JobStatus } from '../lib/progress'
import { STAGE_NAME } from '../lib/stage'

export {
  Badge,
  Button,
  Card,
  Dialog,
  EmptyState,
  ErrorBox,
  FieldError,
  Fold,
  PageHeader,
  Spinner,
  StatTile,
  Tabs,
  type BadgeTone,
  type ButtonVariant,
  type CardTone,
  type TabItem,
} from './common'

/**
 * 下の画面のパンくず. 頭に段階の名前で段階の頭の画面へのリンクを置き, その後に
 * links を「 / 」でつなぐ (ML-Studio の段階の並びと同じ名前で, 今どこにいるかが分かるように)
 */
export function StageCrumbs({ links = [] }: { links?: { to: string; label: ReactNode }[] }) {
  return (
    <>
      <Link to="/" className="hover:text-ink">
        {STAGE_NAME}
      </Link>
      {links.map((link) => (
        <Fragment key={link.to}>
          {' / '}
          <Link to={link.to} className="hover:text-ink">
            {link.label}
          </Link>
        </Fragment>
      ))}
    </>
  )
}

// 状態ごとのアイコンと色. 状態の名前は /api/names の states (バックエンドの JOB_STATE_NAMES)
const STATUS: Record<JobStatus, { icon: LucideIcon; className: string }> = {
  completed: { icon: CheckCircle2, className: 'text-good-text bg-good/10' },
  running: { icon: Loader2, className: 'text-accent-text bg-accent/10' },
  finishing: { icon: Loader2, className: 'text-accent-text bg-accent/10' },
  stopped: { icon: PauseCircle, className: 'text-serious-text bg-serious/10' },
  failed: { icon: XCircle, className: 'text-critical-text bg-critical/10' },
  unknown: { icon: CircleHelp, className: 'text-ink-2 bg-surface-2' },
}

const STATUS_HINT: Record<JobStatus, string> = {
  completed: '最後まで学習しました',
  running: '学習中です',
  finishing: '学習を終え、評価や推論パッケージの書き出しなど、学習後の処理をしています',
  stopped: '中断の要求 (STOP、登録した関数) か Ctrl-C で止めました',
  failed: '正しく終わりませんでした',
  unknown: 'まだ動いているか、どう終わったかが分かりません (記録が残っていません)',
}

/**
 * 実験とジョブの状態. 色だけに頼らずアイコンと文字も付ける. 「状態: 完了」を名前にした
 * 画像 (img) とし, 名前を 1 度だけ読み上げる. 変わっても知らせない (live にしない. 一覧の
 * 行ごとに出すので, 知らせると重なるため)
 */
export function StatusBadge({ status }: { status: JobStatus }) {
  const { icon: Icon, className } = STATUS[status]
  const label = stateName(status)
  return (
    <span
      role="img"
      aria-label={`状態: ${label}`}
      title={STATUS_HINT[status]}
      className={clsx(
        'inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-xs font-medium whitespace-nowrap',
        className,
      )}
    >
      <Icon
        className={clsx(
          'size-3.5',
          (status === 'running' || status === 'finishing') && 'animate-spin',
        )}
        aria-hidden
      />
      {label}
    </span>
  )
}

/**
 * グラフの見出しの指標の名前. 名前の分かる指標は画面の名前 (日本語の名前か, loss などの機械学習の
 * 言葉) と説明を出し (説明の無い指標は名前の表の名前だけ), 記録の名前は title に置く (見出しに英字のキーを並べないため). 名前に段階 (valid/ など) があれば「検証用の」などを添える
 * (比較の画面で train/loss と valid/loss を見分けるため). 説明は, 実験の詳細ならその実験の
 * 役割に合う文 (MetricNotesContext), 他は共通の文. 知らない名前は英字の名前のまま
 */
export function MetricTitle({ name }: { name: string }) {
  const notes = useMetricNotes()
  const text = knownMetricText(name)
  if (text === null) return <span className="font-mono">{name}</span>
  const note = metricLabel(name, undefined, notes)?.note
  return (
    <span className="inline-flex flex-wrap items-baseline gap-x-2" title={`記録の名前: ${name}`}>
      <span>{text}</span>
      {note && (
        <span className="text-xs font-normal text-ink-2">{curveNote(note).replace(/。$/, '')}</span>
      )}
    </span>
  )
}

/** 良い向きをどこから決めたかの説明 (向きのバッジの title) */
const DIRECTION_SOURCES: Record<ColumnDirection['source'], string> = {
  monitor: '学習の設定の、監視する指標の向き (trainer.mode)',
  table: '問題の設定で指標を選ぶときと同じ向き',
  name: '指標の名前から推測した向き',
}

/** 指標の良い向きの目印 (グラフの見出しに添える). どこから決めた向きかを title に書き, 名前から推測した向きはそう書く */
export function DirectionBadge({ value }: { value: ColumnDirection }) {
  const Icon = value.direction === 'max' ? ArrowUp : ArrowDown
  return (
    <span
      className="inline-flex items-center gap-0.5 rounded-full border border-line px-2 py-0.5 text-[11px] text-ink-2"
      title={DIRECTION_SOURCES[value.source]}
    >
      <Icon className="size-3" aria-hidden />
      {directionLabel(value.direction)}
      {value.source === 'name' && ' (推測)'}
    </span>
  )
}
