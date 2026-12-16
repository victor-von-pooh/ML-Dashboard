import { createContext, useContext } from 'react'

import names from '../components/stage-names.json' with { type: 'json' }

/** 段階の鍵 (ML-Studio の段階の並びと同じ) */
export type StageKey = 'problem' | 'data' | 'model' | 'train' | 'infer'

/** 段階の名前. 正は ML-Studio の parts/stage-names.json で, components/stage-names.json はそのコピー */
export const STAGE_NAMES: Record<StageKey, string> = names.stages

/** この段階の名前 (段階の頭の画面の見出しとパンくずの頭に使う) */
export const STAGE_NAME = STAGE_NAMES.train

/**
 * 次にすることの文
 *
 * ML-Studio に載せたとき nextStage があれば次の段階の名前を先に書き, null なら後ろに要る段階が無いと書く.
 * 単独 (onStageChange か nextStage が undefined) では, 今の動きに合う案内 (usage) だけを返す
 *
 * @param stage - ML-Studio とのやり取り (onStageChange と nextStage)
 * @param usage - 次の段階での使い方の案内
 */
export function nextStepText(
  stage: Pick<StageValue, 'onStageChange' | 'nextStage'>,
  usage: string,
): string {
  // ML-Studio が nextStage を渡していない (undefined) 状態は, 後ろに要る段階が無い (null) と分ける
  if (stage.onStageChange === undefined || stage.nextStage === undefined) return usage
  if (stage.nextStage === null) return `次にすること: この後に必要な段階はありません。${usage}`
  return `次にすること: ${STAGE_NAMES[stage.nextStage]}の段階へ進みます。${usage}`
}

/** 文字列を段階の鍵に絞る (知らない鍵は null) */
export function asStageKey(value: string | null | undefined): StageKey | null {
  return value != null && Object.hasOwn(STAGE_NAMES, value) ? (value as StageKey) : null
}

/** ルートの部品が受け取った, ML-Studio とのやり取り (単独では選びを持たず, 通知はどこにも届かない) */
export interface StageValue {
  /** ML-Studio で選んだ問題の識別子 (null は選んでいない) */
  project: string | null
  /** 保存場所の問題の設定に記録されたプロジェクトを登録したときに, その識別子で呼ぶ */
  onProjectChange: (project: string | null) => void
  /** ML-Studio に載せたか (アプリの名前とライトモードとダークモードの切り替えを出さない) */
  embedded: boolean
  /** 段階をまたいで移ってほしいときに呼ぶ (単独では無い) */
  onStageChange?: (stage: StageKey) => void
  /** 次の段階の行き先 (null は後ろに要る段階が無い. 単独では無い) */
  nextStage?: StageKey | null
  /** 段階の物が変わったときに呼ぶ (単独では何もしない) */
  onProgressChange: () => void
  /** ML-Studio で選んだ段の名前 (段に分けた問題で段を選んだときだけ. 他は null か無し) */
  part?: string | null
}

export const StageContext = createContext<StageValue>({
  project: null,
  onProjectChange: () => {},
  embedded: false,
  onProgressChange: () => {},
})

/** ルートの部品が受け取った, ML-Studio とのやり取りを使う */
export function useStage(): StageValue {
  return useContext(StageContext)
}

/**
 * 画面の主なボタンの見た目. ML-Studio の下で問題を選んでいる間は, 次にすることのバーが緑の
 * ボタンを持つので, 画面の主なボタンはほかの操作 (secondary) にする (緑のボタンは 1 画面に 1 つ)
 */
export function useMainVariant(): 'primary' | 'secondary' {
  const { embedded, project } = useStage()
  return embedded && project !== null ? 'secondary' : 'primary'
}

/**
 * problem.yaml の場所から, 問題の設定の識別子 (親のディレクトリの名前) を取る
 *
 * @param path - problem.yaml の場所 (区切りは `/` か `\`)
 */
export function problemIdOf(path: string): string | null {
  const parts = path.split(/[\\/]/).filter((part) => part !== '')
  return parts.length >= 2 ? (parts[parts.length - 2] ?? null) : null
}

/**
 * キーの押された所が部品の外 (ML-Studio の上部のバーなど) かを返す
 *
 * 部品の範囲はルートの部品が付ける `data-stage-root` の中. どこにも focus が無い (body) ときは
 * 部品の中として扱う
 *
 * @param target - キーの event の target
 */
export function outsideStage(target: EventTarget | null): boolean {
  if (!(target instanceof Element)) return false
  if (target === document.body || target === document.documentElement) return false
  return target.closest('[data-stage-root]') === null
}
