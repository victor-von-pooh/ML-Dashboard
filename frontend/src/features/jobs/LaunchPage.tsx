import clsx from 'clsx'
import {
  CheckCircle2,
  Info,
  Layers,
  Loader2,
  PackageCheck,
  PackageX,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
  Trash2,
  TriangleAlert,
  XCircle,
} from 'lucide-react'
import { type ReactNode, useCallback, useEffect, useId, useMemo, useRef, useState } from 'react'
import { Link, useNavigate, useParams, useSearchParams } from 'react-router'

import { encodeRunId, isCopyRefused, type RelaunchPlan, type Requirement } from '../../api/client'
import {
  useBatches,
  useCarried,
  useConfig,
  useCreateBatch,
  useCreateJob,
  useModelSpecs,
  useOwnsProject,
  useProject,
  useReadiness,
  useRecheckReadiness,
  useRecheckRequirements,
  useRelaunch,
  usePublicModels,
  useRequiresStatus,
  useRun,
  useValidateConfig,
} from '../../api/hooks'
import { ConfigKeyName } from '../../components/ConfigKeyCell'
import { Button, Card, ErrorBox, Fold, PageHeader, Spinner, StageCrumbs } from '../../components/ui'
import { configValueText } from '../../lib/configNames'
import { formatDateTime } from '../../lib/format'
import { reshapeHint } from '../../lib/readiness'
import { describeMissing } from '../../lib/requirements'
import { changedYamlKeys, deleteYamlValue, getYamlValue, setYamlValue } from '../../lib/yamlEdit'
import { chosenCandidates } from '../../lib/batches'
import { configForScript } from '../../lib/scripts'
import { clearDraft, readDraft, useDraftWriter, writeDraft } from '../../lib/draft'
import { STAGE_NAMES, useStage } from '../../lib/stage'
import { FirstUseNotice, RequirementCard } from '../requirements/RequirementCard'
import { ActiveBatchNotice, CandidatePicker, MIN_CANDIDATES } from './CandidatePicker'
import { CarriedCard } from './CarriedCard'
import { moveEdits, writeCarried } from './carriedText'
import { ConfigForm } from './ConfigForm'
import { type AutoFilledMonitor, useMonitorAutoFill } from './useMonitorAutoFill'
import { EnvironmentPanel } from './EnvironmentFirst'
import { SleepNotice } from './KeepAwake'
import {
  carriedOffOf,
  draftPlaceOf,
  editedDraftOf,
  isCarriedOff,
  isLaunchDraft,
  rememberLaunch,
} from './launchDraft'
import { NumbersCard } from './NumbersCard'
import { PlaceCard } from './PlaceCard'
import { PublicModelNotice } from './PublicModelNotice'
import { RunningJobs } from './RunningJobs'
import { useColabPlace } from './useColabPlace'
import { useOtherRunningJobs, useRunningJobsOf } from './useRunningJobsOf'
import { useEnvironmentFirst } from './useEnvironmentFirst'
import { launchWaitReason } from './launchWait'
import { useShortPath } from '../../lib/useShortPath'

// 実験の config の中身 (プロジェクトの experiment の config の一覧に無いもの) を
// 選んでいることを表す, config の選択の値
const RUN_CONFIG = 'run:'

/**
 * 学習を起動する画面. URL に ?run=<実験の ID> があれば, その実験の起動のしかた
 * (source.yaml) を入れた状態で開く
 */
export function LaunchPage() {
  const { projectId = '' } = useParams()
  const [params] = useSearchParams()
  const runId = params.get('run') || null
  const plan = useRelaunch(projectId, runId)

  // 実験の詳細で読んだ古い結果で始めないように, 開いてから読み直すまで待つ
  if (runId !== null && !plan.isFetchedAfterMount) return <LaunchLoading projectId={projectId} />
  // 実験の設定を読めない場合も, 理由を出して空の画面で起動できるようにする.
  // 別の実験から開き直したら, 選んだものと書き換えた中身を作り直す
  const key = `${projectId}:${runId ?? ''}`
  return (
    <DraftGate key={key} projectId={projectId} place={draftPlaceOf(projectId, runId)}>
      <LaunchForm
        projectId={projectId}
        runId={runId}
        plan={plan.data ?? null}
        planError={plan.error}
      />
    </DraftGate>
  )
}

/** 画面の見出し */
const LAUNCH_TITLE = '学習を起動'

/** 学習の起動の画面のパンくず (段階の頭とプロジェクト) */
function LaunchCrumbs({ projectId, name }: { projectId: string; name?: string }) {
  return <StageCrumbs links={[{ to: `/projects/${projectId}`, label: name ?? projectId }]} />
}

/** 読み込み中の学習の起動の画面 (見出しが現れるまで h1 の無い間を作らない) */
function LaunchLoading({ projectId }: { projectId: string }) {
  return (
    <>
      <PageHeader breadcrumb={<LaunchCrumbs projectId={projectId} />} title={LAUNCH_TITLE} />
      <Spinner />
    </>
  )
}

/**
 * 下書きがあれば, プロジェクトの config の一覧を読み直すまで待つ (少し前に読んだ一覧では,
 * 消えた config をあるものと取り違えるため). 下書きが無ければ待たない
 */
function DraftGate({
  projectId,
  place,
  children,
}: {
  projectId: string
  place: string
  children: ReactNode
}) {
  // 開いたときに決め, 開いた後に書いた下書きで待ち直さない
  const [hasDraft] = useState(() => readDraft(place, isLaunchDraft) !== null)
  const project = useProject(projectId, hasDraft)
  if (hasDraft && !project.isFetchedAfterMount) return <LaunchLoading projectId={projectId} />
  return children
}

/** config とスクリプトを選び, 必要なら書き換えて学習を起動するフォーム */
function LaunchForm({
  projectId,
  runId,
  plan: initialPlan,
  planError,
}: {
  projectId: string
  runId: string | null
  plan: RelaunchPlan | null
  planError: Error | null
}) {
  const short = useShortPath()
  // 開いたときの結果に固定し, 後から読み直した結果で選んだものを変えない
  const [plan] = useState(initialPlan)
  const project = useProject(projectId)
  const navigate = useNavigate()
  const scriptId = useId()
  const configId = useId()
  const editorId = useId()
  const requiresNoticeId = useId()
  const shapeNoticeId = useId()

  // 実験から開いた場合は, その実験のスクリプトと config を最初に選択
  const fromRun = plan !== null && plan.reason == null ? plan : null
  const runText = fromRun?.config_text ?? ''
  // 前に開いたときの保存していない書き換え (あれば戻す)
  const { project: chosenProblem, onStageChange } = useStage()
  const draftPlace = draftPlaceOf(projectId, runId)
  const [saved] = useState(() => readDraft(draftPlace, isLaunchDraft))
  // 下書きの元の中身を読めなければ, 書き換えたかが分からないので戻さない. 理由と下書きの中身と
  // 捨てるボタンだけを出す. 実験の中身を選んだ下書きは実験の設定を読めないとき, それ以外は
  // config が開いたときの一覧に無く, 実験から開いた config でもないとき
  const missing =
    saved === null
      ? false
      : saved.value.configPath === RUN_CONFIG
        ? fromRun === null
        : project.data !== undefined &&
          saved.value.configPath !== fromRun?.config_path &&
          !project.data.experiment_configs.includes(saved.value.configPath)
  // 書き換えずに始めた学習から戻すときは, 選んだものだけが入っている (中身は今のファイルを読む)
  const reopened = missing ? null : saved
  const [restored, setRestored] = useState(() => editedDraftOf(reopened))
  // 戻さなかった下書き. 捨てるまで残す (書き換えた間だけ新しい下書きで置き換え, 元に戻すと
  // 保存し直す)
  const [stale, setStale] = useState(() => (missing ? editedDraftOf(saved) : null))
  // ② 調整する欄 (スクリプト, config, フォーム, 候補) を囲む要素 (たたんだ欄を開くため)
  const adjustRef = useRef<HTMLDivElement>(null)
  const [script, setScript] = useState<string | null>(
    reopened ? reopened.value.script : (fromRun?.script ?? null),
  )
  const [chosenPath, setChosenPath] = useState<string | null>(
    reopened ? reopened.value.configPath : fromRun ? (fromRun.config_path ?? RUN_CONFIG) : null,
  )
  // 書き換えた中身は, どの config を書き換えたかと組で保存
  // 実験の上書き (overrides) を重ねた中身は, 選んだ config を書き換えたものとして扱う
  const [draft, setDraft] = useState<{ path: string | null; text: string } | null>(
    restored
      ? { path: restored.value.configPath, text: restored.value.text }
      : fromRun?.config_path && (reopened === null || reopened.value.asRun)
        ? { path: fromRun.config_path, text: runText }
        : null,
  )
  const validate = useValidateConfig(projectId)
  const create = useCreateJob(projectId)
  const createBatch = useCreateBatch(projectId)
  const batches = useBatches()
  // 選んだモデルの定義の候補 (選んだ順). どのスクリプトと default で選んだかと組で保存
  const [chosen, setChosen] = useState<{ key: string; paths: string[] }>({ key: '', paths: [] })
  // 監視する指標をユーザーが空にしたか (フォームは config ごとに作り直すので, ここで持つ)
  const [monitorCleared, setMonitorCleared] = useState(false)

  // 最初はプロジェクトの train.py と既定の experiment の config を選択
  const scripts = project.data?.scripts ?? []
  const configs = project.data?.experiment_configs ?? []
  const autoScript = (scripts.includes('train.py') ? 'train.py' : scripts[0]) ?? ''
  const selectedScript = script ?? autoScript
  // スクリプトに対応する config (train_hf.py なら hf.yaml), 次に train.yaml,
  // どちらも無い場合は examples/ の外の最初の config を選択
  const autoConfig =
    configForScript(selectedScript, configs) ??
    configs.find((path) => path === 'configs/experiment/train.yaml') ??
    configs.find((path) => !path.includes('/examples/')) ??
    configs[0] ??
    null
  const configPath = chosenPath ?? autoConfig
  // 実験の config の中身を選んでいる間は, プロジェクトのファイルを読まない
  const usingRunConfig = fromRun !== null && configPath === RUN_CONFIG
  const filePath = usingRunConfig ? null : configPath
  const config = useConfig(projectId, filePath)
  // 前の問題で選んだモデルを学習した設定. 実験の設定でもう一度起動するときと, 初めに選ばれる
  // ファイルと違うものを自分で選んだときは, 選んだものの値を使うので入れない
  const carriedPath =
    runId === null && filePath !== null && filePath === autoConfig && selectedScript !== ''
      ? filePath
      : null
  const carried = useCarried(projectId, carriedPath, selectedScript)
  // 読み直しに失敗したときは, 前に読んだ値も使わない (入れていないと知らせるため)
  const carriedError = carriedPath === null ? null : carried.error
  const carriedSettings =
    carriedPath === null || carriedError !== null ? null : (carried.data ?? null)
  // テンプレートの値に戻したら, 開き直しても入れ直さない
  const [carriedOff, setCarriedOff] = useState(
    () => readDraft(carriedOffOf(projectId), isCarriedOff) !== null,
  )
  // 起動の前の確認は, 実験のスクリプトのままなら実験が元にした default で行う
  const defaultConfig =
    fromRun?.default_config && selectedScript === fromRun.script
      ? fromRun.default_config
      : undefined

  // 選んだ config を書き換えていればその中身, いなければ読み込んだ中身に前の問題の設定を
  // 入れたもの. 元と同じ中身に戻した場合は書き換えていないものとして扱い
  const fileText = usingRunConfig ? runText : (config.data?.text ?? '')
  const carriedText = useMemo(
    () => writeCarried(fileText, carriedSettings?.entries ?? []),
    [fileText, carriedSettings],
  )
  const original = carriedOff ? fileText : carriedText
  // 式を組み立てて学習した実験から開いたときは, 数を変える欄を画面の始めに出す
  const run = useRun(projectId, runId ?? '', fromRun !== null)
  const composedRun = run.data?.config.compose != null ? run.data : null
  // 読み込みの間は, 元の中身が分からないので書き換えていないものとして扱い. 前の問題の設定は,
  // 問題の答えを変えると入れられるかが変わるので, 開いてから読み直すまで待つ
  const loadingCarried = carriedPath !== null && !carried.isFetchedAfterMount
  const knownOriginal = usingRunConfig || (config.data !== undefined && !loadingCarried)
  const edited =
    draft !== null && draft.path === configPath && knownOriginal && draft.text !== original
  const text = draft !== null && draft.path === configPath ? draft.text : original
  // ファイルのままの設定で始めるのでなければ, 画面の中身を渡す
  const sendsText = !filePath || (config.data !== undefined && text !== fileText)
  const loadingConfig = (filePath !== null && config.isPending) || loadingCarried
  // 実験に写したモデルの定義を使う間 (model.spec がコピーを指す間) だけ, その通知と
  // 今の定義に戻すボタンを出す
  const copySpec = fromRun?.model_spec ?? null
  const usingCopy = copySpec !== null && getYamlValue(text, 'model.spec') === copySpec

  // config の requires に書いた機能が足りなければ, 開始のボタンを止めて次の一手を出す
  // (起動の API も同じ決まりで止めるので, 確かめる前に押しても学習は始まらない)
  const requires = useRequiresStatus(
    projectId,
    text,
    selectedScript,
    defaultConfig,
    !loadingConfig && !config.error,
  )
  // 手元に無い公開のモデルのダウンロードと, 推論パッケージが使う容量を, 始める前に伝える
  const publicModels = usePublicModels(
    projectId,
    text,
    selectedScript,
    defaultConfig,
    !loadingConfig && !config.error,
  )
  const recheck = useRecheckRequirements(projectId)
  // 学習に使う環境 (プロジェクトの .venv) が無いか足りなければ, 開始の前に作る
  const environment = useEnvironmentFirst(projectId)
  // 列の予測で, 使う定義の形がデータセットと合わない所 (学習の準備と同じ結果).
  // 準備が確かめるのは default の定義なので, config が同じ定義を使うときだけ出す
  const readiness = useReadiness(projectId)
  const recheckReadiness = useRecheckReadiness(projectId)
  const ownsProject = useOwnsProject(projectId) === true
  const configSpec = getYamlValue(text, 'model.spec')
  const shapeFindings =
    configSpec == null || configSpec === readiness.data?.model_spec?.value
      ? (readiness.data?.model_shape?.findings ?? [])
      : []
  const missingRequirements = requires.data?.missing ?? []
  const requiresError = requires.data?.error ?? null
  // 学習する場所. Colab では Colab の計算機に環境を作るので, この PC の環境は確認しない
  const placeState = useColabPlace({
    projectId,
    text,
    script: selectedScript,
    defaultConfig,
    loading: loadingConfig,
    unreadable: config.error !== null,
  })
  const onColab = placeState.onColab
  // 環境を作る場合は, 足りない機能もその中で入れるので止めない (入らなければ起動の API が断る).
  // できている環境に入れる場合は, 既定の学習の設定に書いた機能だけを入れるので, 書き換えた
  // 中身だけにある機能が足りなければ止める. 環境を確認し終えるまでは決めない (開いた直後だけ
  // 「開始できません」と出て消えるため. その間はボタンを止めて, 確認していることを出す)
  const createsFirst = environment.state.needed && environment.state.creates
  const installed = environment.state.needed ? (readiness.data?.requires ?? []) : []
  const installsLater =
    onColab ||
    createsFirst ||
    environment.loading ||
    missingRequirements.every((item) => installed.includes(item.name))
  const blockedByRequires =
    (!installsLater && missingRequirements.length > 0) ||
    ((onColab || !createsFirst) && requiresError !== null)
  // 環境のジョブの間と, 環境が必要かを読む前は始めない (Colab でも, 環境のジョブの間は起動の API が断る)
  const waitingEnvironment = environment.busy || (!onColab && environment.loading)
  // 書き換えた中身の requires をまだ確かめていない間は, ボタンを止めず通知だけ出す.
  // 欄に打った直後にボタンを押すと, 欄から離れた瞬間に再確認が始まり, ボタンを止めると
  // 押した 1 回目が失われるため (足りない機能があれば起動の API が断る)
  const requiresPending = requires.pending

  // 書き換えた中身を下書きに残す (ML-Studio の画面の中で段階を移るなど, 確認なしに外されても戻せるように).
  // 元の中身を読む間と読めない間は, 書き換えたかが分からないので触らない
  const knownEdited = knownOriginal
  // 実験から開いたときに重ねた上書きのままなら, ユーザーの書きかけではないので残さない
  const untouched =
    fromRun?.config_path != null &&
    draft !== null &&
    draft.path === fromRun.config_path &&
    draft.text === runText
  // 問題の設定から自動で入れた監視する指標と, 入れた直後の config の中身. only は, ほかに
  // 書き換えが無い中身に入れたか
  const [autoFilled, setAutoFilled] = useState<
    (AutoFilledMonitor & { text: string; only: boolean }) | null
  >(null)
  // 自動で入れただけの中身も残さない (開き直すと, 今のファイルの中身にもう一度入るため)
  const onlyFilled = autoFilled !== null && autoFilled.only && autoFilled.text === text
  // ユーザーの書き換え (下書きに残すもの)
  const ownEdit = edited && !untouched && !onlyFilled && configPath !== null
  const discardDraft = useDraftWriter(
    draftPlace,
    ownEdit
      ? { script, configPath, text }
      : stale !== null
        ? undefined
        : knownEdited || configPath === null
          ? null
          : undefined,
    chosenProblem,
  )
  // 書き換えを捨てて下書きを消す (戻さなかった下書きは, 捨てるボタンを押すまで残す)
  const dropDraft = () => {
    if (stale === null) discardDraft()
  }
  // 戻さなかった下書きがありユーザーの書き換えが無ければ (開いたとき, 書き換えを元に戻したか
  // 捨てたとき), まだ書いていない書き換えを捨て, 戻さなかった下書きを書いた時刻のまま保存し直す
  const keepStale = stale !== null && !ownEdit
  const discardRef = useRef(discardDraft)
  useEffect(() => {
    discardRef.current = discardDraft
  })
  useEffect(() => {
    if (!keepStale || stale === null) return
    discardRef.current()
    writeDraft(draftPlace, stale.value, stale.time)
  }, [keepStale, stale, draftPlace])

  // 書き換えたまま再読み込みやタブを閉じる場合はブラウザで確認
  useEffect(() => {
    if (!edited) return
    const warn = (event: BeforeUnloadEvent) => {
      event.preventDefault()
      // 古いブラウザでは returnValue の設定も必要
      event.returnValue = ''
    }
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [edited])

  // 自動で入れた監視する指標のうち, まだ config の中身に書いていないもの
  const autoFillPending = useRef<AutoFilledMonitor | null>(null)
  const onMonitorAutoFilled = useCallback((fill: AutoFilledMonitor) => {
    autoFillPending.current = fill
  }, [])

  // フォームにエラーのある欄 (読めない値, 範囲の外) があれば開始しない. その欄の
  // 値は YAML に書き込んでいないので, 開始すると前の値で学習してしまうため
  const formRef = useRef<HTMLDivElement>(null)
  const numbersRef = useRef<HTMLDivElement>(null)
  const [formError, setFormError] = useState<string | null>(null)

  const selectConfig = (path: string) => {
    setFormError(null)
    if (edited && !window.confirm('書き換えた内容を捨てて、別の学習の設定に切り替えますか')) return
    setChosenPath(path)
    setDraft(null)
    // 前の config に自動で入れた指標の記録は, 新しい config の中身と比べられないので捨てる
    setAutoFilled(null)
    // 捨てた書き換えは, 新しい config を読む間に外されても下書きに残さない
    dropDraft()
    setRestored(null)
    validate.reset()
  }

  // スクリプトを替えたら, 対応する experiment の config があれば合わせて選択
  // 書き換えた内容を捨てない場合は, スクリプトも替えずにそのまま
  const selectScript = (next: string) => {
    setFormError(null)
    const matched = configForScript(next, configs)
    const switching = matched !== undefined && matched !== configPath
    if (
      switching &&
      edited &&
      !window.confirm(
        `書き換えた内容を捨てて、${next} と ${matched.replace('configs/experiment/', '')} に切り替えますか`,
      )
    )
      return
    setScript(next)
    validate.reset()
    if (switching) {
      setChosenPath(matched)
      setDraft(null)
      setAutoFilled(null)
      dropDraft()
      setRestored(null)
    }
  }

  const editText = (value: string) => {
    // 問題の設定の監視する指標を自動で入れた直後の書き換えなら, その中身を記録する
    // (それ以外を書き換えていない間は, 要約に「書き換えた」でなく入れた指標を出すため)
    const fill = autoFillPending.current
    autoFillPending.current = null
    setAutoFilled(fill ? { ...fill, text: value, only: !ownEdit } : (current) => current)
    setFormError(null)
    setDraft({ path: configPath, text: value })
    validate.reset()
  }

  // 前の問題の設定を, テンプレートの値に戻すか入れ直す. ユーザーが書き換えた項目はそのまま残す
  const toggleCarried = () => {
    const next = carriedOff ? carriedText : fileText
    const moved = moveEdits(text, original, next)
    if (moved === null) {
      setFormError('学習の設定の中身を読めません。直してから、もう一度押してください。')
      return
    }
    setFormError(null)
    setDraft(moved === next ? null : { path: configPath, text: moved })
    setAutoFilled((current) => (current?.text === text ? { ...current, text: moved } : current))
    if (carriedOff) clearDraft(carriedOffOf(projectId))
    else writeDraft(carriedOffOf(projectId), true)
    setCarriedOff(!carriedOff)
    validate.reset()
  }

  // 問題の設定の監視する指標を, 「調整する」をたたんだままでも開いたときに入れる.
  // 実験の設定でもう一度起動する場合は, その実験と同じ値で学習するために入れない.
  // ユーザーが指標を空にした後は, config を選び直しても入れ直さない
  const textRef = useRef(text)
  useEffect(() => {
    textRef.current = text
  })
  useMonitorAutoFill({
    projectId,
    projectPath: project.data?.path ?? '',
    script: selectedScript,
    text,
    enabled:
      fromRun === null &&
      !monitorCleared &&
      project.data !== undefined &&
      selectedScript !== '' &&
      // 前に読んだ中身を読み直す間に入れると, 古い中身に書き込んでしまう
      !config.isFetching &&
      !carried.isFetching &&
      knownEdited,
    resetKey: `${selectedScript}:${configPath ?? 'none'}`,
    onFill: (fill, write) => {
      try {
        autoFillPending.current = fill
        editText(write(textRef.current))
      } catch {
        // 読めない YAML には書き込まない (フォームの欄でエラーを出す)
        autoFillPending.current = null
      }
    },
  })

  // 起動する config (書き換えた中身か, プロジェクトのファイル)
  // スクリプトか default を替えたら, 候補は選び直す (候補の欄を出すかも変わるため)
  const candidateKey = `${selectedScript}:${defaultConfig ?? ''}`
  // 選んだ後に一覧から消えたか選べなくなった定義は外す
  const specs = useModelSpecs(projectId, selectedScript, defaultConfig)
  const chosenSpecs = chosenCandidates(chosen, candidateKey, specs.data?.specs ?? [])
  const usingCandidates = chosenSpecs.length >= MIN_CANDIDATES
  const activeBatchId = useId()
  const singleNoteId = useId()
  const waitReasonId = useId()
  const sharingId = useId()
  const setChosenSpecs = (paths: string[]) => setChosen({ key: candidateKey, paths })

  // ② 調整する欄のたたんだ行に出す, 既定から変えた項目の数. スクリプトと config の選び,
  // config の中身で値を変えた項目 (問題の設定から自動で入れた監視する指標は除く), 候補の選び
  const changedConfigKeys = useMemo(() => {
    if (!edited) return 0
    const keys = changedYamlKeys(original, text)
    if (keys === null) return 1
    if (autoFilled === null) return keys.length
    const filled = changedYamlKeys(original, autoFilled.text) ?? []
    const afterFill = changedYamlKeys(autoFilled.text, text) ?? []
    return keys.filter((key) => !filled.includes(key) || afterFill.includes(key)).length
  }, [edited, original, text, autoFilled])
  const changeCount =
    (selectedScript !== autoScript ? 1 : 0) +
    (configPath !== autoConfig ? 1 : 0) +
    changedConfigKeys +
    (chosenSpecs.length > 0 ? 1 : 0)
  const untouchedSummary = original === fileText ? '既定のまま' : '前の問題の設定のまま'
  const adjustSummary = changeCount === 0 ? untouchedSummary : `${changeCount} 項目を変えた`

  const launchBody = sendsText
    ? { script: selectedScript, config_text: text, default_config: defaultConfig }
    : { script: selectedScript, config_path: filePath, default_config: defaultConfig }

  // 1 つだけ学習するときは, 学習する場所も渡す
  const jobBody = {
    ...launchBody,
    place: placeState.place,
    gpu: placeState.gpu,
    confirmed_places: placeState.confirmedPlaces,
  }

  // フォームにエラーのある欄があれば, 知らせて止める (使えない欄は除く)
  const formInvalid = () => {
    const invalid = [numbersRef.current, formRef.current]
      .map((form) => form?.querySelector<HTMLElement>('[aria-invalid="true"]:not(:disabled)'))
      .find((field) => field != null)
    if (invalid) {
      setFormError('フォームにエラーのある欄があります。直してから開始してください。')
      // 式の中の数の欄は, たたむ欄の中にあることがある
      const details = invalid.closest('details')
      if (details) details.open = true
      // たたんだ「調整する」の中の欄には移れないので, 先に開いてから移る
      // 欄を隠しているたたむ欄 (中身の id を aria-controls で指すボタン) を探す
      const panel = invalid.closest<HTMLElement>('[hidden]')
      const toggle = panel
        ? Array.from(
            adjustRef.current?.querySelectorAll<HTMLButtonElement>('button[aria-controls]') ?? [],
          ).find((button) => button.getAttribute('aria-controls') === panel.id)
        : undefined
      if (toggle) {
        toggle.click()
        setTimeout(() => invalid.focus(), 0)
      } else {
        invalid.focus()
      }
      return true
    }
    setFormError(null)
    return false
  }

  // 外されたか (外された後の応答で, ML-Studio のパスを動かさないため)
  const mounted = useRef(true)
  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
    }
  }, [])
  // 起動を押した時点で下書きを除け (応答の前に外されても, 起動した中身を書きかけとして
  // 戻さないため), 起動できなかったら保存し直す. 外された後の応答でも保存し直せるように,
  // 呼び出しごとの callback でなく promise で待つ
  const startWith = <T,>(run: () => Promise<T>, done: (result: T) => void) => {
    if (formInvalid()) return
    const kept = ownEdit ? { script, configPath, text } : null
    // 戻さなかった下書きは, 書き換えで置き換えていなければ残す
    if (kept !== null) discardDraft()
    else dropDraft()
    run().then(
      (result) => {
        if (mounted.current) done(result)
      },
      () => {
        if (kept !== null) writeDraft(draftPlace, kept)
      },
    )
  }

  // 環境が要れば, 中身を環境のジョブに預けてサーバーが起動する (画面を離れても始まる).
  // Colab では環境も Colab の計算機に作るので, そのまま起動する
  const launch = (asIs = false) => {
    startWith(
      () =>
        onColab
          ? create.mutateAsync(jobBody).then(
              (job) => {
                placeState.forget()
                // 実験ができる前に失敗したら, 失敗の理由の欄からこの画面に戻せるように残す
                if (configPath !== null) {
                  const own = ownEdit ? text : null
                  const asRun = untouched
                  rememberLaunch(job.id, { runId, script, configPath, text: own, asRun })
                }
                return job.id
              },
              (error: unknown) => {
                // 確認した後に送るものが増えて断られることがあるので, 一覧を読み直す
                placeState.recheckPlan()
                throw error
              },
            )
          : environment.launch(
              () => create.mutateAsync(jobBody).then((job) => job.id),
              { then_job: jobBody },
              asIs,
            ),
      (id) => void navigate(`/jobs/${id}`),
    )
  }

  // 選んだ候補を, 同じスクリプトと config で順に学習する
  const launchCandidates = (asIs = false) => {
    const body = { ...launchBody, specs: chosenSpecs }
    startWith(
      () =>
        environment.launch(
          () => createBatch.mutateAsync(body).then((batch) => batch.id),
          { then_batch: body },
          asIs,
        ),
      () => void navigate('/jobs'),
    )
  }
  const activeBatch = batches.data?.find(
    (batch) => batch.project_id === projectId && !batch.finished,
  )
  // 動いている学習があれば, 開始のボタンを止める (もう一度押すと同じ学習が同時に始まるため)
  const runningJobs = useRunningJobsOf(projectId)
  // ほかのプロジェクトの学習が動いていれば, GPU とメモリを取り合うことを開始のボタンの下で伝える
  // (同じプロジェクトの学習が動いている間は開始のボタンを止めるので出さない)
  const otherJobs = useOtherRunningJobs(projectId).filter((job) => job.place === placeState.place)
  const sharing = runningJobs.length === 0 ? otherJobs.length : 0
  // 環境のジョブの進み具合と学習を始めている途中は, 環境のパネルが出す
  const environmentShown =
    environment.state.job?.status === 'running' ||
    environment.state.pending ||
    environment.state.ours
  // 開始のボタンを押せない間に, 何を待っているかをボタンのすぐ下に出す
  const waitReason = launchWaitReason({
    running: runningJobs.length > 0,
    checkingEnvironment: !onColab && environment.loading,
    recheckingEnvironment: !onColab && environment.busy && !environmentShown,
    // この PC では, 環境のジョブの進み具合を環境のパネルが出す
    buildingEnvironment: onColab && environment.busy,
    loadingConfig,
    colab: placeState.waitReason,
  })

  if (project.isPending) return <LaunchLoading projectId={projectId} />
  if (project.error) {
    return (
      <>
        <PageHeader
          breadcrumb={<LaunchCrumbs projectId={projectId} />}
          title="プロジェクトを開けません"
        />
        <ErrorBox error={project.error} live={false} />
      </>
    )
  }

  return (
    <>
      <PageHeader
        breadcrumb={<LaunchCrumbs projectId={projectId} name={project.data.name} />}
        title={LAUNCH_TITLE}
        subtitle="学習する場所と設定を選んで、プロジェクトの学習のスクリプトを動かします"
        actions={
          <Link
            to={`/projects/${projectId}/requirements`}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-line bg-surface px-3 text-sm font-medium hover:bg-surface-2"
          >
            <PackageCheck className="size-4" aria-hidden />
            追加の依存
          </Link>
        }
      />

      <RunningJobs projectId={projectId} className="mb-4" />

      {activeBatch && <ActiveBatchNotice id={activeBatchId} batch={activeBatch} />}

      {keepStale && (
        <div className="mb-4 flex flex-wrap items-center gap-3 rounded-xl border border-line bg-surface px-4 py-3 text-sm">
          <TriangleAlert className="size-4 shrink-0 text-warning-text" aria-hidden />
          <span role="status" className="min-w-0 flex-1">
            {stale.value.configPath === RUN_CONFIG ? (
              <>実験 {runId} の設定を読めません。</>
            ) : (
              <>
                下書きの学習の設定 (
                <span className="font-mono break-all">{stale.value.configPath}</span>)
                がありません。{' '}
              </>
            )}
            学習の設定を書き換えたかどうかが分からないので、下書きは戻していません (
            <span className="tabular-nums">{formatDateTime(stale.time)}</span>)
          </span>
          <Button
            variant="secondary"
            icon={Trash2}
            onClick={() => {
              discardDraft()
              setStale(null)
              // 押したボタンごと通知が消えるので, config の欄に移る
              document.getElementById(configId)?.focus()
            }}
          >
            下書きを捨てる
          </Button>
          {/* 戻さない中身も, 読むだけで見て写せるようにする */}
          <details className="w-full">
            <summary className="cursor-pointer text-xs text-ink-2">下書きの中身を見る</summary>
            <textarea
              readOnly
              aria-label="下書きの中身"
              value={stale.value.text}
              rows={Math.min(12, stale.value.text.split('\n').length + 1)}
              className="mt-2 w-full rounded-lg border border-line bg-bg p-2 font-mono text-xs"
            />
          </details>
        </div>
      )}

      {restored && (
        <div className="mb-4 flex flex-wrap items-center gap-3 rounded-xl border border-line bg-surface px-4 py-3 text-sm">
          <Info className="size-4 shrink-0 text-accent" aria-hidden />
          <span role="status" className="min-w-0 flex-1">
            保存していない書き換えを下書きから戻しました (
            <span className="tabular-nums">{formatDateTime(restored.time)}</span>)
          </span>
          <Button
            variant="secondary"
            icon={RotateCcw}
            onClick={() => {
              // 選んだ config の元の中身 (実験から開いた場合は実験の設定) に戻す
              discardDraft()
              setDraft(
                fromRun?.config_path && configPath === fromRun.config_path
                  ? { path: fromRun.config_path, text: runText }
                  : null,
              )
              setRestored(null)
              validate.reset()
            }}
          >
            下書きを捨てる
          </Button>
        </div>
      )}

      {runId !== null && (
        <RunSourceNotice
          projectId={projectId}
          runId={runId}
          plan={plan}
          error={planError}
          defaultConfig={defaultConfig}
          copyNote={usingCopy ? (fromRun?.model_spec_note ?? null) : null}
          copyRefused={usingCopy && isCopyRefused(create.error)}
          onRestoreSpec={() => {
            // model.spec だけを今の定義 (戻す値が無ければ default の値) に戻す
            const original = fromRun?.model_spec_original ?? null
            // コピーを使えなかった起動のエラーも消す (今の定義で起動し直すため)
            create.reset()
            editText(
              original === null
                ? deleteYamlValue(text, 'model.spec')
                : setYamlValue(text, 'model.spec', original),
            )
          }}
        />
      )}

      {composedRun && (
        <div ref={numbersRef}>
          <NumbersCard
            // 学習の設定を選び直したら, 書きかけの字とエラーも作り直す
            key={`${selectedScript}:${configPath ?? 'none'}`}
            projectId={projectId}
            script={selectedScript}
            place={placeState.place}
            defaultConfig={defaultConfig}
            text={text}
            run={composedRun}
            onChange={editText}
          />
        </div>
      )}

      <LaunchSummary
        script={selectedScript}
        configPath={usingRunConfig ? null : configPath}
        runId={usingRunConfig ? runId : null}
        spec={getYamlValue(text, 'model.spec')}
        defaultSpec={specs.data?.default_spec ?? null}
        edited={edited}
        autoFilled={edited && autoFilled?.text === text ? autoFilled : null}
      />

      <CarriedCard
        settings={carriedSettings}
        error={carriedError}
        text={text}
        off={carriedOff}
        onToggle={toggleCarried}
      />

      <PlaceCard
        // 環境ができるとこの PC で学習が始まるので, それを待つ間も選び直せなくする
        starting={
          create.isPending ||
          environment.state.ours ||
          (environment.state.launches && environment.busy)
        }
        state={{
          ...placeState,
          setPlace: (next) => {
            // 前の場所で確認した結果を, 選び直した場所の結果と取り違えないため
            validate.reset()
            create.reset()
            placeState.setPlace(next)
          },
        }}
      />

      <div className="mb-4 space-y-4">
        {shapeFindings.length > 0 && (
          <ShapeNotice
            id={shapeNoticeId}
            findings={shapeFindings}
            onRecheck={() => recheckReadiness.mutate()}
            rechecking={recheckReadiness.isPending || readiness.isFetching}
            inStudio={onStageChange !== undefined}
            onModelStage={onStageChange && ownsProject ? () => onStageChange('model') : undefined}
          />
        )}
        <RequiresNotice
          id={requiresNoticeId}
          projectId={projectId}
          requires={requires.data?.requires ?? []}
          // 環境を作る場合は, 足りない機能もその中で入れるので止める通知を出さない
          missing={installsLater ? [] : missingRequirements}
          error={requiresError}
          unknown={requires.data?.unknown ?? []}
          checkError={onColab ? null : (requires.data?.check_error ?? null)}
          onRecheck={() => recheck.mutate()}
          rechecking={recheck.isPending || requires.isFetching}
          pending={requiresPending}
          requestError={requires.error ?? recheck.error ?? null}
        />
      </div>

      {/* ① 起動の前の確認と学習の開始 */}
      <div className="grid grid-cols-1 items-start gap-4 lg:grid-cols-2">
        <Card title="起動の前の確認">
          <div className="space-y-3 text-sm">
            <Button
              icon={ShieldCheck}
              onClick={() =>
                validate.mutate({
                  text,
                  script: selectedScript,
                  defaultConfig,
                  place: placeState.place,
                })
              }
              disabled={validate.isPending || loadingConfig}
            >
              {/* プロジェクトの Python でのデバイスの確認 (数秒) を待つ間の表示 */}
              {validate.isPending ? '確認しています' : '学習の設定を確認する'}
            </Button>
            {validate.data?.ok === false && (
              <div className="space-y-1">
                <ErrorBox error={validate.data.error} />
                {validate.data.default_config && (
                  <p className="text-xs text-ink-3">
                    既定: <span className="font-mono">{validate.data.default_config}</span>
                  </p>
                )}
              </div>
            )}
            {validate.data?.ok && (
              <div>
                <p className="mb-2 flex items-center gap-1.5 text-good-text">
                  <CheckCircle2 className="size-4" aria-hidden />
                  読み込めました。既定との違い {Object.keys(validate.data.diff).length} 項目
                </p>
                {validate.data.default_config && (
                  <p className="mb-2 text-xs text-ink-3">
                    既定: <span className="font-mono">{validate.data.default_config}</span>
                  </p>
                )}
                <ul className="space-y-0.5 text-xs text-ink-2">
                  {Object.entries(validate.data.diff).map(([key, value]) => (
                    <li key={key} className="break-words">
                      <ConfigKeyName configKey={key} />:{' '}
                      <span className="font-mono break-all">
                        {configValueText(value.default)} → {configValueText(value.experiment)}
                      </span>
                    </li>
                  ))}
                </ul>
                {(validate.data.notes ?? []).map((note) => (
                  <p key={note} className="mt-2 flex items-start gap-1.5 text-xs text-ink-3">
                    <Info className="mt-0.5 size-3.5 shrink-0" aria-hidden />
                    {note}
                  </p>
                ))}
                {(validate.data.warnings ?? []).map((warning) => (
                  <p
                    key={warning}
                    className="mt-2 flex items-start gap-1.5 text-xs text-warning-text"
                  >
                    <TriangleAlert className="mt-0.5 size-3.5 shrink-0" aria-hidden />
                    {warning}
                  </p>
                ))}
              </div>
            )}
            {validate.error && <ErrorBox error={validate.error} />}
          </div>
        </Card>
        <div className="space-y-4">
          {formError && <ErrorBox error={formError} />}
          {create.error && <ErrorBox error={create.error} />}
          {createBatch.error && <ErrorBox error={createBatch.error} />}
          {usingCandidates && onColab && (
            <p className="flex items-start gap-1.5 text-xs text-ink-2">
              <Info className="mt-0.5 size-3.5 shrink-0" aria-hidden />
              <span id={singleNoteId}>
                Colab では、選んだ {chosenSpecs.length}{' '}
                個の候補をまとめて学習できません。「学習を開始」を押すと、候補を使わず、今の設定で 1
                回だけ学習します。候補を順に学習するときは、学習する場所を「この
                PC」にしてください。
              </span>
            </p>
          )}
          {usingCandidates && !onColab && (
            <Button
              variant="primary"
              icon={Layers}
              className="h-10 w-full"
              disabled={
                !selectedScript ||
                createBatch.isPending ||
                create.isPending ||
                loadingConfig ||
                blockedByRequires ||
                waitingEnvironment ||
                activeBatch !== undefined
              }
              onClick={() => launchCandidates()}
              aria-describedby={
                [
                  activeBatch ? activeBatchId : null,
                  blockedByRequires || requiresPending ? requiresNoticeId : null,
                  shapeFindings.length > 0 ? `${shapeNoticeId}-title ${shapeNoticeId}` : null,
                ]
                  .filter(Boolean)
                  .join(' ') || undefined
              }
            >
              {createBatch.isPending
                ? '候補のまとまりを作っています (候補の学習の設定を確認しています)'
                : `${chosenSpecs.length} 個の候補を順に学習する`}
            </Button>
          )}
          {/* まとまりを作っている間の文を読み上げにも出す */}
          <p className="sr-only" aria-live="polite">
            {createBatch.isPending ? '候補のまとまりを作っています' : ''}
          </p>
          {usingCandidates && !onColab && (
            <p id={singleNoteId} className="text-xs text-ink-3">
              「学習を開始」は選んだ候補を使わず、今の学習の設定で 1 つだけ学習します。
            </p>
          )}
          <Button
            variant={
              (usingCandidates && !onColab) || runningJobs.length > 0 ? 'secondary' : 'primary'
            }
            icon={Play}
            className="h-10 w-full"
            disabled={
              !selectedScript ||
              create.isPending ||
              loadingConfig ||
              blockedByRequires ||
              waitingEnvironment ||
              placeState.waitReason !== null ||
              runningJobs.length > 0
            }
            onClick={() => launch()}
            aria-describedby={
              [
                waitReason !== null ? waitReasonId : null,
                sharing > 0 ? sharingId : null,
                blockedByRequires || requiresPending ? requiresNoticeId : null,
                shapeFindings.length > 0 ? `${shapeNoticeId}-title ${shapeNoticeId}` : null,
                usingCandidates ? singleNoteId : null,
              ]
                .filter(Boolean)
                .join(' ') || undefined
            }
          >
            {create.isPending ? '起動しています' : '学習を開始'}
          </Button>
          {waitReason !== null && (
            <p id={waitReasonId} className="flex items-start gap-1.5 text-xs text-ink-2">
              {runningJobs.length > 0 || (onColab && !placeState.checking && !environment.busy) ? (
                <Info className="mt-0.5 size-3.5 shrink-0" aria-hidden />
              ) : (
                <Loader2
                  className="mt-0.5 size-3.5 shrink-0 animate-spin motion-reduce:animate-none"
                  aria-hidden
                />
              )}
              {waitReason}
            </p>
          )}
          {sharing > 0 && (
            <p id={sharingId} className="flex items-start gap-1.5 text-xs text-warning-text">
              <TriangleAlert className="mt-0.5 size-3.5 shrink-0" aria-hidden />
              <span>
                {onColab
                  ? `ほかの Colab の学習が動いています (${sharing} 本)。Colab で同時に使える GPU の数には上限があるので、始められないことがあります。`
                  : `ほかのプロジェクトの学習が動いています (${sharing} 本)。同時に動かすと GPU とメモリを取り合うので、メモリが足りなくなって止まるか、遅くなることがあります。`}
              </span>
            </p>
          )}
          {!onColab && (
            <EnvironmentPanel
              state={environment.state}
              onStartAsIs={() =>
                environment.state.job?.then_kind === 'batch' ? launchCandidates(true) : launch(true)
              }
            />
          )}
          {/* ボタンの下に出す. 上に出すと, 欄から離れた瞬間に文が増えてボタンが動き, 押した操作が失われる */}
          {requiresPending && (
            <p aria-hidden className="text-xs text-ink-3">
              追加の依存を確認しています
            </p>
          )}
          {(edited || original !== fileText) && (
            <p className="text-xs text-ink-3">
              {edited ? '書き換えた学習の設定' : '前の問題の設定を入れた中身'}
              は、この段階の保存先に保存して渡します。 プロジェクトのファイルは変えません。
            </p>
          )}
          {/* 大きさを Hugging Face から読む間に遅れて出るので, 開始のボタンが動かないように下に置く */}
          {publicModels && (
            <PublicModelNotice
              found={publicModels}
              onColab={onColab}
              text={text}
              onChange={editText}
            />
          )}
          {/* 学習を任せて離れる前に, 蓋を閉じると止まることを伝える */}
          <SleepNotice place={placeState.place} />
        </div>
      </div>

      {/* ② 調整する欄. 既定のままで学習を始められるので, たたんで置く */}
      <div ref={adjustRef} className="mt-6">
        <Fold title="調整する" summary={adjustSummary}>
          <div className="grid grid-cols-1 items-start gap-4 lg:grid-cols-2">
            <div className="space-y-4">
              <Card title="設定">
                <div className="space-y-4 text-sm">
                  <div>
                    <label htmlFor={scriptId} className="mb-1 block text-xs font-medium text-ink-2">
                      学習のスクリプト
                    </label>
                    {scripts.length === 0 && (
                      <p className="mb-1 text-xs text-critical-text">
                        train で始まる Python のファイル (train.py など) が見つかりません。
                      </p>
                    )}
                    <select
                      id={scriptId}
                      value={selectedScript}
                      onChange={(event) => selectScript(event.target.value)}
                      className="h-9 w-full rounded-lg border border-line bg-bg px-2 font-mono text-sm"
                    >
                      {scripts.map((item) => (
                        <option key={item} value={item}>
                          {item}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label htmlFor={configId} className="mb-1 block text-xs font-medium text-ink-2">
                      実験用の学習の設定
                    </label>
                    {configs.length === 0 && (
                      <p className="mb-1 text-xs text-ink-3">
                        configs/experiment に yaml
                        がありません。右の欄に書くか、空のまま既定の学習の設定で起動します。
                      </p>
                    )}
                    <select
                      id={configId}
                      value={configPath ?? ''}
                      onChange={(event) => selectConfig(event.target.value)}
                      className="h-9 w-full rounded-lg border border-line bg-bg px-2 font-mono text-xs"
                    >
                      {fromRun && !fromRun.config_path && (
                        <option value={RUN_CONFIG}>実験 {runId} の学習の設定</option>
                      )}
                      {/* 一覧を読んだ後に作られた config も選べるように追加 */}
                      {[
                        ...configs,
                        ...(fromRun?.config_path && !configs.includes(fromRun.config_path)
                          ? [fromRun.config_path]
                          : []),
                      ].map((item) => (
                        <option key={item} value={item}>
                          {item.replace('configs/experiment/', '')}
                        </option>
                      ))}
                    </select>
                  </div>
                  <p className="text-xs text-ink-3">
                    Python:{' '}
                    <span className="font-mono break-all" title={project.data.python}>
                      {short(project.data.python)}
                    </span>
                  </p>
                </div>
              </Card>

              <div ref={formRef} className="space-y-4">
                {/* 実験から開いたときは, 画面の始めに出している */}
                {!composedRun && !loadingConfig && (
                  <NumbersCard
                    key={`numbers:${selectedScript}:${configPath ?? 'none'}`}
                    projectId={projectId}
                    script={selectedScript}
                    place={placeState.place}
                    defaultConfig={defaultConfig}
                    text={text}
                    onChange={editText}
                  />
                )}
                <ConfigForm
                  // config かスクリプトを選び直したら, フォームの状態 (選び直した名前など) も作り直す
                  key={`${selectedScript}:${configPath ?? 'none'}`}
                  projectId={projectId}
                  projectPath={project.data.path}
                  script={selectedScript}
                  place={placeState.place}
                  text={text}
                  // 指標は欄をたたんだままでも入れるので, 欄の外 (useMonitorAutoFill) で入れる
                  autoFillMonitor={false}
                  monitorFilledFrom={autoFilled?.problemPath ?? null}
                  onMonitorCleared={() => setMonitorCleared(true)}
                  onMonitorAutoFilled={onMonitorAutoFilled}
                  onChange={editText}
                />
              </div>

              <CandidatePicker
                key={candidateKey}
                projectId={projectId}
                script={selectedScript}
                defaultConfig={defaultConfig}
                currentSpec={getYamlValue(text, 'model.spec')}
                chosen={chosenSpecs}
                onChange={setChosenSpecs}
              />
            </div>

            <Card
              title={<label htmlFor={editorId}>学習の設定の中身</label>}
              actions={
                edited && (usingRunConfig || config.data) ? (
                  <Button
                    variant="ghost"
                    icon={RotateCcw}
                    onClick={() => {
                      setDraft(null)
                      validate.reset()
                    }}
                  >
                    元に戻す
                  </Button>
                ) : undefined
              }
              padded={false}
            >
              {config.error && <ErrorBox error={config.error} live={false} />}
              <textarea
                id={editorId}
                value={text}
                spellCheck={false}
                onChange={(event) => editText(event.target.value)}
                className={clsx(
                  'block min-h-[520px] w-full resize-y rounded-b-xl bg-bg p-4 font-mono text-xs leading-relaxed outline-none',
                  'focus-visible:ring-2 focus-visible:ring-accent',
                )}
              />
            </Card>
          </div>
        </Fold>
      </div>
    </>
  )
}

/** 何を学習するかの 1 行の要約 (「調整する」を開かなくても, 既定で選んだものが分かるように) */
function LaunchSummary({
  script,
  configPath,
  runId,
  spec,
  defaultSpec,
  edited,
  autoFilled,
}: {
  script: string
  configPath: string | null
  /** 実験の config の中身を選んでいるときの実験の ID */
  runId: string | null
  /** experiment の config の model.spec (書いていなければ undefined) */
  spec: unknown
  /** default の config の model.spec (分からなければ null) */
  defaultSpec: string | null
  edited: boolean
  /** 監視する指標を問題の設定から入れただけで, 他を書き換えていなければ, その値 */
  autoFilled: AutoFilledMonitor | null
}) {
  const config =
    runId !== null
      ? `実験 ${runId} の学習の設定`
      : configPath
        ? configPath.replace('configs/experiment/', '')
        : '既定の学習の設定'
  const model = typeof spec === 'string' && spec !== '' ? spec : defaultSpec
  return (
    <Card title="学習するもの" className="mb-4">
      <div className="space-y-1 text-sm text-ink-2">
        {script ? (
          <p>
            <span className="font-mono">{script}</span>
            {' を '}
            <span className="font-mono break-all">{config}</span>
            {' の設定で学習します。'}
            {model && (
              <>
                {' モデルの定義は '}
                <span className="font-mono break-all">{model}</span>
                {' です。'}
              </>
            )}
          </p>
        ) : (
          <p className="text-critical-text">
            学習のスクリプトがありません。train で始まる Python のファイル (train.py など)
            をプロジェクトに置いてください。
          </p>
        )}
        {autoFilled ? (
          <p className="text-xs text-ink-3">
            監視する指標は問題「{autoFilled.problem}」の設定から{' '}
            <span className="font-mono">{autoFilled.monitor}</span> を入れました。
          </p>
        ) : (
          edited && <p className="text-xs text-ink-3">学習の設定は画面で書き換えています。</p>
        )}
        <p className="text-xs text-ink-3">変えるときは、下の「調整する」を開いてください。</p>
      </div>
    </Card>
  )
}

/** モデルの定義の形がデータセットと合わない所 (列の予測. 学習の準備と同じ結果) */
function ShapeNotice({
  id,
  findings,
  onRecheck,
  rechecking,
  onModelStage,
  inStudio,
}: {
  /** 開始のボタンの aria-describedby に使う要約の id (見出しは `${id}-title`) */
  id: string
  findings: string[]
  /** 学習の準備を確認し直す (定義を保存し直した後) */
  onRecheck: () => void
  rechecking: boolean
  /** モデルの作成・選定の段階へ移る (ML-Studio の下だけ) */
  onModelStage: (() => void) | undefined
  /** ML-Studio の下 (onStageChange がある) か */
  inStudio: boolean
}) {
  return (
    <Card
      name="モデルの定義の形がデータセットと合いません"
      actions={
        <Button variant="ghost" icon={RefreshCw} onClick={onRecheck} disabled={rechecking}>
          再確認
        </Button>
      }
      title={
        <span id={`${id}-title`} className="flex items-center gap-1.5 text-critical-text">
          <XCircle className="size-4" aria-hidden />
          モデルの定義の形がデータセットと合いません
        </span>
      }
    >
      <div className="space-y-2 text-xs">
        <p id={id} className="text-ink-2">
          このまま学習を始めると失敗します。
        </p>
        <ul className="list-disc space-y-0.5 pl-5" aria-label="モデルの定義の直す所">
          {findings.map((finding, index) => (
            <li key={`${index}-${finding}`}>{finding}</li>
          ))}
        </ul>
        <p className="text-ink-2">{reshapeHint(inStudio)}</p>
        {onModelStage && <Button onClick={onModelStage}>{STAGE_NAMES.model}の段階へ</Button>}
      </div>
    </Card>
  )
}

/** config の requires に書いた機能のうち, 足りないものと確かめられないもの */
function RequiresNotice({
  id,
  projectId,
  requires,
  missing,
  error,
  unknown,
  checkError,
  onRecheck,
  rechecking,
  pending,
  requestError,
}: {
  id: string
  projectId: string
  requires: string[]
  missing: Requirement[]
  error: string | null
  unknown: string[]
  checkError: string | null
  onRecheck: () => void
  rechecking: boolean
  pending: boolean
  requestError: Error | null
}) {
  // 開始のボタンを押せない理由の短い要約 (読み上げと aria-describedby に使う)
  const described = missing.length > 0 ? describeMissing(missing) : null
  const summary = pending
    ? '追加の依存を確認しています'
    : described
      ? described.summary
      : error
        ? '追加の依存の指定 (requires) にエラーがあるので開始できません。'
        : ''
  const link = (
    <Link to={`/projects/${projectId}/requirements`} className="text-accent-text hover:underline">
      追加の依存の一覧
    </Link>
  )
  return (
    <div className="space-y-3">
      <p id={id} role="status" className="sr-only">
        {summary}
      </p>
      {requestError && (
        <p className="flex items-start gap-1.5 text-xs text-warning-text">
          <TriangleAlert className="mt-0.5 size-3.5 shrink-0" aria-hidden />
          追加の依存を確認できませんでした: {requestError.message}
        </p>
      )}
      {error && <ErrorBox error={`追加の依存の指定 (requires) のエラー: ${error}`} live={false} />}
      {described && (
        <Card
          name="開始を止めた追加の依存"
          title={
            <span className="flex items-center gap-1.5 text-critical-text">
              <PackageX className="size-4" aria-hidden />
              {described.title}
            </span>
          }
          actions={
            <Button variant="ghost" icon={RefreshCw} onClick={onRecheck} disabled={rechecking}>
              再確認
            </Button>
          }
        >
          <div className="space-y-3">
            <p className="text-xs text-ink-2">
              {described.text} 次の手順で入れてから「再確認」を押します ({link})。
            </p>
            {missing.map((requirement) => (
              <RequirementCard key={requirement.name} requirement={requirement} />
            ))}
          </div>
        </Card>
      )}
      {/* 足りない機能はカードに出すので, 入っている機能の重みの取得だけを出す */}
      <FirstUseNotice
        names={requires.filter((name) => !missing.some((item) => item.name === name))}
      />
      {unknown.length > 0 && (
        <p className="flex items-start gap-1.5 text-xs text-warning-text">
          <TriangleAlert className="mt-0.5 size-3.5 shrink-0" aria-hidden />
          {unknown.join('、')}{' '}
          は確認できる追加の依存の一覧に無いので、入っているかを確認していません
        </p>
      )}
      {checkError && (
        <p className="flex items-start gap-1.5 text-xs text-warning-text">
          <TriangleAlert className="mt-0.5 size-3.5 shrink-0" aria-hidden />
          追加の依存が入っているかを確認できませんでした (開始は止めません): {checkError}
        </p>
      )}
    </div>
  )
}

/** 実験から開いた場合に, 何を入れたかと, 入れられない理由を出す */
function RunSourceNotice({
  projectId,
  runId,
  plan,
  error,
  defaultConfig,
  copyNote,
  copyRefused,
  onRestoreSpec,
}: {
  projectId: string
  runId: string
  plan: RelaunchPlan | null
  error: Error | null
  defaultConfig: string | undefined
  copyNote: string | null
  copyRefused: boolean
  onRestoreSpec: () => void
}) {
  const runLink = (
    <Link
      to={`/projects/${projectId}/runs/${encodeRunId(runId)}`}
      className="font-mono break-all text-accent-text hover:underline"
    >
      {runId}
    </Link>
  )
  if (error) {
    return (
      <div className="mb-4">
        <ErrorBox error={error}>
          <p className="mt-1">実験 {runId} の設定を読めませんでした。</p>
        </ErrorBox>
      </div>
    )
  }
  if (plan?.reason) {
    return (
      <p className="mb-4 flex items-start gap-1.5 text-sm text-warning-text">
        <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />
        <span>
          実験 {runLink} の設定は入れられません: {plan.reason}
        </span>
      </p>
    )
  }
  return (
    <div className="mb-4 space-y-1 text-sm text-ink-2">
      <p className="flex items-start gap-1.5">
        <Info className="mt-0.5 size-4 shrink-0" aria-hidden />
        <span>
          実験 {runLink} のスクリプトと実験用の学習の設定を入れました
          {defaultConfig && (
            <>
              。起動の前の確認は実験が元にした既定の学習の設定 (
              <span className="font-mono">{defaultConfig}</span>) で行います
            </>
          )}
        </span>
      </p>
      {copyNote && (
        <p className="flex flex-wrap items-start gap-1.5 text-xs text-ink-3">
          <Info className="mt-0.5 size-3.5 shrink-0" aria-hidden />
          <span className="min-w-0 flex-1">
            {copyRefused
              ? 'コピーした定義が使えなくなったので起動していません。「今の定義で起動する」を押すか、実験の詳細から開き直してください。'
              : copyNote}
          </span>
          <Button variant="ghost" icon={RotateCcw} onClick={onRestoreSpec}>
            今の定義で起動する
          </Button>
        </p>
      )}
      {(plan?.notes ?? []).map((note) => (
        <p key={note} className="flex items-start gap-1.5 text-xs text-ink-3">
          <Info className="mt-0.5 size-3.5 shrink-0" aria-hidden />
          {note}
        </p>
      ))}
    </div>
  )
}
