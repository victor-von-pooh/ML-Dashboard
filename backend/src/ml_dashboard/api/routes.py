from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

import ml_eda
import ml_inference
import ml_quest
import ml_quest.verdict
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ml_dashboard.core.chain_verdicts import ChainCache
from ml_dashboard.core.evaluation_summary import forget_missing_summaries
from ml_dashboard.core.job_state import job_state_names
from ml_dashboard.core.keep_awake import keep_awake_available
from ml_dashboard.core.loader import optim_param_names, skip_reasons
from ml_dashboard.core.metric_table import metric_directions, metric_notes
from ml_dashboard.core.model_candidates import describe_models, run_key
from ml_dashboard.core.models import (
    Better,
    History,
    LogEntry,
    PartProgress,
    PartsProgress,
    PolicyEstimate,
    ProblemProject,
    ProblemRun,
    ProblemRuns,
    ProblemTrainings,
    ProjectCandidate,
    ProjectDetail,
    ProjectInfo,
    RecordedProjects,
    RunDetail,
    RunParams,
    RunResults,
    RunSummary,
    SampleCloud,
    StageProgress,
    TargetPolicy,
)
from ml_dashboard.core.parts import CURRENT_PART, PartError, part_names, scoped
from ml_dashboard.core.policy_estimate import (
    PolicyEstimateError,
    estimate_trajectory,
)
from ml_dashboard.core.problems import (
    load_problem,
    problem_ids_every_part,
    problem_project,
    problem_trainings,
    recorded_projects,
)
from ml_dashboard.core.progress import (
    PlaceJobs,
    ProblemBrokenError,
    ProblemMissingError,
    job_failed,
    job_order,
    progress_of,
    read_progress_problem,
)
from ml_dashboard.core.projects import (
    Project,
    ProjectError,
    ProjectStore,
    find_projects,
    get_output_dirs,
    list_experiment_configs,
    list_scripts,
)
from ml_dashboard.core.results import (
    SampleCloudError,
    heading_verdict,
    read_results,
    read_sample_cloud,
)
from ml_dashboard.core.runs import (
    AUDIO_SUFFIXES,
    IMAGE_SUFFIXES,
    TEXT_SUFFIXES,
    RunData,
    RunNotFoundError,
    collect_params,
    find_run_dirs,
    forget_missing_stalls,
    is_withheld_weights,
    make_run_id,
    read_source,
    resolve_run_dir,
    resolve_run_file,
    resume_path,
    summarize_run,
)
from ml_dashboard.unexpected import log_caught

router = APIRouter()

# 実験の ID (<name>/<日付>/<時刻>) を 3 つの部分で受け付けるパス
RUN_PATH = "/projects/{project_id}/runs/{name}/{date}/{time}"

# 見つからない場合の応答の説明
NOT_FOUND: dict[int | str, dict[str, str]] = {
    404: {"description": "プロジェクトか実験が見つからない"}
}

# 問題の設定が見つからないときの応答の説明
PROBLEM_NOT_FOUND: dict[int | str, dict[str, str]] = {
    404: {"description": "問題の設定が見つからない"}
}


class ProjectCreate(BaseModel):
    path: str
    name: Optional[str] = None
    python: Optional[str] = None


class ProjectMove(BaseModel):
    path: str


class ScanRequest(BaseModel):
    path: str


def get_store(request: Request) -> ProjectStore:
    """
    アプリに保存したプロジェクトの登録簿を取得する関数

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    store: ProjectStore
        プロジェクトの登録簿
    """
    store: ProjectStore = request.app.state.store

    return store


def get_project(request: Request, project_id: str) -> Project:
    """
    ID からプロジェクトを取得し, 無ければ 404 にする関数

    Parameters
    ----------
    request: Request
        リクエスト
    project_id: str
        プロジェクトの ID

    Returns
    ----------
    project: Project
        登録したプロジェクト
    """
    project = get_store(request).get(project_id)
    if project is None:
        raise HTTPException(
            404, f"プロジェクト {project_id} が見つかりません。"
        )

    return project


def get_project_output_dirs(project: Project) -> list[Path]:
    """
    プロジェクトの出力先を取得し, ディレクトリが無ければ 404 にする関数

    Parameters
    ----------
    project: Project
        登録したプロジェクト

    Returns
    ----------
    output_dirs: list[Path]
        出力先の候補
    """
    try:
        output_dirs = get_output_dirs(Path(project.path))
    except ProjectError as error:
        raise HTTPException(404, str(error)) from error

    return output_dirs


def get_run_data(
    request: Request, project_id: str, name: str, date: str, time: str
) -> RunData:
    """
    パスから実験を読み込み, 無ければ 404 にする関数

    Parameters
    ----------
    request: Request
        リクエスト
    project_id: str
        プロジェクトの ID
    name: str
        実験の名前
    date: str
        日付のディレクトリ名
    time: str
        時刻のディレクトリ名

    Returns
    ----------
    data: RunData
        読み込んだ実験
    """
    output_dirs = get_project_output_dirs(get_project(request, project_id))
    try:
        run_dir = resolve_run_dir(output_dirs, f"{name}/{date}/{time}")
    except RunNotFoundError as error:
        raise HTTPException(404, str(error)) from error
    data = RunData(run_dir.parent.parent.parent, run_dir)

    return data


def problem_places(request: Request) -> dict[str, tuple[str, Optional[str]]]:
    """
    プロジェクトの場所から, それを記録した問題の識別子と段の名前への対応を,
    選んだ段によらず全ての段の記録から読む関数

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    places: dict[str, tuple[str, Optional[str]]]
        場所 (リンクを辿った場所) から, 問題の識別子と段の名前 (段に分けた
        問題でなければ None) の組への対応
    """
    # 開いたプロジェクトが同じ問題の別の段のものかを画面が判断できるように,
    # 選んだ段 (ヘッダー x-ml-part) では絞らない. 問題の設定が変わらない間は
    # キャッシュを使う
    problems_dir: Path = request.app.state.problems_dir
    places = problem_ids_every_part(problems_dir)

    return places


def to_info(
    project: Project, places: dict[str, tuple[str, Optional[str]]]
) -> ProjectInfo:
    """
    プロジェクトに実験の数, 最新の実験, 記録した問題と段を加える関数

    Parameters
    ----------
    project: Project
        登録したプロジェクト
    places: dict[str, tuple[str, Optional[str]]]
        場所から, 記録した問題の識別子と段の名前の組への対応
        (problem_places の値)

    Returns
    ----------
    info: ProjectInfo
        一覧に表示するプロジェクトの情報
    """
    # ディレクトリが消えているなど読めない場合も, 理由を付けて一覧には表示
    try:
        runs = find_run_dirs(get_output_dirs(Path(project.path)))
        error = None
    except (ProjectError, OSError) as caught:
        runs = []
        error = str(caught)
    latest = make_run_id(*runs[0]) if runs else None
    try:
        found = places.get(str(Path(project.path).resolve()))
    except (OSError, RuntimeError):
        found = None
    problem_id, part = found if found is not None else (None, None)
    info = ProjectInfo(
        **project.known_fields(), run_count=len(runs), latest_run=latest,
        error=error, problem_id=problem_id, part=part
    )

    return info


class AppInfo(BaseModel):
    # このアプリを動かしているユーザーのホームの実パス
    home: str
    # この計算機で学習の間のスリープを止められるか (core/keep_awake.py)
    keep_awake: bool = False


@router.get("/info")
def get_info() -> AppInfo:
    """
    画面が場所を ~ から書くための, このアプリを動かしているユーザーのホームを
    返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    info: AppInfo
        home (ホームの実パス. 記録や表示の場所は expanduser().resolve() なので,
        リンクを通るホームでも合うように解決する) と keep_awake (学習の
        間のスリープを止められるか)
    """
    info = AppInfo(
        home=str(Path.home().resolve()), keep_awake=keep_awake_available()
    )

    return info


class Names(BaseModel):
    # 指標の名前 (キーは学習の記録と評価の列の名前)
    metrics: dict[str, str]
    # 前処理の手順の名前 (キーは ML-EDA の手順の名前 op)
    steps: dict[str, str]
    # エピソードの終わり方の名前 (キーは安全上の制約付きの評価の end)
    ends: dict[str, str]
    # 正解の出どころの名前 (キーは task.yaml の target.origin.type)
    origins: dict[str, str]
    # 出力の形の名前 (キーは task.yaml の output)
    outputs: dict[str, str]
    # 役割の名前 (キーは task.yaml の role)
    roles: dict[str, str]
    # 分割の名前 (キーは評価の split と, 学習の記録の列の頭の train, valid)
    splits: dict[str, str]
    # 異常の度合いの決め方の名前 (キーは config の anomaly.score)
    scores: dict[str, str]
    # モデルの定義をコピーしなかった理由の文 (キーは source.yaml の
    # model_spec の status)
    skips: dict[str, str]
    # ジョブと実験の状態の名前 (キーはジョブの state と実験の status)
    states: dict[str, str]
    # Optimizer の引数の名前 (キーは config の optimizer.params の引数)
    optimizer_params: dict[str, str]
    # Scheduler の引数の名前 (キーは config の scheduler.params の引数)
    scheduler_params: dict[str, str]
    # 作り方の名前 (キーは task.yaml の method)
    methods: dict[str, str]
    # 評価の種類の名前 (キーは ML-Quest の evaluation_kind が返す評価の種類)
    evaluation_titles: dict[str, str]
    # 評価の種類ごとの列の名前 (評価の種類から, 列と名前の辞書への辞書)
    evaluation_columns: dict[str, dict[str, str]]
    # 判定の文を件で数える実験で, evaluation_columns の代わりに使う列の
    # 名前 (ML-Quest の ITEM_COLUMN_NAMES. 無い列は evaluation_columns)
    item_columns: dict[str, dict[str, str]]
    # 名前がデータで決まる列 (数値の配列の 1 件ごとの誤差の rmse:<チャンネル>
    # など) の, 評価の種類ごとの名前の始まりと画面の名前 (ML-Quest の
    # COLUMN_PREFIX_NAMES. {name} に始まりの後ろの名前を入れる)
    column_prefixes: dict[str, dict[str, str]]
    # 判定の表の unit の列の値 (item など) から, 数える単位の名前 (件) への
    # 辞書 (ML-Quest の判定の ITEM_ROWS と ITEM_UNIT)
    row_units: dict[str, str]
    # 意思決定の欄の名前 (キーは problem.yaml の decision の項目)
    decision_fields: dict[str, str]
    # 意思決定の型ごとに名前の変わる欄 (型から, 欄と名前の辞書への辞書)
    decision_type_fields: dict[str, dict[str, str]]
    # 判定のバッジの語 (キーは ML-Quest の判定の level)
    level_badges: dict[str, str]
    # 指標の向き (ML-Quest の metric_better. キーは METRICS の値, 別名,
    # METRIC_EXTRA_BETTER の指標)
    metric_better: dict[str, Better]
    # 指標の共通の意味の文 (ML-Quest の metric_note を問題の設定を渡さずに
    # 引いたもの. キーは METRICS の値, 別名, METRIC_EXTRA_NOTES の指標)
    metric_notes: dict[str, str]


@router.get("/names")
def get_names() -> Names:
    """
    画面に出す名前の表を返す関数

    名前は値を決めているライブラリが持つ (指標, 役割, 出力の形, 作り方,
    評価の種類と列, 意思決定の欄, 判定のバッジの語は ML-Quest, 前処理の
    手順, 正解の出どころ, 終わり方は ML-EDA, 分割と異常の度合いの決め方は
    ML-Inference, コピーしなかった理由, Optimizer の引数の名前, Scheduler
    の引数の名前は ML-Found, ジョブの状態はこのアプリの job_state). 画面は
    名前の表を持たず, ここから読む (段階をまたいで同じ名前で読めるように).
    ML-Inference と ML-Found は名前の表だけを読むので, PyTorch を読まない

    Parameters
    ----------
    None

    Returns
    ----------
    names: Names
        metrics (指標), steps (前処理の手順), roles (役割), outputs (出力の
        形), origins (正解の出どころ), ends (終わり方), splits (分割),
        scores (異常の度合いの決め方), skips (モデルの定義をコピーしなかった
        理由), states (ジョブと実験の状態), optimizer_params (Optimizer の
        引数), scheduler_params (Scheduler の引数), methods (作り方),
        evaluation_titles (評価の種類) ごとの, キーから名前への辞書と,
        evaluation_columns (評価の種類ごとの列の名前), item_columns (判定
        の文を件で数える実験の列の名前), column_prefixes (名前がデータで
        決まる列の名前), row_units (判定の表の unit の値から数える単位),
        decision_fields (意思決定の欄), decision_type_fields (意思決定の
        型ごとに名前の変わる欄), level_badges (判定のバッジの語),
        metric_better (指標の向き), metric_notes (指標の共通の意味の文).
        学習・評価の画面はタスクの名前を出さないので, タスクの表は返さない
    """
    optimizer_params, scheduler_params = optim_param_names()
    names = Names(
        metrics=dict(ml_quest.METRIC_NAMES),
        steps=dict(ml_eda.STEP_NAMES),
        ends=dict(ml_eda.END_NAMES),
        origins=dict(ml_eda.ORIGIN_NAMES),
        outputs=dict(ml_quest.OUTPUT_NAMES),
        roles=dict(ml_quest.ROLE_NAMES),
        splits=dict(ml_inference.SPLIT_NAMES),
        scores=dict(ml_inference.SCORE_NAMES),
        skips=skip_reasons(),
        states=job_state_names(),
        optimizer_params=optimizer_params,
        scheduler_params=scheduler_params,
        methods=dict(ml_quest.METHOD_NAMES),
        evaluation_titles=dict(ml_quest.EVALUATION_TITLES),
        evaluation_columns={
            kind: dict(columns)
            for kind, columns in ml_quest.EVALUATION_COLUMN_NAMES.items()
        },
        item_columns={
            kind: dict(columns)
            for kind, columns in ml_quest.ITEM_COLUMN_NAMES.items()
        },
        column_prefixes={
            kind: dict(heads)
            for kind, heads in ml_quest.COLUMN_PREFIX_NAMES.items()
        },
        row_units={
            ml_quest.verdict.ITEM_ROWS: ml_quest.verdict.ITEM_UNIT
        },
        decision_fields=dict(ml_quest.DECISION_FIELD_NAMES),
        decision_type_fields={
            kind: dict(fields)
            for kind, fields in ml_quest.DECISION_TYPE_FIELD_NAMES.items()
        },
        level_badges=dict(ml_quest.verdict.LEVEL_BADGES),
        metric_better=metric_directions(),
        metric_notes=metric_notes(),
    )

    return names


@router.get("/projects")
def list_projects(request: Request) -> list[ProjectInfo]:
    """
    登録したプロジェクトの一覧を返す関数

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    projects: list[ProjectInfo]
        プロジェクトの一覧
    """
    places = problem_places(request)
    projects = [
        to_info(project, places) for project in get_store(request).load()
    ]

    return projects


@router.post("/projects", status_code=201)
def create_project(request: Request, body: ProjectCreate) -> ProjectInfo:
    """
    プロジェクトを登録する関数

    Parameters
    ----------
    request: Request
        リクエスト
    body: ProjectCreate
        プロジェクトのディレクトリ, 名前, Python

    Returns
    ----------
    info: ProjectInfo
        登録したプロジェクト
    """
    try:
        project = get_store(request).add(body.path, body.name, body.python)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    info = to_info(project, problem_places(request))

    return info


@router.post("/projects/scan")
def scan_projects(
    request: Request, body: ScanRequest
) -> list[ProjectCandidate]:
    """
    ディレクトリの下の ML-Found のプロジェクトを探す関数

    Parameters
    ----------
    request: Request
        リクエスト
    body: ScanRequest
        探し始めるディレクトリ

    Returns
    ----------
    candidates: list[ProjectCandidate]
        見つけたプロジェクトと, 登録済みかどうか
    """
    root = Path(body.path).expanduser().resolve()
    if not root.is_dir():
        raise HTTPException(400, f"フォルダが見つかりません: {root}")

    registered = {project.path for project in get_store(request).load()}
    candidates = [
        ProjectCandidate(
            path=str(path), name=path.name,
            registered=str(path) in registered
        )
        for path in find_projects(root)
    ]

    return candidates


@router.get("/problems/projects")
def list_recorded_projects(request: Request) -> RecordedProjects:
    """
    ML-Pathfinder の問題の設定に記録された, 登録していない学習の
    プロジェクトを返す関数

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    result: RecordedProjects
        今あり, default の config を持ち, 登録していないプロジェクト
        (更新の新しい順)
    """
    registered = {project.path for project in get_store(request).load()}
    problems_dir: Path = request.app.state.problems_dir
    result = recorded_projects(problems_dir, registered)

    return result


def place_jobs(request: Request, place: Path) -> PlaceJobs:
    """
    登録したプロジェクトのジョブを 1 度だけ走査し, 実行中か終了処理中の
    ジョブがあるか, 環境のジョブが動いているか, 最も新しく起動したジョブと
    その実験を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    place: Path
        学習のプロジェクトの場所 (登録していなければジョブは無い)

    Returns
    ----------
    jobs: PlaceJobs
        running, environment (環境のジョブが動いているか), then (その
        ジョブが終わった後に学習を起動するか), latest
        (起動の時刻, 終わった時刻, ID の順で最も新しいもの), run_dir
        (最も新しいジョブの実験. 無いか辿れなければ None)
    """
    # この場所の登録のジョブだけの job.json の読み取り (GET で保存しない
    # ため, refresh は通さず, プロセスの生死は is_active で確認)
    projects = {
        item.id: item for item in get_store(request).load()
        if Path(item.path) == place
    }
    found = PlaceJobs()
    if not projects:
        return found

    # 環境のジョブはこのプロセスのスレッドの有無で動いているかを見て,
    # 記録は読むだけにする (GET で書き換えないため)
    environments = request.app.state.environments
    for project_id in projects:
        if environments.running(project_id):
            found.environment = True
            found.then = found.then or environments.launches(project_id)
    manager = request.app.state.jobs
    for path in manager.jobs_dir.glob("*/job.json"):
        job = manager.load(path.parent.name)
        if job is None or job.project_id not in projects:
            continue
        if not found.running and manager.is_active(
            job, projects[job.project_id]
        ):
            found.running = True
        if found.latest is None or job_order(job) > job_order(found.latest):
            found.latest = job

    # 最も新しいジョブの実験 (失敗の案内の行き先と, 直したかの比べに使う)
    # と, 失敗したときの出力の末尾 (メモリ不足の見分けに使う)
    latest = found.latest
    if job_failed(latest):
        assert latest is not None
        found.output = manager.output_tail(latest)
    if latest is not None and latest.run_id is not None:
        try:
            found.run_dir = resolve_run_dir(
                manager.output_dirs(latest, projects[latest.project_id]),
                latest.run_id
            )
        except (ProjectError, RunNotFoundError, OSError):
            found.run_dir = None

    return found


def registered_project(request: Request, place: Path) -> Optional[Project]:
    """
    学習のプロジェクトの場所を登録したプロジェクトを返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    place: Path
        学習のプロジェクトの場所

    Returns
    ----------
    project: Optional[Project]
        その場所を登録したプロジェクト (選んだ問題の欄の開く先と同じ
        対応. 登録していなければ None)
    """
    projects = {
        project.path: project for project in get_store(request).load()
    }
    project = projects.get(str(place))

    return project


@router.get(
    "/progress",
    responses={
        404: {"description": "問題が保存先に無い"},
        422: {"description": "問題か学習のプロジェクトを読めない"},
    },
)
def get_progress(
    request: Request, problem: str, part: Optional[str] = None
) -> StageProgress:
    """
    ML-Studio の段階の並びに出す, 学習・評価の段階の進みを問題の単位で返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem: str
        問題の識別子 (保存場所の直下のディレクトリの名前)
    part: Optional[str] = None
        段に分けた問題で見る段の名前

    Returns
    ----------
    progress: StageProgress
        state (skip, blocked, running, stale, done, none), summary,
        back (blocked と stale で problem, data, model. 他は None),
        next (none と stale での次の 1 手 (label, detail, path). 最も
        新しいジョブが失敗していれば, その実験かジョブの画面. 他は None)

    Raises
    ----------
    HTTPException
        問題が無いか識別子の形が違えば 404, 読めない場所と壊れた問題は 422
    """
    # 段に分けた問題では, ML-Studio が引数で渡した段で決める
    if part is not None:
        CURRENT_PART.set(part)
    result = stage_progress(request, problem)

    return result


def read_problem_or_http(
    request: Request, problem: str, whole: bool = False
) -> dict[str, Any]:
    """
    進みを決める問題の設定を読み, 読めなければ HTTP のエラーにする関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem: str
        問題の識別子
    whole: bool = False
        段に分けた問題を, 選んだ段に絞らずに読むか

    Returns
    ----------
    found: dict[str, Any]
        問題の設定

    Raises
    ----------
    HTTPException
        問題が無いか識別子の形が違えば 404, 読めない場所と壊れた問題は 422
    """
    # 読めない場所は 422 (例外の文は出さない), 形のエラーは 500 のまま
    problems_dir: Path = request.app.state.problems_dir
    try:
        found = read_progress_problem(problems_dir, problem, whole)
    except ProblemMissingError as error:
        raise HTTPException(
            404, "問題が見つかりません。"
        ) from error
    except ProblemBrokenError as error:
        raise HTTPException(422, str(error)) from error
    except (OSError, RuntimeError) as error:
        # 読めない場所 (権限, 循環したリンク) は想定どおり
        log_caught(error, "問題を読めません", expected=True)
        raise HTTPException(
            422, "問題を読めません (権限を確認してください)。"
        ) from error

    return found


def stage_progress(request: Request, problem: str) -> StageProgress:
    """
    今の段 (CURRENT_PART) の, 学習・評価の段階の進みを決める関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem: str
        問題の識別子

    Returns
    ----------
    progress: StageProgress
        進み

    Raises
    ----------
    HTTPException
        問題が無いか識別子の形が違えば 404, 読めない場所と壊れた問題は 422
    """
    found = read_problem_or_http(request, problem)
    result = progress_or_http(
        found, lambda place: place_jobs(request, place),
        lambda place: registered_project(request, place)
    )

    return result


def progress_or_http(
    found: dict[str, Any], jobs_of: Callable[[Path], PlaceJobs],
    project_of: Callable[[Path], Optional[Project]]
) -> StageProgress:
    """
    段が 1 つの問題の設定から進みを決め, 調べられなければ HTTP のエラーに
    する関数

    Parameters
    ----------
    found: dict[str, Any]
        段が 1 つの問題の設定
    jobs_of: Callable[[Path], PlaceJobs]
        学習のプロジェクトの場所から, そのジョブを返す関数
    project_of: Callable[[Path], Optional[Project]]
        学習のプロジェクトの場所から, 登録したプロジェクトを返す関数

    Returns
    ----------
    progress: StageProgress
        進み

    Raises
    ----------
    HTTPException
        壊れた問題と, 調べられない学習のプロジェクトは 422
    """
    try:
        result = progress_of(found, jobs_of, project_of)
    except ProblemBrokenError as error:
        raise HTTPException(422, str(error)) from error
    except (OSError, RuntimeError) as error:
        log_caught(error, "学習のプロジェクトを調べられません", expected=True)
        raise HTTPException(
            422, "学習のプロジェクトを調べられません (権限と、循環した"
            "リンクが無いことを確認してください)。"
        ) from error

    return result


@router.get(
    "/progress/parts",
    responses={
        404: {"description": "問題が保存先に無い"},
        422: {"description": "問題か学習のプロジェクトを読めない"},
    },
)
def get_parts_progress(request: Request, problem: str) -> PartsProgress:
    """
    段に分けた問題について, 段ごとの学習の進捗を返す関数

    学習が終わったジョブの画面で, 次に学習する段が残っているか (残って
    いれば次の段へ, 無ければ推論の段階へ) を案内するために使う

    Parameters
    ----------
    request: Request
        リクエスト
    problem: str
        問題の識別子 (保存場所の直下のディレクトリの名前)

    Returns
    ----------
    progress: PartsProgress
        current (上部のバーの「段」の欄で選んだ段. 問題に無い段なら None)
        と, 段の順の進捗 (段が 1 つの問題では空)

    Raises
    ----------
    HTTPException
        問題が無いか識別子の形が違えば 404, 読めない場所と壊れた問題は 422
    """
    whole = read_problem_or_http(request, problem, whole=True)
    names = part_names(whole)
    # 問題の設定とジョブの一覧は 1 度だけ読み, 段の間で使い回す (段ごとに
    # 読み直すと, 段の数に比例して遅くなるため)
    jobs: dict[Path, PlaceJobs] = {}
    projects: dict[Path, Optional[Project]] = {}

    def jobs_of(place: Path) -> PlaceJobs:
        if place not in jobs:
            jobs[place] = place_jobs(request, place)
        return jobs[place]

    def project_of(place: Path) -> Optional[Project]:
        if place not in projects:
            projects[place] = registered_project(request, place)
        return projects[place]

    current = CURRENT_PART.get()
    if current not in names:
        current = None

    # 段の順の進捗 (1 つの段が読めなくても, ほかの段は返す)
    parts: list[PartProgress] = []
    for index, name in enumerate(names, start=1):
        # 名前の無い段は選べないので, 学習を始められない段として載せる
        if name is None:
            parts.append(PartProgress(
                name=f"{index} 段目", state="blocked",
                summary="段に名前が無いので選べません (問題の設定の段階で"
                "名前を付けてください)。", selectable=False
            ))
            continue
        try:
            try:
                stage = dict(scoped(whole, name))
            except PartError as error:
                raise HTTPException(422, str(error)) from error
            found = progress_or_http(stage, jobs_of, project_of)
            parts.append(PartProgress(
                name=name, state=found.state, summary=found.summary
            ))
        except HTTPException as error:
            if error.status_code != 422:
                raise
            detail = error.detail if isinstance(error.detail, str) \
                else "この段の進捗を読めません。"
            parts.append(PartProgress(
                name=name, state="blocked", summary=detail
            ))
    progress = PartsProgress(current=current, parts=parts)

    return progress


@router.get("/problems/{problem_id}/project", responses=NOT_FOUND)
def read_problem_project(request: Request, problem_id: str) -> ProblemProject:
    """
    識別子の問題の設定と, 記録した学習のプロジェクトとの対応を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の設定の識別子 (保存場所の problems の直下のディレクトリの名前)

    Returns
    ----------
    result: ProblemProject
        問題の設定の名前と場所, 記録したプロジェクトの場所と登録の ID,
        開けない理由

    Raises
    ----------
    HTTPException
        保存場所に無い識別子は 404
    """
    # ML-Studio で選んだ問題を, 登録したプロジェクトと対応させる
    registered = {
        project.path: project.id for project in get_store(request).load()
    }
    problems_dir: Path = request.app.state.problems_dir
    result = problem_project(problems_dir, problem_id, registered)
    if result is None:
        raise HTTPException(
            404, f"問題 {problem_id} が見つかりません。"
        )

    return result


@router.get("/problems/{problem_id}/runs", responses=PROBLEM_NOT_FOUND)
def list_problem_runs(
    request: Request, problem_id: str, part: Optional[str] = None,
    limit: Optional[int] = Query(None, ge=1)
) -> ProblemRuns:
    """
    問題の設定が段ごとに記録した学習のプロジェクトから, 選んだ段の実験を
    判定を付けて新しい順に返す関数

    学習・評価の段階のジョブを通さずに動かした実験も, プロジェクトの出力先に
    あれば返す. 登録していないプロジェクトも記録した場所から読む. 概要と
    判定は返す実験だけ読む

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の設定の識別子 (保存場所 problems の直下にあるディレクトリの名前)
    part: Optional[str]
        段に分けた問題の段の名前 (無いか空ならヘッダー x-ml-part の段. 段が
        1 つの問題では見ない)
    limit: Optional[int]
        返す実験の数の上限 (None は全て)

    Returns
    ----------
    result: ProblemRuns
        使った段, 記録したプロジェクトの場所と登録の ID, 学習のプロジェクトを
        開けない理由, 新しい順の実験 (判定 verdict は完了した実験だけ), 全ての
        実験の数

    Raises
    ----------
    HTTPException
        保存場所に無い識別子は 404
    """
    # 段は引数 part を優先し, 無ければ段階の画面と同じくヘッダーの段
    chosen = part or CURRENT_PART.get()
    registered = {
        project.path: project.id for project in get_store(request).load()
    }
    problems_dir: Path = request.app.state.problems_dir
    token = CURRENT_PART.set(chosen)
    try:
        found = problem_project(problems_dir, problem_id, registered)
    finally:
        CURRENT_PART.reset(token)
    if found is None:
        raise HTTPException(
            404, f"問題 {problem_id} が見つかりません。"
        )
    # 段が 1 つの問題では段の名前を返さない (ML-Studio が今の段と取り違え
    # ないため)
    problem, _ = load_problem(Path(found.problem_path))
    result = ProblemRuns(
        problem_id=problem_id,
        part=chosen if part_names(problem) else None,
        project_path=found.project_path, project_id=found.project_id,
        reason=found.reason
    )
    if found.project_path is None:
        return result

    # 出力先を読めないプロジェクトは, 理由を付けて実験を空にする
    project_dir = Path(found.project_path)
    try:
        output_dirs = get_output_dirs(project_dir)
    except ProjectError as error:
        result.reason = str(error)
        return result
    pairs, result.total = summarize_runs(project_dir, output_dirs, limit)
    # 判定はカードの見出しと同じ判定 (推論の段階の結果は 1 回の応答で
    # 問題ごとに 1 回だけ読む)
    cache = ChainCache()
    result.runs = [
        ProblemRun(
            **run.model_dump(exclude={"verdict"}),
            verdict=(
                heading_verdict(run_dir, cache)
                if run.status == "completed" else None
            )
        )
        for run_dir, run in pairs
    ]

    # 消した実験の評価のキャッシュと, 止まっている時間の記録を破棄する
    # (ML-Studio がこの API だけを読むときも残し続けないため)
    forget_missing_summaries()
    forget_missing_stalls()

    return result


@router.post(
    "/problems/{problem_id}/project",
    responses={
        **NOT_FOUND,
        400: {"description": "記録した場所を登録できない (Python が無いなど)"},
        409: {"description": "記録したプロジェクトを開けない"},
    },
)
def register_problem_project(
    request: Request, problem_id: str
) -> ProjectInfo:
    """
    識別子の問題の設定が記録した学習のプロジェクトを登録して返す関数

    既に登録していれば, 登録し直さずにそのプロジェクトを返す (ML-Studio
    で選んだ問題を開いたときに自動で登録するため, 何度呼んでも 1 つにする)

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の設定の識別子 (保存場所の problems の直下のディレクトリの名前)

    Returns
    ----------
    info: ProjectInfo
        登録したか, 既に登録していたプロジェクト

    Raises
    ----------
    HTTPException
        保存場所に無い識別子は 404. 開けない問題 (記録が無いなど) は 409,
        登録できない場所は 400
    """
    # 対応は GET と同じ関数で決める (開く先を同じにするため)
    store = get_store(request)
    registered = {project.path: project.id for project in store.load()}
    problems_dir: Path = request.app.state.problems_dir
    result = problem_project(problems_dir, problem_id, registered)
    if result is None:
        raise HTTPException(
            404, f"問題 {problem_id} が見つかりません。"
        )
    if result.project_path is None:
        raise HTTPException(
            409, result.reason or "学習のプロジェクトの記録がありません。"
        )
    try:
        project = store.add(result.project_path, reuse=True)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    info = to_info(project, problem_places(request))

    return info


@router.get("/problems/training")
def list_problem_trainings(request: Request) -> ProblemTrainings:
    """
    ML-Pathfinder の問題の設定ごとの, 学習で監視する指標と向きを返す関数

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    result: ProblemTrainings
        問題の設定ごとの監視する指標と向きか, 渡せない理由 (更新の新しい
        順)
    """
    # 値は ML-Quest の受け渡しから受け取る
    problems_dir: Path = request.app.state.problems_dir
    result = problem_trainings(problems_dir)

    return result


@router.get("/projects/{project_id}", responses=NOT_FOUND)
def read_project(request: Request, project_id: str) -> ProjectDetail:
    """
    プロジェクトの詳細を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    project_id: str
        プロジェクトの ID

    Returns
    ----------
    detail: ProjectDetail
        出力先, 学習のスクリプト, experiment の config を加えた情報
    """
    project = get_project(request, project_id)
    project_dir = Path(project.path)
    output_dirs = get_project_output_dirs(project)
    detail = ProjectDetail(
        **to_info(project, problem_places(request)).model_dump(),
        output_dirs=[str(path) for path in output_dirs],
        scripts=list_scripts(project_dir),
        experiment_configs=list_experiment_configs(project_dir)
    )

    return detail


@router.patch("/projects/{project_id}", responses=NOT_FOUND)
def move_project(
    request: Request, project_id: str, body: ProjectMove
) -> ProjectInfo:
    """
    プロジェクトのディレクトリを付け替える関数 (メモとタグは残す)

    Parameters
    ----------
    request: Request
        リクエスト
    project_id: str
        プロジェクトの ID
    body: ProjectMove
        新しいディレクトリ

    Returns
    ----------
    info: ProjectInfo
        付け替えたプロジェクト
    """
    # ディレクトリのエラーは 400, ID が無い場合は 404
    try:
        project = get_store(request).move(project_id, body.path)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    if project is None:
        raise HTTPException(
            404, f"プロジェクト {project_id} が見つかりません。"
        )
    info = to_info(project, problem_places(request))

    return info


@router.delete(
    "/projects/{project_id}", status_code=204, responses=NOT_FOUND
)
def delete_project(request: Request, project_id: str) -> None:
    """
    プロジェクトの登録を外す関数, 実験のファイルは消さない

    Parameters
    ----------
    request: Request
        リクエスト
    project_id: str
        プロジェクトの ID

    Returns
    ----------
    None
    """
    if not get_store(request).remove(project_id):
        raise HTTPException(
            404, f"プロジェクト {project_id} が見つかりません。"
        )

    # 同じ ID を後から別のプロジェクトが使っても引き継がないようにメモも削除
    request.app.state.notes.remove(project_id)


@router.get("/projects/{project_id}/runs", responses=NOT_FOUND)
def list_runs(request: Request, project_id: str) -> list[RunSummary]:
    """
    プロジェクトの実験の一覧を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    project_id: str
        プロジェクトの ID

    Returns
    ----------
    runs: list[RunSummary]
        実験の概要, 新しい順 (判定 verdict は完了した実験だけ, 再開に使う
        last.pt の場所 resume_from は続きから学習できる実験だけ)
    """
    project = get_project(request, project_id)
    output_dirs = get_project_output_dirs(project)
    pairs, _ = summarize_runs(Path(project.path), output_dirs)
    # 一覧の判定の列と右の欄のバッジのために, 完了した実験の判定を添える
    # (判定の数の評価だけを読む軽い処理. 問題の実験の一覧と同じ). 判定は
    # カードの見出しと同じ判定で, 推論の段階の結果は 1 回の応答で問題ごとに
    # 1 回だけ読む
    cache = ChainCache()
    # 起動の画面の再開の欄のために, 続きから学習できる実験の last.pt の
    # 場所も添える
    runs = [
        run.model_copy(
            update={
                "verdict": (
                    heading_verdict(run_dir, cache)
                    if run.status == "completed" else None
                ),
                "resume_from": resume_path(
                    Path(project.path), run_dir, run.status
                )
            }
        )
        for run_dir, run in pairs
    ]

    # 消した実験の評価のキャッシュと, 止まっている時間の記録を破棄する
    forget_missing_summaries()
    forget_missing_stalls()

    return runs


def summarize_runs(
    project_dir: Path, output_dirs: list[Path], limit: Optional[int] = None
) -> tuple[list[tuple[Path, RunSummary]], int]:
    """
    プロジェクトの実験の概要を, 使ったモデルの定義の名前を付けて新しい順に
    集める関数

    Parameters
    ----------
    project_dir: Path
        プロジェクトのディレクトリ
    output_dirs: list[Path]
        プロジェクトの出力先の候補
    limit: Optional[int]
        概要を読む実験の数の上限 (None は全て)

    Returns
    ----------
    runs: list[tuple[Path, RunSummary]]
        実験のディレクトリと概要の組, 新しい順に limit まで
    total: int
        全ての実験の数
    """
    # 概要は返す実験だけ読む (概要は実験ごとにログと表を読むため)
    pairs = find_run_dirs(output_dirs)
    shown = pairs if limit is None else pairs[:limit]
    summaries = [
        summarize_run(output_dir, run_dir) for output_dir, run_dir in shown
    ]

    # 使ったモデルの定義の名前は, 全ての実験の起動のしかたから決める (返さ
    # ない実験の source.yaml だけを読み, コピーから起動し直した実験の元を
    # 辿るため)
    sources = {
        run_key(run_dir): read_source(run_dir) for _, run_dir in pairs[
            len(shown):
        ]
    }
    sources.update({
        run_key(run_dir): run.source
        for (_, run_dir), run in zip(shown, summaries, strict=True)
    })
    models = describe_models(project_dir, sources)
    runs = []
    for (_, run_dir), run in zip(shown, summaries, strict=True):
        run.model = models.get(run_key(run_dir))
        runs.append((run_dir, run))

    return runs, len(pairs)


@router.get(RUN_PATH, responses=NOT_FOUND)
def get_run(
    request: Request, project_id: str, name: str, date: str, time: str
) -> RunDetail:
    """
    実験の詳細を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    project_id: str
        プロジェクトの ID
    name: str
        実験の名前
    date: str
        日付のディレクトリ名
    time: str
        時刻のディレクトリ名

    Returns
    ----------
    detail: RunDetail
        実験の詳細
    """
    data = get_run_data(request, project_id, name, date, time)
    detail = data.detail()
    detail.path = str(data.run_dir)

    # モデルの定義の名前は, プロジェクトの全ての実験の source.yaml だけを
    # 読んで決定 (コピーから起動し直した実験の元を辿るため)
    project = get_project(request, project_id)
    sources = {
        run_key(run_dir): read_source(run_dir)
        for _, run_dir in find_run_dirs(get_project_output_dirs(project))
    }
    sources[run_key(data.run_dir)] = detail.source
    detail.model = describe_models(Path(project.path), sources).get(
        run_key(data.run_dir)
    )

    return detail


@router.get(RUN_PATH + "/history", responses=NOT_FOUND)
def get_history(
    request: Request, project_id: str, name: str, date: str, time: str
) -> History:
    """
    実験の指標の推移を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    project_id: str
        プロジェクトの ID
    name: str
        実験の名前
    date: str
        日付のディレクトリ名
    time: str
        時刻のディレクトリ名

    Returns
    ----------
    history: History
        history.csv の中身, 無い場合はログから作り直したもの
    """
    history = get_run_data(request, project_id, name, date, time).history

    return history


@router.get(RUN_PATH + "/log", responses=NOT_FOUND)
def get_log(
    request: Request, project_id: str, name: str, date: str, time: str
) -> list[LogEntry]:
    """
    実験のログを返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    project_id: str
        プロジェクトの ID
    name: str
        実験の名前
    date: str
        日付のディレクトリ名
    time: str
        時刻のディレクトリ名

    Returns
    ----------
    entries: list[LogEntry]
        train.log の記録
    """
    entries = get_run_data(request, project_id, name, date, time).entries

    return entries


@router.get(RUN_PATH + "/results", responses=NOT_FOUND)
def get_results(
    request: Request, project_id: str, name: str, date: str, time: str
) -> RunResults:
    """
    実験の任意のファイル (task.yaml, evaluations/, samples/) を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    project_id: str
        プロジェクトの ID
    name: str
        実験の名前
    date: str
        日付のディレクトリ名
    time: str
        時刻のディレクトリ名

    Returns
    ----------
    results: RunResults
        何の実験か, データ全体の評価, 見本. 無い実験は空
    """
    project = get_project(request, project_id)
    output_dirs = get_project_output_dirs(project)
    try:
        run_dir = resolve_run_dir(output_dirs, f"{name}/{date}/{time}")
    except RunNotFoundError as error:
        raise HTTPException(404, str(error)) from error

    results = read_results(run_dir, project, get_store(request))

    return results


@router.get(
    RUN_PATH + "/trajectories/{trajectory}/estimate",
    responses={
        **NOT_FOUND,
        422: {"description": "見積もれない軌跡 (理由の文)"}
    }
)
def get_policy_estimate(
    request: Request, project_id: str, name: str, date: str, time: str,
    trajectory: str, policy: TargetPolicy = "uniform",
    epsilon: float = Query(0.1, ge=0.0, le=1.0),
    gamma: float = Query(1.0, ge=0.0, le=1.0)
) -> PolicyEstimate:
    """
    記録した軌跡から, 決まった形の方策の良さを見積もる関数

    Parameters
    ----------
    request: Request
        リクエスト
    project_id: str
        プロジェクトの ID
    name: str
        実験の名前
    date: str
        日付のディレクトリ名
    time: str
        時刻のディレクトリ名
    trajectory: str
        軌跡の名前 (trajectories/<名前>.csv)
    policy: TargetPolicy = "uniform"
        uniform (一様) か epsilon_greedy (記録で最も多い行動の ε-greedy)
    epsilon: float = Query(0.1, ge=0.0, le=1.0)
        ε-greedy の ε
    gamma: float = Query(1.0, ge=0.0, le=1.0)
        割引率

    Returns
    ----------
    estimate: PolicyEstimate
        ML-Found の estimate_policy_value の結果と, 見積もった方策
    """
    output_dirs = get_project_output_dirs(get_project(request, project_id))
    try:
        run_dir = resolve_run_dir(output_dirs, f"{name}/{date}/{time}")
        estimate = estimate_trajectory(
            run_dir, trajectory, policy, epsilon, gamma
        )
    except RunNotFoundError as error:
        raise HTTPException(404, str(error)) from error
    except PolicyEstimateError as error:
        raise HTTPException(422, str(error)) from error

    return estimate


@router.get(
    RUN_PATH + "/samples/cloud",
    responses={
        **NOT_FOUND,
        422: {"description": "読めない形か大きすぎる点群のファイル"}
    }
)
def get_sample_cloud(
    request: Request, project_id: str, name: str, date: str, time: str,
    path: str
) -> SampleCloud:
    """
    点群の見本の点を, ファイルのままの座標と元の座標で返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    project_id: str
        プロジェクトの ID
    name: str
        実験の名前
    date: str
        日付のディレクトリ名
    time: str
        時刻のディレクトリ名
    path: str
        見本の一覧の点群の見本の, 実験のディレクトリからの相対パス

    Returns
    ----------
    cloud: SampleCloud
        間引いた点, 元の座標, 単位, 元の座標に戻せない理由
    """
    output_dirs = get_project_output_dirs(get_project(request, project_id))
    try:
        run_dir = resolve_run_dir(output_dirs, f"{name}/{date}/{time}")
        cloud = read_sample_cloud(run_dir, path)
    except RunNotFoundError as error:
        raise HTTPException(404, str(error)) from error
    except SampleCloudError as error:
        raise HTTPException(422, str(error)) from error

    return cloud


@router.get(
    RUN_PATH + "/files/{file_path:path}", response_class=FileResponse,
    responses=NOT_FOUND
)
def get_file(
    request: Request, project_id: str, name: str, date: str, time: str,
    file_path: str
) -> FileResponse:
    """
    実験のディレクトリの中のファイルを返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    project_id: str
        プロジェクトの ID
    name: str
        実験の名前
    date: str
        日付のディレクトリ名
    time: str
        時刻のディレクトリ名
    file_path: str
        実験のディレクトリからの相対パス

    Returns
    ----------
    response: FileResponse
        ファイルの中身
    """
    output_dirs = get_project_output_dirs(get_project(request, project_id))
    try:
        run_dir = resolve_run_dir(output_dirs, f"{name}/{date}/{time}")
        path = resolve_run_file(run_dir, file_path)
    except RunNotFoundError as error:
        raise HTTPException(404, str(error)) from error

    # 方策パッケージを持つ実験の重みは配らない (使ってよいかは画面の外で人が
    # 決めるため)
    if is_withheld_weights(run_dir, path):
        raise HTTPException(
            403,
            "方策パッケージがある実験の重みは"
            "この段階からは配布しません。",
        )

    # 実験のファイルの中のスクリプトが API を呼べないように,
    # 画像と音はそのまま, 文字のファイルは text/plain, それ以外は保存させる
    # 形で返却
    headers = {
        "X-Content-Type-Options": "nosniff",
        "Content-Security-Policy": "sandbox; default-src 'none'"
    }
    suffix = path.suffix.lower()
    if suffix in IMAGE_SUFFIXES or suffix in AUDIO_SUFFIXES:
        response = FileResponse(path, headers=headers)
        return response
    if suffix in TEXT_SUFFIXES:
        response = FileResponse(
            path, headers=headers, media_type="text/plain; charset=utf-8"
        )
        return response

    response = FileResponse(
        path, headers=headers, filename=path.name,
        media_type="application/octet-stream"
    )

    return response


@router.get("/projects/{project_id}/params", responses=NOT_FOUND)
def list_params(request: Request, project_id: str) -> list[RunParams]:
    """
    プロジェクトの実験の config と結果を分析用に返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    project_id: str
        プロジェクトの ID

    Returns
    ----------
    params: list[RunParams]
        実験ごとの平らな config と結果, 読めない実験は除外
    """
    output_dirs = get_project_output_dirs(get_project(request, project_id))
    params = [
        item for item in (
            collect_params(output_dir, run_dir)
            for output_dir, run_dir in find_run_dirs(output_dirs)
        )
        if item is not None
    ]

    return params
