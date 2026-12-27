import shutil
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from ml_dashboard.api.batches import job_running
from ml_dashboard.core.batches import BatchActiveError
from ml_dashboard.core.batches import is_active as batch_active
from ml_dashboard.core.jobs import is_job_id
from ml_dashboard.core.models import OwnedCount, OwnedKept, OwnedSummary
from ml_dashboard.core.owned import SHARED_REASON, owned_places, shared_places
from ml_dashboard.core.problems import is_folder_name
from ml_dashboard.core.projects import Project

router = APIRouter()

# 画面に出す物の名前 (出す順)
PROJECT_LABEL = "学習のプロジェクトの登録"
JOB_LABEL = "学習のジョブ"
BATCH_LABEL = "候補のまとまり"
NOTE_LABEL = "実験のメモ"
ENVIRONMENT_LABEL = "環境のジョブ"
LABELS = (PROJECT_LABEL, JOB_LABEL, BATCH_LABEL, NOTE_LABEL, ENVIRONMENT_LABEL)

# 途中の処理があって消せない理由 (画面の文)
JOB_BUSY = (
    "学習のジョブが実行中です。止めて、終わってから消してください。"
)
COLAB_BUSY = (
    "Colab の GPU を解放している途中です。解放が終わってから消してください。"
)
BATCH_BUSY = (
    "候補のまとまりを進めている途中です。取りやめてから消してください。"
)
ENVIRONMENT_BUSY = (
    "学習の環境を作っている途中です。終わってから消してください。"
)

# 消す API が同時に 2 つ動かないようにするロック (アプリが 1 つのプロセスで
# 1 つの保存場所を持つため, モジュールに 1 つ)
DELETE_LOCK = threading.Lock()


class OwnedRequest(BaseModel):
    # 消す問題の識別子, problem.yaml の場所, 学習のプロジェクトの場所
    # (ML-Studio が ML-Pathfinder から読んだもの)
    problem_id: str
    problem_file: Optional[str] = None
    projects: list[str] = []


@dataclass
class ProjectOwned:
    # 登録したプロジェクト 1 件につながる, 保存場所の中の物
    project: Project
    shared: bool
    jobs: list[str] = field(default_factory=list)
    batches: list[str] = field(default_factory=list)
    notes: int = 0
    environment: bool = False
    busy: list[str] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        """
        画面に出す物の名前ごとの数を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        counts: dict[str, int]
            名前ごとの数
        """
        counts = {
            PROJECT_LABEL: 1, JOB_LABEL: len(self.jobs),
            BATCH_LABEL: len(self.batches), NOTE_LABEL: self.notes,
            ENVIRONMENT_LABEL: int(self.environment)
        }

        return counts


def collect_project(app: Any, project: Project, shared: bool) -> ProjectOwned:
    """
    登録したプロジェクト 1 件につながる, 保存場所の中の物と途中の処理を
    集める関数

    Parameters
    ----------
    app: Any
        API のアプリ (FastAPI)
    project: Project
        プロジェクト (登録を外した後でもよい)
    shared: bool
        ほかの問題も場所を記録しているか

    Returns
    ----------
    item: ProjectOwned
        ジョブ, 候補のまとまり, メモ, 環境のジョブと, 途中の処理の理由
    """
    item = ProjectOwned(project=project, shared=shared)

    # 学習のジョブ. 記録だけを読み, 実行中のものはプロセスで確かめる
    jobs = app.state.jobs
    for path in sorted(jobs.jobs_dir.glob("*/job.json")):
        job = jobs.load(path.parent.name)
        if job is None or job.project_id != project.id:
            continue
        item.jobs.append(job.id)
        running = job.status == "running" and jobs.is_active(job, project)
        if running and JOB_BUSY not in item.busy:
            item.busy.append(JOB_BUSY)
        # 記録を消すと, 残った GPU を解放できなくなる
        if (
            not running and jobs.holds_colab(job.id)
            and COLAB_BUSY not in item.busy
        ):
            item.busy.append(COLAB_BUSY)

    # 候補のまとまり
    # 消す所 (BatchManager.remove) は保存された記録で終わったかを見るので,
    # 読み直した結果が終わっていても, 記録が途中なら途中と見る (ほかの
    # プロセスが持ち主で, まだ記録を書き換えていない間)
    batches = app.state.batches
    listed = [
        batch for batch in batches.list_batches()
        if batch.project_id == project.id
    ]
    item.batches = [batch.id for batch in listed]
    active = batches.active_for(
        project.id, lambda job_id: job_running(app, job_id)
    )
    if active is not None or any(batch_active(batch) for batch in listed):
        item.busy.append(BATCH_BUSY)

    # 実験のメモと環境のジョブ
    item.notes = len(app.state.notes.load(project.id))
    environments = app.state.environments
    item.environment = environments.job_dir(project.id).exists()
    if environments.running(project.id):
        item.busy.append(ENVIRONMENT_BUSY)

    return item


def collect(app: Any, body: OwnedRequest) -> list[ProjectOwned]:
    """
    問題につながる登録したプロジェクトと, 保存場所の中の物を集める関数

    Parameters
    ----------
    app: Any
        API のアプリ (FastAPI)
    body: OwnedRequest
        問題の識別子と学習のプロジェクトの場所

    Returns
    ----------
    owned: list[ProjectOwned]
        場所を登録したプロジェクトごとの物と途中の処理 (場所の名前の順)
    """
    # 登録は場所 (リンクを辿った場所) で 1 件だけ
    root: Path = app.state.problems_dir
    places = owned_places(root, body.problem_id, body.projects)
    shared = shared_places(root, body.problem_id)
    by_path = {project.path: project for project in app.state.store.load()}
    owned = [
        collect_project(app, by_path[place], place in shared)
        for place in places if place in by_path
    ]

    return owned


def summarize(owned: list[ProjectOwned]) -> OwnedSummary:
    """
    集めた物を, 消える物と残る物の数と途中の処理の理由にまとめる関数

    Parameters
    ----------
    owned: list[ProjectOwned]
        プロジェクトごとの物

    Returns
    ----------
    summary: OwnedSummary
        数が 0 の名前を除いた, 消える物と残る物. 途中の処理の理由
    """
    removed = dict.fromkeys(LABELS, 0)
    kept = dict.fromkeys(LABELS, 0)
    busy: list[str] = []
    for item in owned:
        target = kept if item.shared else removed
        for label, count in item.counts().items():
            target[label] += count
        busy += [reason for reason in item.busy if reason not in busy]
    summary = OwnedSummary(
        remove=[
            OwnedCount(label=label, count=count)
            for label, count in removed.items() if count
        ],
        keep=[
            OwnedKept(label=label, count=count, reason=SHARED_REASON)
            for label, count in kept.items() if count
        ],
        busy="".join(busy) or None
    )

    return summary


def remove_dir(path: Path) -> None:
    """
    保存場所の中のディレクトリを消す関数 (リンクは辿らずにリンクだけを消す)

    Parameters
    ----------
    path: Path
        消すディレクトリ

    Returns
    ----------
    None
    """
    if path.is_symlink():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)


def remove_owned(app: Any, item: ProjectOwned) -> None:
    """
    登録を外したプロジェクトの, 保存場所の中の物を消す関数

    Parameters
    ----------
    app: Any
        API のアプリ (FastAPI)
    item: ProjectOwned
        消すプロジェクトの物

    Returns
    ----------
    None
    """
    # 候補のまとまりは, まとまりのロックの中で終わったことを確かめて消す
    for batch_id in item.batches:
        app.state.batches.remove(batch_id)
    jobs = app.state.jobs
    with jobs.lock:
        for job_id in item.jobs:
            if is_job_id(job_id):
                remove_dir(jobs.job_dir(job_id))
    app.state.notes.remove(item.project.id)
    environments = app.state.environments
    with environments.lock:
        remove_dir(environments.job_dir(item.project.id))


def unregister(app: Any, owned: list[ProjectOwned]) -> list[Project]:
    """
    共有していないプロジェクトの登録を外す関数

    Parameters
    ----------
    app: Any
        API のアプリ (FastAPI)
    owned: list[ProjectOwned]
        プロジェクトごとの物

    Returns
    ----------
    removed: list[Project]
        外した登録
    """
    store = app.state.store
    ids = {item.project.id for item in owned if not item.shared}
    with store.lock:
        projects = store.load()
        removed = [project for project in projects if project.id in ids]
        if removed:
            store.save([
                project for project in projects if project.id not in ids
            ])

    return removed


def register_again(app: Any, removed: list[Project]) -> None:
    """
    外した登録を戻す関数 (外した後に途中の処理が始まっていた場合)

    Parameters
    ----------
    app: Any
        API のアプリ (FastAPI)
    removed: list[Project]
        外した登録

    Returns
    ----------
    None
    """
    store = app.state.store
    with store.lock:
        projects = store.load()
        known = {project.id for project in projects}
        store.save(
            projects + [item for item in removed if item.id not in known]
        )


@router.post("/problems/owned")
def count_owned(request: Request, body: OwnedRequest) -> OwnedSummary:
    """
    問題と一緒に消える物と残る物を数える関数 (何も変えない)

    Parameters
    ----------
    request: Request
        リクエスト
    body: OwnedRequest
        問題の識別子と学習のプロジェクトの場所

    Returns
    ----------
    summary: OwnedSummary
        消える物と残る物の数と, 途中の処理があれば理由
    """
    summary = summarize(collect(request.app, body))

    return summary


@router.post(
    "/problems/owned/delete",
    responses={409: {"description": "途中の処理があり消せない"}}
)
def delete_owned(request: Request, body: OwnedRequest) -> OwnedSummary:
    """
    問題につながる, 保存場所の中の物を消す関数

    共有していない学習のプロジェクトの登録と, そのジョブ, 候補のまとまり,
    メモ, 環境のジョブの記録と, 前の問題から預かった学習の設定を消す. 学習の
    プロジェクトのフォルダ (実験と .venv) は消さない. 途中の処理があれば
    何も消さずに 409

    Parameters
    ----------
    request: Request
        リクエスト
    body: OwnedRequest
        問題の識別子と学習のプロジェクトの場所

    Returns
    ----------
    summary: OwnedSummary
        消した物と残した物の数
    """
    app = request.app
    with DELETE_LOCK:
        first = collect(app, body)
        summary = summarize(first)
        if summary.busy is not None:
            raise HTTPException(409, summary.busy)

        # 先に登録を外し, 新しい学習と環境のジョブを始められなくする. 外す
        # 所だけを, 学習と環境のジョブを始める所と同じロックの中で行う
        # (始める所はロックの中で登録がまだあるかをもう一度確認する).
        # 外した後の消す側の再確認はロックの外で行う (まとまりの進め方が
        # 「まとまりのロック → launch_lock」の順で取るため). 最初の確認から
        # 外すまでの間に始まっていれば, 登録を戻して断る
        with app.state.environments.launch_lock:
            removed = unregister(app, first)
        owned = [
            collect_project(app, project, False) for project in removed
        ]
        racing = [reason for item in owned for reason in item.busy]
        if racing:
            register_again(app, removed)
            raise HTTPException(409, racing[0])

        # 外したプロジェクトの, 保存場所の中の物を消す. 途中で失敗したら
        # 登録を戻す (もう一度呼べば残りを消せるように)
        try:
            for item in owned:
                remove_owned(app, item)
        except BatchActiveError as error:
            register_again(app, removed)
            raise HTTPException(409, BATCH_BUSY) from error
        except OSError as error:
            register_again(app, removed)
            raise HTTPException(
                500,
                "学習・評価の段階の記録を消せませんでした (学習の"
                f"プロジェクトの登録は戻しました): {error}"
            ) from error

        # 前の問題から預かった設定は, 使う人が作った物ではないので数えない
        if is_folder_name(body.problem_id):
            app.state.carried.drop(body.problem_id)

        # 返す数は, 実際に消した物と残した物
        summary = summarize(owned + [item for item in first if item.shared])

    return summary
