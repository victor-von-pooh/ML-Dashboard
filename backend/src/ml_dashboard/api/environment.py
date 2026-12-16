from functools import partial
from typing import Literal, Optional

from fastapi import APIRouter, FastAPI, HTTPException, Request
from pydantic import BaseModel, model_validator

from ml_dashboard.api.batches import BatchCreate, create_batch
from ml_dashboard.api.jobs import (
    JobCreate,
    create_job,
    describe,
    get_jobs,
    project_map,
)
from ml_dashboard.api.routes import NOT_FOUND, get_project
from ml_dashboard.core.environment import EnvironmentJobs, check_readiness
from ml_dashboard.core.models import EnvironmentJob, ProjectReadiness
from ml_dashboard.unexpected import message_of

router = APIRouter()

# 環境のジョブを始められない場合の応答
CONFLICT: dict[int | str, dict[str, str]] = {
    400: {"description": "入れるものが無い"},
    409: {"description": "動いているか, 確認した後に変わった"}
}


class EnvironmentRequest(BaseModel):
    # ユーザーが画面で確かめたコマンド (学習の準備の commands と同じもの)
    commands: list[list[str]]
    # 終わった後に起動する学習か候補のまとまり (どちらか片方か, どちらも
    # 無し). 「学習を開始」から環境を作るときに, 画面を離れても始めるため
    then_job: Optional[JobCreate] = None
    then_batch: Optional[BatchCreate] = None

    @model_validator(mode="after")
    def one_then(self) -> "EnvironmentRequest":
        """
        終わった後に起動するものが 1 つ以下かを確かめる関数

        Returns
        ----------
        request: EnvironmentRequest
            確かめた要求

        Raises
        ----------
        ValueError
            学習と候補のまとまりの両方を渡した場合
        """
        if self.then_job is not None and self.then_batch is not None:
            raise ValueError("then_job と then_batch はどちらか片方だけ")

        return self


def get_environment_jobs(request: Request) -> EnvironmentJobs:
    """
    アプリの環境のジョブの管理を取り出す関数

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    jobs: EnvironmentJobs
        環境のジョブの管理
    """
    jobs: EnvironmentJobs = request.app.state.environments

    return jobs


@router.get("/projects/{project_id}/readiness", responses=NOT_FOUND)
def read_readiness(
    request: Request, project_id: str, refresh: bool = False
) -> ProjectReadiness:
    """
    プロジェクトの学習の準備 (データセット, モデルの定義, 環境) を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    project_id: str
        プロジェクトの ID
    refresh: bool = False
        キャッシュした確認の結果を使わずに確かめ直す場合は True

    Returns
    ----------
    readiness: ProjectReadiness
        確かめた結果, 入れるコマンド, 最後の環境のジョブ
    """
    project = get_project(request, project_id)
    readiness = check_readiness(project, refresh=refresh)
    readiness.job = get_environment_jobs(request).get(project.id)

    return readiness


@router.get("/projects/{project_id}/environment", responses=NOT_FOUND)
def read_environment_job(
    request: Request, project_id: str
) -> Optional[EnvironmentJob]:
    """
    プロジェクトの最後の環境のジョブと出力の末尾を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    project_id: str
        プロジェクトの ID

    Returns
    ----------
    job: Optional[EnvironmentJob]
        ジョブ, 無い場合は null
    """
    project = get_project(request, project_id)
    job = get_environment_jobs(request).get(project.id)

    return job


@router.post(
    "/projects/{project_id}/environment", status_code=201,
    responses=NOT_FOUND | CONFLICT
)
def start_environment_job(
    request: Request, project_id: str, body: EnvironmentRequest
) -> EnvironmentJob:
    """
    プロジェクトの .venv を作るか, 足りないものを入れるジョブを始める関数

    画面でユーザーが確かめたコマンドが, 今の確認の結果と同じ場合だけ
    動かす (確かめた内容と違うものを入れないため)

    Parameters
    ----------
    request: Request
        リクエスト
    project_id: str
        プロジェクトの ID
    body: EnvironmentRequest
        ユーザーが確かめたコマンド

    Returns
    ----------
    job: EnvironmentJob
        始めたジョブ
    """
    # 学習が動いていないことは, 学習の起動と共有するロックの中で確かめる
    project = get_project(request, project_id)
    then: Optional[
        tuple[Literal["job", "batch"], JobCreate | BatchCreate]
    ] = None
    if body.then_job is not None:
        then = ("job", body.then_job)
    elif body.then_batch is not None:
        then = ("batch", body.then_batch)
    try:
        job = get_environment_jobs(request).start(
            project, body.commands, partial(training_running, request),
            None if then is None else (
                then[0],
                partial(launch_after, request.app, project.id, then[1])
            )
        )
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    except (RuntimeError, LookupError) as error:
        raise HTTPException(409, str(error)) from error

    return job


def training_running(request: Request, project_id: str) -> bool:
    """
    プロジェクトの学習のジョブが動いているかを返す関数

    動いている学習の環境のパッケージを入れ替えると, 後から読み込む所で
    学習が壊れるため, 環境のジョブを始める前に確かめる

    Parameters
    ----------
    request: Request
        リクエスト
    project_id: str
        プロジェクトの ID

    Returns
    ----------
    running: bool
        動いている学習のジョブがある場合は True
    """
    # 状態は取得のたびに更新されるので, 一覧から今の状態を見る
    jobs = get_jobs(request).list_jobs(project_map(request))
    running = any(
        job.project_id == project_id and job.status == "running"
        for job in jobs
    )

    return running


def needs_environment(readiness: ProjectReadiness) -> bool:
    """
    学習の前にまだ環境を作る必要があるかを返す関数 (画面の
    needsEnvironment と同じ決め方)

    Parameters
    ----------
    readiness: ProjectReadiness
        学習の準備

    Returns
    ----------
    needed: bool
        入れる先がプロジェクトの .venv で, まだ無いか, ML-Found が無いか,
        学習に使う Python を付け替えていない場合は True
    """
    needed = readiness.managed and (
        not readiness.environment_exists or readiness.ml_found is False
        or readiness.switch_python
    )

    return needed


def launch_after(
    app: FastAPI, project_id: str, body: JobCreate | BatchCreate
) -> str:
    """
    環境のジョブが終わった後に, 準備を確かめ直して学習か候補のまとまりを
    起動する関数 (環境のジョブのスレッドで動く)

    Parameters
    ----------
    app: FastAPI
        アプリ (起動の API と同じ状態を使う)
    project_id: str
        プロジェクトの ID
    body: JobCreate | BatchCreate
        学習の起動 (JobCreate) か候補のまとまり (BatchCreate) の中身

    Returns
    ----------
    launched_id: str
        起動したジョブかまとまりの ID

    Raises
    ----------
    RuntimeError
        起動できなかった場合 (文は画面に出す理由)
    """
    # 起動の API を, アプリだけを持つリクエストで呼ぶ (付け替えた Python
    # を使うよう, プロジェクトは登録から読み直す)
    request = Request({"type": "http", "app": app})
    try:
        project = get_project(request, project_id)
        if needs_environment(check_readiness(project, refresh=True)):
            raise RuntimeError(
                "環境のジョブは終わりましたが、まだ足りないものがあります。"
            )
        if isinstance(body, JobCreate):
            launched_id = create_job(request, project_id, body).id
        else:
            launched_id = create_batch(request, project_id, body).id
    except HTTPException as error:
        raise RuntimeError(str(error.detail)) from error
    except RuntimeError:
        raise
    except Exception as error:
        raise RuntimeError(
            message_of(error, "学習の起動に失敗しました", describe(error))
        ) from error

    return launched_id
