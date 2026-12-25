import tempfile
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from ml_dashboard.api.jobs import (
    BAD_REQUEST,
    MAX_CONFIG_BYTES,
    describe,
    resolve_default,
)
from ml_dashboard.api.routes import NOT_FOUND, get_project
from ml_dashboard.core.colab_cli import (
    GPU_MEMORY,
    ColabError,
    ColabGpu,
    LoginFlow,
    LoginRequiredError,
    read_usage,
)
from ml_dashboard.core.colab_files import (
    SEND_BYTES_PER_SEC,
    ColabFilesError,
)
from ml_dashboard.core.colab_launch import (
    CPU_WARNING,
    check_colab_config,
    colab_device,
    load_launch_config,
    plan_send,
)
from ml_dashboard.core.projects import default_config_for
from ml_dashboard.unexpected import mark_user_code

router = APIRouter()


class ColabGpuInfo(BaseModel):
    name: ColabGpu
    # GPU のメモリ (GB)
    memory_gb: int


class ColabStatus(BaseModel):
    # ログインしているか. 確認できない場合は None で, error に理由
    logged_in: Optional[bool]
    # 残高 (コンピューティング ユニット) と, 今 1 時間あたりに減る量
    balance: Optional[float] = None
    rate: Optional[float] = None
    error: Optional[str] = None
    gpus: list[ColabGpuInfo]


class ColabLogin(BaseModel):
    # ユーザーがブラウザで開く Google のログインのページ
    url: str


class ColabLoginCode(BaseModel):
    # Google のページに出たコード
    code: str


class ColabPlanRequest(BaseModel):
    # experiment の config の中身
    text: str
    # 学習のスクリプトと, 元にする default の config (起動と同じ選び方)
    script: Optional[str] = None
    default_config: Optional[str] = None


class ColabPlan(BaseModel):
    # 送るファイルの数と大きさ (バイト), 送る時間の目安 (秒)
    files: int
    size: int
    seconds: float
    # 送るもののうち, プロジェクトの外にある場所と, 前の実験 (再開元など).
    # 起動のときに, 画面で確認した場所として JobCreate に渡す
    outside: list[str]
    runs: list[str]
    # 学習の設定についての注意 (CPU を選んでいる場合など)
    warnings: list[str]


def get_login(request: Request) -> LoginFlow:
    """
    アプリに保存したログインの流れを取得する関数

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    login: LoginFlow
        ログインの流れ
    """
    login: LoginFlow = request.app.state.colab_login

    return login


@router.get("/colab")
def read_colab() -> ColabStatus:
    """
    Colab にログインしているかと, 残高, 選べる GPU を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    status: ColabStatus
        Colab の状態
    """
    gpus = [
        ColabGpuInfo(name=name, memory_gb=memory)
        for name, memory in GPU_MEMORY.items()
    ]
    try:
        balance, rate = read_usage()
    except LoginRequiredError:
        return ColabStatus(logged_in=False, gpus=gpus)
    except ColabError as error:
        return ColabStatus(logged_in=None, error=str(error), gpus=gpus)
    status = ColabStatus(
        logged_in=True, balance=balance, rate=rate, gpus=gpus
    )

    return status


@router.post("/colab/login", responses=BAD_REQUEST)
def start_colab_login(request: Request) -> ColabLogin:
    """
    Google アカウントでのログインを始める関数

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    login: ColabLogin
        ユーザーがブラウザで開くページ
    """
    try:
        login = ColabLogin(url=get_login(request).start())
    except ColabError as error:
        raise HTTPException(400, str(error)) from error

    return login


@router.post("/colab/login/code", status_code=204, responses=BAD_REQUEST)
def finish_colab_login(request: Request, body: ColabLoginCode) -> None:
    """
    Google のページに出たコードを受け取り, ログインを終える関数

    Parameters
    ----------
    request: Request
        リクエスト
    body: ColabLoginCode
        コード

    Returns
    ----------
    None
    """
    if not body.code.strip():
        raise HTTPException(
            400, "Google のページに出たコードを入れてください。"
        )
    try:
        get_login(request).finish(body.code)
    except ColabError as error:
        raise HTTPException(400, str(error)) from error


@router.post(
    "/projects/{project_id}/colab-plan", responses=NOT_FOUND | BAD_REQUEST
)
def plan_colab(
    request: Request, project_id: str, body: ColabPlanRequest
) -> ColabPlan:
    """
    Colab で学習するときに送る物の, 数と大きさと場所を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    project_id: str
        プロジェクトの ID
    body: ColabPlanRequest
        学習の設定

    Returns
    ----------
    plan: ColabPlan
        送る物
    """
    project = get_project(request, project_id)
    if len(body.text.encode()) > MAX_CONFIG_BYTES:
        raise HTTPException(400, "学習の設定が大きすぎます。")
    default_path = resolve_default(
        project, body.default_config
    ) or default_config_for(Path(project.path), body.script)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "experiment.yaml"
        path.write_text(body.text, encoding="utf-8")
        try:
            cfg = load_launch_config(default_path, path)
            refused = check_colab_config(cfg)
            if refused is None:
                device, refused = colab_device(cfg.experiment.device)
            # 起動でも断るものは, 送ってよいかを確認してもらう前に断る
            if refused is not None:
                raise ColabFilesError(refused)
            plan = plan_send(project, cfg)
        except ColabFilesError as error:
            raise HTTPException(400, str(error)) from error
        except Exception as error:
            # ユーザーが書いた設定の読み込みなので, 種類と文をそのまま出す
            message = describe(error).replace(str(path), "experiment.yaml")
            raise mark_user_code(HTTPException(
                400, f"学習の設定にエラーがあります: {message}"
            )) from error
    result = ColabPlan(
        files=len(plan.files), size=plan.size,
        seconds=plan.size / SEND_BYTES_PER_SEC, outside=plan.outside,
        runs=plan.runs, warnings=[CPU_WARNING] if device == "cpu" else []
    )

    return result
