from pathlib import Path

from fastapi import APIRouter, HTTPException, Request

from ml_dashboard.api.routes import (
    NOT_FOUND,
    get_project,
    get_project_output_dirs,
    get_run_data,
)
from ml_dashboard.core.policy_trials import (
    NOT_CONFIRMED,
    PolicyMeasurement,
    PolicyMeasurementRequest,
    PolicyRef,
    PolicySimulation,
    PolicyTrials,
    copy_late,
    describe_simulation,
)
from ml_dashboard.core.runs import RunNotFoundError, resolve_run_dir

router = APIRouter()

# 方策を動かせない場合の応答
REFUSED: dict[int | str, dict[str, str]] = {
    400: {"description": "動かせない方策か環境, 違う形の評価"}
}


def get_policy_trials(request: Request) -> PolicyTrials:
    """
    アプリの, 方策を動かす管理を取り出す関数

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    trials: PolicyTrials
        方策を動かす管理
    """
    trials: PolicyTrials = request.app.state.policy_trials

    return trials


def find_run_dir(request: Request, ref: PolicyRef) -> Path:
    """
    方策を学習した実験のディレクトリを探す関数

    Parameters
    ----------
    request: Request
        リクエスト
    ref: PolicyRef
        プロジェクトと実験の ID

    Returns
    ----------
    run_dir: Path
        実験のディレクトリ

    Raises
    ----------
    HTTPException
        プロジェクトか実験が無い場合は 404
    """
    places = get_project_output_dirs(get_project(request, ref.project_id))
    try:
        run_dir = resolve_run_dir(places, ref.run_id)
    except RunNotFoundError as error:
        raise HTTPException(404, str(error)) from error

    return run_dir


@router.get(
    "/projects/{project_id}/runs/{name}/{date}/{time}/simulation",
    responses=NOT_FOUND
)
def read_simulation(
    request: Request, project_id: str, name: str, date: str, time: str
) -> PolicySimulation:
    """
    実験の環境のコピーと, 方策を比べるときにそのまま渡せる評価を返す関数

    環境は動かさない. 画面を開くだけで呼んでよい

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
    simulation: PolicySimulation
        環境のコピー, 成功を知らせるか, 評価
    """
    data = get_run_data(request, project_id, name, date, time)
    simulation = describe_simulation(data.run_dir)

    return simulation


@router.post(
    "/projects/{project_id}/runs/{name}/{date}/{time}/simulation",
    responses=NOT_FOUND | REFUSED
)
def copy_simulation(
    request: Request, project_id: str, name: str, date: str, time: str,
    simulator: bool = False
) -> PolicySimulation:
    """
    環境のコピーが無い前の実験に, 今のプロジェクトの環境をコピーする関数

    どのファイルを読むかを調べるために, 環境を 1 度だけ作って初めの状態に
    する. コピーが既にあれば何もしない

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
    simulator: bool = False
        シミュレータだけで動くことを, ユーザーが確かめたか

    Returns
    ----------
    simulation: PolicySimulation
        環境のコピー, 成功を知らせるか, 評価
    """
    data = get_run_data(request, project_id, name, date, time)
    project = get_project(request, project_id)
    if not simulator:
        raise HTTPException(400, NOT_CONFIRMED)
    try:
        copy_late(project.python, Path(project.path), data.run_dir,
                  get_project_output_dirs(project))
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    simulation = describe_simulation(data.run_dir)

    return simulation


@router.post(
    "/policy-measurements", status_code=201, responses=NOT_FOUND | REFUSED
)
def start_policy_measurement(
    request: Request, body: PolicyMeasurementRequest
) -> PolicyMeasurement:
    """
    1 つか 2 つの方策を, 渡された環境と条件で動かし始める関数

    同じ要求が動いていればそれを返し, 前に同じ条件で動かしていれば, 動かさ
    ずに終わった結果を返す

    Parameters
    ----------
    request: Request
        リクエスト
    body: PolicyMeasurementRequest
        評価, 問い, 方策

    Returns
    ----------
    found: PolicyMeasurement
        動かした記録 (進み具合は番号で読む)
    """
    refs = [body.policy, *([] if body.other is None else [body.other])]
    run_dirs = [find_run_dir(request, ref) for ref in refs]
    python = get_project(request, body.policy.project_id).python
    try:
        found = get_policy_trials(request).start(body, run_dirs, python)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error

    return found


@router.get(
    "/policy-measurements/{measurement_id}", responses=NOT_FOUND
)
def read_policy_measurement(
    request: Request, measurement_id: str
) -> PolicyMeasurement:
    """
    方策を動かした進み具合と, 終わっていれば結果を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    measurement_id: str
        記録の番号

    Returns
    ----------
    found: PolicyMeasurement
        動かした記録
    """
    try:
        found = get_policy_trials(request).get(measurement_id)
    except LookupError as error:
        raise HTTPException(404, str(error.args[0])) from error

    return found


@router.post(
    "/policy-measurements/{measurement_id}/stop", responses=NOT_FOUND
)
def stop_policy_measurement(
    request: Request, measurement_id: str
) -> PolicyMeasurement:
    """
    動いている方策を止める関数 (もう一度始めると, 続きから動かす)

    Parameters
    ----------
    request: Request
        リクエスト
    measurement_id: str
        記録の番号

    Returns
    ----------
    found: PolicyMeasurement
        動かした記録
    """
    try:
        found = get_policy_trials(request).stop(measurement_id)
    except LookupError as error:
        raise HTTPException(404, str(error.args[0])) from error

    return found
