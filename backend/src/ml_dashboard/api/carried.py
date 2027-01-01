"""
前の問題で選んだモデルを学習した設定を, 次の問題の始まりの設定として預かる API

ML-Studio が次の問題を作った直後に, 2 つの問題の場所と, 選んだモデルを学習した
実験を渡す. 学習を始める画面は, 開くたびに今のテンプレートと比べた結果を読む
"""

import logging
from pathlib import Path
from typing import Any, Optional

import ml_quest
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from ml_dashboard.api.jobs import resolve_config
from ml_dashboard.api.routes import NOT_FOUND, get_project
from ml_dashboard.core.carried import (
    LOST_RUN,
    NO_PROJECT,
    NO_RUN,
    CarriedStore,
    Copied,
    changed_reason,
    copy_settings,
    entries_of,
    refused_before,
    sorts_of,
    split_changed,
)
from ml_dashboard.core.env_refs import config_without_env, flatten
from ml_dashboard.core.loader import import_ml_found
from ml_dashboard.core.parts import part_names
from ml_dashboard.core.problems import (
    problem_ids_every_part,
    read_record,
    stored_problem,
)
from ml_dashboard.core.projects import default_config_for, get_output_dirs
from ml_dashboard.core.runs import RunNotFoundError, resolve_run_dir

router = APIRouter()

LOGGER = logging.getLogger(__name__)

# 問題か設定を読めないときと, 預かれないときの応答
UNREADABLE: dict[int | str, dict[str, str]] = {
    422: {"description": "問題か学習の設定を読めないか, 保存場所に書けない"}
}


class SettingsCarry(BaseModel):
    # 次の問題, 前の問題と, 選んだモデルを学習した実験
    path: str = Field(description="次の問題の problem.yaml の場所")
    previous: str = Field(description="前の問題の problem.yaml の場所")
    run: Optional[str] = Field(
        default=None,
        description="選んだモデルを学習した実験 (前の問題の学習のプロジェクト"
        "の実験の保存場所からの <名前>/<日付>/<時刻>. 分からなければ無し)"
    )


class SettingsCarried(BaseModel):
    # 預かった設定
    name: str = Field(description="前の問題の名前")
    settings: dict[str, Any] = Field(
        description="預かった設定の, . でつないだ項目と値 (引き継がなければ空)"
    )
    reason: Optional[str] = Field(
        default=None, description="引き継がなかった理由 (引き継げば無し)"
    )


class StartEntry(BaseModel):
    # 学習を始める画面に入れる設定
    key: str = Field(description=". でつないだ項目")
    value: Any = Field(description="前の問題の値")
    template: Any = Field(description="今のテンプレートの値 (無ければ null)")


class StartSkipped(StartEntry):
    # 引き継がなかった設定
    reason: str = Field(description="引き継がなかった理由")


class StartSettings(BaseModel):
    # 学習を始める画面に出す, 前の問題の設定. reason があれば 1 つも入れて
    # いない
    name: str = Field(description="前の問題の名前")
    entries: list[StartEntry] = []
    skipped: list[StartSkipped] = []
    reason: Optional[str] = Field(
        default=None, description="全ての設定を引き継がなかった理由"
    )


def get_carried(request: Request) -> CarriedStore:
    """
    預かった設定を残すものを, アプリから取り出す関数

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    store: CarriedStore
        預かった設定を残すもの
    """
    store: CarriedStore = request.app.state.carried

    return store


def problem_id_of(root: Path, text: str) -> tuple[str, Path]:
    """
    送られた problem.yaml の場所を, 保存場所の問題の識別子にする関数

    Parameters
    ----------
    root: Path
        ML-Pathfinder の保存場所の problems
    text: str
        problem.yaml の場所

    Returns
    ----------
    found: tuple[str, Path]
        識別子と, 保存場所の problem.yaml

    Raises
    ----------
    HTTPException
        保存場所の問題のファイルでなければ 404
    """
    # 場所は比べるだけで, 開くのは識別子から求めた保存場所のファイル
    given = Path(text)
    path = stored_problem(root, given.parent.name)
    try:
        same = path is not None and given.resolve() == path.resolve()
    except (OSError, RuntimeError, ValueError):
        same = False
    if path is None or not same:
        raise HTTPException(404, f"問題 {text} が見つかりません。")

    return given.parent.name, path


def read_whole(path: Path) -> dict[str, Any]:
    """
    問題の設定を, 段を選ばずに読む関数

    Parameters
    ----------
    path: Path
        problem.yaml

    Returns
    ----------
    problem: dict[str, Any]
        問題の設定

    Raises
    ----------
    HTTPException
        読めないファイルは 422
    """
    try:
        problem: dict[str, Any] = ml_quest.load_problem(path)
    except Exception as error:
        LOGGER.warning("問題を読めません", exc_info=error)
        raise HTTPException(
            422, "問題の設定を読めません (ファイルが壊れているか、新しい"
            "バージョンのアプリで作った問題です)。"
        ) from error

    return problem


def copy_run(previous: Path, run: Optional[str]) -> Copied:
    """
    前の問題の学習のプロジェクトから, 実験の設定を写す関数

    Parameters
    ----------
    previous: Path
        前の問題の problem.yaml (段が 1 つの問題)
    run: Optional[str]
        実験 (<名前>/<日付>/<時刻>. 分からなければ None)

    Returns
    ----------
    copied: Copied
        写した設定か, 引き継がなかった理由
    """
    if run is None:
        return Copied({}, {}, NO_RUN)
    record, _ = read_record(previous)
    try:
        project = Path(record["project_path"]).resolve() if record else None
        if project is None or not project.is_dir():
            return Copied({}, {}, NO_PROJECT)
        run_dir = resolve_run_dir(get_output_dirs(project), run)
    except RunNotFoundError:
        return Copied({}, {}, LOST_RUN)
    except Exception as error:
        LOGGER.warning("前の問題のプロジェクトを開けません", exc_info=error)
        return Copied({}, {}, NO_PROJECT)
    copied = copy_settings(run_dir)

    return copied


def read_template(
    project_dir: Path, config: Path, script: Optional[str]
) -> dict[str, Any]:
    """
    学習を始める画面で選んだファイルのままの設定を, 平らにして読む関数

    Parameters
    ----------
    project_dir: Path
        学習のプロジェクトのディレクトリ
    config: Path
        選んだ experiment の config
    script: Optional[str]
        学習のスクリプトの名前

    Returns
    ----------
    template: dict[str, Any]
        . でつないだ項目と値 (環境変数を引く値は書いたまま)

    Raises
    ----------
    HTTPException
        読めなければ 422
    """
    import_ml_found()
    from ml_found.config import load_config

    default = default_config_for(project_dir, script)
    try:
        cfg, _ = load_config(str(default), str(config))
        template = flatten(config_without_env(cfg))
    except Exception as error:
        LOGGER.warning("学習の設定を読めません", exc_info=error)
        raise HTTPException(
            422, "このプロジェクトの学習の設定を読めないので、前の問題の設定を"
            "入れられません。「学習の設定を確認する」を押すと、直すところが"
            "分かります。"
        ) from error

    return template


@router.post("/problems/carry", responses=NOT_FOUND | UNREADABLE)
def carry_settings(request: Request, body: SettingsCarry) -> SettingsCarried:
    """
    前の問題で選んだモデルを学習した設定を, 次の問題の始まりの設定として預かる
    関数

    今の設定を写しておくので, 後で前の問題を変えても消しても, 次の問題は
    変わらない. 引き継げないときも, 理由を画面に出すために記録を残す. 同じ
    問題にもう一度頼まれたら, 前の記録と入れ替える

    Parameters
    ----------
    request: Request
        リクエスト
    body: SettingsCarry
        次の問題と前の問題の場所と, 選んだモデルを学習した実験

    Returns
    ----------
    carried: SettingsCarried
        預かった設定か, 引き継がなかった理由

    Raises
    ----------
    HTTPException
        保存場所に無い問題は 404, 読めないか, 記録を書けなければ 422
    """
    root: Path = request.app.state.problems_dir
    problem_id, path = problem_id_of(root, body.path)
    previous = problem_id_of(root, body.previous)[1]
    after, before = read_whole(path), read_whole(previous)
    sorts = None if part_names(before) else sorts_of(before)
    refused = refused_before(before, sorts)
    copied = (
        copy_run(previous, body.run) if refused is None
        else Copied({}, {}, refused)
    )
    name = str(before.get("name"))
    record = {
        "path": str(path.parent.resolve() / path.name),
        "created": str(after.get("created_at")), "name": name, "sorts": sorts,
        **copied._asdict()
    }
    store = get_carried(request)
    try:
        store.keep(problem_id, record)
    except OSError as error:
        raise HTTPException(
            422, f"学習・評価の保存場所に書けません: {error}"
        ) from error
    store.sweep(root)
    carried = SettingsCarried(
        name=name, settings=copied.settings, reason=copied.reason
    )

    return carried


@router.get(
    "/projects/{project_id}/carried", responses=NOT_FOUND | UNREADABLE
)
def read_carried(
    request: Request, project_id: str, config_path: str,
    script: Optional[str] = None
) -> Optional[StartSettings]:
    """
    学習を始める画面に入れる, 前の問題の設定を返す関数

    次の問題を作った後に, 使う人が問題の答えやテンプレートを変えることがあるの
    で,
    入れられるかは開くたびに確かめる

    Parameters
    ----------
    request: Request
        リクエスト
    project_id: str
        プロジェクトの ID
    config_path: str
        選んだ experiment の config の, プロジェクトからの相対パス
    script: Optional[str] = None
        学習のスクリプトの名前

    Returns
    ----------
    settings: Optional[StartSettings]
        入れる設定と引き継がなかった設定 (頼まれていない問題は None)

    Raises
    ----------
    HTTPException
        プロジェクトか config が無ければ 404, 読めなければ 422
    """
    project = get_project(request, project_id)
    config = resolve_config(project, config_path)
    root: Path = request.app.state.problems_dir
    project_dir = Path(project.path)
    found = problem_ids_every_part(root).get(str(project_dir.resolve()))
    path = stored_problem(root, found[0]) if found else None
    record = get_carried(request).read(found[0]) if found else None
    if path is None or record is None:
        return None
    after = read_whole(path)
    # 同じ識別子で作り直した別の問題には使わない
    if record.get("created") != str(after.get("created_at")):
        return None

    name = str(record.get("name"))
    reason = record.get("reason") or changed_reason(record.get("sorts"), after)
    if reason is not None:
        return StartSettings(name=name, reason=reason)
    template = read_template(project_dir, config, script)
    entries, unknown = entries_of(record["settings"], template)
    others, skipped = split_changed(record["changed"], template)
    settings = StartSettings(
        name=name,
        entries=[StartEntry(**item._asdict()) for item in entries + others],
        skipped=[
            StartSkipped(**item._asdict()) for item in unknown + skipped
        ]
    )

    return settings
