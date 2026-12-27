import json
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest
from fastapi.testclient import TestClient

from ml_dashboard.api import environment as environment_api
from ml_dashboard.core import environment
from ml_dashboard.core.environment import EnvironmentJobs
from ml_dashboard.core.jobs import JobManager
from ml_dashboard.core.loader import import_ml_found
from ml_dashboard.core.requirements import REPORT_CACHE, REPORT_MARK
from ml_dashboard.unexpected import UNEXPECTED_REASON

from conftest import api_app

# ML-Found と段階のライブラリの pip の指定
FOUND = "ml-found @ git+https://github.com/victor-von-pooh/ML-Found.git"
EDA = "ml-eda[parquet] @ git+https://github.com/victor-von-pooh/ML-EDA.git"

# 学習の準備を持つ default の config
READY_CONFIG = """\
experiment:
  name: demo
  output_dir: outputs
data:
  dataset: outputs/dataset
model:
  spec: models/model.yaml
requires: [eda, ros2, project_only]
"""


@pytest.fixture(autouse=True)
def mock_commands(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """
    pip で入れずに, 中身の無い .venv だけを作るように差し替える関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        差し替えに使う

    Returns
    ----------
    None
    """
    REPORT_CACHE.clear()
    monkeypatch.setattr(environment, "find_uv", no_uv)
    monkeypatch.setattr(environment, "library_revisions", no_revisions)
    monkeypatch.setattr(environment, "venv_command", bare_venv)
    monkeypatch.setattr(environment, "install_command", echo_install)
    yield
    REPORT_CACHE.clear()


def no_uv() -> Optional[str]:
    """
    uv が無いものとする関数

    Parameters
    ----------
    None

    Returns
    ----------
    uv: Optional[str]
        常に None
    """
    uv = None

    return uv


def no_revisions() -> dict[str, str]:
    """
    固定するコミットが無いものとする関数 (pip の指定は git の main のまま)

    Parameters
    ----------
    None

    Returns
    ----------
    revisions: dict[str, str]
        常に空
    """
    revisions: dict[str, str] = {}

    return revisions


def bare_venv(project_dir: Path, uv: Optional[str]) -> list[str]:
    """
    pip を入れない .venv を作るコマンドを返す関数 (ネットワークを使わない)

    Parameters
    ----------
    project_dir: Path
        プロジェクトのディレクトリ
    uv: Optional[str]
        uv のパス (使わない)

    Returns
    ----------
    command: list[str]
        引数のリスト
    """
    command = [
        sys.executable, "-m", "venv", "--without-pip",
        str(project_dir / ".venv")
    ]

    return command


def echo_install(
    python: str, arguments: list[str], uv: Optional[str]
) -> list[str]:
    """
    入れる代わりに引数を出力するコマンドを返す関数

    Parameters
    ----------
    python: str
        入れる先の Python
    arguments: list[str]
        pip install に渡す引数
    uv: Optional[str]
        uv のパス (使わない)

    Returns
    ----------
    command: list[str]
        引数のリスト
    """
    command = [
        python, "-c", "import sys; print('install', *sys.argv[1:])",
        *arguments
    ]

    return command


def register(
    client: TestClient, project_dir: Path, python: str = sys.executable
) -> str:
    """
    Python を指定してプロジェクトを登録する関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    python: str = sys.executable
        プロジェクトの Python (既定はダッシュボードの Python で, 仮想環境
        が見つからなかったときと同じ)

    Returns
    ----------
    project_id: str
        登録したプロジェクトの ID
    """
    response = client.post(
        "/api/projects", json={"path": str(project_dir), "python": python}
    )
    assert response.status_code == 201
    project_id: str = response.json()["id"]

    return project_id


def wait_job(client: TestClient, project_id: str) -> dict[str, Any]:
    """
    環境のジョブが終わるまで待つ関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_id: str
        プロジェクトの ID

    Returns
    ----------
    job: dict[str, Any]
        終わったジョブ
    """
    deadline = time.monotonic() + 60
    job: dict[str, Any] = {}
    while time.monotonic() < deadline:
        job = client.get(f"/api/projects/{project_id}/environment").json()
        if job["status"] != "running":
            return job
        time.sleep(0.2)
    raise AssertionError(f"環境のジョブが終わりません: {job}")


def test_create_environment(client: TestClient, project_dir: Path) -> None:
    """
    .venv の無いプロジェクトで, 確かめたコマンドだけを動かして .venv を
    作り, 学習に使う Python にすることを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    None
    """
    config = project_dir / "configs" / "default" / "train.yaml"
    config.write_text(READY_CONFIG, encoding="utf-8")
    project_id = register(client, project_dir)
    url = f"/api/projects/{project_id}/readiness"

    # データセットとモデルの定義が無く, .venv も無い
    readiness = client.get(url).json()
    assert readiness["dataset"]["value"] == "outputs/dataset"
    assert readiness["dataset"]["exists"] is False
    assert readiness["model_spec"]["path"] == str(
        project_dir / "models" / "model.yaml"
    )
    assert readiness["managed"] is True
    assert readiness["environment_exists"] is False
    assert readiness["target_python"] == str(
        project_dir / ".venv" / "bin" / "python"
    )
    assert readiness["requires"] == ["eda", "ros2", "project_only"]
    assert readiness["unknown"] == ["project_only"]
    assert readiness["missing"] == ["eda", "ros2"]
    assert readiness["installer"] == "venv"
    assert readiness["switch_python"] is True
    assert readiness["ready"] is False
    assert readiness["job"] is None

    # .venv を作り, ML-Found と pip で入る機能だけを入れる (ros2 は除く)
    commands = readiness["commands"]
    assert len(commands) == 2
    assert commands[0][-1] == str(project_dir / ".venv")
    assert commands[1][-2:] == [FOUND, EDA]

    # 画面で確かめたものと違うコマンドは動かさない
    url_job = f"/api/projects/{project_id}/environment"
    changed = client.post(url_job, json={"commands": commands[:1]})
    assert changed.status_code == 409
    assert client.get(url_job).json() is None

    started = client.post(url_job, json={"commands": commands})
    assert started.status_code == 201
    assert started.json()["status"] == "running"
    job = wait_job(client, project_id)
    assert job["status"] == "succeeded"
    assert job["return_code"] == 0
    assert f"install {FOUND} {EDA}" in job["output"]

    # 作った .venv が学習に使う Python になり, ML-Found が無いと分かる
    project = client.get(f"/api/projects/{project_id}").json()
    assert project["python"] == readiness["target_python"]
    after = client.get(url).json()
    assert after["environment_exists"] is True
    assert after["ml_found"] is False
    assert after["check_error"] is None
    assert after["commands"] == [
        echo_install(readiness["target_python"], [FOUND, EDA], None)
    ]
    assert after["job"]["status"] == "succeeded"


def test_pinned_libraries(
    client: TestClient, project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    ダッシュボードが動いているコミットが分かれば, 環境に入れる ML-Found と
    段階のライブラリがそのコミットに固定されることを確かめる関数

    Parameters
    ----------
    client: TestClient
        API のクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替えに使う

    Returns
    ----------
    None
    """
    found = "1" * 40
    eda = "2" * 40
    monkeypatch.setattr(
        environment, "library_revisions",
        lambda: {"ml-found": found, "ml-eda": eda}
    )
    config = project_dir / "configs" / "default" / "train.yaml"
    config.write_text(READY_CONFIG, encoding="utf-8")
    project_id = register(client, project_dir)

    readiness = client.get(f"/api/projects/{project_id}/readiness").json()
    assert readiness["commands"][1][-2:] == [
        f"{FOUND}@{found}", f"{EDA}@{eda}"
    ]


def test_ready_project(client: TestClient, project_dir: Path) -> None:
    """
    データセット, モデルの定義, 要る機能がそろうと準備ができたとし,
    入れるコマンドが無いことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    None
    """
    config = project_dir / "configs" / "default" / "train.yaml"
    config.write_text(
        READY_CONFIG.replace("[eda, ros2, project_only]", "[]"),
        encoding="utf-8"
    )
    (project_dir / "outputs" / "dataset").mkdir(parents=True)
    (project_dir / "models").mkdir()
    (project_dir / "models" / "model.yaml").write_text("{}\n")

    # ダッシュボードの Python (ML-Found が入っている) を他の環境として登録
    link = project_dir.parent / "env" / "bin" / "python"
    link.parent.mkdir(parents=True)
    link.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    link.chmod(0o755)
    project_id = register(client, project_dir, str(link))
    readiness = client.get(f"/api/projects/{project_id}/readiness").json()

    assert readiness["managed"] is False
    assert readiness["target_python"] == str(link)
    assert readiness["dataset"]["exists"] is True
    assert readiness["model_spec"]["exists"] is True
    assert readiness["ml_found"] is True
    assert readiness["commands"] == []
    assert readiness["switch_python"] is False
    assert readiness["ready"] is True

    # 入れるものが無ければ始めない
    response = client.post(
        f"/api/projects/{project_id}/environment", json={"commands": []}
    )
    assert response.status_code == 400


def test_project_without_data(client: TestClient, project_dir: Path) -> None:
    """
    書いた式だけで学習するプロジェクトは, データの設定が無くてもデータを使わ
    ないプロジェクトとし, 書き忘れとは分けることを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    None
    """
    config = project_dir / "configs" / "default" / "train.yaml"
    project_id = register(client, project_dir)
    composed = "compose:\n  terms:\n    近さ: {formula: mean(dist(p))}\n"
    for text, unused in (
        # 式だけの課題, データの場所を書き忘れた課題, 自分で書いたスクリプト
        (composed, True), (composed + "data:\n  batch_size: 64\n", False),
        ("experiment:\n  name: mine\n", False)
    ):
        config.write_text(text, encoding="utf-8")
        readiness = client.get(
            f"/api/projects/{project_id}/readiness"
        ).json()
        assert readiness["dataset_unused"] is unused, text
        assert readiness["dataset"]["value"] is None


def test_placeholder_model(client: TestClient, project_dir: Path) -> None:
    """
    config に仮のモデルの目印があれば, モデルの定義のファイルが無くても
    準備ができたとし, 目印が無いか真偽でなければ止めることを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    None
    """
    config = project_dir / "configs" / "default" / "train.yaml"
    (project_dir / "outputs" / "dataset").mkdir(parents=True)

    # ダッシュボードの Python (ML-Found が入っている) を他の環境として登録
    link = project_dir.parent / "env" / "bin" / "python"
    link.parent.mkdir(parents=True)
    link.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    link.chmod(0o755)
    project_id = register(client, project_dir, str(link))

    # 目印の値ごとの, 目印として読むかと準備ができたか
    base = READY_CONFIG.replace("[eda, ros2, project_only]", "[]")
    cases = [
        ("  placeholder: true\n", True),
        ("  placeholder: 'true'\n", False),
        ("", False),
    ]
    for line, expected in cases:
        config.write_text(
            base.replace("  spec: models/model.yaml\n",
                         "  spec: models/model.yaml\n" + line),
            encoding="utf-8"
        )
        readiness = client.get(
            f"/api/projects/{project_id}/readiness"
        ).json()
        assert readiness["model_spec"]["exists"] is False
        assert readiness["model_placeholder"] is expected
        assert readiness["ready"] is expected

    # 読めない場所は, 目印があっても止める
    config.write_text(
        base.replace("  spec: models/model.yaml\n",
                     "  spec: ${missing}\n  placeholder: true\n"),
        encoding="utf-8"
    )
    readiness = client.get(f"/api/projects/{project_id}/readiness").json()
    assert readiness["model_spec"]["error"]
    assert readiness["model_placeholder"] is True
    assert readiness["ready"] is False

    # 目印があれば, 空の場所も無いのと同じく止めない
    config.write_text(
        base.replace("  spec: models/model.yaml\n",
                     "  spec: ''\n  placeholder: true\n"),
        encoding="utf-8"
    )
    readiness = client.get(f"/api/projects/{project_id}/readiness").json()
    assert readiness["model_spec"]["exists"] is False
    assert readiness["model_spec"]["error"] is None
    assert readiness["ready"] is True

    # model.spec が無ければ目印も読まない
    config.write_text(
        base.replace("  spec: models/model.yaml\n", "  placeholder: true\n"),
        encoding="utf-8"
    )
    readiness = client.get(f"/api/projects/{project_id}/readiness").json()
    assert readiness["model_spec"] is None
    assert readiness["model_placeholder"] is False


def test_other_environment_without_ml_found(
    client: TestClient, project_dir: Path, tmp_path: Path
) -> None:
    """
    ユーザーが選んだ他の環境は作らず, 足りないものだけをその Python に入れ,
    失敗したジョブは Python を付け替えないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # ML-Found を読み込めない Python の代わり (入れるコマンドは失敗する)
    payload = json.dumps({"error": "ModuleNotFoundError: ml_found"})
    python = tmp_path / "other" / "python3"
    python.parent.mkdir()
    python.write_text(
        f"#!/bin/sh\nif [ \"$1\" = -c ] && [ \"$#\" = 2 ]; then\n"
        f"echo '{REPORT_MARK}{payload}'\nelse\nexit 3\nfi\n",
        encoding="utf-8"
    )
    python.chmod(0o755)
    project_id = register(client, project_dir, str(python))

    readiness = client.get(f"/api/projects/{project_id}/readiness").json()
    assert readiness["managed"] is False
    assert readiness["ml_found"] is False
    assert readiness["commands"] == [echo_install(str(python), [FOUND], None)]

    response = client.post(
        f"/api/projects/{project_id}/environment",
        json={"commands": readiness["commands"]}
    )
    assert response.status_code == 201
    job = wait_job(client, project_id)
    assert job["status"] == "failed"
    assert job["return_code"] == 3
    project = client.get(f"/api/projects/{project_id}").json()
    assert project["python"] == str(python)


def test_found_submodule_and_bad_config(
    client: TestClient, project_dir: Path
) -> None:
    """
    ML-Found を submodule で持つプロジェクトはそれを -e で入れ, 読めない
    パスの項目は理由を返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    None
    """
    (project_dir / "ML-Found").mkdir()
    (project_dir / "ML-Found" / "pyproject.toml").write_text("")
    config = project_dir / "configs" / "default" / "train.yaml"
    config.write_text(
        "experiment:\n  name: demo\n  output_dir: outputs\n"
        "data:\n  dataset: ${missing.value}\n",
        encoding="utf-8"
    )
    project_id = register(client, project_dir)
    readiness = client.get(f"/api/projects/{project_id}/readiness").json()

    assert readiness["dataset"]["error"]
    assert readiness["dataset"]["exists"] is None
    assert readiness["model_spec"] is None
    assert readiness["commands"][1][-2:] == [
        "-e", str(project_dir / "ML-Found")
    ]


def test_interrupted_job(client: TestClient, project_dir: Path) -> None:
    """
    ダッシュボードを起動し直して見届けられなかったジョブを, 途中で
    止まったものとして返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    None
    """
    project_id = register(client, project_dir)
    jobs = api_app(client).state.environments
    directory = jobs.job_dir(project_id)
    directory.mkdir(parents=True)
    (directory / "job.json").write_text(json.dumps({
        "project_id": project_id, "status": "running",
        "started_at": "2026-01-01T00:00:00+09:00", "commands": [["true"]]
    }))
    (directory / "output.log").write_text("途中\n")

    job = client.get(f"/api/projects/{project_id}/environment").json()
    assert job["status"] == "interrupted"
    assert job["output"] == "途中\n"
    assert client.get("/api/projects/missing/environment").status_code == 404


def test_outdated_ml_found(
    client: TestClient, project_dir: Path, tmp_path: Path
) -> None:
    """
    環境の ML-Found の登録簿に無い機能を, 古いバージョンとして足りないものに
    数えることを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    config = project_dir / "configs" / "default" / "train.yaml"
    config.write_text(
        "experiment:\n  name: demo\n  output_dir: outputs\n"
        "requires: [eda]\n",
        encoding="utf-8"
    )
    entry = {
        "name": "rl", "description": "強化学習",
        "checks": [{"kind": "module", "name": "gymnasium", "ok": True}],
        "match": "all", "available": True,
        "install": {"kind": "pip", "packages": ["gymnasium"]}
    }
    payload = json.dumps({"requirements": [entry]})
    python = tmp_path / "old" / "python3"
    python.parent.mkdir()
    python.write_text(
        f"#!/bin/sh\necho '{REPORT_MARK}{payload}'\n", encoding="utf-8"
    )
    python.chmod(0o755)
    project_id = register(client, project_dir, str(python))

    readiness = client.get(f"/api/projects/{project_id}/readiness").json()
    assert readiness["ml_found"] is True
    assert readiness["missing"] == []
    assert readiness["outdated"] == ["eda"]
    assert readiness["check_error"] is None
    assert readiness["commands"] == [echo_install(
        str(python), ["--force-reinstall", "--no-deps", FOUND], None
    )]
    assert readiness["ready"] is False


def wait_for_file(
    python: str, arguments: list[str], uv: Optional[str]
) -> list[str]:
    """
    目印のファイルができるまで終わらないコマンドを返す関数

    Parameters
    ----------
    python: str
        入れる先の Python
    arguments: list[str]
        pip install に渡す引数 (使わない)
    uv: Optional[str]
        uv のパス (使わない)

    Returns
    ----------
    command: list[str]
        引数のリスト (目印のファイルは入れる先の Python と同じ場所の done)
    """
    done = Path(python).parent / "done"
    command = [
        sys.executable, "-c",
        "import pathlib, sys, time\n"
        "while not pathlib.Path(sys.argv[1]).exists(): time.sleep(0.05)",
        str(done)
    ]

    return command


@pytest.fixture
def absent_feature() -> Iterator[str]:
    """
    どの環境にも無いモジュールを要る機能を, ダッシュボードの ML-Found の
    登録簿に加える関数

    Parameters
    ----------
    None

    Returns
    ----------
    name: str
        機能の名前 (テストの後に登録簿から除く)
    """
    import_ml_found()
    from ml_found.utils.requirements import (
        register_requirement,
        unregister_requirement,
    )

    # 毎回作る名前のモジュールなので, どの環境にも入っていないもの
    name = "absent_feature"
    module = f"absent_{uuid.uuid4().hex}"
    register_requirement(
        name, "テストの中で作る, どこにも無い依存",
        [{"kind": "module", "name": module}],
        {"kind": "pip", "packages": [module.replace("_", "-")]}
    )
    yield name
    unregister_requirement(name)


def test_busy_environment(
    client: TestClient, project_dir: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, absent_feature: str
) -> None:
    """
    環境のジョブが動いている間は, もう 1 つのジョブと学習の起動を断る
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替えに使う
    absent_feature: str
        どの環境にも無いモジュールを要る機能の名前

    Returns
    ----------
    None
    """
    from ml_found import describe_requirements

    monkeypatch.setattr(environment, "install_command", wait_for_file)
    config = project_dir / "configs" / "default" / "train.yaml"
    config.write_text(
        "experiment:\n  name: demo\n  output_dir: outputs\n"
        f"requires: [{absent_feature}]\n",
        encoding="utf-8"
    )

    # プロジェクトの Python は, 登録した機能を確かめた結果を返すもの
    # (別のプロセスの ML-Found の登録簿には, テストで加えた機能が無いため)
    payload = json.dumps(
        {"requirements": describe_requirements([absent_feature])}
    )
    python = tmp_path / "env" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text(
        f"#!/bin/sh\necho '{REPORT_MARK}{payload}'\n", encoding="utf-8"
    )
    python.chmod(0o755)
    project_id = register(client, project_dir, str(python))
    readiness = client.get(f"/api/projects/{project_id}/readiness").json()
    assert readiness["missing"] == [absent_feature]
    assert len(readiness["commands"]) == 1

    url = f"/api/projects/{project_id}/environment"
    started = client.post(url, json={"commands": readiness["commands"]})
    assert started.status_code == 201
    try:
        busy = client.post(url, json={"commands": readiness["commands"]})
        assert busy.status_code == 409
        training = client.post(
            f"/api/projects/{project_id}/jobs", json={"script": "train.py"}
        )
        assert training.status_code == 409
    finally:
        (python.parent / "done").write_text("")
    assert wait_job(client, project_id)["status"] == "succeeded"
    assert client.get(f"/api/projects/{project_id}").json()["python"] == (
        str(python)
    )


def test_missing_other_environment_and_absolute_dataset(
    client: TestClient, project_dir: Path, tmp_path: Path
) -> None:
    """
    ユーザーが選んだ他の環境が無い場合は何も動かさず, 絶対パスの
    データセットをそのまま確かめることを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    dataset = tmp_path / "shared" / "dataset"
    dataset.mkdir(parents=True)
    config = project_dir / "configs" / "default" / "train.yaml"
    config.write_text(
        "experiment:\n  name: demo\n  output_dir: outputs\n"
        f"data:\n  root: {dataset.parent}\n"
        "  dataset: ${data.root}/dataset\n",
        encoding="utf-8"
    )
    python = tmp_path / "gone" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    python.chmod(0o755)
    project_id = register(client, project_dir, str(python))
    python.unlink()

    readiness = client.get(f"/api/projects/{project_id}/readiness").json()
    assert readiness["dataset"]["path"] == str(dataset)
    assert readiness["dataset"]["exists"] is True
    assert readiness["managed"] is False
    assert readiness["environment_exists"] is False
    assert readiness["commands"] == []
    assert readiness["ready"] is False


def test_environment_while_training(
    client: TestClient, project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    学習のジョブが動いている間は, 環境のジョブを始めないことを確かめる
    関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替えに使う

    Returns
    ----------
    None
    """
    config = project_dir / "configs" / "default" / "train.yaml"
    config.write_text(READY_CONFIG, encoding="utf-8")
    project_id = register(client, project_dir)
    readiness = client.get(f"/api/projects/{project_id}/readiness").json()

    # このプロジェクトの学習が動いている形の一覧に差し替え
    running = SimpleNamespace(project_id=project_id, status="running")
    monkeypatch.setattr(JobManager, "list_jobs", JobsStub([running]).list_jobs)
    url = f"/api/projects/{project_id}/environment"
    response = client.post(url, json={"commands": readiness["commands"]})
    assert response.status_code == 409
    assert "学習が動いている" in response.json()["detail"]
    assert client.get(url).json() is None


class JobsStub:
    def __init__(self, jobs: list[SimpleNamespace]):
        # 返すジョブの一覧
        self.jobs = jobs

    def list_jobs(self, *args: Any) -> list[SimpleNamespace]:
        """
        保存したジョブの一覧を返す関数

        Parameters
        ----------
        *args: Any
            使わない引数 (自身と登録したプロジェクト)

        Returns
        ----------
        jobs: list[SimpleNamespace]
            保存したジョブ
        """
        jobs = self.jobs

        return jobs


class RunningStub:
    def __init__(self) -> None:
        # 呼ばれた回数 (1 回目だけ動いていないと答える)
        self.calls = 0

    def running(self, *args: Any) -> bool:
        """
        最初の確認の後に環境のジョブが始まった形で答える関数

        Parameters
        ----------
        *args: Any
            使わない引数 (自身とプロジェクトの ID)

        Returns
        ----------
        alive: bool
            2 回目からは True
        """
        self.calls += 1
        alive = self.calls > 1

        return alive


def test_training_recheck(
    client: TestClient, project_dir: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    config の確認の後に環境のジョブが始まった場合は, 学習を起動せず
    409 を返し, 作ったジョブのディレクトリを消すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替えに使う

    Returns
    ----------
    None
    """
    # 最初の確認は通り, 起動の前の再確認で動いていると答える
    project_id = register(client, project_dir)
    stub = RunningStub()
    monkeypatch.setattr(EnvironmentJobs, "running", stub.running)
    response = client.post(
        f"/api/projects/{project_id}/jobs",
        json={"script": "train.py", "config_text": "{}\n"}
    )
    assert response.status_code == 409, response.text
    assert "環境に入れている" in response.json()["detail"]
    assert stub.calls == 2

    # ジョブのディレクトリ (中身を書いた config ごと) は残さない
    jobs_dir = tmp_path / "home" / "jobs"
    assert not jobs_dir.exists() or not list(jobs_dir.iterdir())
    assert client.get("/api/jobs").json() == []


def test_launch_lock_shared(
    client: TestClient, project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    学習の起動と環境のジョブの開始が同じロックを使い, 学習の確認を
    そのロックの中で行うことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替えに使う

    Returns
    ----------
    None
    """
    config = project_dir / "configs" / "default" / "train.yaml"
    config.write_text(READY_CONFIG, encoding="utf-8")
    project_id = register(client, project_dir)
    readiness = client.get(f"/api/projects/{project_id}/readiness").json()

    # 学習の一覧を読む間, 共有のロックを持っていること
    environments = api_app(client).state.environments
    held: list[bool] = []
    stub = LockProbe(environments.launch_lock, project_id, held)
    monkeypatch.setattr(JobManager, "list_jobs", stub.list_jobs)
    url = f"/api/projects/{project_id}/environment"
    response = client.post(url, json={"commands": readiness["commands"]})
    assert response.status_code == 409
    assert held == [True]


class LockProbe:
    def __init__(self, lock: Any, project_id: str, held: list[bool]):
        # 確かめるロック, 学習が動いている形にするプロジェクトと, 呼ばれた
        # ときにロックを持っていたかの記録
        self.lock = lock
        self.project_id = project_id
        self.held = held

    def list_jobs(self, *args: Any) -> list[SimpleNamespace]:
        """
        ロックを持っているかを記録し, 動いている学習を返す関数

        Parameters
        ----------
        *args: Any
            使わない引数 (自身と登録したプロジェクト)

        Returns
        ----------
        jobs: list[SimpleNamespace]
            プロジェクトの動いている学習のジョブ 1 つ
        """
        self.held.append(self.lock.locked())
        jobs = [
            SimpleNamespace(project_id=self.project_id, status="running")
        ]

        return jobs


def test_old_version_readiness(
    client: TestClient, project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    準備の足りない機能のうち, バージョンが古いものに入っているバージョンと
    下限を添え, 入っていない機能と分けて返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替えに使う

    Returns
    ----------
    None
    """
    from ml_dashboard.core.requirements import to_report

    def item(name: str, check: dict[str, Any]) -> dict[str, Any]:
        """
        確認の方法 1 つの機能の項目を作る関数

        Parameters
        ----------
        name: str
            機能の名前
        check: dict[str, Any]
            確認の方法の結果

        Returns
        ----------
        entry: dict[str, Any]
            ML-Found の describe_requirements の 1 項目の形
        """
        entry = {
            "name": name, "description": "d", "checks": [check],
            "match": "all", "available": False,
            "install": {"kind": "pip", "packages": [], "command": "pip x"},
            "note": None
        }

        return entry

    report = to_report(sys.executable, "now", {"requirements": [
        item("rl", {"kind": "module", "name": "gymnasium", "ok": False,
                    "error": "バージョン 0.29.1 は古い. 1.0 以上が必要",
                    "version": "0.29.1", "min_version": "1.0"}),
        item("eda", {"kind": "module", "name": "ml_eda", "ok": False,
                     "error": None})
    ]})
    report.ml_found = True

    def fake_check(*args: Any, **kwargs: Any) -> Any:
        """
        差し込んだ確認の結果を返す関数

        Parameters
        ----------
        *args: Any
            check_requirements の引数
        **kwargs: Any
            check_requirements の名前付きの引数

        Returns
        ----------
        report: Any
            差し込んだ結果
        """
        return report

    monkeypatch.setattr(environment, "check_requirements", fake_check)
    config = project_dir / "configs" / "default" / "train.yaml"
    config.write_text(
        "experiment:\n  name: demo\n  output_dir: outputs\n"
        "requires: [rl, eda]\n",
        encoding="utf-8"
    )
    link = project_dir.parent / "env" / "bin" / "python"
    link.parent.mkdir(parents=True)
    link.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    link.chmod(0o755)
    project_id = register(client, project_dir, str(link))
    readiness = client.get(f"/api/projects/{project_id}/readiness").json()
    assert readiness["missing"] == ["rl", "eda"]
    assert readiness["old_versions"] == {
        "rl": "gymnasium 0.29.1, 1.0 以上が必要です"
    }


def linked_venv(project_dir: Path, uv: Optional[str]) -> list[str]:
    """
    ダッシュボードの Python (ML-Found が入っている) を呼ぶだけの .venv を
    作るコマンドを返す関数 (ネットワークを使わずに, そろった環境を作る)

    Parameters
    ----------
    project_dir: Path
        プロジェクトのディレクトリ
    uv: Optional[str]
        uv のパス (使わない)

    Returns
    ----------
    command: list[str]
        引数のリスト
    """
    script = (
        "import pathlib, sys; "
        "path = pathlib.Path(sys.argv[1]) / 'bin' / 'python'; "
        "path.parent.mkdir(parents=True); "
        "path.write_text('#!/bin/sh\\nexec \"' + sys.executable "
        "+ '\" \"$@\"\\n'); path.chmod(0o755)"
    )
    command = [sys.executable, "-c", script, str(project_dir / ".venv")]

    return command


def wait_then(client: TestClient, project_id: str) -> dict[str, Any]:
    """
    環境のジョブの後の起動が済むまで待つ関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_id: str
        プロジェクトの ID

    Returns
    ----------
    job: dict[str, Any]
        起動した ID か起動できなかった理由が入ったジョブ
    """
    deadline = time.monotonic() + 60
    job: dict[str, Any] = {}
    while time.monotonic() < deadline:
        job = client.get(f"/api/projects/{project_id}/environment").json()
        if job["then_id"] is not None or job["then_error"] is not None:
            return job
        if job["status"] in ("failed", "interrupted"):
            return job
        time.sleep(0.2)
    raise AssertionError(f"環境のジョブの後の起動が済みません: {job}")


def test_environment_then_launch(
    client: TestClient, project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    「学習を開始」から始めた環境のジョブが, 終わった後に画面を待たずに
    預かった中身で学習を起動することを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替えに使う

    Returns
    ----------
    None
    """
    # ML-Found を読める .venv を作る環境のジョブ
    monkeypatch.setattr(environment, "venv_command", linked_venv)
    project_id = register(client, project_dir)
    readiness = client.get(f"/api/projects/{project_id}/readiness").json()
    assert readiness["environment_exists"] is False
    url = f"/api/projects/{project_id}/environment"
    started = client.post(url, json={
        "commands": readiness["commands"],
        "then_job": {"script": "train.py", "config_text": "{}\n"},
    })
    assert started.status_code == 201, started.text
    assert started.json()["then_kind"] == "job"

    # 終わると起動したジョブの ID を記録し, ジョブの一覧にも出る
    job = wait_then(client, project_id)
    assert job["status"] == "succeeded", job["output"]
    assert job["then_error"] is None
    jobs = client.get("/api/jobs").json()
    assert [item["id"] for item in jobs] == [job["then_id"]]


def test_environment_then_handoff(
    client: TestClient, project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    環境のジョブが成功してから預かった学習を起動し終えるまでも, 環境の
    ジョブが動いている扱いにし, 別に押した「学習を開始」を断ることを
    確かめる関数. 預かった学習の起動は断らない

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替えに使う

    Returns
    ----------
    None
    """
    from ml_dashboard.api import environment as environment_api

    # 預かった学習の起動の手前で止め, 移る間を作る
    entered, release = threading.Event(), threading.Event()
    launch_after = environment_api.launch_after

    def held(*args: Any) -> str:
        entered.set()
        assert release.wait(60)
        launched: str = launch_after(*args)

        return launched

    monkeypatch.setattr(environment, "venv_command", linked_venv)
    monkeypatch.setattr(environment_api, "launch_after", held)
    project_id = register(client, project_dir)
    readiness = client.get(f"/api/projects/{project_id}/readiness").json()
    url = f"/api/projects/{project_id}/environment"
    then = {"script": "train.py", "config_text": "{}\n"}
    started = client.post(url, json={
        "commands": readiness["commands"], "then_job": then,
    })
    assert started.status_code == 201, started.text
    try:
        # 環境のジョブは成功で記録したが, 学習はまだ起動していない間
        assert entered.wait(60)
        job = client.get(url).json()
        assert job["status"] == "succeeded", job["output"]
        assert job["then_id"] is None and job["then_error"] is None
        environments = api_app(client).state.environments
        assert environments.running(project_id)
        assert environments.launches(project_id)

        # 別に押した「学習を開始」と候補のまとまりは断る
        refused = client.post(f"/api/projects/{project_id}/jobs", json=then)
        assert refused.status_code == 409, refused.text
        batch = client.post(
            f"/api/projects/{project_id}/batches",
            json={**then, "specs": ["models/a.yaml"]}
        )
        assert batch.status_code == 409, batch.text
        assert client.get("/api/jobs").json() == []
    finally:
        release.set()

    # 預かった学習だけが起動し, 終われば動いている扱いを外す
    job = wait_then(client, project_id)
    assert job["then_error"] is None, job["then_error"]
    jobs = client.get("/api/jobs").json()
    assert [item["id"] for item in jobs] == [job["then_id"]]
    environments.threads[project_id].join(60)
    assert not environments.running(project_id)
    assert not environments.launches(project_id)


def test_environment_then_refused(
    client: TestClient, project_dir: Path
) -> None:
    """
    環境のジョブの後にまだ足りないものがあれば起動せず, 理由を記録に残す
    ことを確かめる関数. 学習と候補のまとまりを両方渡すと断る

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    None
    """
    # 中身の無い .venv では ML-Found が無いまま
    project_id = register(client, project_dir)
    readiness = client.get(f"/api/projects/{project_id}/readiness").json()
    url = f"/api/projects/{project_id}/environment"
    then = {"script": "train.py", "config_text": "{}\n"}
    both = client.post(url, json={
        "commands": readiness["commands"], "then_job": then,
        "then_batch": {**then, "specs": ["models/a.yaml"]},
    })
    assert both.status_code == 422
    started = client.post(url, json={
        "commands": readiness["commands"], "then_job": then,
    })
    assert started.status_code == 201, started.text
    job = wait_then(client, project_id)
    assert job["status"] == "succeeded"
    assert job["then_id"] is None
    assert "まだ足りないもの" in job["then_error"]
    assert client.get("/api/jobs").json() == []


def test_then_unexpected(
    client: TestClient, project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    環境のジョブの後の学習の起動で起きた想定外の例外が, 英語の名前でなく
    固定の文で記録に残ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    monkeypatch: pytest.MonkeyPatch
        起動の前の確認を差し替える pytest の fixture

    Returns
    ----------
    None
    """
    project_id = register(client, project_dir)
    readiness = client.get(f"/api/projects/{project_id}/readiness").json()

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise KeyError("price")

    monkeypatch.setattr(environment_api, "check_readiness", broken)
    started = client.post(f"/api/projects/{project_id}/environment", json={
        "commands": readiness["commands"],
        "then_job": {"script": "train.py", "config_text": "{}\n"},
    })
    assert started.status_code == 201, started.text
    job = wait_then(client, project_id)
    assert job["then_error"] == (
        f"学習の起動に失敗しました。{UNEXPECTED_REASON}"
    )


def test_add_git_settings() -> None:
    """
    既にある git の設定の後ろに足し, それらを壊さないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    settings = environment.GIT_SETTINGS

    # 何も無ければ 0 番から足す
    added = environment.add_git_settings({"HOME": "/home"}, settings)
    assert added == {
        "HOME": "/home", "GIT_CONFIG_COUNT": "2",
        "GIT_CONFIG_KEY_0": "maintenance.autoDetach",
        "GIT_CONFIG_VALUE_0": "false",
        "GIT_CONFIG_KEY_1": "gc.autoDetach",
        "GIT_CONFIG_VALUE_1": "false",
    }

    # 既にある 2 つは残し, 2 番から足す. 元の辞書は書き換えない
    env = {
        "GIT_CONFIG_COUNT": "2",
        "GIT_CONFIG_KEY_0": "http.proxy", "GIT_CONFIG_VALUE_0": "p",
        "GIT_CONFIG_KEY_1": "core.askPass", "GIT_CONFIG_VALUE_1": "",
    }
    added = environment.add_git_settings(env, settings)
    assert added["GIT_CONFIG_COUNT"] == "4"
    assert added["GIT_CONFIG_KEY_0"] == "http.proxy"
    assert added["GIT_CONFIG_VALUE_0"] == "p"
    assert added["GIT_CONFIG_KEY_1"] == "core.askPass"
    assert added["GIT_CONFIG_KEY_2"] == "maintenance.autoDetach"
    assert added["GIT_CONFIG_VALUE_2"] == "false"
    assert added["GIT_CONFIG_KEY_3"] == "gc.autoDetach"
    assert added["GIT_CONFIG_VALUE_3"] == "false"
    assert env["GIT_CONFIG_COUNT"] == "2"
    assert "GIT_CONFIG_KEY_2" not in env

    # 空の値は 0 とみなす. 数でない値は git がエラーにするので足さない
    added = environment.add_git_settings({"GIT_CONFIG_COUNT": ""}, settings)
    assert added["GIT_CONFIG_COUNT"] == "2"
    bogus = {"GIT_CONFIG_COUNT": "x"}
    assert environment.add_git_settings(bogus, settings) == bogus


def fake_uv(tmp_path: Path, failures: int) -> Path:
    """
    初めの何回かは失敗し, 受け取った git の設定を記録する uv の代わりを
    作る関数

    Parameters
    ----------
    tmp_path: Path
        置く場所
    failures: int
        失敗する回数

    Returns
    ----------
    script: Path
        実行できるスクリプト
    """
    script = tmp_path / "uv"
    script.write_text(
        f"#!{sys.executable}\n"
        "import os, pathlib, sys\n"
        f"calls = pathlib.Path({str(tmp_path / 'calls')!r})\n"
        "with calls.open('a') as f:\n"
        "    keys = [os.environ.get(f'GIT_CONFIG_KEY_{i}') for i in\n"
        "            range(int(os.environ.get('GIT_CONFIG_COUNT', '0')))]\n"
        "    f.write(','.join(str(k) for k in keys) + '\\n')\n"
        f"sys.exit(1 if len(calls.read_text().splitlines()) <= {failures}"
        " else 0)\n",
        encoding="utf-8"
    )
    script.chmod(0o755)

    return script


def run_fake(
    tmp_path: Path, commands: list[list[str]]
) -> tuple[int, list[str], str]:
    """
    環境のジョブのコマンドを動かし, 終了コード, 呼ばれた記録, 出力を返す
    関数

    Parameters
    ----------
    tmp_path: Path
        作業の場所
    commands: list[list[str]]
        動かすコマンド

    Returns
    ----------
    return_code: int
        最後のコマンドの終了コード
    calls: list[str]
        uv の代わりが呼ばれるたびに記録した git の設定の名前
    output: str
        ジョブの出力
    """
    jobs = EnvironmentJobs(tmp_path / "data", SimpleNamespace())
    job: Any = SimpleNamespace(commands=commands)
    project: Any = SimpleNamespace(path=str(tmp_path))
    path = tmp_path / "output.log"
    return_code = jobs.run_commands(job, project, path)
    calls_path = tmp_path / "calls"
    calls = (
        calls_path.read_text().splitlines() if calls_path.exists() else []
    )
    output = path.read_text(encoding="utf-8")

    return return_code, calls, output


def test_install_retried_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    入れるコマンドだけを 1 回やり直し, git の設定を足して渡すことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        作業の場所
    monkeypatch: pytest.MonkeyPatch
        親の環境変数の差し替えに使う

    Returns
    ----------
    None
    """
    # 親が渡す設定は残し, その後ろに足す
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "http.proxy")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "p")
    install = [str(fake_uv(tmp_path, 1)), "pip", "install", "x"]
    return_code, calls, output = run_fake(tmp_path, [install])
    assert return_code == 0
    assert calls == ["http.proxy,maintenance.autoDetach,gc.autoDetach"] * 2
    assert output.count(environment.RETRY_NOTE) == 1

    # 2 回目も失敗したら止めて失敗とし, 後のコマンドは動かさない
    (tmp_path / "calls").unlink()
    (tmp_path / "output.log").unlink()
    after = [sys.executable, "-c", "open('after', 'w')"]
    install = [str(fake_uv(tmp_path, 2)), "pip", "install", "x"]
    return_code, calls, output = run_fake(tmp_path, [install, after])
    assert return_code == 1
    assert len(calls) == 2
    assert output.count(environment.RETRY_NOTE) == 1
    assert not (tmp_path / "after").exists()

    # 入れるコマンドでなければ, やり直さない
    (tmp_path / "calls").unlink()
    (tmp_path / "output.log").unlink()
    other = [str(fake_uv(tmp_path, 1)), "venv", "x"]
    return_code, calls, output = run_fake(tmp_path, [other])
    assert return_code == 1
    assert len(calls) == 1
    assert environment.RETRY_NOTE not in output
    assert environment.is_install([sys.executable, "-m", "pip", "install"])
