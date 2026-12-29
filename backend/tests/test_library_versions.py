import json
import os
import socket
import subprocess
import sys
import threading
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pytest
from fastapi.testclient import TestClient
from test_environment import register, wait_job, wait_then

from ml_dashboard.core import environment
from ml_dashboard.core.loader import import_ml_found
from ml_dashboard.core.requirements import (
    CHECK_SCRIPT,
    REPORT_CACHE,
    REPORT_MARK,
    parse_output,
    run_check,
)

from conftest import write_run

# このアプリのライブラリのコミットと, 前に入れたコミット
APP = {
    "ml-found": "a" * 40, "ml-eda": "b" * 40, "ml-inference": "c" * 40,
    "ml-modelcontrol": "d" * 40
}
OLD = "0" * 40

URL = "https://github.com/victor-von-pooh"

# このアプリのコミットの pip の指定
FOUND = f"ml-found @ git+{URL}/ML-Found.git@{APP['ml-found']}"
EDA = f"ml-eda[parquet] @ git+{URL}/ML-EDA.git@{APP['ml-eda']}"
INFERENCE = f"ml-inference @ git+{URL}/ML-Inference.git@{APP['ml-inference']}"
CONTROL = (
    f"ml-modelcontrol @ git+{URL}/ML-ModelControl.git"
    f"@{APP['ml-modelcontrol']}"
)

# 要る機能を書いた default の config
CONFIG = """\
experiment:
  name: demo
  output_dir: outputs
requires: [{names}]
"""

# 環境の Python の代わり. 登録簿の確認には installed.json の中身を答え,
# ほかはダッシュボードの Python で動かす
FAKE_PYTHON = """\
#!/bin/sh
if [ "$1" = "-c" ]; then
  exec "{python}" -c 'import sys; print("{mark}" + open(sys.argv[1]).read())' \
"{record}"
fi
exec "{python}" "$@"
"""

# 入れるコマンドの代わり. 引数の git の指定のコミットを installed.json に書く
FAKE_INSTALL = """\
import json, pathlib, re, sys

path = pathlib.Path(sys.argv[1])
payload = json.loads(path.read_text())
for item in sys.argv[2:]:
    match = re.fullmatch(r"([a-z-]+)(?:\\[.*\\])? @ git\\+(.+)@(.+)", item)
    if match:
        name, url, commit = match.groups()
        payload["libraries"][name] = {"complete": True, "direct_url": (
            json.dumps({
                "url": url, "vcs_info": {"vcs": "git", "commit_id": commit}
            })
        )}
        for entry in payload.get("requirements", []):
            entry["available"] = True
path.write_text(json.dumps(payload))
print("install", *sys.argv[2:])
"""


@pytest.fixture(autouse=True)
def fake_libraries(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """
    このアプリのコミットを決め, 入れるコマンドをネットワークを使わないもの
    に差し替える関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        差し替えに使う

    Returns
    ----------
    None
    """
    REPORT_CACHE.clear()
    monkeypatch.setattr(environment, "library_revisions", lambda: dict(APP))
    monkeypatch.setattr(environment, "find_uv", lambda: "uv")
    monkeypatch.setattr(environment, "install_command", fake_install)
    yield
    REPORT_CACHE.clear()


def fake_install(
    python: str, arguments: list[str], uv: Optional[str]
) -> list[str]:
    """
    入れたことだけを環境の記録に書くコマンドを返す関数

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
    record = str(Path(python).parent / "installed.json")
    command = [sys.executable, "-c", FAKE_INSTALL, record, *arguments]

    return command


def from_git(name: str, commit: str) -> str:
    """
    git の URL から入れた記録 (direct_url.json) の中身を作る関数

    Parameters
    ----------
    name: str
        パッケージの名前
    commit: str
        コミット

    Returns
    ----------
    text: str
        direct_url.json の中身
    """
    text = json.dumps({
        "url": f"{URL}/{name}.git",
        "vcs_info": {"vcs": "git", "commit_id": commit}
    })

    return text


def make_python(
    directory: Path, libraries: dict[str, Optional[str]],
    absent: tuple[str, ...] = (), error: Optional[str] = None,
    halfway: tuple[str, ...] = ()
) -> str:
    """
    入っているライブラリと足りない機能を決めた, 環境の Python の代わりを
    作る関数

    Parameters
    ----------
    directory: Path
        環境のディレクトリ (.venv など)
    libraries: dict[str, Optional[str]]
        入っているライブラリの名前と direct_url.json の中身
    absent: tuple[str, ...] = ()
        足りない機能の名前
    error: Optional[str] = None
        ML-Found を読み込めない場合は, その理由
    halfway: tuple[str, ...] = ()
        入れている途中で止まったライブラリの名前

    Returns
    ----------
    python: str
        作った Python のパス
    """
    import_ml_found()
    from ml_found import describe_requirements

    payload: dict[str, Any] = {"libraries": {
        name: {"direct_url": text, "complete": name not in halfway}
        for name, text in libraries.items()
    }}
    if error is not None:
        payload["error"] = error
    else:
        payload["requirements"] = [
            {**entry, "available": entry["name"] not in absent}
            for entry in describe_requirements(check=False)
        ]
    python = directory / "bin" / "python"
    python.parent.mkdir(parents=True)
    record = python.parent / "installed.json"
    record.write_text(json.dumps(payload), encoding="utf-8")
    python.write_text(FAKE_PYTHON.format(
        python=sys.executable, mark=REPORT_MARK, record=record
    ), encoding="utf-8")
    python.chmod(0o755)

    return str(python)


def write_config(project_dir: Path, *names: str) -> None:
    """
    要る機能を書いた default の config を置く関数

    Parameters
    ----------
    project_dir: Path
        プロジェクトのディレクトリ
    *names: str
        要る機能の名前

    Returns
    ----------
    None
    """
    config = project_dir / "configs" / "default" / "train.yaml"
    config.write_text(CONFIG.format(names=", ".join(names)), encoding="utf-8")


def read_readiness(client: TestClient, project_id: str) -> dict[str, Any]:
    """
    学習の準備を, キャッシュを使わずに読む関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_id: str
        プロジェクトの ID

    Returns
    ----------
    readiness: dict[str, Any]
        学習の準備
    """
    readiness: dict[str, Any] = client.get(
        f"/api/projects/{project_id}/readiness", params={"refresh": "true"}
    ).json()

    return readiness


def test_replace_then_train(client: TestClient, project_dir: Path) -> None:
    """
    アプリが作った .venv に前のバージョンのライブラリが入っていれば, 要る
    機能に無いものも含めて入れ直してから, 預かった学習を始めることを
    確かめる関数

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
    write_config(project_dir, "eda")
    python = make_python(project_dir / ".venv", {
        "ml-found": from_git("ML-Found", OLD),
        "ml-eda": from_git("ML-EDA", APP["ml-eda"]),
        "ml-inference": from_git("ML-Inference", OLD)
    })
    project_id = register(client, project_dir, python)

    # 足りない機能は無いが, 違うバージョンのものだけを入れ直す
    readiness = read_readiness(client, project_id)
    assert readiness["missing"] == []
    assert readiness["libraries"] == [
        {"name": "ML-Found", "installed": OLD, "wanted": APP["ml-found"],
         "action": "replace"},
        {"name": "ML-Inference", "installed": OLD,
         "wanted": APP["ml-inference"], "action": "replace"}
    ]
    assert readiness["prepares"] is True
    assert readiness["ready"] is False
    assert len(readiness["commands"]) == 1
    assert readiness["commands"][0][4:] == [
        "--reinstall-package", "ml-found",
        "--reinstall-package", "ml-inference", FOUND,
        f"ml-inference @ git+{URL}/ML-Inference.git@{APP['ml-inference']}"
    ]

    started = client.post(f"/api/projects/{project_id}/environment", json={
        "commands": readiness["commands"],
        "then_job": {"script": "train.py", "config_text": "{}\n"}
    })
    assert started.status_code == 201, started.text
    job = wait_then(client, project_id)
    assert job["then_error"] is None, job
    jobs = client.get("/api/jobs").json()
    assert [item["id"] for item in jobs] == [job["then_id"]]

    # 入れ直した後は, 同じバージョンなので何も入れない
    after = read_readiness(client, project_id)
    assert after["libraries"] == []
    assert after["commands"] == []
    assert after["prepares"] is False


def test_replace_with_missing(
    client: TestClient, project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    足りない機能は, 違うバージョンのライブラリと一緒に入れることと, pip では
    バージョンの番号が同じでも入れ直すように分けて動かすことを確かめる関数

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
    write_config(project_dir, "eda", "rl")
    python = make_python(project_dir / ".venv", {
        "ml-found": from_git("ML-Found", OLD),
        "ml-eda": from_git("ML-EDA", OLD)
    }, absent=("rl",))
    project_id = register(client, project_dir, python)
    readiness = read_readiness(client, project_id)
    assert readiness["missing"] == ["rl"]
    assert readiness["prepares"] is True
    commands = [command[4:] for command in readiness["commands"]]
    assert commands == [[
        "--reinstall-package", "ml-found", "--reinstall-package", "ml-eda",
        FOUND, f"ml-eda[parquet] @ git+{URL}/ML-EDA.git@{APP['ml-eda']}",
        "gymnasium>=1.0"
    ]]

    monkeypatch.setattr(environment, "find_uv", lambda: None)
    readiness = read_readiness(client, project_id)
    commands = [command[4:] for command in readiness["commands"]]
    assert commands == [
        [FOUND, EDA, "gymnasium>=1.0"],
        ["--force-reinstall", "--no-deps", FOUND, EDA]
    ]


def test_missing_only(client: TestClient, project_dir: Path) -> None:
    """
    同じバージョンの環境に足りない機能だけがあるときも, 学習の前に入れる
    ことと, pip で入らない機能がまだ無い間は始めないことを確かめる関数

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
    write_config(project_dir, "rl")
    python = make_python(
        project_dir / ".venv",
        {"ml-found": from_git("ML-Found", APP["ml-found"])},
        absent=("rl", "ros2")
    )
    project_id = register(client, project_dir, python)
    readiness = read_readiness(client, project_id)
    assert readiness["libraries"] == []
    assert readiness["commands"][0][4:] == ["gymnasium>=1.0"]
    assert readiness["prepares"] is True

    write_config(project_dir, "rl", "ros2")
    readiness = read_readiness(client, project_id)
    assert [item["name"] for item in readiness["manual"]] == ["ros2"]
    assert readiness["prepares"] is False


@pytest.mark.parametrize("place", ["chosen", "submodule"])
def test_keep_own_environment(
    client: TestClient, project_dir: Path, tmp_path: Path, place: str
) -> None:
    """
    ユーザーが選んだ Python と, 自分の ML-Found を持つプロジェクトは, 違う
    バージョンでも入れ直さず, 違うことだけを返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    place: str
        chosen はユーザーが選んだ Python, submodule は自分の ML-Found

    Returns
    ----------
    None
    """
    write_config(project_dir, "eda")
    directory = tmp_path / "chosen"
    if place == "submodule":
        directory = project_dir / ".venv"
        (project_dir / "ML-Found").mkdir()
        (project_dir / "ML-Found" / "pyproject.toml").write_text("")
    python = make_python(directory, {
        "ml-found": from_git("ML-Found", OLD),
        "ml-eda": from_git("ML-EDA", OLD)
    })
    project_id = register(client, project_dir, python)
    readiness = read_readiness(client, project_id)
    assert readiness["managed"] is (place == "submodule")
    assert [
        (item["name"], item["action"]) for item in readiness["libraries"]
    ] == [("ML-Found", "keep"), ("ML-EDA", "keep")]
    assert readiness["commands"] == []
    assert readiness["prepares"] is False
    refused = client.post(
        f"/api/projects/{project_id}/environment", json={"commands": []}
    )
    assert refused.status_code == 400


def test_own_libraries(
    client: TestClient, project_dir: Path, tmp_path: Path
) -> None:
    """
    アプリが作った .venv でも, フォルダから入れたものと, どのバージョンかが
    分からないものは入れ直さないことを確かめる関数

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
    write_config(project_dir, "eda")
    folder = tmp_path / "ML-EDA"
    folder.mkdir()
    python = make_python(project_dir / ".venv", {
        "ml-found": from_git("ML-Found", OLD),
        "ml-eda": json.dumps({
            "url": folder.as_uri(), "dir_info": {"editable": True}
        }),
        "ml-inference": None
    })
    project_id = register(client, project_dir, python)
    readiness = read_readiness(client, project_id)
    assert [
        (item["name"], item["installed"], item["action"])
        for item in readiness["libraries"]
    ] == [
        ("ML-Found", OLD, "replace"), ("ML-EDA", None, "unknown"),
        ("ML-Inference", None, "unknown")
    ]
    assert readiness["commands"][0][4:] == [
        "--reinstall-package", "ml-found", FOUND
    ]


def test_broken_found(client: TestClient, project_dir: Path) -> None:
    """
    入れている途中で止まって読み込めない ML-Found は, 記録のコミットが同じ
    でも入れ直すことを確かめる関数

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
    write_config(project_dir, "eda")
    python = make_python(
        project_dir / ".venv",
        {"ml-found": from_git("ML-Found", APP["ml-found"])},
        error="ImportError: No module named 'ml_found.engine'"
    )
    project_id = register(client, project_dir, python)
    readiness = read_readiness(client, project_id)
    assert readiness["ml_found"] is False
    assert readiness["commands"][0][4:] == [
        "--reinstall-package", "ml-found", FOUND, EDA
    ]
    assert readiness["prepares"] is True


def test_stopped_halfway(client: TestClient, project_dir: Path) -> None:
    """
    入れ直しの途中で止まった環境では, 記録の無いライブラリも, 消えたままの
    ライブラリも入れ直すことを確かめる関数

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
    # 推論が使う 3 つのうち, ML-Inference は入れ終え, ML-ModelControl は
    # 途中で, ML-EDA は消えたまま. 登録簿の確認では推論を使えると返る
    write_config(project_dir, "inference")
    python = make_python(project_dir / ".venv", {
        "ml-found": from_git("ML-Found", APP["ml-found"]),
        "ml-modelcontrol": None,
        "ml-inference": from_git("ML-Inference", APP["ml-inference"])
    }, halfway=("ml-modelcontrol",))
    project_id = register(client, project_dir, python)
    readiness = read_readiness(client, project_id)
    assert readiness["ready"] is False
    assert readiness["missing"] == ["inference"]
    assert [
        (item["name"], item["installed"], item["action"])
        for item in readiness["libraries"]
    ] == [("ML-ModelControl", None, "replace")]
    assert readiness["commands"][0][4:] == [
        "--reinstall-package", "ml-modelcontrol", CONTROL, INFERENCE, EDA
    ]
    assert readiness["prepares"] is True

    # 入れ直した後は, 何も入れずに始められる
    url = f"/api/projects/{project_id}/environment"
    started = client.post(url, json={"commands": readiness["commands"]})
    assert started.status_code == 201, started.text
    assert wait_job(client, project_id)["status"] == "succeeded"
    readiness = read_readiness(client, project_id)
    assert readiness["libraries"] == []
    assert readiness["commands"] == []


def test_terminal_training(client: TestClient, project_dir: Path) -> None:
    """
    端末から直に始めた学習が動いている間も, 環境に入れないことを確かめる
    関数. 強制終了して実行中のまま残った記録では断らない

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
    write_config(project_dir)
    python = make_python(
        project_dir / ".venv", {"ml-found": from_git("ML-Found", OLD)}
    )
    project_id = register(client, project_dir, python)
    readiness = read_readiness(client, project_id)
    run_dir = write_run(project_dir, "12-00-00")
    record = {
        "format_version": 1, "status": "running", "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "started_at": datetime.now().astimezone().isoformat()
    }
    (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
    url = f"/api/projects/{project_id}/environment"
    body = {"commands": readiness["commands"]}
    refused = client.post(url, json=body)
    assert refused.status_code == 409
    assert "学習が動いている" in refused.json()["detail"]

    # 居ない番号のプロセスの記録
    record["pid"] = 2 ** 30
    (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
    assert client.post(url, json=body).status_code == 201


def test_pressed_twice(
    client: TestClient, project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    2 つの画面から続けて押しても 1 つだけが始まり, 始める前の確認の間も,
    もう片方の画面には動いているジョブとして見えることを確かめる関数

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
    write_config(project_dir)
    python = make_python(
        project_dir / ".venv", {"ml-found": from_git("ML-Found", OLD)}
    )
    project_id = register(client, project_dir, python)
    readiness = read_readiness(client, project_id)

    # 1 つ目の始める前の確認を, 2 つ目を押すまで止める
    entered, release = threading.Event(), threading.Event()
    check = environment.check_readiness

    def held(*args: Any, **kwargs: Any) -> Any:
        """
        合図まで待ってから確かめる関数

        Parameters
        ----------
        *args: Any
            check_readiness の引数
        **kwargs: Any
            check_readiness の名前付きの引数

        Returns
        ----------
        readiness: Any
            確かめた結果
        """
        entered.set()
        assert release.wait(60)
        readiness = check(*args, **kwargs)

        return readiness

    monkeypatch.setattr(environment, "check_readiness", held)
    url = f"/api/projects/{project_id}/environment"
    body = {
        "commands": readiness["commands"],
        "then_job": {"script": "train.py", "config_text": "{}\n"}
    }
    codes: list[int] = []
    first = threading.Thread(
        target=lambda: codes.append(client.post(url, json=body).status_code)
    )
    first.start()
    try:
        assert entered.wait(60)
        second = client.post(url, json=body)
        assert second.status_code == 409
        assert client.get(url).json()["status"] == "running"
    finally:
        release.set()
    first.join(60)
    assert codes == [201]
    job = wait_then(client, project_id)
    assert job["then_error"] is None, job
    assert len(client.get("/api/jobs").json()) == 1


def test_check_script(tmp_path: Path) -> None:
    """
    本物の確認のスクリプトが, 動いている Python に入っている自前の
    ライブラリの記録を添えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    report = run_check(sys.executable, tmp_path)
    assert report.error is None
    names = [item.name for item in report.libraries]
    assert "ml-found" in names and "ml-eda" in names

    # 入っていないライブラリは返さない. 入れた記録が無いものと, 記録に
    # あるファイルが無いものは, 途中で止まったものとする
    for name, record in (
        ("no-record", None), ("no-file", "no_file/__init__.py,,\n"),
        ("whole", "whole-1.0.dist-info/METADATA,,\nwhole/old.pyc,,\n")
    ):
        folder = tmp_path / f"{name.replace('-', '_')}-1.0.dist-info"
        folder.mkdir()
        (folder / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n",
            encoding="utf-8"
        )
        if record is not None:
            (folder / "RECORD").write_text(record, encoding="utf-8")
    script = CHECK_SCRIPT.replace(
        "'ml-eda'", "'no-such-library', 'no-record', 'no-file', 'whole'"
    )
    done = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path, check=True, capture_output=True, text=True
    )
    payload = parse_output(done.stdout)
    assert payload is not None
    complete = {
        name: item["complete"] for name, item in payload["libraries"].items()
    }
    assert complete.pop("ml-found") is True
    assert "no-such-library" not in complete
    assert {name: complete[name] for name in (
        "no-record", "no-file", "whole"
    )} == {"no-record": False, "no-file": False, "whole": True}
