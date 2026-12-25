import io
import json
import os
import signal
import socket
import sys
import tarfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

import pytest
from fastapi.testclient import TestClient
from omegaconf import OmegaConf
from test_jobs import FAKE_TRAIN, wait_for

from ml_dashboard.core import (
    colab_cli,
    colab_files,
    colab_remote,
    colab_runner,
)
from ml_dashboard.core import jobs as core_jobs
from ml_dashboard.core.colab_cli import ColabError, Machine
from ml_dashboard.core.colab_files import (
    ColabFilesError,
    apply_snapshot,
    make_plan,
)
from ml_dashboard.core.colab_runner import Runner, StoppedError
from ml_dashboard.core.colab_spec import MACHINE_FILE, ColabSpec

from conftest import api_app
from test_api import register

# 実験を 1 つ書き, 10 秒まで止める要求を待つスクリプト. 割り込みは
# 受けたことを書いてから, 割り込みのまま終わる
WAIT_TRAIN = '''\
import json, os, socket, sys, time
from pathlib import Path

run = Path("outputs/demo/2099-01-01/00-00-00")
run.mkdir(parents=True)
(run / "run.json").write_text(json.dumps(
    {"status": "running", "pid": os.getpid(), "hostname": socket.gethostname()}
))
print("job", os.environ["ML_FOUND_JOB_ID"], os.environ["TZ"], flush=True)
print("secret", os.environ.get("MY_SECRET"), flush=True)
time.sleep(0.5)
(run / "history.csv").write_text("epoch\\n1\\n")
try:
    for _ in range(200):
        if (run / "STOP").exists():
            print("stop", (run / "STOP").read_text().strip(), flush=True)
            sys.exit(3)
        time.sleep(0.05)
except KeyboardInterrupt:
    print("interrupted", flush=True)
    raise
'''


# 間隔を短くして動かす, 見守るプロセス
FAST_RUNNER = """\
import sys
from ml_dashboard.core import colab_runner

colab_runner.POLL_SEC = 0.05
sys.exit(colab_runner.main())
"""


@pytest.fixture(autouse=True)
def add_default_keys(project_dir: Path) -> None:
    """
    テストの設定に書く項目を, プロジェクトの default の config に足す関数
    (default に無い項目は, experiment の config に書けないため)

    Parameters
    ----------
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    None
    """
    path = project_dir / "configs" / "default" / "train.yaml"
    with path.open("a") as file:
        file.write("requires: []\ndata:\n  key: null\n  path: null\n")


@pytest.fixture
def colab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """
    Colab CLI を偽のコマンドに替え, Google 側とみなす場所を返す関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        環境変数の差し替え

    Returns
    ----------
    home: Path
        偽のコマンドが状態を読み書きするディレクトリ
    """
    home = tmp_path / "google"
    (home / "machines").mkdir(parents=True)
    command = home / "colab"
    fake = Path(__file__).parent / "fake_colab.py"
    command.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{fake}" "$@"\n')
    command.chmod(0o755)
    monkeypatch.setenv("FAKE_COLAB_HOME", str(home))
    monkeypatch.setenv(colab_cli.CLI_ENV, str(command))
    monkeypatch.setenv("MY_SECRET", "do-not-send")

    # 見守るプロセスと解放の間隔を短くし, テストが待つ時間を短縮
    monkeypatch.setattr(colab_runner, "RELEASE_WAIT_SEC", 0.01)
    monkeypatch.setattr(
        core_jobs, "runner_command",
        lambda job_dir: [sys.executable, "-c", FAST_RUNNER, str(job_dir)]
    )

    return home


def make_runner(
    tmp_path: Path, project_dir: Path, script: str = WAIT_TRAIN
) -> tuple[Runner, io.BytesIO]:
    """
    テストのプロジェクトを Colab で学習する Runner を作る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    project_dir: Path
        プロジェクトのディレクトリ
    script: str
        学習のスクリプトの中身

    Returns
    ----------
    runner: Runner
        間隔を短くした Runner
    output: io.BytesIO
        標準出力の書き込み先
    """
    (project_dir / "train.py").write_text(script)
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    config = project_dir / "configs" / "experiment" / "train.yaml"
    spec = ColabSpec(
        job_id="0123456789ab", project=str(project_dir), script="train.py",
        config=str(config), gpu="T4",
        files=[str(project_dir / "train.py"), str(config)],
        output_dirs=[str(project_dir / "outputs")], packages=["ml-found"]
    )
    output = io.BytesIO()
    runner = Runner(
        job_dir, spec, Machine("ml-dashboard-0123456789ab"), output,
        poll_sec=0.05
    )

    return runner, output


def run_until(
    runner: Runner, ready: Callable[[], bool], action: Callable[[], None]
) -> int:
    """
    条件を満たしたときに操作をしながら, 学習を最後まで見守る関数

    Parameters
    ----------
    runner: Runner
        見守るもの
    ready: Callable[[], bool]
        操作をしてよいかの条件
    action: Callable[[], None]
        操作

    Returns
    ----------
    return_code: int
        学習の終了コード
    """
    def act() -> None:
        # 条件を満たすまで最大 20 秒
        for _ in range(400):
            if ready():
                action()
                return
            time.sleep(0.05)

    thread = threading.Thread(target=act)
    thread.start()
    try:
        return_code = runner.run()
    finally:
        thread.join()

    return return_code


def calls(home: Path, command: str) -> list[str]:
    """
    偽のコマンドが受けた呼び出しのうち, 指定した種類のものを返す関数

    Parameters
    ----------
    home: Path
        Google 側とみなすディレクトリ
    command: str
        コマンドの種類

    Returns
    ----------
    lines: list[str]
        呼び出しの引数
    """
    lines = [
        line for line in (home / "calls.txt").read_text().splitlines()
        if line.split()[0] == command
    ]

    return lines


def test_colab_job(
    client: TestClient, project_dir: Path, colab: Path
) -> None:
    """
    Colab で学習し, 進み具合, 中断, 結果, GPU の解放, 再実行が手元の学習と
    同じ操作でできることを確認する関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    colab: Path
        Google 側とみなすディレクトリ

    Returns
    ----------
    None
    """
    # ML-Found と同じく, 記録に計算機の名前も書くスクリプト
    (project_dir / "train.py").write_text(
        FAKE_TRAIN.replace("import argparse,", "import argparse, socket,")
        .replace(
            '"pid": os.getpid(),',
            '"pid": os.getpid(), "hostname": socket.gethostname(),'
        )
    )
    (project_dir / ".env").write_text("TOKEN=secret")
    (project_dir / ".venv").mkdir()
    (project_dir / ".venv" / "lib.py").write_text("")
    (project_dir / "outputs" / "dataset").mkdir()
    (project_dir / "outputs" / "dataset" / "train.csv").write_text("x\n1\n")
    project_id = register(client, project_dir)
    url = f"/api/projects/{project_id}/jobs"
    body = {
        "script": "train.py", "config_text": "trainer:\n  epochs: 5\n",
        "place": "colab", "gpu": "L4"
    }

    # 送ることを承知していない起動は断り, 何も呼ばない
    refused = client.post(url, json=body)
    assert refused.status_code == 400
    assert "Google" in refused.json()["detail"]
    assert not (colab / "calls.txt").exists()

    created = client.post(url, json=body | {"send_ok": True})
    assert created.status_code == 201, created.text
    assert (created.json()["place"], created.json()["gpu"]) == ("colab", "L4")
    job_id = created.json()["id"]

    # 学習中の進み具合と中断は, 手元の学習と同じ
    job = wait_for(client, job_id, "run_id", ...)
    assert calls(colab, "new")[0].endswith("--gpu L4")
    assert job["state"] == "running"
    assert job["attached"] is True
    assert job["progress"]["batch"] == 3
    client.post(f"/api/jobs/{job_id}/stop", json={"now": True})
    job = wait_for(client, job_id, "status", "finished")
    assert (job["return_code"], job["state"]) == (0, "stopped")
    output = client.get(f"/api/jobs/{job_id}/output").json()["text"]
    assert "done stopped now" in output
    assert "GPU を解放しました。" in output

    # 計算機は残さず, 秘密のファイルと前の実験は送っていない
    assert list((colab / "machines").iterdir()) == []
    [listing] = colab.glob("ml-dashboard-*.json")
    sent = json.loads(listing.read_text())
    assert f"{project_dir}/outputs/dataset/train.csv" in sent
    assert not [path for path in sent if "/.env" in path or ".venv" in path]
    assert not [path for path in sent if "/outputs/demo/2026-11-08/" in path]

    # 再実行も, 同じ GPU の Colab で始まる
    again = client.post(f"/api/jobs/{job_id}/rerun")
    assert again.status_code == 201, again.text
    assert (again.json()["place"], again.json()["gpu"]) == ("colab", "L4")

    # すぐに止める操作は割り込みになり, 手元の学習と同じ終わり方
    again_id = again.json()["id"]
    wait_for(client, again_id, "run_id", ...)
    client.post(f"/api/jobs/{again_id}/stop", json={"force": True})
    job = wait_for(client, again_id, "status", "finished")
    assert (job["return_code"], job["state"]) == (-signal.SIGINT, "stopped")
    assert list((colab / "machines").iterdir()) == []


def test_runner_result(
    tmp_path: Path, project_dir: Path, colab: Path
) -> None:
    """
    記録, 標準出力, 終了コードが手元に届き, 記録のプロセスの番号が見守る
    プロセスのものになることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    project_dir: Path
        プロジェクトのディレクトリ
    colab: Path
        Google 側とみなすディレクトリ

    Returns
    ----------
    None
    """
    # 分けて返す場合も同じ中身になるように, 分ける大きさを小さく設定
    (colab / "settings.json").write_text(
        json.dumps({"INLINE_BYTES": 2000, "PART_BYTES": 3000})
    )
    runner, output = make_runner(tmp_path, project_dir)
    run_dir = project_dir / "outputs" / "demo" / "2099-01-01" / "00-00-00"
    return_code = run_until(
        runner, (run_dir / "history.csv").exists,
        lambda: (run_dir / "STOP").write_text("now\n") and None
    )

    assert return_code == 3
    status = json.loads((run_dir / "run.json").read_text())
    assert (status["pid"], status["hostname"]) == (
        os.getpid(), socket.gethostname()
    )
    text = output.getvalue().decode()
    assert "job 0123456789ab" in text
    assert "stop now" in text
    # この PC の環境変数は送らず, ライブラリは学習の前に導入
    assert "secret None" in text
    assert text.index("installed pip install") < text.index("job 0123")
    assert not (runner.job_dir / MACHINE_FILE).exists()
    assert list((colab / "machines").iterdir()) == []


def test_runner_interrupt(
    tmp_path: Path, project_dir: Path, colab: Path
) -> None:
    """
    手元に届いた割り込みが学習に届き, 終了コードも割り込みになることを
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    project_dir: Path
        プロジェクトのディレクトリ
    colab: Path
        Google 側とみなすディレクトリ

    Returns
    ----------
    None
    """
    runner, output = make_runner(tmp_path, project_dir)
    run_dir = project_dir / "outputs" / "demo" / "2099-01-01" / "00-00-00"
    return_code = run_until(
        runner, (run_dir / "history.csv").exists,
        lambda: runner.on_signal(signal.SIGINT, None)
    )

    assert return_code == -signal.SIGINT
    assert "interrupted" in output.getvalue().decode()


@pytest.mark.parametrize("refused", [False, True])
def test_runner_stop_before_training(
    tmp_path: Path, project_dir: Path, colab: Path, refused: bool
) -> None:
    """
    学習を始める前の中断では, 学習を始めずに GPU を解放することを確認する
    関数. GPU を確保できなかった場合も, 失敗ではなく中断として終わる

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    project_dir: Path
        プロジェクトのディレクトリ
    colab: Path
        Google 側とみなすディレクトリ
    refused: bool
        GPU の確保を断られるかどうか

    Returns
    ----------
    None
    """
    runner, _ = make_runner(tmp_path, project_dir)
    allocate = runner.machine.allocate

    def stop_after_allocate(gpu: str) -> None:
        # GPU を確保している間に, 中断が届いた場合
        runner.on_signal(signal.SIGINT, None)
        allocate(gpu)

    if refused:
        (colab / "busy").touch()
    runner.machine.allocate = stop_after_allocate  # type: ignore[method-assign]
    with pytest.raises(StoppedError):
        runner.run()
    assert calls(colab, "stop")
    assert not calls(colab, "exec")
    assert not (runner.job_dir / MACHINE_FILE).exists()
    assert list((colab / "machines").iterdir()) == []


@pytest.mark.parametrize(
    ("flag", "message"),
    [
        ("no_gpu", "上限に達しているか"),
        ("no_right", "今の Google アカウントでは使えません"),
        ("busy", "空きが一時的に無い"),
        ("exec_fails", "学習を始められませんでした: Kernel died"),
        ("logged_out", "ログインが必要です"),
    ],
)
def test_runner_cannot_start(
    tmp_path: Path, project_dir: Path, colab: Path, flag: str, message: str,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    学習を始められない場合に, 理由を付けて失敗し, GPU を残さないことを
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    project_dir: Path
        プロジェクトのディレクトリ
    colab: Path
        Google 側とみなすディレクトリ
    flag: str
        偽のコマンドの状態
    message: str
        理由に入る文
    monkeypatch: pytest.MonkeyPatch
        定数の差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setattr(colab_runner, "START_SEC", 0.2)
    (colab / flag).touch()
    runner, _ = make_runner(tmp_path, project_dir)
    with pytest.raises(ColabError, match=message):
        runner.run()
    assert not (runner.job_dir / MACHINE_FILE).exists()
    assert list((colab / "machines").iterdir()) == []


def test_runner_reconnect(
    tmp_path: Path, project_dir: Path, colab: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    接続が切れている間も学習は続き, 戻った後に続きを受け取ることを確認する
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    project_dir: Path
        プロジェクトのディレクトリ
    colab: Path
        Google 側とみなすディレクトリ
    monkeypatch: pytest.MonkeyPatch
        定数の差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setattr(colab_runner, "QUIET_SEC", 0.2)
    monkeypatch.setattr(colab_runner, "STALL_SEC", 5.0)
    script = WAIT_TRAIN.replace("range(200)", "range(30)")
    runner, output = make_runner(tmp_path, project_dir, script)
    run_dir = project_dir / "outputs" / "demo" / "2099-01-01" / "00-00-00"

    def disconnect() -> None:
        # 学習が終わるより長く, 接続を切る
        (colab / "offline").touch()
        time.sleep(3)
        (colab / "offline").unlink()

    return_code = run_until(
        runner, (run_dir / "run.json").exists, disconnect
    )
    assert return_code == 0
    assert (run_dir / "history.csv").read_text() == "epoch\n1\n"
    text = output.getvalue().decode()
    assert text.count("Colab に接続できません。") == 1
    assert text.count("Colab に接続できました。") == 1


def test_runner_machine_gone(
    tmp_path: Path, project_dir: Path, colab: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    計算機が回収されたら, 待ち続けずに失敗することを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    project_dir: Path
        プロジェクトのディレクトリ
    colab: Path
        Google 側とみなすディレクトリ
    monkeypatch: pytest.MonkeyPatch
        定数の差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setattr(colab_runner, "QUIET_SEC", 0.2)
    runner, _ = make_runner(tmp_path, project_dir)
    run_dir = project_dir / "outputs" / "demo" / "2099-01-01" / "00-00-00"
    with pytest.raises(ColabError, match="回収されました"):
        run_until(
            runner, (run_dir / "run.json").exists, runner.machine.release
        )
    assert not (runner.job_dir / MACHINE_FILE).exists()


def test_release_leftover(
    client: TestClient, project_dir: Path, colab: Path
) -> None:
    """
    見守るプロセスが強制終了されて残った GPU を, ダッシュボードが解放する
    ことを確認する関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    colab: Path
        Google 側とみなすディレクトリ

    Returns
    ----------
    None
    """
    (project_dir / "train.py").write_text(WAIT_TRAIN)
    project_id = register(client, project_dir)
    created = client.post(
        f"/api/projects/{project_id}/jobs", json={
            "script": "train.py", "place": "colab", "send_ok": True
        }
    )
    job_id = created.json()["id"]
    job_dir = api_app(client).state.jobs.job_dir(job_id)
    for _ in range(200):
        if (colab / f"ml-dashboard-{job_id}.pid").exists():
            break
        time.sleep(0.05)
    os.kill(api_app(client).state.jobs.load(job_id).pid, signal.SIGKILL)

    job = wait_for(client, job_id, "status", "finished")
    assert job["state"] == "failed"
    for _ in range(200):
        if not (job_dir / MACHINE_FILE).exists():
            break
        time.sleep(0.05)
    assert list((colab / "machines").iterdir()) == []

    # 解放した後は, 読み直しても何も起動しない
    released = len(calls(colab, "stop"))
    client.get("/api/jobs")
    time.sleep(0.3)
    assert len(calls(colab, "stop")) == released


def test_release_failure(
    tmp_path: Path, project_dir: Path, colab: Path
) -> None:
    """
    解放できなかった場合に, 後で解放できるように記録を残すことを確認する
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    project_dir: Path
        プロジェクトのディレクトリ
    colab: Path
        Google 側とみなすディレクトリ

    Returns
    ----------
    None
    """
    runner, output = make_runner(tmp_path, project_dir)
    runner.machine.allocate("T4")
    (runner.job_dir / MACHINE_FILE).write_text(runner.machine.name)
    (colab / "offline").touch()
    runner.release()
    assert (runner.job_dir / MACHINE_FILE).exists()
    assert "解放できませんでした" in output.getvalue().decode()

    (colab / "offline").unlink()
    runner.release()
    assert not (runner.job_dir / MACHINE_FILE).exists()
    assert list((colab / "machines").iterdir()) == []


def test_courier(tmp_path: Path) -> None:
    """
    受け取りの印を待って次のまとまりを作り, 変わったものが無い間が続いても
    止まらないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    base = tmp_path / colab_remote.BASE_DIR
    base.mkdir(parents=True)
    outputs = tmp_path / "work" / "outputs"
    outputs.mkdir(parents=True)
    courier = colab_remote.Courier(tmp_path, base, ["/work/outputs"])
    (outputs / "a.txt").write_text("1")
    (outputs / "STOP").write_text("")
    assert courier.publish("training") is True

    # 受け取られるまでは, 変わっても次を作らない
    (outputs / "b.txt").write_text("2")
    assert courier.publish("training") is False
    (base / "ack-1").touch()
    assert courier.publish("training") is True
    (base / "ack-2").touch()

    # 変わったものが無ければ作らず, その後に変われば作る
    assert courier.publish("training") is False
    assert courier.publish("training") is False
    (outputs / "a.txt").unlink()
    assert courier.publish("training") is True
    meta = json.loads((base / "snap-3.json").read_text())
    assert meta["removed"] == ["/work/outputs/a.txt"]

    # 止める要求のファイルは返さず, 受け取られたまとまりは消す
    assert "/work/outputs/STOP" not in courier.returned
    assert [path.name for path in base.glob("snap-*")] == ["snap-3.json"]


def plan_for(
    project_dir: Path, config: dict[str, Any],
    run_dirs: Optional[list[Path]] = None
) -> tuple[set[str], list[str]]:
    """
    送るファイルを, プロジェクトからの相対パスで返す関数

    Parameters
    ----------
    project_dir: Path
        プロジェクトのディレクトリ
    config: dict[str, Any]
        学習の設定
    run_dirs: Optional[list[Path]] = None
        前の実験

    Returns
    ----------
    files: set[str]
        送るファイル (外のファイルは絶対パス)
    outside: list[str]
        プロジェクトの外の場所
    """
    plan = make_plan(project_dir, OmegaConf.create(config), run_dirs or [])
    files = {
        str(path.relative_to(project_dir))
        if path.is_relative_to(project_dir) else str(path)
        for path in plan.files
    }

    return files, plan.outside


def test_make_plan(tmp_path: Path) -> None:
    """
    送るファイルに, 設定が指す外のデータと再開元の実験が入り, 隠しファイルと
    他の実験が入らないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    project = tmp_path / "project"
    runs = [project / "outputs" / "demo" / name for name in ("r1", "r2")]
    for run in runs:
        (run / "checkpoints").mkdir(parents=True)
        (run / "checkpoints" / "last.pt").write_text("w")
    (project / "train.py").write_text("")
    (project / ".git").mkdir()
    (project / ".git" / "config").write_text("")
    (project / "__pycache__").mkdir()
    (project / "__pycache__" / "a.pyc").write_text("")
    data = tmp_path / "data"
    data.mkdir()
    (data / "train.csv").write_text("x")
    (data / ".secret").write_text("x")
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / "image.png").write_text("x")
    (project / "images").symlink_to(linked)
    # 自分を含むディレクトリへのリンクでも終わる
    (project / "loop").symlink_to(project)

    files, outside = plan_for(
        project, {
            "data": {"dataset": str(data), "url": "https://example.com/a"},
            "trainer": {"resume_from": "outputs/demo/r2/checkpoints/last.pt"},
            "experiment": {"output_dir": "outputs"}
        }, runs
    )
    assert files == {
        "train.py", "images/image.png", str(data / "train.csv"),
        "outputs/demo/r2/checkpoints/last.pt"
    }
    assert outside == sorted([str(data), str(linked.resolve())])


def test_make_plan_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    広すぎる場所, 隠しフォルダ, 大きすぎるデータを送らないことを確認する
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        ホームと上限の差し替え

    Returns
    ----------
    None
    """
    home = tmp_path / "home"
    project = home / "work" / "project"
    project.mkdir(parents=True)
    (project / "train.py").write_text("x" * 100)
    for name in (".ssh", ".ml-fathom"):
        (home / name / "data").mkdir(parents=True)
        (home / name / "data" / "key").write_text("x")
    monkeypatch.setenv("HOME", str(home))

    for place in (str(home) + "/", str(project.parent) + "/", "../"):
        with pytest.raises(ColabFilesError, match="広すぎる"):
            plan_for(project, {"data": {"dir": place}})
    with pytest.raises(ColabFilesError, match="名前が"):
        plan_for(project, {"data": {"dir": "~/.ssh/data"}})

    # 段階のアプリの保存場所のデータは送れる
    files, _ = plan_for(project, {"data": {"dir": "~/.ml-fathom/data"}})
    assert str(home / ".ml-fathom" / "data" / "key") in files

    # リンクの先が隠しフォルダの場合も断る
    (project / "keys").symlink_to(home / ".ssh")
    with pytest.raises(ColabFilesError, match="名前が"):
        plan_for(project, {})
    (project / "keys").unlink()

    monkeypatch.setattr(colab_files, "MAX_SEND_BYTES", 10)
    with pytest.raises(ColabFilesError, match="大きすぎ"):
        plan_for(project, {})


def test_apply_snapshot_refused(tmp_path: Path) -> None:
    """
    届いた記録が出力先の外を書き換えず, 止める要求も上書きしないことを
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outputs / "link").symlink_to(outside)

    def apply(name: str, removed: Optional[list[str]] = None) -> list[Path]:
        archive = tmp_path / "snap.tar"
        with tarfile.open(archive, "w") as tar:
            if name:
                info = tarfile.TarInfo("files" + name)
                info.size = 1
                tar.addfile(info, io.BytesIO(b"x"))
        placed = apply_snapshot(
            archive, removed or [], "host", [outputs.resolve()], io.BytesIO()
        )

        return placed

    for name in (
        f"{outside}/a", f"{outputs}/../outside/a", f"{outputs}/link/a"
    ):
        with pytest.raises(ColabFilesError, match="出力先の外"):
            apply(name)
        with pytest.raises(ColabFilesError, match="出力先の外"):
            apply("", [name])
    assert list(outside.iterdir()) == []
    assert apply(f"{outputs}/STOP") == []
    assert apply(f"{outputs}/run/a.txt") == [outputs / "run" / "a.txt"]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("experiment:\n  device: mps\n", "Colab では使えません"),
        ("data:\n  key: ${oc.env:MY_SECRET}\n", "環境変数"),
        ("requires: [ros2]\n", "ros2"),
    ],
)
def test_colab_config_refused(
    client: TestClient, project_dir: Path, colab: Path, text: str,
    message: str
) -> None:
    """
    Colab で使えない設定を, 送る前に断ることを確認する関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    colab: Path
        Google 側とみなすディレクトリ
    text: str
        学習の設定
    message: str
        理由に入る文

    Returns
    ----------
    None
    """
    project_id = register(client, project_dir)
    checked = client.post(
        f"/api/projects/{project_id}/validate",
        json={"text": text, "place": "colab"}
    ).json()
    assert checked["ok"] is False
    assert message in checked["error"]
    assert "do-not-send" not in checked["error"]

    created = client.post(
        f"/api/projects/{project_id}/jobs", json={
            "script": "train.py", "config_text": text, "place": "colab",
            "send_ok": True
        }
    )
    assert created.status_code == 400
    assert message in created.json()["detail"]
    assert not (colab / "calls.txt").exists()


def test_colab_config(
    client: TestClient, project_dir: Path, colab: Path
) -> None:
    """
    この PC に無い GPU と追加の依存でも Colab では通り, 自作のクラスを使う
    設定も同じ確認になることを確認する関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    colab: Path
        Google 側とみなすディレクトリ

    Returns
    ----------
    None
    """
    (project_dir / "custom_optim.py").write_text(
        "from torch.optim import SGD\n\n\nclass Mine(SGD):\n    pass\n"
    )
    project_id = register(client, project_dir)
    url = f"/api/projects/{project_id}/validate"
    custom = "optimizer:\n  name: custom_optim.Mine\n  params:\n    lr: 0.1\n"
    for optimizer in ("", custom):
        text = f"experiment:\n  device: cuda\nrequires: [cuda]\n{optimizer}"
        checked = client.post(
            url, json={"text": text, "place": "colab"}
        ).json()
        assert checked["ok"] is True, checked["error"]

        # CPU を選んだ設定は, GPU を使わないことを注意
        checked = client.post(url, json={
            "text": f"experiment:\n  device: cpu\n{optimizer}",
            "place": "colab"
        }).json()
        assert checked["ok"] is True, checked["error"]
        assert any("GPU を使わずに" in text for text in checked["warnings"])


def test_colab_plan(
    client: TestClient, project_dir: Path, tmp_path: Path
) -> None:
    """
    送る物の数, 大きさ, プロジェクトの外の場所を返すことを確認する関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    data = tmp_path / "data.csv"
    data.write_text("x" * 3000)
    project_id = register(client, project_dir)
    url = f"/api/projects/{project_id}/colab-plan"
    plan = client.post(url, json={"text": f"data:\n  path: {data}\n"}).json()
    assert plan["outside"] == [str(data)]
    assert plan["size"] >= 3000
    # 設定 3 つ, スクリプト, 外のデータ (前の実験は送らない)
    assert plan["files"] == 5

    refused = client.post(url, json={"text": "data:\n  path: /\n"})
    assert refused.status_code == 400
    assert "広すぎる" in refused.json()["detail"]
    broken = client.post(url, json={"text": "trainer:\n  epoch: 1\n"})
    assert broken.status_code == 400


def test_colab_login(client: TestClient, colab: Path) -> None:
    """
    ログインの状態, ログインの流れ, 残高を返すことを確認する関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    colab: Path
        Google 側とみなすディレクトリ

    Returns
    ----------
    None
    """
    # 始めていないログインのコードは受け付けない
    code = {"code": "good-code"}
    assert client.post("/api/colab/login/code", json=code).status_code == 400

    (colab / "logged_out").touch()
    assert client.get("/api/colab").json()["logged_in"] is False

    # 違うコードでは失敗し, Google の返事の細部は出さない
    started = client.post("/api/colab/login")
    assert started.json()["url"].startswith("https://accounts.google.com/")
    failed = client.post("/api/colab/login/code", json={"code": "bad"})
    assert failed.status_code == 400
    assert "invalid_grant" not in failed.json()["detail"]
    assert client.get("/api/colab").json()["logged_in"] is False

    client.post("/api/colab/login")
    empty = client.post("/api/colab/login/code", json={"code": " "})
    assert empty.status_code == 400
    done = client.post("/api/colab/login/code", json={"code": " good-code "})
    assert done.status_code == 204
    status = client.get("/api/colab").json()
    assert status["logged_in"] is True
    assert (status["balance"], status["rate"]) == (1080.5, 1.76)
    assert [gpu["name"] for gpu in status["gpus"]] == [
        "T4", "L4", "A100", "H100"
    ]

    # 接続できない場合は, ログインしていないものとしない
    (colab / "offline").touch()
    status = client.get("/api/colab").json()
    assert status["logged_in"] is None
    assert "Connection error" in status["error"]


def test_colab_without_uv(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    uv が無い PC では, 必要なものを伝えることを確認する関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    monkeypatch: pytest.MonkeyPatch
        コマンドの探し方の差し替え

    Returns
    ----------
    None
    """
    monkeypatch.delenv(colab_cli.CLI_ENV, raising=False)
    monkeypatch.setattr(colab_cli.shutil, "which", lambda name: None)
    status = client.get("/api/colab").json()
    assert status["logged_in"] is None
    assert "uv が必要です" in status["error"]
    assert client.post("/api/colab/login").status_code == 400
