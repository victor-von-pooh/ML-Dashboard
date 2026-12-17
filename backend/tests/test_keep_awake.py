import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import pytest
from fastapi.testclient import TestClient
from test_jobs import wait_for

from ml_dashboard.core import jobs as core_jobs
from ml_dashboard.core import keep_awake
from ml_dashboard.core.runs import pid_alive

from conftest import api_app
from test_api import register, wait_started

# 目印を作り, release のファイルが置かれるまで待つ学習の代わりのスクリプト
WAITING_TRAIN = """\
import time
from pathlib import Path

Path("started").write_text("")
while not Path("release").exists():
    time.sleep(0.05)
"""

# 本物のスリープを止めずに, 渡した pid のプロセスが居なくなるまで待つ
# 止めるプロセスの代わり
WAITER = """\
import os, sys, time

pid = int(sys.argv[1])
while True:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        break
    time.sleep(0.05)
"""


def waiter_command(pid: int) -> Optional[list[str]]:
    """
    止めるプロセスの代わりに, 学習のプロセスの終わりを待つコマンドを作る
    関数

    Parameters
    ----------
    pid: int
        学習のプロセスの番号

    Returns
    ----------
    command: Optional[list[str]]
        ダッシュボードの Python で WAITER を動かすコマンド
    """
    command = [sys.executable, "-c", WAITER, str(pid)]

    return command


def start_waiting_job(client: TestClient, project_dir: Path) -> str:
    """
    release を待つ学習のジョブを起動し, 動き始めるまで待つ関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    job_id: str
        起動したジョブの ID
    """
    (project_dir / "train.py").write_text(WAITING_TRAIN)
    project_id = register(client, project_dir)
    created = client.post(
        f"/api/projects/{project_id}/jobs", json={"script": "train.py"}
    )
    assert created.status_code == 201
    job_id: str = created.json()["id"]
    wait_started(project_dir / "started")

    return job_id


@pytest.mark.parametrize(
    ("platform", "found", "head"),
    [
        ("darwin", {"caffeinate"}, ["caffeinate", "-i", "-w", "123"]),
        (
            "linux", {"systemd-inhibit", "sh", "grep"},
            ["systemd-inhibit", "--what=idle:sleep"]
        ),
        ("linux", {"sh", "grep"}, None),
        ("darwin", set(), None),
        ("win32", {"caffeinate", "systemd-inhibit", "sh", "grep"}, None),
    ]
)
def test_awake_command(
    monkeypatch: pytest.MonkeyPatch, platform: str, found: set[str],
    head: Optional[list[str]]
) -> None:
    """
    OS と見つかるコマンドごとに, スリープを止めるコマンドを確認する関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        OS の名前とコマンドの探し方の差し替え
    platform: str
        OS の名前 (sys.platform)
    found: set[str]
        見つかるコマンド
    head: Optional[list[str]]
        コマンドの頭, 止められない場合は None

    Returns
    ----------
    None
    """
    monkeypatch.delenv(keep_awake.KEEP_AWAKE_ENV)
    monkeypatch.setattr(keep_awake.sys, "platform", platform)
    monkeypatch.setattr(
        keep_awake.shutil, "which",
        lambda name: f"/bin/{name}" if name in found else None
    )

    command = keep_awake.awake_command(123)
    if head is None:
        assert command is None
        assert keep_awake.keep_awake_available() is False
        return
    assert command is not None
    assert command[:len(head)] == head
    # Linux は学習の pid を引数で渡し, シェルのループで終わりを待つ
    if platform == "linux":
        assert command[-5:] == [
            "sh", "-c", keep_awake.WAIT_EXIT, "sh", "123"
        ]
    assert keep_awake.keep_awake_available() is True

    # 環境変数で止めないと決めた場合は作らない
    monkeypatch.setenv(keep_awake.KEEP_AWAKE_ENV, "0")
    assert keep_awake.awake_command(123) is None


def test_keep_awake_while_running(
    client: TestClient, project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    学習が動いている間だけ止めるプロセスが動き, 学習が終わると止めるプロセス
    も終わることを確認する関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    monkeypatch: pytest.MonkeyPatch
        止めるコマンドの差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setattr(keep_awake, "awake_command", waiter_command)
    assert client.get("/api/info").json()["keep_awake"] is True

    job_id = start_waiting_job(client, project_dir)
    job = client.get(f"/api/jobs/{job_id}").json()
    assert job["keep_awake"] == "on"
    assert client.get("/api/jobs").json()[0]["keep_awake"] == "on"

    # ダッシュボードを起動し直しても, 止めるプロセスの pid で on と読む
    manager = api_app(client).state.jobs
    record = manager.load(job_id)
    assert record is not None
    assert record.awake == "started"
    awake_pid = record.awake_pid
    assert awake_pid is not None
    fresh = core_jobs.JobManager(manager.jobs_dir.parent)
    assert fresh.keep_awake_state(record) == "on"

    # 学習が終わると, 状態は返さず, 止めるプロセスも終わる
    (project_dir / "release").write_text("")
    job = wait_for(client, job_id, "status", "finished")
    assert job["keep_awake"] is None
    for _ in range(200):
        client.get("/api/jobs")
        if not pid_alive(awake_pid) and job_id not in manager.awake:
            break
        time.sleep(0.05)
    assert not pid_alive(awake_pid)
    assert job_id not in manager.awake

    # 起動し直した後も, 止めるプロセスが居なければ off
    record.status = "running"
    assert fresh.keep_awake_state(record) == "off"


@pytest.mark.parametrize(
    ("command", "state"),
    [
        # 起動できないコマンド
        (["/nonexistent/keep-awake"], "off"),
        # 学習より先に終わったコマンド (権限で断られた場合など)
        ([sys.executable, "-c", "pass"], "off"),
        # 止める仕組みが無い計算機
        (None, "unsupported"),
    ]
)
def test_keep_awake_not_held(
    client: TestClient, project_dir: Path, monkeypatch: pytest.MonkeyPatch,
    command: Optional[list[str]], state: str
) -> None:
    """
    スリープを止められないときの状態を確認する関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    monkeypatch: pytest.MonkeyPatch
        止めるコマンドの差し替え
    command: Optional[list[str]]
        止めるコマンド, 仕組みが無い場合は None
    state: str
        学習の間のジョブの keep_awake

    Returns
    ----------
    None
    """
    monkeypatch.setattr(keep_awake, "awake_command", lambda pid: command)
    assert client.get("/api/info").json()["keep_awake"] is (
        command is not None
    )

    job_id = start_waiting_job(client, project_dir)
    try:
        wait_for(client, job_id, "keep_awake", state)
    finally:
        (project_dir / "release").write_text("")
    job = wait_for(client, job_id, "status", "finished")
    assert job["keep_awake"] is None


def test_old_job_without_keep_awake(tmp_path: Path) -> None:
    """
    この欄より前のジョブは, 動いていても状態を返さないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    manager = core_jobs.JobManager(tmp_path)
    job = core_jobs.Job(
        id="0" * 12, project_id="p", script="train.py", config="c.yaml",
        created_at=core_jobs.now_iso(), pid=1, status="running",
        return_code=None, run_id=None, finished_at=None, stop_requested=False
    )
    assert manager.keep_awake_state(job) is None


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="/proc を読む Linux だけ"
)
def test_wait_exit_ends_on_zombie() -> None:
    """
    Linux の待つループが, 終了コードを受け取っていない (ゾンビの) 学習の
    プロセスを終わったものとして, 数秒で抜けることを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # すぐ終わる子を, 終了コードを受け取らずにゾンビのまま置く
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    try:
        status = Path(f"/proc/{child.pid}/status")
        for _ in range(200):
            if "Z" in status.read_text().split("State:")[1].split()[0]:
                break
            time.sleep(0.05)
        assert pid_alive(child.pid)

        # systemd-inhibit を挟まずに, 待つループだけを動かす
        started = time.monotonic()
        subprocess.run(
            ["sh", "-c", keep_awake.WAIT_EXIT, "sh", str(child.pid)],
            check=True, timeout=10
        )
        assert time.monotonic() - started < 10
    finally:
        child.wait()


@pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="/proc を読む Linux だけ"
)
def test_wait_exit_waits_for_running() -> None:
    """
    待つループが, 動いているプロセスの間は抜けないことを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"]
    )
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            subprocess.run(
                ["sh", "-c", keep_awake.WAIT_EXIT, "sh", str(child.pid)],
                timeout=3
            )
    finally:
        child.kill()
        child.wait()
