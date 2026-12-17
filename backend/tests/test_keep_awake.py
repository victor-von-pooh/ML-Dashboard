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
            "linux", {"systemd-inhibit", "tail"},
            ["systemd-inhibit", "--what=idle:sleep"]
        ),
        ("linux", {"tail"}, None),
        ("darwin", set(), None),
        ("win32", {"caffeinate", "systemd-inhibit", "tail"}, None),
    ]
)
def test_awake_command(
    monkeypatch: pytest.MonkeyPatch, platform: str, found: set[str],
    head: Optional[list[str]]
) -> None:
    """
    OS と見つかるコマンドごとに, スリープを止めるコマンドを確かめる関数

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
    # Linux は学習の pid の終わりを tail で待つ
    if platform == "linux":
        assert command[-4:] == ["tail", "--pid=123", "-f", "/dev/null"]
    assert keep_awake.keep_awake_available() is True

    # 環境変数で止めないと決めた場合は作らない
    monkeypatch.setenv(keep_awake.KEEP_AWAKE_ENV, "0")
    assert keep_awake.awake_command(123) is None


def test_keep_awake_while_running(
    client: TestClient, project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    学習が動いている間だけ止めるプロセスが動き, 学習が終わると止めるプロセス
    も終わることを確かめる関数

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
    スリープを止められないときの状態を確かめる関数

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
    この欄より前のジョブは, 動いていても状態を返さないことを確かめる関数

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
