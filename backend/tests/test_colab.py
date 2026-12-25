import io
import json
import os
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Optional

import pytest
from fastapi.testclient import TestClient
from omegaconf import OmegaConf
from test_jobs import FAKE_TRAIN, wait_for

from ml_dashboard.api.owned import COLAB_BUSY, collect_project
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
    check_confirmed,
    make_plan,
    write_bundle,
)
from ml_dashboard.core.colab_runner import Runner, StoppedError
from ml_dashboard.core.colab_spec import (
    MACHINE_FILE,
    ColabSpec,
    read_machine,
    read_status,
    write_machine,
)
from ml_dashboard.core.jobs import JobManager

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
    for _ in range(1200):
        if (run / "STOP").exists():
            print("stop", (run / "STOP").read_text().strip(), flush=True)
            sys.exit(3)
        time.sleep(0.05)
except KeyboardInterrupt:
    print("interrupted", flush=True)
    raise
'''


# ML-Found と同じく, 記録に計算機の名前も書くスクリプト. PC の負荷が高いと
# 受け取りに時間がかかるので, 止める操作を長く待つ
NAMED_TRAIN = FAKE_TRAIN.replace(
    "import argparse,", "import argparse, socket,"
).replace(
    '"pid": os.getpid(),',
    '"pid": os.getpid(), "hostname": socket.gethostname(),'
).replace("range(200)", "range(1200)")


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
        output_dirs=[str(project_dir / "outputs")], packages=["ml-found"],
        confirmed=[]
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
    (project_dir / "train.py").write_text(NAMED_TRAIN)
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

    # 送ることを確認していない起動は断り, 何も呼ばない
    refused = client.post(url, json=body)
    assert refused.status_code == 400
    assert "Google" in refused.json()["detail"]
    assert not (colab / "calls.txt").exists()

    created = client.post(url, json=body | {"confirmed_places": []})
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


def test_colab_linked_outputs(
    client: TestClient, project_dir: Path, colab: Path, tmp_path: Path
) -> None:
    """
    出力先が別のディスクなどへのリンクでも, 進み具合と結果が手元に届き,
    止められることを確認する関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    colab: Path
        Google 側とみなすディレクトリ
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    disk = tmp_path / "disk"
    (project_dir / "outputs").rename(disk)
    (project_dir / "outputs").symlink_to(disk)
    (project_dir / "train.py").write_text(NAMED_TRAIN)
    project_id = register(client, project_dir)
    url = f"/api/projects/{project_id}"
    text = "trainer:\n  epochs: 1\n"
    plan = client.post(f"{url}/colab-plan", json={"text": text}).json()
    created = client.post(f"{url}/jobs", json={
        "script": "train.py", "config_text": text, "place": "colab",
        "confirmed_places": plan["outside"] + plan["runs"]
    })
    assert created.status_code == 201, created.text
    job_id = created.json()["id"]
    run_id = wait_for(client, job_id, "run_id", ...)["run_id"]
    client.post(f"/api/jobs/{job_id}/stop", json={"now": True})
    job = wait_for(client, job_id, "status", "finished")
    assert (job["return_code"], job["state"]) == (0, "stopped")
    record = json.loads((disk / run_id / "run.json").read_text())
    assert record["status"] == "stopped"


def test_runner_slow_download(
    tmp_path: Path, project_dir: Path, colab: Path
) -> None:
    """
    大きいまとまりは, 分けた 1 つごとに受け取りの途中の印を送ることを確認する
    関数 (計算機が, 受け取りの途中で自分を返さないようにするため)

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
    (colab / "settings.json").write_text(json.dumps({
        "INLINE_BYTES": 2000, "PART_BYTES": 8000
    }))
    runner, _ = make_runner(tmp_path, project_dir, (
        "import os\nfrom pathlib import Path\n"
        "run = Path('outputs/demo/2099-01-01/00-00-00')\n"
        "run.mkdir(parents=True)\n"
        "(run / 'best.pt').write_bytes(os.urandom(20000))\n"
    ))
    assert runner.run() == 0
    run_dir = project_dir / "outputs" / "demo" / "2099-01-01" / "00-00-00"
    assert (run_dir / "best.pt").stat().st_size == 20000
    parts = [
        line for line in calls(colab, "download") if ".part-" in line
    ]
    taken = [
        line for line in calls(colab, "upload")
        if line.endswith(f"/{colab_remote.TAKEN_FILE}")
    ]
    assert len(taken) == len(parts) >= 3


def test_runner_long_transfer(
    tmp_path: Path, project_dir: Path, colab: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    1 回の送受信が長く待たされただけでは, 学習が止まったとみなさないことを
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    project_dir: Path
        プロジェクトのディレクトリ
    colab: Path
        Google 側とみなすディレクトリ
    monkeypatch: pytest.MonkeyPatch
        時計の差し替え

    Returns
    ----------
    None
    """
    runner, _ = make_runner(tmp_path, project_dir)
    monkeypatch.setattr(runner.machine, "exists", lambda: True)
    now = [0.0]
    monkeypatch.setattr(colab_runner.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(colab_runner.time, "sleep", lambda _: None)
    tried: list[float] = []

    def slow() -> None:
        # 1 回で, 止まったとみなす長さの 10 倍を経過
        tried.append(now[0])
        now[0] += colab_runner.STALL_SEC * 10
        if len(tried) < 3:
            raise ColabError("timeout")

    runner.wait(slow)
    assert len(tried) == 3


def test_runner_stop_changed(
    tmp_path: Path, project_dir: Path, colab: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    エポックの区切りで止める要求の後に, 途中で止める要求に替えたら, STOP を
    送り直すことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    project_dir: Path
        プロジェクトのディレクトリ
    colab: Path
        Google 側とみなすディレクトリ
    monkeypatch: pytest.MonkeyPatch
        送信の差し替え

    Returns
    ----------
    None
    """
    runner, _ = make_runner(tmp_path, project_dir)
    sent: list[str] = []
    monkeypatch.setattr(
        runner.machine, "upload",
        lambda local, remote: sent.append(Path(local).read_text())
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    runner.run_dirs = {run_dir}
    runner.forward()
    for text in ("", "", "now", "now"):
        (run_dir / "STOP").write_text(text)
        runner.forward()
    assert sent == ["", "now"]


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

    # 断られた場合は, 解放するものが無いので頼まない
    assert bool(calls(colab, "stop")) is not refused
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


@pytest.mark.parametrize("flag", ["offline", "logged_out"])
def test_runner_reconnect(
    tmp_path: Path, project_dir: Path, colab: Path, flag: str,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    接続が切れている間も学習は続き, 戻った後に続きを受け取ることを確認する
    関数. ログインの更新に失敗して, ログインを求められた場合も同じ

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
    monkeypatch: pytest.MonkeyPatch
        定数の差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setattr(colab_runner, "QUIET_SEC", 0.2)
    monkeypatch.setattr(colab_runner, "STALL_SEC", 2.0)
    script = WAIT_TRAIN.replace("range(1200)", "range(30)")
    runner, output = make_runner(tmp_path, project_dir, script)
    run_dir = project_dir / "outputs" / "demo" / "2099-01-01" / "00-00-00"
    shown: list[str] = []

    def disconnect() -> None:
        # 学習が終わるより長く, 接続を切る. その間は画面の状態にも出す
        (colab / flag).touch()
        time.sleep(0.5)
        # つなぎ直す時刻を過ぎても, 切れている間はカーネルにつながない
        monkeypatch.setattr(colab_runner, "HOLD_SEC", 0.5)
        time.sleep(2.5)
        shown.append(read_status(runner.job_dir) or "")
        (colab / flag).unlink()

    return_code = run_until(
        runner, (run_dir / "run.json").exists, disconnect
    )
    assert return_code == 0
    assert (run_dir / "history.csv").read_text() == "epoch\n1\n"
    text = output.getvalue().decode()
    assert text.count("Colab に接続できません。") == 1
    assert text.count("Colab に接続できました。") == 1
    assert "Colab に接続できません。" in shown[0]
    assert read_status(runner.job_dir) is None


@pytest.mark.parametrize("broken", ["ended", "hung"])
def test_runner_hold(
    tmp_path: Path, project_dir: Path, colab: Path, broken: str,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    カーネルにつないだ CLI が終わるか, 接続が切れたまま動いている場合に,
    つなぎ直して, 計算機が終了する前に学習を終えることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    project_dir: Path
        プロジェクトのディレクトリ
    colab: Path
        Google 側とみなすディレクトリ
    broken: str
        CLI が終わる (ended) か, 接続が切れたまま動く (hung) か
    monkeypatch: pytest.MonkeyPatch
        定数の差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setattr(colab_runner, "QUIET_SEC", 0.2)
    monkeypatch.setattr(colab_runner, "HOLD_RETRY_SEC", 0.2)
    if broken == "hung":
        monkeypatch.setattr(colab_runner, "HOLD_SEC", 0.5)
    (colab / "reclaim").write_text("2.5")
    script = WAIT_TRAIN.replace("range(1200)", "range(100)")
    runner, _ = make_runner(tmp_path, project_dir, script)
    run_dir = project_dir / "outputs" / "demo" / "2099-01-01" / "00-00-00"

    first: list[subprocess.Popen[bytes]] = []

    def disconnect() -> None:
        assert runner.process is not None
        first.append(runner.process)
        number = signal.SIGKILL if broken == "ended" else signal.SIGSTOP
        os.killpg(runner.process.pid, number)

    return_code = run_until(
        runner, (run_dir / "run.json").exists, disconnect
    )
    assert return_code == 0
    assert (run_dir / "history.csv").read_text() == "epoch\n1\n"
    assert len(calls(colab, "exec")) >= 2
    assert first[0].poll() is not None
    if broken == "ended":
        # つないでいる間は, つなぎ直しを繰り返さない
        assert len(calls(colab, "exec")) == 2


def test_runner_failure_reason(
    tmp_path: Path, project_dir: Path, colab: Path
) -> None:
    """
    学習が失敗したときは, 画面が理由として読む出力の最後の行に, 後片付けの
    行を書かないことを確認する関数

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
    runner, output = make_runner(
        tmp_path, project_dir, "raise ValueError('batch_size のエラー')\n"
    )
    assert runner.run() == 1
    lines = output.getvalue().decode().splitlines()
    assert lines[-1] == "ValueError: batch_size のエラー"
    assert list((colab / "machines").iterdir()) == []


def test_runner_unreadable(
    tmp_path: Path, project_dir: Path, colab: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    計算機はあるのに受け取りの失敗が続く場合は, 待ち続けずに理由を付けて
    失敗し, GPU を解放することを確認する関数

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
    monkeypatch.setattr(colab_runner, "STALL_SEC", 0.6)
    runner, _ = make_runner(tmp_path, project_dir)

    def broken(remote: str, local: Path) -> None:
        raise ColabError("Colab のエラー: No space left on device")

    runner.machine.download = broken  # type: ignore[method-assign]
    with pytest.raises(ColabError, match="No space left on device"):
        runner.run()
    assert list((colab / "machines").iterdir()) == []


@pytest.mark.parametrize("times", [1, 9])
def test_runner_broken_snapshot(
    tmp_path: Path, project_dir: Path, colab: Path, times: int
) -> None:
    """
    届いた記録が壊れていたら受け取り直し, 続けて壊れている場合だけ失敗する
    ことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    project_dir: Path
        プロジェクトのディレクトリ
    colab: Path
        Google 側とみなすディレクトリ
    times: int
        壊れて届く回数

    Returns
    ----------
    None
    """
    # 記録を別のファイルに分けて返させ, その 1 つを途中で切断
    (colab / "settings.json").write_text(json.dumps({"INLINE_BYTES": 100}))
    runner, _ = make_runner(tmp_path, project_dir, "print('trained')\n")
    download = runner.machine.download
    cut: list[str] = []

    def damage(remote: str, local: Path) -> None:
        download(remote, local)
        if ".part-" in remote and len(cut) < times:
            cut.append(remote)
            local.write_bytes(local.read_bytes()[:-1])

    runner.machine.download = damage  # type: ignore[method-assign]
    if times == 1:
        assert runner.run() == 0
    else:
        with pytest.raises(ColabError, match="続けて壊れて"):
            runner.run()
    assert list((colab / "machines").iterdir()) == []


def test_runner_full_disk(
    tmp_path: Path, project_dir: Path, colab: Path
) -> None:
    """
    この PC のディスクの空きが無くて書けなくても, GPU を解放することを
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
    class FullDisk(io.BytesIO):
        def write(self, data: Any) -> int:
            raise OSError(28, "No space left on device")

    runner, _ = make_runner(tmp_path, project_dir)
    runner.output = FullDisk()
    with pytest.raises(OSError, match="No space left"):
        runner.run()
    assert calls(colab, "exec")
    assert list((colab / "machines").iterdir()) == []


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
    with pytest.raises(ColabError, match="計算機が無くなりました"):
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
            "script": "train.py", "place": "colab",
            "confirmed_places": []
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
    write_machine(runner.job_dir, "allocated")
    (colab / "offline").touch()
    runner.release()
    assert (runner.job_dir / MACHINE_FILE).exists()
    assert "解放できませんでした" in output.getvalue().decode()

    (colab / "offline").unlink()
    runner.release()
    assert not (runner.job_dir / MACHINE_FILE).exists()
    assert list((colab / "machines").iterdir()) == []


def start_job(
    client: TestClient, project_dir: Path
) -> tuple[JobManager, str]:
    """
    最後まで待つスクリプトの学習を, API から Colab で始める関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    jobs: JobManager
        ジョブの管理
    job_id: str
        ジョブの ID
    """
    (project_dir / "train.py").write_text(WAIT_TRAIN)
    project_id = register(client, project_dir)
    created = client.post(
        f"/api/projects/{project_id}/jobs", json={
            "script": "train.py", "place": "colab", "confirmed_places": []
        }
    )
    assert created.status_code == 201, created.text
    jobs: JobManager = api_app(client).state.jobs
    job_id: str = created.json()["id"]

    return jobs, job_id


def wait_until(ready: Callable[[], bool]) -> None:
    """
    条件を満たすまで, 最大 20 秒待つ関数

    Parameters
    ----------
    ready: Callable[[], bool]
        条件

    Returns
    ----------
    None
    """
    for _ in range(400):
        if ready():
            return
        time.sleep(0.05)

    raise AssertionError("待っても条件を満たさない")


def test_release_without_screen(
    client: TestClient, project_dir: Path, colab: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    GPU を確保している途中で見守るプロセスが強制終了されても, 後からできた
    計算機を, 画面を開かなくても解放することを確認する関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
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
    monkeypatch.setattr(core_jobs, "RELEASE_CHECK_SEC", 0.1)
    monkeypatch.setattr(core_jobs, "RELEASE_RETRY_SEC", 0.1)
    (colab / "slow_new").write_text("1.5")
    jobs, job_id = start_job(client, project_dir)
    wait_until(lambda: "new" in (
        (colab / "calls.txt").read_text()
        if (colab / "calls.txt").exists() else ""
    ))
    job = jobs.load(job_id)
    assert job is not None and job.pid is not None
    assert read_status(jobs.job_dir(job_id)) == "GPU (T4) を確保しています。"
    os.kill(job.pid, signal.SIGKILL)

    # この後は API を呼ばない. できる前の解放では, 記録を消さない決まり
    wait_until((colab / "created.txt").exists)
    wait_until(lambda: not jobs.holds_colab(job_id))
    assert list((colab / "machines").iterdir()) == []

    # 残るものが無くなれば, 調べるスレッドも終わる
    wait_until(lambda: jobs.watcher is None)

    # 解放の様子は学習の出力に足さず, 画面にも前の状態を残さない
    output = client.get(f"/api/jobs/{job_id}/output").json()["text"]
    assert "解放" not in output
    assert client.get(f"/api/jobs/{job_id}").json()["colab_status"] is None


def test_release_only_leftover(
    client: TestClient, project_dir: Path, colab: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    残った GPU を調べる間も, 動いている学習の GPU は解放しないことと, 解放の
    プロセスを起動できなくても, 後の回で解放することを確認する関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    colab: Path
        Google 側とみなすディレクトリ
    monkeypatch: pytest.MonkeyPatch
        定数と, 解放のプロセスの起動の差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setattr(core_jobs, "RELEASE_CHECK_SEC", 0.05)
    monkeypatch.setattr(core_jobs, "RELEASE_RETRY_SEC", 0.05)
    start_release = core_jobs.start_release
    failed: list[Path] = []

    def flaky(job_dir: Path, env: dict[str, str]) -> Any:
        if len(failed) < 2:
            failed.append(job_dir)
            raise OSError(24, "Too many open files")
        return start_release(job_dir, env)

    monkeypatch.setattr(core_jobs, "start_release", flaky)
    jobs, job_id = start_job(client, project_dir)
    wait_until((colab / f"ml-dashboard-{job_id}.pid").exists)
    time.sleep(1)
    assert failed == []
    assert calls(colab, "stop") == []

    job = jobs.load(job_id)
    assert job is not None and job.pid is not None
    os.kill(job.pid, signal.SIGKILL)
    wait_until(lambda: not jobs.holds_colab(job_id))
    assert len(failed) == 2
    assert list((colab / "machines").iterdir()) == []


def test_release_after_restart(
    client: TestClient, project_dir: Path, colab: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    ダッシュボードを起動し直すと, 動いている学習はそのままにし, 残った GPU は
    PC の名前が変わっていても解放することを確認する関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    colab: Path
        Google 側とみなすディレクトリ
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        PC の名前の差し替え

    Returns
    ----------
    None
    """
    jobs, job_id = start_job(client, project_dir)
    wait_until((colab / f"ml-dashboard-{job_id}.pid").exists)
    monkeypatch.setattr(core_jobs.socket, "gethostname", lambda: "renamed")
    JobManager(jobs.jobs_dir.parent)
    time.sleep(0.5)
    assert calls(colab, "stop") == []

    process = jobs.processes[job_id]
    process.kill()
    process.wait()
    JobManager(jobs.jobs_dir.parent)
    wait_until(lambda: not jobs.holds_colab(job_id))
    assert list((colab / "machines").iterdir()) == []


def test_stop_after_restart(
    client: TestClient, project_dir: Path, colab: Path
) -> None:
    """
    実験の記録が届く前にダッシュボードを起動し直しても, 学習を止められる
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
    (colab / "slow_new").write_text("1")
    jobs, job_id = start_job(client, project_dir)
    wait_until(lambda: jobs.holds_colab(job_id))

    # 起動し直した後と同じく, 起動したプロセスの記録を消去
    process = jobs.processes.pop(job_id)
    stopped = client.post(f"/api/jobs/{job_id}/stop", json={"now": True})
    assert stopped.json()["attached"] is True
    assert process.wait(20) == -signal.SIGINT
    assert calls(colab, "exec") == []
    assert list((colab / "machines").iterdir()) == []


def test_owned_waits_for_release(
    client: TestClient, project_dir: Path, colab: Path
) -> None:
    """
    GPU を解放していないジョブがある間は, 問題と一緒に記録を消さないことを
    確認する関数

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
    jobs, job_id = start_job(client, project_dir)
    wait_until((colab / f"ml-dashboard-{job_id}.pid").exists)
    (colab / "offline").touch()
    jobs.processes[job_id].kill()
    wait_for(client, job_id, "status", "finished")
    app = api_app(client)
    [project] = app.state.store.load()
    assert collect_project(app, project, False).busy == [COLAB_BUSY]

    # 接続が戻って解放できれば, 消せる
    (colab / "offline").unlink()
    jobs.releases[job_id][0].wait(20)
    jobs.releases.clear()
    client.get("/api/jobs")
    wait_until(lambda: not jobs.holds_colab(job_id))
    assert collect_project(app, project, False).busy == []


def test_failure_line(
    client: TestClient, project_dir: Path, colab: Path
) -> None:
    """
    学習を始められなかったジョブの出力の最後の行が, 画面が見分ける形の理由に
    なることを確認する関数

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
    (colab / "no_gpu").touch()
    _, job_id = start_job(client, project_dir)
    job = wait_for(client, job_id, "status", "finished")
    assert (job["state"], job["return_code"]) == ("failed", 1)
    output = client.get(f"/api/jobs/{job_id}/output").json()["text"]
    assert output.splitlines()[-1].startswith(
        "[Colab] 失敗: Colab で GPU を確保できませんでした。"
    )


def test_release_uncertain(
    tmp_path: Path, project_dir: Path, colab: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    GPU を確保できたかが分からない場合は, 解放したと伝えずに記録を残し, 後で
    確認できたら消すことを確認する関数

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
    (colab / "lost_reply").touch()
    runner, output = make_runner(tmp_path, project_dir)
    with pytest.raises(ColabError, match="返事が届きませんでした"):
        runner.run()
    assert read_machine(runner.job_dir)[0] == "allocating"
    text = output.getvalue().decode()
    assert "確保できたかを確認できませんでした" in text
    assert "解放しました" not in text

    # 確保の待ち時間が過ぎても計算機が無ければ, 残っていない
    monkeypatch.setattr(colab_runner, "TRANSFER_TIMEOUT", 0.0)
    runner.release()
    assert read_machine(runner.job_dir)[0] is None

    # Colab を続けて使える時間を過ぎたものは, 確認できなくても残さない
    write_machine(runner.job_dir, "allocated")
    (colab / "offline").touch()
    runner.release()
    assert read_machine(runner.job_dir)[0] == "allocated"
    monkeypatch.setattr(colab_runner, "MACHINE_LIFE_SEC", 0.0)
    runner.release()
    assert read_machine(runner.job_dir)[0] is None


def test_command_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    待つ時間が過ぎた CLI を, CLI が起動した子のプロセスごと止めることを
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        コマンドの差し替え

    Returns
    ----------
    None
    """
    command = tmp_path / "colab"
    pid_path = tmp_path / "pid"
    command.write_text(
        f'#!/bin/sh\nsleep 60 &\necho $! > "{pid_path}"\nwait\n'
    )
    command.chmod(0o755)
    monkeypatch.setenv(colab_cli.CLI_ENV, str(command))
    with pytest.raises(ColabError, match="応答がありません"):
        colab_cli.run_colab(["usage"], timeout=1.0)

    def stopped() -> bool:
        try:
            os.kill(int(pid_path.read_text()), 0)
        except ProcessLookupError:
            return True
        return False

    wait_until(stopped)


def test_last_line_secret() -> None:
    """
    CLI の失敗の文に入ったトークンを, 理由の文に出さないことを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    line = colab_cli.last_line(
        "[colab] Upload failed: /api/contents/a?authuser=0"
        "&colab-runtime-proxy-token=eyJhbGci (Caused by NewConnectionError)\n"
    )
    assert "eyJhbGci" not in line
    assert line.endswith("token=*** (Caused by NewConnectionError)")
    assert colab_cli.last_line("status_code=503") == "status_code=503"


def test_keyring(colab: Path) -> None:
    """
    ログインの情報を 1 回だけ読めなかった場合はやり直し, 続けて読めない場合は
    ログインしていない場合と分けて理由を出すことを確認する関数

    Parameters
    ----------
    colab: Path
        Google 側とみなすディレクトリ

    Returns
    ----------
    None
    """
    (colab / "keyring").write_text("1")
    assert colab_cli.read_usage() == (1080.5, 1.76)

    (colab / "keyring").write_text("9")
    with pytest.raises(ColabError, match="読めませんでした") as caught:
        colab_cli.read_usage()
    assert not isinstance(caught.value, colab_cli.LoginRequiredError)


def test_remote_leave(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    手元が結果を受け取らないままでも, 待つ時間が過ぎたら, 計算機が自分を
    Colab に返すことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        定数と環境変数の差し替え

    Returns
    ----------
    None
    """
    asked: list[str] = []

    class Manager(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            # 1 回目は失敗を返し, やり直すことも確認
            asked.append(self.path)
            self.send_response(500 if len(asked) == 1 else 200)
            self.end_headers()

    server = HTTPServer(("127.0.0.1", 0), Manager)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    # 計算機の中とみなすディレクトリに, 送ったものを配置
    script = tmp_path / "project" / "train.py"
    script.parent.mkdir()
    script.write_text("print('trained')")
    base = tmp_path / "root" / colab_remote.BASE_DIR
    base.mkdir(parents=True)
    parts = write_bundle([script], base)
    (base / "job.json").write_text(json.dumps({
        "project": str(script.parent), "script": "train.py",
        "config": str(script), "output_dirs": [], "packages": [],
        "parts": len(parts), "env": {}
    }))
    monkeypatch.setenv(colab_remote.ROOT_ENV, str(tmp_path / "root"))
    monkeypatch.setenv(
        colab_remote.RUNTIME_ENV, f"127.0.0.1:{server.server_port}"
    )
    for name, value in (
        ("TICK_SEC", 0.05), ("PICKUP_SEC", 0.5), ("LEAVE_SEC", 0.0)
    ):
        monkeypatch.setattr(colab_remote, name, value)
    began = time.monotonic()
    try:
        colab_remote.main()
    finally:
        server.shutdown()
        server.server_close()

    # 待つ時間が過ぎるまでは返さない
    assert time.monotonic() - began >= 0.5
    assert asked == ["/unassign", "/unassign"]
    assert "trained" in (base / "output.log").read_text()


def test_remote_waits_for_pickup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    手元が最後のまとまりを受け取っている間は, 待つ上限を過ぎても計算機を
    返さず, 受け取り終えたらすぐに進むことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        定数の差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setattr(colab_remote, "TICK_SEC", 0.02)
    monkeypatch.setattr(colab_remote, "PICKUP_SEC", 1.0)
    base = tmp_path / colab_remote.BASE_DIR
    base.mkdir()
    (base / "output.log").touch()
    taken = base / colab_remote.TAKEN_FILE

    def pick_up() -> None:
        # 上限より長くかけて受け取り, 終わったら受け取った印を配置
        wait_until((base / "snap-1.json").exists)
        for _ in range(6):
            time.sleep(0.3)
            taken.write_text("ok")
        (base / "ack-1").write_text("ok")

    thread = threading.Thread(target=pick_up)
    courier = colab_remote.Courier(tmp_path, base, [])
    began = time.monotonic()
    thread.start()
    colab_remote.deliver(courier, 0)
    spent = time.monotonic() - began
    thread.join()
    assert spent >= 1.8
    assert courier.ready()


def test_remote_stop_while_installing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    ライブラリを入れている間に届いた中断では, 学習を始めないことを確認する
    関数. 入れるコマンドが中断を無視して最後まで動いた場合も同じ

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        定数と環境変数の差し替え

    Returns
    ----------
    None
    """
    base = tmp_path / colab_remote.BASE_DIR
    (tmp_path / "work").mkdir()
    base.mkdir()
    tools = tmp_path / "tools"
    tools.mkdir()
    # 中断が届いても止まらず, 届いたことを書いてから最後まで動いて終わる
    (tools / "uv").write_text(
        f'#!/bin/sh\ntrap \'touch "{base}/got"\' INT\n'
        f'touch "{base}/signal-0" "{base}/ready"\n'
        f'while [ ! -e "{base}/got" ]; do sleep 0.05; done\n'
    )
    (tools / "uv").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}:{os.environ['PATH']}")
    monkeypatch.setattr(colab_remote, "TICK_SEC", 0.05)
    with tarfile.open(base / "bundle.part-0", "w:gz"):
        pass

    def interrupt() -> None:
        wait_until((base / "ready").exists)
        # 書きかけ (空) のファイルは, 書き終わるまで残して待つ決まり
        time.sleep(0.2)
        (base / "signal-0").write_text("INT")

    thread = threading.Thread(target=interrupt)
    thread.start()
    courier = colab_remote.Courier(tmp_path, base, [])
    return_code = colab_remote.train(
        {
            "parts": 1, "project": "/work", "packages": ["ml-found"],
            "script": "train.py", "config": "/work/a.yaml", "env": {}
        }, tmp_path, courier
    )
    thread.join()
    assert return_code == -signal.SIGINT
    assert (base / "output.log").read_text() == ""


def test_remote_full_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    計算機で記録のまとまりを書けなくても, 学習を止めずに次の回でやり直す
    ことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        定数の差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setattr(colab_remote, "TICK_SEC", 0.05)
    base = tmp_path / colab_remote.BASE_DIR
    base.mkdir()
    courier = colab_remote.Courier(tmp_path, base, [])
    split = courier.split
    failed: list[int] = []

    def full(archive: Path, number: int) -> dict[str, Any]:
        if not failed:
            failed.append(number)
            raise OSError(28, "No space left on device")
        return split(archive, number)

    monkeypatch.setattr(courier, "split", full)
    return_code = colab_remote.watch(
        [sys.executable, "-c", "import time; time.sleep(0.5)"], tmp_path,
        dict(os.environ), courier, "training"
    )
    assert (return_code, failed) == (0, [1])
    assert (base / "snap-1.json").exists()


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


def test_make_plan_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    リンクの先が隠しファイルか広すぎる場所なら送らず, 同じデータを 2 つの
    名前で使う場合は両方送ることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        ホームの差し替え

    Returns
    ----------
    None
    """
    home = tmp_path / "home"
    project = home / "work" / "project"
    (project / "data").mkdir(parents=True)
    (project / "data" / "a.csv").write_text("x")
    (project / "alias").symlink_to(project / "data")
    (project / ".env").write_text("TOKEN=secret")
    (project / "settings").symlink_to(project / ".env")
    (project / "venv" / "lib").mkdir(parents=True)
    (project / "venv" / "pyvenv.cfg").write_text("")
    (project / "venv" / "lib" / "torch.py").write_text("")
    run = project / "outputs" / "demo" / "r1"
    run.mkdir(parents=True)
    (run / "history.csv").write_text("x")
    (project / "latest").symlink_to(run)
    (home / ".ssh").mkdir()
    (home / ".ssh" / "id").write_text("x")
    (home / "keys").symlink_to(home / ".ssh")
    (home / "everything").symlink_to(home)
    monkeypatch.setenv("HOME", str(home))

    files, outside = plan_for(project, {}, [run])
    assert files == {"data/a.csv", "alias/a.csv"}
    assert outside == []
    for place, message in (
        ("~/keys/", "名前が"), ("~/everything/", "広すぎる"),
        ("./.env", "名前が")
    ):
        with pytest.raises(ColabFilesError, match=message):
            plan_for(project, {"data": {"dir": place}})


def test_make_plan_real_places(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    設定がリンクの名前で場所を指していても, 送ってよいかをリンクの先の場所で
    判断することを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        ホームの差し替え

    Returns
    ----------
    None
    """
    home = tmp_path / "home"
    project = home / "work" / "project"
    project.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    for name in ("public", "private", ".ssh"):
        (home / name).mkdir()
        (home / name / f"{name}.csv").write_text("x")
    link = home / "current"
    link.symlink_to(home / "public")
    cfg = OmegaConf.create({"data": {"dir": str(link)}})
    first = make_plan(project, cfg, [])
    assert first.outside == [str(home / "public")]
    assert first.files == [link / "public.csv"]

    # 確認した後にリンクの先が替わったら, 確認していない場所として断る
    link.unlink()
    link.symlink_to(home / "private")
    with pytest.raises(ColabFilesError, match="増えています"):
        check_confirmed(make_plan(project, cfg, []), first.outside)

    # プロジェクトが隠しフォルダの下にあっても, 中のリンクの先は送れる
    hidden = home / ".work" / "project"
    hidden.mkdir(parents=True)
    (hidden / "data").symlink_to(home / "public")
    cfg = OmegaConf.create({"data": {"file": "data/public.csv"}})
    plan = make_plan(hidden, cfg, [])
    assert plan.files == [hidden / "data" / "public.csv"]
    assert plan.outside == [str(home / "public")]

    # 段階のアプリの保存場所の名前でも, 先が外なら見せ, 隠しフォルダなら断る
    store = project / ".ml-fathom"
    store.symlink_to(home / "private")
    cfg = OmegaConf.create({"data": {"dir": ".ml-fathom/"}})
    plan = make_plan(project, cfg, [])
    assert plan.outside == [str(home / "private")]
    assert plan.files == [store / "private.csv"]
    store.unlink()
    store.symlink_to(home / ".ssh")
    with pytest.raises(ColabFilesError, match="名前が"):
        make_plan(project, cfg, [])


def test_make_plan_run_links(tmp_path: Path) -> None:
    """
    前の実験を指すリンクは, 設定が指すときだけ, 実験の一覧に出して送ること
    と, 先が無いリンクを無視することを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    project = tmp_path / "project"
    run = project / "outputs" / "demo" / "r1"
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints" / "last.pt").write_text("w")
    (project / "latest").symlink_to(run)
    (project / "weights").symlink_to(run / "checkpoints")
    (project / "best.pt").symlink_to(run / "checkpoints" / "last.pt")
    (project / "loop").symlink_to(project / "loop")
    (project / "gone").symlink_to("/nonexistent/place")

    plan = make_plan(project, OmegaConf.create({}), [run])
    assert (plan.files, plan.outside, plan.runs) == ([], [], [])

    cfg = {"trainer": {"resume_from": "latest/checkpoints/last.pt"}}
    plan = make_plan(project, OmegaConf.create(cfg), [run])
    assert project / "latest" / "checkpoints" / "last.pt" in plan.files
    assert plan.runs == [str(run)]

    # プロジェクトの外に置いたリンクで前の実験を指しても, 書いた名前で送る
    link = tmp_path / "best.pt"
    link.symlink_to(run / "checkpoints" / "last.pt")
    cfg = {"trainer": {"resume_from": str(link)}}
    plan = make_plan(project, OmegaConf.create(cfg), [run])
    assert link in plan.files
    assert plan.runs == [str(run)]

    # 区切りの無い名前でも, 前の実験を指すリンクなら場所とみなす
    cfg = {"model": {"name": "best.pt", "weights": "best"}}
    plan = make_plan(project, OmegaConf.create(cfg), [run])
    assert project / "best.pt" in plan.files
    assert plan.runs == [str(run)]


def test_make_plan_moved_weights(tmp_path: Path) -> None:
    """
    設定が指す前の実験の重みがリンクで, 先が別の場所でも, 設定に書いた名前で
    送ることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    project = tmp_path / "project"
    first, second = (project / "outputs" / "demo" / n for n in ("r1", "r2"))
    disk = tmp_path / "disk"
    for directory in (first, second, disk):
        directory.mkdir(parents=True)
        (directory / "epoch3.pt").write_text("w")
    (first / "last.pt").symlink_to(disk / "epoch3.pt")
    (first / "checkpoints").symlink_to(disk)
    (first / "init.pt").symlink_to(second / "epoch3.pt")

    for name, runs in (
        ("last.pt", [first]), ("checkpoints/epoch3.pt", [first]),
        ("init.pt", [first, second])
    ):
        cfg = {"trainer": {"resume_from": f"outputs/demo/r1/{name}"}}
        plan = make_plan(project, OmegaConf.create(cfg), [first, second])
        assert first / name in plan.files
        assert plan.runs == [str(run) for run in runs]
        # 実験ごと送るので, 中のほかのリンクの先 (disk) も一覧に出る
        assert plan.outside == [str(disk)]


def test_check_confirmed(tmp_path: Path) -> None:
    """
    ユーザーが確認していない場所が増えていたら断り, 確認した場所の中と,
    減った場合は通すことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    project = tmp_path / "project"
    run = project / "outputs" / "demo" / "r1"
    run.mkdir(parents=True)
    (run / "last.pt").write_text("w")
    data = tmp_path / "data"
    (data / "images").mkdir(parents=True)
    (data / "images" / "a.png").write_text("x")
    plan = make_plan(project, OmegaConf.create({
        "data": {"dir": f"{data}/", "images": str(data / "images")},
        "trainer": {"resume_from": "outputs/demo/r1/last.pt"}
    }), [run])

    # 中にある場所は, 外側の 1 つにまとめて表示
    assert (plan.outside, plan.runs) == ([str(data)], [str(run)])
    check_confirmed(plan, [str(data), str(run), "/other"])
    check_confirmed(plan, [str(tmp_path)])
    with pytest.raises(ColabFilesError, match="増えています") as caught:
        check_confirmed(plan, [str(data)])
    assert str(run) in str(caught.value)
    assert str(data) not in str(caught.value)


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
            "confirmed_places": []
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
    assert (plan["outside"], plan["runs"]) == ([str(data)], [])
    assert plan["warnings"] == []
    assert plan["size"] >= 3000
    # 設定 3 つ, スクリプト, 外のデータ (前の実験は送らない)
    assert plan["files"] == 5

    # 再開元の実験は送るので一覧に入れ, CPU を選んだ設定には注意を返却
    day = project_dir / "outputs" / "demo" / "2026-11-08"
    run = sorted(day.iterdir())[0]
    plan = client.post(url, json={
        "text": f"data:\n  path: {run}\nexperiment:\n  device: cpu\n"
    }).json()
    assert (plan["outside"], plan["runs"]) == ([], [str(run)])
    assert "GPU を使わずに" in plan["warnings"][0]

    refused = client.post(url, json={"text": "data:\n  path: /\n"})
    assert refused.status_code == 400
    assert "広すぎる" in refused.json()["detail"]
    broken = client.post(url, json={"text": "trainer:\n  epoch: 1\n"})
    assert broken.status_code == 400

    # 起動でも断る設定は, 送ってよいかを確認してもらう前に断る
    for text, reason in (
        ("experiment:\n  name: ${oc.env:HOME}\n", "環境変数"),
        ("experiment:\n  device: mps\n", "Colab では使えません"),
        ("requires: [ros2]\n", "Colab に入れられません"),
    ):
        refused = client.post(url, json={"text": text})
        assert refused.status_code == 400
        assert reason in refused.json()["detail"]


def test_confirmed_places(
    client: TestClient, project_dir: Path, colab: Path, tmp_path: Path
) -> None:
    """
    画面で確認していない場所を送る起動と, 確認した後に設定が指す場所を増やした
    やり直しを断ることを確認する関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    colab: Path
        Google 側とみなすディレクトリ
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    (project_dir / "train.py").write_text("print('trained')\n")
    data = tmp_path / "data.csv"
    data.write_text("x")
    config = project_dir / "configs" / "experiment" / "train.yaml"
    config.write_text(f"data:\n  path: {data}\n")
    project_id = register(client, project_dir)
    url = f"/api/projects/{project_id}/jobs"
    body = {
        "script": "train.py", "config_path": "configs/experiment/train.yaml",
        "place": "colab"
    }
    refused = client.post(url, json=body | {"confirmed_places": []})
    assert refused.status_code == 400
    assert str(data) in refused.json()["detail"]
    assert client.get("/api/jobs").json() == []

    created = client.post(url, json=body | {"confirmed_places": [str(data)]})
    assert created.status_code == 201, created.text
    job_id = created.json()["id"]
    wait_for(client, job_id, "status", "finished")
    again = client.post(f"/api/jobs/{job_id}/rerun")
    assert again.status_code == 201, again.text
    wait_for(client, again.json()["id"], "status", "finished")

    private = tmp_path / "private.csv"
    private.write_text("x")
    config.write_text(f"data:\n  path: {private}\n")
    sent = len(calls(colab, "new"))
    refused = client.post(f"/api/jobs/{job_id}/rerun")
    assert refused.status_code == 400
    assert str(private) in refused.json()["detail"]
    assert len(calls(colab, "new")) == sent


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
