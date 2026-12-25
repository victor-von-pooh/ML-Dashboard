"""
Colab CLI の代わりに動く, テスト用のコマンド

環境変数 FAKE_COLAB_HOME のディレクトリを Google 側とみなす. 計算機は
machines/<名前> のディレクトリで, そこを計算機の / とみなして送受信する.
カーネルは, 計算機に送られた colab_remote.py を別のプロセスで動かす

次のファイルを置くと, その状態になる

- offline: 接続できない
- logged_out: ログインが必要
- keyring: ログインの情報を読めない (中に書いた数の回数だけ)
- no_gpu: GPU を確保できない
- no_right: 選んだ GPU を使えない
- busy: GPU の空きが無い
- lost_reply: GPU の確保を頼んだ返事が届かない
- slow_new: GPU の確保に時間がかかる (中に書いた秒数)
- exec_fails: カーネルを動かせない
- reclaim: カーネルにつないだものが無いと計算機を終了する (中に書いた秒数)
- settings.json: colab_remote の定数の差し替え
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

KERNEL = """\
import importlib.util, json, sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("remote", sys.argv[1])
remote = importlib.util.module_from_spec(spec)
spec.loader.exec_module(remote)
settings = Path(sys.argv[2])
values = {"TICK_SEC": 0.05, "LEAVE_SEC": 0.05}
if settings.exists():
    values |= json.loads(settings.read_text())
for name, value in values.items():
    assert hasattr(remote, name)
    setattr(remote, name, value)
remote.main()
"""


def fail(message: str) -> None:
    """
    エラーの文を出して, 失敗で終わる関数

    Parameters
    ----------
    message: str
        エラーの文

    Returns
    ----------
    None
    """
    print(f"[colab] {message}")
    sys.exit(1)


def login(home: Path) -> None:
    """
    ログインしていなければ, コードを求める関数

    Parameters
    ----------
    home: Path
        Google 側とみなすディレクトリ

    Returns
    ----------
    None
    """
    keyring = home / "keyring"
    if keyring.exists():
        left = int(keyring.read_text())
        if left > 0:
            keyring.write_text(str(left - 1))
            print("Warning: Could not read the OAuth token from the OS")
            input("Enter the authorization code: ")
    if not (home / "logged_out").exists():
        return
    print("https://accounts.google.com/o/oauth2/auth?x=1", file=sys.stderr)
    if input("Enter the authorization code: ") != "good-code":
        fail("invalid_grant")
    (home / "logged_out").unlink()


def run_kernel(home: Path, machine: Path) -> None:
    """
    計算機のカーネルを, このコマンドが先に止まっても続くように動かす関数

    Parameters
    ----------
    home: Path
        Google 側とみなすディレクトリ
    machine: Path
        計算機のディレクトリ

    Returns
    ----------
    None
    """
    # ライブラリを入れるコマンドの代わりに, 引数を書くだけの uv を用意
    tools = home / "tools"
    tools.mkdir(exist_ok=True)
    (tools / "uv").write_text('#!/bin/sh\necho "installed $@"\n')
    (tools / "uv").chmod(0o755)
    # 手元の環境変数は, Google の計算機には無い
    env = {
        key: value for key, value in os.environ.items() if key != "MY_SECRET"
    }
    kernel = subprocess.Popen(
        [
            sys.executable, "-c", KERNEL,
            str(machine / "content" / "remote.py"),
            str(home / "settings.json")
        ],
        env=env | {
            "ML_DASHBOARD_COLAB_ROOT": str(machine),
            "PATH": f"{tools}:{os.environ['PATH']}"
        },
        start_new_session=True
    )
    (home / f"{machine.name}.pid").write_text(str(kernel.pid))
    stay_connected(home, lambda: kernel.poll() is None)


def is_running(pid: int) -> bool:
    """
    プロセスが動いているかを判定する関数

    Parameters
    ----------
    pid: int
        プロセスの番号

    Returns
    ----------
    running: bool
        動いているかどうか
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False

    return True


def stay_connected(home: Path, busy: Callable[[], bool]) -> None:
    """
    カーネルが空くまで, つないでいることを記録しながら待つ関数

    Parameters
    ----------
    home: Path
        Google 側とみなすディレクトリ
    busy: Callable[[], bool]
        カーネルが動いているか

    Returns
    ----------
    None
    """
    while busy():
        (home / "connected").touch()
        time.sleep(0.05)


def remove_machine(home: Path, machine: Path) -> None:
    """
    計算機のカーネルを止めて, 計算機を消す関数

    Parameters
    ----------
    home: Path
        Google 側とみなすディレクトリ
    machine: Path
        計算機のディレクトリ

    Returns
    ----------
    None
    """
    pid = home / f"{machine.name}.pid"
    if pid.exists():
        try:
            os.killpg(int(pid.read_text()), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    shutil.rmtree(machine)


def reclaim(home: Path, machine: Path) -> None:
    """
    カーネルにつないだものが長く無ければ, 本物と同じく計算機を終了する関数

    Parameters
    ----------
    home: Path
        Google 側とみなすディレクトリ
    machine: Path
        計算機のディレクトリ

    Returns
    ----------
    None
    """
    limit, connected = home / "reclaim", home / "connected"
    if not limit.exists() or not connected.exists():
        return
    if time.time() - connected.stat().st_mtime > float(limit.read_text()):
        remove_machine(home, machine)


def main() -> None:
    """
    コマンドの本体の関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    home = Path(os.environ["FAKE_COLAB_HOME"])
    command, *arguments = sys.argv[1:]
    with (home / "calls.txt").open("a") as file:
        file.write(" ".join([command, *arguments]) + "\n")
    if (home / "offline").exists():
        if command == "exec":
            # 本物は, つなげなかったエラーの文によっては, 計算機が無くなった
            # とみなして手元の記録を消す
            (home / "forgotten").touch()
        fail("Connection error")
    login(home)
    if command == "usage":
        print("Current balance: 1,080.50 compute units")
        print("Usage rate: 1.76/hr")
        return
    machines = home / "machines"
    if command == "sessions":
        forgotten = (home / "forgotten").exists()
        for path in sorted(machines.iterdir()):
            print(f"{'?' if forgotten else path.name}  GPU  IDLE")
        return

    machine = machines / arguments[arguments.index("-s") + 1]
    if command == "new":
        if (home / "no_gpu").exists():
            fail("Allocation refused (precondition failed). Try later.")
        if (home / "no_right").exists():
            fail("Backend rejected accelerator 'T4'. Try a different one.")
        if (home / "busy").exists():
            fail("Backend returned HTTP 503 while allocating T4. Wait.")
        if (home / "lost_reply").exists():
            fail("Allocation request for T4 timed out. Run `colab sessions`.")
        if (home / "slow_new").exists():
            time.sleep(float((home / "slow_new").read_text()))
        (machine / "content").mkdir(parents=True)
        # 解放された後でも, 一度はできたことを確認できるように記録
        (home / "created.txt").write_text(machine.name)
        return
    if machine.is_dir():
        reclaim(home, machine)
    if not machine.is_dir() or (home / "forgotten").exists():
        fail(f"Session '{machine.name}' not found.")
    if command == "upload":
        target = machine / arguments[3].lstrip("/")
        if not target.parent.is_dir():
            # 本物と同じく, 無いディレクトリには送れない
            fail("Upload failed: 500 Server Error: Internal Server Error")
        shutil.copyfile(arguments[2], target)
    elif command == "download":
        source = machine / arguments[2].lstrip("/")
        if not source.exists():
            fail(
                "Download failed: File or directory not found: "
                f"{arguments[2]}"
            )
        shutil.copyfile(source, arguments[3])
    elif command == "exec":
        if (home / "exec_fails").exists():
            fail("Kernel died")
        pid = home / f"{machine.name}.pid"
        if pid.exists():
            # カーネルが動いている間は, つないだまま順番を待つ
            running = int(pid.read_text())
            stay_connected(home, lambda: is_running(running))
        else:
            run_kernel(home, machine)
    elif command == "stop":
        # 送られたファイルを後で確認できるように, 一覧を残して削除
        files = [
            "/" + path.relative_to(machine).as_posix()
            for path in machine.rglob("*") if path.is_file()
        ]
        (home / f"{machine.name}.json").write_text(json.dumps(files))
        remove_machine(home, machine)


if __name__ == "__main__":
    main()
