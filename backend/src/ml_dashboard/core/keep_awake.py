"""
学習のプロセスが動いている間だけ, 計算機のスリープを止める

OS の設定は変えず, 学習のプロセスの終わりを待つ別のプロセスでスリープを
抑止する. 抑止するプロセスは学習のプロセスが終われば自分で終わるので,
ダッシュボードが先に落ちてもスリープの抑止は残らない
"""

import os
import shutil
import subprocess
import sys
from typing import Literal, Optional

# 学習の間のスリープを止めないための環境変数 (0 で止めない)
KEEP_AWAKE_ENV = "ML_DASHBOARD_KEEP_AWAKE"

# Linux で学習のプロセスの終わりを待つシェルのスクリプト (pid は引数の $1).
# 終わったプロセスは親が終了コードを受け取るまでゾンビで残り, kill(pid, 0)
# では動いていると読めるので, /proc の状態でゾンビ (Z) と終了中 (X) を
# 終わったものとして扱う. ダッシュボードがジョブを読み直さなくても, 学習が
# 終われば 2 秒ほどで抑止を外すため
WAIT_EXIT = (
    'while [ -e "/proc/$1" ] && '
    '! grep -q "^State:[[:space:]]*[ZX]" "/proc/$1/status" 2>/dev/null; '
    "do sleep 2; done"
)

# 止めるプロセスを起動できたか (ジョブの記録の awake)
AwakeStart = Literal["started", "unsupported", "failed"]

# 動いている学習のジョブの, スリープを止めているか (ジョブの keep_awake)
AwakeState = Literal["on", "off", "unsupported"]


def awake_command(pid: int) -> Optional[list[str]]:
    """
    学習のプロセスが終わるまでスリープを止めるコマンドを作る関数

    Parameters
    ----------
    pid: int
        学習のプロセスの番号

    Returns
    ----------
    command: Optional[list[str]]
        macOS は caffeinate, Linux は systemd-inhibit で WAIT_EXIT の
        終わりを待つコマンド. 止める仕組みが無い計算機と, 環境変数で止めないと
        決めた場合は None
    """
    if os.environ.get(KEEP_AWAKE_ENV) == "0":
        return None

    # 操作が無いときのスリープだけを止める (画面は消えてよい)
    if sys.platform == "darwin" and shutil.which("caffeinate"):
        return ["caffeinate", "-i", "-w", str(pid)]

    # シェルが学習のプロセスの終わりを待ち, 終わると抑止を外す
    if (
        sys.platform.startswith("linux") and shutil.which("systemd-inhibit")
        and shutil.which("sh") and shutil.which("grep")
    ):
        return [
            "systemd-inhibit", "--what=idle:sleep", "--who=ML-Dashboard",
            "--why=学習が動いているため", "--mode=block",
            "sh", "-c", WAIT_EXIT, "sh", str(pid)
        ]

    return None


def keep_awake_available() -> bool:
    """
    この計算機で学習の間のスリープを止められるかを判定する関数

    Parameters
    ----------
    None

    Returns
    ----------
    available: bool
        止めるコマンドを作れるかどうか (pid は仮の値で作る)
    """
    available = awake_command(os.getpid()) is not None

    return available


def start_keep_awake(
    pid: int
) -> tuple[AwakeStart, Optional["subprocess.Popen[bytes]"]]:
    """
    学習のプロセスが終わるまでスリープを止めるプロセスを起動する関数

    Parameters
    ----------
    pid: int
        学習のプロセスの番号

    Returns
    ----------
    start: AwakeStart
        起動できたか (started), 仕組みが無いか (unsupported), 起動に
        失敗したか (failed)
    process: Optional[subprocess.Popen[bytes]]
        起動した止めるプロセス, 起動しなかった場合は None
    """
    command = awake_command(pid)
    if command is None:
        return "unsupported", None

    # 学習と同じく別のグループで起動し, 端末の Ctrl-C で先に外れないように
    # 設定
    try:
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, start_new_session=True
        )
    except OSError:
        return "failed", None

    return "started", process
