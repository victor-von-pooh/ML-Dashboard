"""
学習を始める前のデバイスの確認を, プロジェクトの Python (学習の環境) で
行う

ダッシュボードの Python とプロジェクトの Python では, 入っている PyTorch が
違うことがある (CUDA 付きの PyTorch は学習の環境にだけ入れるなど). 学習で
使えるデバイスは学習の環境で決まるので, 確認も学習の環境の別のプロセスで
ML-Found の get_device を呼んで行う
"""

import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from ml_dashboard.core.jobs import child_env
from ml_dashboard.core.requirements import (
    CACHE_SECONDS,
    CHECK_TIMEOUT,
    STDERR_CHARS,
    parse_output,
    stop_group,
)

# プロジェクトの Python でデバイスを確かめるスクリプト
# 学習のスクリプトの出力と混ざらないように目印を付けて出力
DEVICE_MARK = "ML_DASHBOARD_DEVICE "
DEVICE_SCRIPT = f"""\
import json
import sys

try:
    from ml_found.utils import get_device
except ImportError as error:
    payload = {{"error": f"{{type(error).__name__}}: {{error}}"}}
else:
    try:
        payload = {{"device": get_device(sys.argv[1]).type}}
    except ValueError as error:
        payload = {{"value_error": str(error)}}
print({DEVICE_MARK!r} + json.dumps(payload))
sys.stdout.flush()
"""


@dataclass(frozen=True)
class DeviceCheck:
    # 選ばれたデバイスの種類 (cuda, mps, cpu). 使えないか確認できない
    # 場合は None
    device: Optional[str] = None
    # 使えないデバイスの理由 (ML-Found の get_device の文)
    value_error: Optional[str] = None
    # 確認できなかった理由 (Python が無い, 落ちた, 時間切れなど)
    failure: Optional[str] = None
    # 確認が時間内に終わらなかったか
    timed_out: bool = False


class DeviceCache:
    def __init__(self) -> None:
        # プロジェクトの Python とデバイスの名前ごとの, 確かめた時刻と結果
        self.entries: dict[tuple[str, str], tuple[float, DeviceCheck]] = {}
        self.lock = threading.Lock()
        # 同じ鍵の確認を 1 つずつにするロック
        self.key_locks: dict[tuple[str, str], threading.Lock] = {}
        # Python ごとの, キャッシュした結果を捨てた時刻 (それより前に始めた
        # 確認の結果はキャッシュしない)
        self.forgotten: dict[str, float] = {}

    def get(self, key: tuple[str, str]) -> Optional[DeviceCheck]:
        """
        キャッシュする時間の中の結果を取り出す関数

        Parameters
        ----------
        key: tuple[str, str]
            プロジェクトの Python とデバイスの名前

        Returns
        ----------
        check: Optional[DeviceCheck]
            キャッシュした結果, 無いか古い場合は None
        """
        with self.lock:
            found = self.entries.get(key)
        check = None
        if found is not None and time.monotonic() - found[0] < CACHE_SECONDS:
            check = found[1]

        return check

    def key_lock(self, key: tuple[str, str]) -> threading.Lock:
        """
        鍵ごとの確認のロックを取り出す関数

        Parameters
        ----------
        key: tuple[str, str]
            プロジェクトの Python とデバイスの名前

        Returns
        ----------
        lock: threading.Lock
            同じ鍵の確認を 1 つずつにするロック
        """
        with self.lock:
            lock = self.key_locks.setdefault(key, threading.Lock())

        return lock

    def put(
        self, key: tuple[str, str], check: DeviceCheck, started: float
    ) -> None:
        """
        確かめた結果をキャッシュする関数 (確認できなかった結果は除く)

        Parameters
        ----------
        key: tuple[str, str]
            プロジェクトの Python とデバイスの名前
        check: DeviceCheck
            確かめた結果
        started: float
            確認を始めた時刻 (time.monotonic). 捨てた時刻より前なら
            キャッシュしない (環境に入れている途中の結果を残さないため)

        Returns
        ----------
        None
        """
        if check.failure is not None:
            return
        with self.lock:
            forgotten = self.forgotten.get(key[0])
            if forgotten is not None and started < forgotten:
                return
            self.entries[key] = (time.monotonic(), check)

    def forget(self, python: str) -> None:
        """
        ある Python で確かめた結果を捨てる関数 (環境に入れた後など)

        Parameters
        ----------
        python: str
            プロジェクトの Python

        Returns
        ----------
        None
        """
        with self.lock:
            self.forgotten[python] = time.monotonic()
            for key in [key for key in self.entries if key[0] == python]:
                del self.entries[key]

    def clear(self) -> None:
        """
        キャッシュした結果を全て捨てる関数 (テスト用)

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        with self.lock:
            self.entries.clear()
            self.key_locks.clear()
            self.forgotten.clear()


# プロセスの中で共有する, 確かめた結果
DEVICE_CACHE = DeviceCache()


def is_dashboard_python(python: Optional[str]) -> bool:
    """
    プロジェクトの Python がダッシュボード自身の Python かを判定する関数

    仮想環境の Python は元の Python へのリンクなので, リンクを辿らずに
    パスで比べる (辿ると別の環境を同じとみなすため)

    Parameters
    ----------
    python: Optional[str]
        プロジェクトの Python, 分からない場合は None

    Returns
    ----------
    same: bool
        ダッシュボードの Python か, 分からない場合は True
    """
    if python is None:
        return True
    same = os.path.abspath(python) == os.path.abspath(sys.executable)

    return same


def run_device_check(
    python: str, project_dir: Path, device: str
) -> DeviceCheck:
    """
    プロジェクトの Python の別のプロセスで, デバイスが使えるかを確かめる関数

    Parameters
    ----------
    python: str
        プロジェクトの Python
    project_dir: Path
        プロジェクトのディレクトリ (学習と同じくここから動かす)
    device: str
        config の experiment.device

    Returns
    ----------
    check: DeviceCheck
        選ばれたデバイスか使えない理由. 確かめられない場合は理由
    """
    try:
        process = subprocess.Popen(
            [python, "-c", DEVICE_SCRIPT, device], cwd=project_dir,
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, encoding="utf-8",
            errors="replace", env=child_env(), start_new_session=True
        )
    except OSError as error:
        check = DeviceCheck(failure=f"Python を動かせません: {error}")
        return check
    try:
        stdout, stderr = process.communicate(timeout=CHECK_TIMEOUT)
    except subprocess.TimeoutExpired:
        stop_group(process)
        check = DeviceCheck(
            failure=f"{CHECK_TIMEOUT} 秒で終わりませんでした", timed_out=True
        )
        return check

    # 目印の付いた行が無い場合は, 標準エラー出力の末尾を理由に追加
    payload: Optional[dict[str, Any]] = parse_output(stdout, DEVICE_MARK)
    if payload is None:
        tail = stderr.strip()[-STDERR_CHARS:]
        check = DeviceCheck(
            failure=f"終了コード {process.returncode}"
            + (f": {tail}" if tail else "")
        )
        return check
    if isinstance(payload.get("value_error"), str):
        check = DeviceCheck(value_error=payload["value_error"])
    elif isinstance(payload.get("device"), str):
        check = DeviceCheck(device=payload["device"])
    elif isinstance(payload.get("error"), str):
        check = DeviceCheck(
            failure=f"ML-Found を読み込めません: {payload['error']}"
        )
    else:
        check = DeviceCheck(failure="結果の形が違います")

    return check


def check_device(
    python: str, project_dir: Path, device: str
) -> DeviceCheck:
    """
    プロジェクトの Python でデバイスを確かめる関数 (結果を少しの間
    キャッシュする)

    Parameters
    ----------
    python: str
        プロジェクトの Python
    project_dir: Path
        プロジェクトのディレクトリ
    device: str
        config の experiment.device

    Returns
    ----------
    check: DeviceCheck
        選ばれたデバイスか使えない理由. 確かめられない場合は理由
    """
    # 同じ Python とデバイスの確認は 1 つずつ行う. 待った要求は, 先に
    # 終わった確認の結果をそのまま使う
    key = (python, device)
    started = time.monotonic()
    with DEVICE_CACHE.key_lock(key):
        cached = DEVICE_CACHE.get(key)
        if cached is not None:
            check = cached
            return check
        check = run_device_check(python, project_dir, device)
        DEVICE_CACHE.put(key, check, started)

    return check
