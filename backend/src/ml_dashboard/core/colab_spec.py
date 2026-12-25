"""
Colab での学習の指定と, 見守るプロセスの起動のしかたを決めるモジュール

ジョブの管理 (jobs.py) と, 見守るプロセス (colab_runner.py) の両方が使う
"""

import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Optional

# ジョブのディレクトリに置く, Colab での学習の指定
SPEC_FILE = "colab.json"

# 計算機の状態 (MachineState) を書くファイル. 解放すると消すので, 残って
# いればまだ解放していない (ジョブの管理が, 残ったものを解放する)
MACHINE_FILE = "colab_machine.txt"

# 確保を頼んだところか, 確保できたか
MachineState = Literal["allocating", "allocated"]

# 学習を始める前にしていることと, 接続が切れていることを画面に出す文の
# ファイル (無ければ, 画面に出すことは無い)
STATUS_FILE = "colab_status.txt"

# 残った計算機を解放するプロセスの出力を書くファイル. 学習の出力に足すと,
# 画面が最後の行から読む失敗の理由が変わるので, 別のファイルを使用
RELEASE_LOG = "colab_release.log"

# 計算機が無くなったとみなす秒数. Colab は, どのプランでも 24 時間を超えて
# 続けて使わせない. ログアウトした後など, 解放を確認できないままでも,
# 記録を残し続けないための上限
MACHINE_LIFE_SEC = 86400.0


@dataclass(frozen=True)
class ColabSpec:
    # 学習の指定 (パスは手元の絶対パス)
    job_id: str
    project: str
    script: str
    config: str
    gpu: str
    # 送るファイル, 記録を受け取る出力先, 計算機に入れるライブラリ
    files: list[str]
    output_dirs: list[str]
    packages: list[str]
    # 送ってよいとユーザーが画面で確認した, プロジェクトの外の場所と前の実験
    # (同じ設定でやり直すときに, 増えていないかの確認に使用)
    confirmed: list[str]


def write_spec(job_dir: Path, spec: ColabSpec) -> None:
    """
    Colab での学習の指定をジョブのディレクトリに書く関数

    Parameters
    ----------
    job_dir: Path
        ジョブのディレクトリ
    spec: ColabSpec
        指定

    Returns
    ----------
    None
    """
    (job_dir / SPEC_FILE).write_text(
        json.dumps(asdict(spec), ensure_ascii=False, indent=2),
        encoding="utf-8"
    )


def read_spec(job_dir: Path) -> ColabSpec:
    """
    Colab での学習の指定をジョブのディレクトリから読む関数

    Parameters
    ----------
    job_dir: Path
        ジョブのディレクトリ

    Returns
    ----------
    spec: ColabSpec
        指定
    """
    text = (job_dir / SPEC_FILE).read_text(encoding="utf-8")
    spec = ColabSpec(**json.loads(text))

    return spec


def write_machine(job_dir: Path, state: MachineState) -> None:
    """
    計算機の状態をジョブのディレクトリに書く関数

    Parameters
    ----------
    job_dir: Path
        ジョブのディレクトリ
    state: MachineState
        状態

    Returns
    ----------
    None
    """
    (job_dir / MACHINE_FILE).write_text(state)


def read_machine(
    job_dir: Path
) -> tuple[Optional[MachineState], float]:
    """
    計算機の状態と, 書いてからの長さを読む関数

    Parameters
    ----------
    job_dir: Path
        ジョブのディレクトリ

    Returns
    ----------
    state: Optional[MachineState]
        状態, 計算機が残っていない場合は None
    age: float
        書いてからの秒数
    """
    path = job_dir / MACHINE_FILE
    try:
        text = path.read_text()
        age = time.time() - path.stat().st_mtime
    except FileNotFoundError:
        return None, 0.0
    state: MachineState = "allocating" if text == "allocating" else "allocated"

    return state, age


def write_status(job_dir: Path, text: Optional[str]) -> None:
    """
    画面に出す, 今していることの文を書く関数

    Parameters
    ----------
    job_dir: Path
        ジョブのディレクトリ
    text: Optional[str]
        画面に出す文, 出すことが無くなった場合は None

    Returns
    ----------
    None
    """
    path = job_dir / STATUS_FILE
    if text is None:
        path.unlink(missing_ok=True)
        return
    # 書きかけを画面が読まないように, 一時ファイルから置き換え
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def read_status(job_dir: Path) -> Optional[str]:
    """
    画面に出す, 今していることの文を読む関数

    Parameters
    ----------
    job_dir: Path
        ジョブのディレクトリ

    Returns
    ----------
    text: Optional[str]
        画面に出す文, 無い場合は None
    """
    try:
        text = (job_dir / STATUS_FILE).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None

    return text


def runner_command(job_dir: Path, *options: str) -> list[str]:
    """
    見守るプロセスを動かすコマンドを返す関数

    Parameters
    ----------
    job_dir: Path
        ジョブのディレクトリ
    options: str
        追加の引数 (--release は, 残った計算機の解放だけをする)

    Returns
    ----------
    command: list[str]
        引数のリスト
    """
    command = [
        sys.executable, "-m", "ml_dashboard.core.colab_runner",
        str(job_dir), *options
    ]

    return command


def start_release(
    job_dir: Path, env: dict[str, str]
) -> "subprocess.Popen[bytes]":
    """
    終わったジョブが解放していない計算機を, 別のプロセスで解放する関数

    Parameters
    ----------
    job_dir: Path
        ジョブのディレクトリ
    env: dict[str, str]
        解放するプロセスの環境変数

    Returns
    ----------
    process: subprocess.Popen[bytes]
        解放するプロセス
    """
    with (job_dir / RELEASE_LOG).open("ab") as output:
        process = subprocess.Popen(
            runner_command(job_dir, "--release"), cwd=job_dir, env=env,
            stdin=subprocess.DEVNULL, stdout=output,
            stderr=subprocess.STDOUT, start_new_session=True
        )

    return process
