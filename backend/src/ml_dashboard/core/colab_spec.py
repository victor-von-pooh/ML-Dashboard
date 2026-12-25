"""
Colab での学習の指定と, 見守るプロセスの起動のしかたを決めるモジュール

ジョブの管理 (jobs.py) と, 見守るプロセス (colab_runner.py) の両方が使う
"""

import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

# ジョブのディレクトリに置く, Colab での学習の指定
SPEC_FILE = "colab.json"

# 確保した計算機の名前を書くファイル. 解放すると消すので, 残っていれば
# まだ解放していない (ジョブの管理が, 残ったものを解放する)
MACHINE_FILE = "colab_machine.txt"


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
    with (job_dir / "output.log").open("ab") as output:
        process = subprocess.Popen(
            runner_command(job_dir, "--release"), cwd=job_dir, env=env,
            stdin=subprocess.DEVNULL, stdout=output,
            stderr=subprocess.STDOUT, start_new_session=True
        )

    return process
