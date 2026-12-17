"""
学習がメモリ不足か OS による強制終了で止まったかを見分け, 下げるバッチサイズを
決める

画面 (frontend の lib/failure.ts) と同じ文の並びで見分ける. 並びは画面の
lib/memory-errors.json と同じで, 同じかはテスト (test_memory.py) で確かめる.
進捗の応答 (ML-Studio の上部のバーに出す次にすること) はサーバーで文を作るため,
ここにも同じ並びを持つ
"""

import re
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from omegaconf.errors import OmegaConfBaseException

from ml_dashboard.core.runs import load_yaml, read_json

# 原因を探す出力の末尾の行の数 (空の行を除く. 画面と同じ数)
TAIL_LINES = 15

# メモリが足りないときの文 (Python, PyTorch の CUDA と MPS, NumPy)
MEMORY_PATTERNS = (
    re.compile(r"\bMemoryError\b"),
    re.compile(r"out of memory", re.IGNORECASE),
    re.compile(r"Unable to allocate"),
    re.compile(r"Cannot allocate memory"),
    re.compile(r"can't allocate memory"),
    re.compile(r"std::bad_alloc"),
    re.compile(r"CUBLAS_STATUS_ALLOC_FAILED"),
    re.compile(r"CUDNN_STATUS_NOT_ENOUGH_MEMORY"),
)

# データを読み込むワーカー (DataLoader の worker) が OS に止められたときの
# PyTorch の文
KILLED_PATTERNS = (
    re.compile(r"DataLoader worker \(pid \d+\) is killed by signal: Killed"),
)

# OS に止められた終了コード (macOS と Linux は, メモリが足りないとき SIGKILL
# で止める. シェルを挟むと 137)
KILLED_CODES = (-9, 137)

MemoryCause = Literal["memory", "killed"]


def tail_of(output: str, count: int) -> str:
    """
    空の行を除いた出力の末尾の行を返す関数

    Parameters
    ----------
    output: str
        標準出力
    count: int
        行の数

    Returns
    ----------
    tail: str
        末尾の count 行 (改行でつないだもの)
    """
    lines = [line for line in output.split("\n") if line.strip() != ""]
    tail = "\n".join(lines[-count:])

    return tail


def memory_cause(
    error: Optional[str], output: str, return_code: Optional[int]
) -> Optional[MemoryCause]:
    """
    学習がメモリ不足か OS による強制終了で止まったかを返す関数

    画面の原因の表と同じ順に見る. メモリの文が最も確かな手がかりなので先に
    見て, 終了コードはほかの原因の文が無いときだけ見る

    Parameters
    ----------
    error: Optional[str]
        実験のエラーの文 (無ければ None)
    output: str
        標準出力の末尾
    return_code: Optional[int]
        終了コード (無ければ None)

    Returns
    ----------
    cause: Optional[MemoryCause]
        メモリ不足なら "memory", 強制終了なら "killed", どちらでもない
        か分からなければ None
    """
    text = f"{error or ''}\n{tail_of(output, TAIL_LINES)}"
    if any(pattern.search(text) for pattern in MEMORY_PATTERNS):
        return "memory"
    if any(pattern.search(text) for pattern in KILLED_PATTERNS):
        return "killed"
    # 終了コードはほかの原因の手がかりが無いときだけ (画面は先にほかの
    # 原因を探すので, 実験のエラーか出力にエラーの行があれば決めない)
    if return_code in KILLED_CODES and not error and "Error" not in text:
        return "killed"

    return None


def run_batch_size(run_dir: Path) -> tuple[bool, Optional[int]]:
    """
    実験の config.yaml から data.batch_size を読む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    read: bool
        config.yaml を読めたか (無いか空か壊れていれば False)
    batch_size: Optional[int]
        1 以上の整数の data.batch_size, 無いか整数でなければ None
    """
    try:
        config = load_yaml(run_dir / "config.yaml")
    except (OmegaConfBaseException, yaml.YAMLError, UnicodeDecodeError):
        return False, None
    if not config:
        return False, None
    data = config.get("data")
    value: Any = data.get("batch_size") if isinstance(data, dict) else None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return True, None

    return True, value


def memory_detail(cause: MemoryCause, run_dir: Path) -> str:
    """
    ML-Studio の上部のバーに出す, 理由と下げるバッチサイズの文を作る関数

    下げる値は今の値の半分 (切り捨て). 要るメモリはバッチサイズにおおよそ
    比例するが, どこまで下げれば収まるかは測らないと分からないため. バーの
    文は 1 行で 40 字ほどに収め, 2 文目はユーザーがすることを「〜して
    ください」で書く

    Parameters
    ----------
    cause: MemoryCause
        memory_cause の結果
    run_dir: Path
        落ちた実験のディレクトリ

    Returns
    ----------
    detail: str
        「。」で閉じた 2 文
    """
    # 強制終了はメモリ以外でも起きるので「かもしれません」と書く
    lead = (
        "メモリ不足で止まりました。"
        if cause == "memory" else
        "メモリ不足で OS に強制終了されたかもしれません。"
    )
    read, batch_size = run_batch_size(run_dir)
    if not read:
        advice = "バッチサイズを小さくしてください。"
    elif batch_size is None:
        advice = "学習の設定の中身で、バッチサイズにあたる値を下げてください。"
    elif batch_size == 1:
        advice = "バッチサイズは 1 なので、モデルを小さくしてください。"
    elif cause == "killed":
        # 1 文目が長いので, 字数のため今の値を省く
        advice = f"バッチサイズを {batch_size // 2} に下げてください。"
    else:
        advice = (
            f"バッチサイズを {batch_size} から {batch_size // 2} に"
            "下げてください。"
        )
    detail = lead + advice

    return detail


def run_memory_detail(
    run_dir: Path, output: str, return_code: Optional[int]
) -> Optional[str]:
    """
    失敗した実験がメモリ不足か強制終了で止まっていれば, バーの文を返す関数

    Parameters
    ----------
    run_dir: Path
        失敗したジョブの実験のディレクトリ
    output: str
        失敗したジョブの標準出力の末尾
    return_code: Optional[int]
        失敗したジョブの終了コード

    Returns
    ----------
    detail: Optional[str]
        memory_detail の文. どちらの原因でもなければ None
    """
    error = read_json(run_dir / "run.json").get("error")
    cause = memory_cause(
        error if isinstance(error, str) else None, output, return_code
    )
    if cause is None:
        return None

    return memory_detail(cause, run_dir)
