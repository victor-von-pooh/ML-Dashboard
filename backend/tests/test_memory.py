"""
学習がメモリ不足か強制終了で止まったかの見分け (core/memory.py) と, 画面の
並び (frontend/src/lib/memory-errors.json) が同じかを確かめるテスト
"""

import json
import re
from pathlib import Path

import pytest

from ml_dashboard.core.memory import (
    KILLED_CODES,
    KILLED_PATTERNS,
    MEMORY_PATTERNS,
    TAIL_LINES,
    memory_cause,
    memory_detail,
    run_batch_size,
)

# 画面が持つ見分けの並び
ERRORS_COPY = (
    Path(__file__).parents[2] / "frontend/src/lib/memory-errors.json"
)


def as_json(patterns: tuple[re.Pattern[str], ...]) -> list[dict[str, str]]:
    """
    正規表現の並びを, 画面の JSON と同じ形にする関数

    Parameters
    ----------
    patterns: tuple[re.Pattern[str], ...]
        正規表現の並び

    Returns
    ----------
    items: list[dict[str, str]]
        pattern と flags (大文字と小文字を区別しなければ "i")
    """
    items = [
        {
            "pattern": pattern.pattern,
            "flags": "i" if pattern.flags & re.IGNORECASE else "",
        }
        for pattern in patterns
    ]

    return items


def test_patterns_match_frontend() -> None:
    """
    サーバーの見分けの並びが, 画面の memory-errors.json と同じかを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    copy = json.loads(ERRORS_COPY.read_text(encoding="utf-8"))

    assert copy["memory"] == as_json(MEMORY_PATTERNS)
    assert copy["killed"] == as_json(KILLED_PATTERNS)
    assert copy["killed_codes"] == list(KILLED_CODES)
    assert copy["tail_lines"] == TAIL_LINES


@pytest.mark.parametrize(
    ("error", "output", "code", "expected"),
    [
        ("OutOfMemoryError: CUDA out of memory.", "", 1, "memory"),
        (None, "RuntimeError: MPS backend out of memory\n", 1, "memory"),
        (None, "MemoryError\n", 1, "memory"),
        (None, "RuntimeError: CUBLAS_STATUS_ALLOC_FAILED\n", 1, "memory"),
        (
            None,
            "RuntimeError: DataLoader worker (pid 123) is killed by signal: "
            "Killed.\n", 1, "killed"
        ),
        (None, "epoch 3\n", -9, "killed"),
        (None, "epoch 3\n", 137, "killed"),
        (None, "epoch 3\n", 1, None),
        ("KeyError: 'rain'", "", -9, None),
        (None, "ValueError: 壊れた値\n", -9, None),
        # 末尾の 15 行より前の警告は見ない
        (
            None,
            "WARNING: CUDA out of memory, retrying\n"
            + "".join(f"epoch {i}\n" for i in range(20))
            + "ValueError: x\n", 1, None
        ),
    ],
)
def test_memory_cause(
    error: str | None, output: str, code: int, expected: str | None
) -> None:
    """
    実験のエラー, 出力の末尾, 終了コードからメモリ不足と強制終了を見分ける
    ことを確かめる関数

    Parameters
    ----------
    error: str | None
        実験のエラー
    output: str
        出力
    code: int
        終了コード
    expected: str | None
        見分けた原因

    Returns
    ----------
    None
    """
    assert memory_cause(error, output, code) == expected


def test_run_batch_size(tmp_path: Path) -> None:
    """
    実験の config.yaml から 1 以上の整数の data.batch_size だけを読むことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    config = tmp_path / "config.yaml"
    assert run_batch_size(tmp_path) == (False, None)
    config.write_text("data:\n  batch_size: 64\n")
    assert run_batch_size(tmp_path) == (True, 64)
    for text in ("data:\n  batch_size: true\n", "data:\n  batch_size: 0\n",
                 "data:\n  batch_size: 8.5\n", "data: 3\n", "trainer: {}\n"):
        config.write_text(text)
        assert run_batch_size(tmp_path) == (True, None)
    config.write_text("data: [\n")
    assert run_batch_size(tmp_path) == (False, None)


def test_memory_detail_unknown(tmp_path: Path) -> None:
    """
    実験の config を読めなければ, 値を書かずにバッチサイズを小さくする文に
    することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    assert memory_detail("memory", tmp_path) == (
        "メモリ不足で止まりました。バッチサイズを小さくしてください。"
    )


def test_memory_detail_killed(tmp_path: Path) -> None:
    """
    強制終了の文は, 1 文目でメモリ不足かもしれないと書き, 値があれば下げる
    値だけを書くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    lead = "メモリ不足で OS に強制終了されたかもしれません。"
    config = tmp_path / "config.yaml"
    config.write_text("data:\n  batch_size: 32\n")
    assert memory_detail("killed", tmp_path) == (
        lead + "バッチサイズを 16 に下げてください。"
    )
    config.write_text("data:\n  batch_size: 1\n")
    assert memory_detail("killed", tmp_path) == (
        lead + "バッチサイズは 1 なので、モデルを小さくしてください。"
    )
    config.write_text("trainer:\n  epochs: 3\n")
    assert memory_detail("killed", tmp_path) == (
        lead + "学習の設定の中身で、バッチサイズにあたる値を下げてください。"
    )
