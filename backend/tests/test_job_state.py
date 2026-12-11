from typing import Optional

import pytest

from ml_dashboard.core.job_state import (
    JobState,
    decide_state,
    estimate_remaining,
    may_stop_early,
    progress_ratio,
)
from ml_dashboard.core.models import Progress, RunStatus


def make_progress(**changes: object) -> Progress:
    """
    進み具合を作る関数

    Parameters
    ----------
    **changes: object
        変える欄

    Returns
    ----------
    progress: Progress
        進み具合 (3 エポックの 5 バッチ目, 25 秒)
    """
    values: dict[str, object] = {
        "phase": "train", "epoch": 3, "total_epochs": 10, "batch": 5,
        "total_batches": 10, "stage": "batches", "elapsed_sec": 25,
        "updated_at": "2026-11-13T01:00:00+09:00", "start_epoch": 1
    }
    values.update(changes)
    progress = Progress(**values)  # type: ignore[arg-type]

    return progress


def test_progress_ratio() -> None:
    """
    エポックの中の割合が, 学習以外の間は 1 になることを確かめる関数

    Returns
    ----------
    None
    """
    assert progress_ratio(make_progress()) == 0.5
    assert progress_ratio(make_progress(phase="valid", batch=1)) == 1
    assert progress_ratio(make_progress(total_batches=None)) == 0
    assert progress_ratio(make_progress(phase="train_eval")) == 1
    assert progress_ratio(make_progress(batch=30)) == 1


def test_estimate_remaining() -> None:
    """
    画面にあった見積もりと同じ例で, 残りの秒が合うことを確かめる関数

    Returns
    ----------
    None
    """
    # 2.5 エポックに 25 秒なので, 残りの 7.5 エポックは 75 秒
    assert estimate_remaining(make_progress()) == pytest.approx(75)
    # 最初のエポックの間は, 準備の時間が入るので検証の後まで見積もらない
    assert estimate_remaining(make_progress(epoch=1, batch=0)) is None
    assert estimate_remaining(make_progress(epoch=1, batch=9)) is None
    first_valid = make_progress(epoch=1, phase="valid", elapsed_sec=10)
    assert estimate_remaining(first_valid) is None
    # 2 エポック目に入れば, 終えた 1 エポックの平均から出す
    second = make_progress(epoch=2, batch=0, elapsed_sec=12)
    assert estimate_remaining(second) == pytest.approx(108)
    # 再開した学習は, 再開したエポックの間は見積もらない
    started = make_progress(
        epoch=51, total_epochs=100, elapsed_sec=5, start_epoch=51
    )
    assert estimate_remaining(started) is None
    assert estimate_remaining(make_progress(elapsed_sec=0)) is None
    # エポック 51 から再開し, 52 の半分まで 15 秒なので 1 エポック 10 秒,
    # 残り 48.5 エポック
    resumed = make_progress(
        epoch=52, total_epochs=100, elapsed_sec=15, start_epoch=51
    )
    assert estimate_remaining(resumed) == pytest.approx(485)
    # 検証中は学習を終えたものとし, 3 エポックに 30 秒なので残り 7 エポック
    valid = make_progress(phase="valid", elapsed_sec=30)
    assert estimate_remaining(valid) == pytest.approx(70)
    unknown = make_progress(total_batches=None, elapsed_sec=20)
    assert estimate_remaining(unknown) == pytest.approx(80)
    # 予定を超えても負にしない
    over = make_progress(epoch=12, total_epochs=10)
    assert estimate_remaining(over) == 0


@pytest.mark.parametrize(
    "config, expected",
    [
        ({"trainer": {"early_stopping": {"use": True, "patience": 5}}}, True),
        ({"trainer": {"early_stopping": {"use": False}}}, False),
        # 書いていなければ ML-Found の既定 (使わない)
        ({"trainer": {"epochs": 3}}, False),
        ({}, False),
        # 形の崩れた config は使わないとみなす
        ({"trainer": "x"}, False),
        ({"trainer": {"early_stopping": {"use": "yes"}}}, False),
    ],
)
def test_may_stop_early(config: dict[str, object], expected: bool) -> None:
    """
    早期終了を使う config だけ, 早く終わりうるとすることを確かめる関数

    Parameters
    ----------
    config: dict[str, object]
        実験の config
    expected: bool
        早く終わりうるか

    Returns
    ----------
    None
    """
    assert may_stop_early(config) is expected


@pytest.mark.parametrize(
    "status, run, code, stop, force, expected",
    [
        # 実験が無いジョブは終了コードで決める
        ("finished", None, 1, False, 0, "failed"),
        ("finished", None, 0, False, 0, "completed"),
        ("running", None, None, False, 0, "running"),
        ("finished", None, 1, True, 0, "stopped"),
        # 実験の状態を優先する
        ("finished", "stopped", 1, False, 0, "stopped"),
        ("finished", "failed", 1, False, 0, "failed"),
        ("running", "running", None, False, 0, "running"),
        ("running", "unknown", None, False, 0, "unknown"),
        # run.json を書く前に止まった実験は終了コードで決める
        ("finished", "unknown", 1, False, 0, "failed"),
        ("finished", "running", 0, False, 0, "completed"),
        # 学習を終えて終了処理の間は完了にしない
        ("running", "completed", None, False, 0, "finishing"),
        ("finished", "completed", 0, False, 0, "completed"),
        ("finished", "completed", 1, False, 0, "failed"),
        ("finished", "completed", -2, True, 0, "stopped"),
        # 終了コードの分からないプロセスは実験の状態, 割り込みがあれば中断
        ("finished", "completed", None, False, 0, "completed"),
        ("finished", "completed", None, True, 1, "stopped"),
    ],
)
def test_decide_state(
    status: str, run: Optional[RunStatus], code: Optional[int], stop: bool,
    force: int, expected: JobState
) -> None:
    """
    画面の規則と同じ例で, ジョブの状態が決まることを確かめる関数

    Parameters
    ----------
    status: str
        プロセスの生死
    run: Optional[RunStatus]
        実験の状態
    code: Optional[int]
        終了コード
    stop: bool
        中断の要求
    force: int
        割り込みの回数
    expected: JobState
        期待する状態

    Returns
    ----------
    None
    """
    assert decide_state(status, run, code, stop, force) == expected
