"""
ジョブの終わり方と残りの秒を, 実験の記録とプロセスの様子から決める

画面と ML-Studio のスマホ用の API が同じ値を使うので, 規則はここの
1 か所だけに置く
"""

from typing import Literal, Optional

from ml_dashboard.core.models import Progress, RunStatus

# ジョブの状態. 実験の状態に, 学習を終えて終了処理をしている間を足したもの
JobState = Literal[
    "running", "finishing", "completed", "stopped", "failed", "unknown"
]


def progress_ratio(progress: Progress) -> float:
    """
    エポックの中の進み具合を求める関数

    Parameters
    ----------
    progress: Progress
        進み具合

    Returns
    ----------
    ratio: float
        0 から 1 (学習以外の間は学習を終えたものとして 1)
    """
    if progress.phase != "train":
        ratio = 1.0
    elif not progress.total_batches:
        ratio = 0.0
    else:
        ratio = min(1.0, progress.batch / progress.total_batches)

    return ratio


def estimate_remaining(progress: Progress) -> Optional[float]:
    """
    これまでの速さから, 予定のエポックを終えるまでの残りの秒数を見積もる
    関数

    Parameters
    ----------
    progress: Progress
        進み具合

    Returns
    ----------
    remaining: Optional[float]
        残りの秒数 (見積もれなければ None)
    """
    # 経過はこのプロセスの分だけなので, 再開した場合は再開してからの
    # エポックで割る
    ratio = progress_ratio(progress)
    done = progress.epoch - progress.start_epoch + ratio
    if done <= 0 or progress.elapsed_sec <= 0:
        return None
    left = progress.total_epochs - (progress.epoch - 1) - ratio
    remaining = max(0.0, progress.elapsed_sec / done * left)

    return remaining


def decide_state(
    status: str,
    run_status: Optional[RunStatus],
    return_code: Optional[int],
    stop_requested: bool,
    force_count: int,
) -> JobState:
    """
    プロセスの生死と実験の状態を合わせて, ジョブの状態を決める関数

    Parameters
    ----------
    status: str
        プロセスの生死 (running か finished)
    run_status: Optional[RunStatus]
        実験の状態 (実験がまだ無ければ None)
    return_code: Optional[int]
        終了コード (分からなければ None)
    stop_requested: bool
        中断を要求したか
    force_count: int
        割り込みを送った回数

    Returns
    ----------
    state: JobState
        ジョブの状態
    """
    # 実験は完了でもプロセスが動いている間は, 学習の終了処理の途中
    # (ML-Found は fit の終わりに完了を書き, 推論パッケージはその後に書き出す)
    state: JobState
    if status == "running" and run_status == "completed":
        state = "finishing"
        return state
    if status == "finished" and run_status == "completed":
        # 実験は完了でも終了コードが 0 でなければ, 終了処理で止まった
        if return_code is not None and return_code != 0:
            state = "stopped" if stop_requested else "failed"
            return state
        # 終了コードの分からない (ダッシュボードが起動していない) プロセスは,
        # 割り込みを送っていれば中断, それ以外は実験の状態に従う
        if return_code is None and force_count > 0:
            state = "stopped"
            return state
    # 終わったジョブの実験の状態が分からない (run.json を書く前に止まった)
    # 場合は, 終了コードで判断する
    settled = status == "finished" and run_status in ("unknown", "running")
    if run_status is not None and not settled:
        state = run_status
    elif status == "running":
        state = "running"
    elif stop_requested:
        state = "stopped"
    else:
        state = "completed" if return_code == 0 else "failed"

    return state
