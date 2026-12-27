"""
ジョブの終わり方と残りの秒を, 実験の記録とプロセスの様子から決める

画面と ML-Studio のスマホ用の API が同じ値を使うので, 規則はここの
1 か所だけに置く
"""

import importlib
from typing import Any, Literal, Optional

from ml_dashboard.core.loader import ML_FOUND_IMPORT_LOCK
from ml_dashboard.core.models import Progress, RunStatus

# ジョブの状態. 実験の状態に, 学習を終えて終了処理をしている間を足したもの
JobState = Literal[
    "running", "finishing", "completed", "stopped", "failed", "unknown"
]

# 終了処理の間 (finishing) の名前. この状態はこのモジュールが決めるので,
# 名前もここだけが持つ
FINISHING_NAME = "終了処理中"


def job_state_names() -> dict[str, str]:
    """
    ジョブの状態の名前を返す関数

    学習・評価の画面 (/api/names の states), ML-Studio の画面と ML-Mobile
    (ML-Studio のスマホ用の API の state_name) はここから受け取る. 実験の
    状態 (RunStatus) と表に無い値 (unknown) の名前は, 値を書く ML-Found の
    RUN_STATUS_NAMES と UNKNOWN_RUN_STATUS_NAME から引く. ML-Found の中で
    この表を持つモジュールは PyTorch を読まないので, 画面が起動してすぐに
    読んでも起動が遅くならない. 読み込みは他の ML-Found の読み込みと同じ
    排他の中で行う

    Parameters
    ----------
    None

    Returns
    ----------
    names: dict[str, str]
        ジョブの状態 (JobState) から画面の名前
    """
    with ML_FOUND_IMPORT_LOCK:
        experiment = importlib.import_module("ml_found.experiment")
        runs = dict(experiment.RUN_STATUS_NAMES)
        unknown = str(experiment.UNKNOWN_RUN_STATUS_NAME)
    names = {
        "running": runs["running"],
        "finishing": FINISHING_NAME,
        "completed": runs["completed"],
        "stopped": runs["stopped"],
        "failed": runs["failed"],
        "unknown": unknown,
    }

    return names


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


# 残りの秒が出る時点 (epoch は最初のエポックの後, valid は最初の検証の後)
RemainingAfter = Literal["epoch", "valid"]


def valid_every(config: dict[str, Any]) -> int:
    """
    実験の config から, 検証するエポックの間隔を求める関数

    Parameters
    ----------
    config: dict[str, Any]
        実験の config.yaml の中身

    Returns
    ----------
    every: int
        trainer.valid_every_n_epochs (1 以上の整数でなければ 1)
    """
    trainer = config.get("trainer")
    value = (
        trainer.get("valid_every_n_epochs") if isinstance(trainer, dict)
        else None
    )
    every = 1
    if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
        every = value

    return every


def first_judged_epoch(progress: Progress, every: int) -> int:
    """
    このプロセスで最初に検証するエポックを求める関数

    ML-Found は, 番号が間隔で割り切れるエポックと予定の最後のエポックで
    検証する (番号は通しなので, 再開しても同じエポック)

    Parameters
    ----------
    progress: Progress
        進み具合
    every: int
        検証するエポックの間隔

    Returns
    ----------
    epoch: int
        最初に検証するエポックの番号
    """
    start = progress.start_epoch
    multiple = (start + every - 1) // every * every
    epoch = min(multiple, progress.total_epochs)

    return epoch


def estimate_remaining(
    progress: Progress, every: int = 1
) -> Optional[float]:
    """
    これまでの速さから, 予定のエポックを終えるまでの残りの秒数を見積もる
    関数

    Parameters
    ----------
    progress: Progress
        進み具合
    every: int = 1
        検証するエポックの間隔

    Returns
    ----------
    remaining: Optional[float]
        残りの秒数 (最初の検証を含むエポックを終えるまでなど, 見積もれな
        ければ None)
    """
    # 最初のエポックは準備の時間が入って途中の速さが当てにならない. 検証
    # の時間も, 検証するエポックを終えるまで分からない. そのため, この
    # プロセスで最初に検証するエポックを終えるまでは見積もらない
    if (
        progress.epoch <= first_judged_epoch(progress, every)
        or progress.elapsed_sec <= 0
    ):
        return None
    # 経過はこのプロセスの分だけなので, 再開した場合は再開してからの
    # エポックで割る. 1 エポックの時間は終えた分の平均にする (エポックごと
    # のばらつきで値が跳ねないため)
    ratio = progress_ratio(progress)
    done = progress.epoch - progress.start_epoch + ratio
    left = progress.total_epochs - (progress.epoch - 1) - ratio
    remaining = max(0.0, progress.elapsed_sec / done * left)

    return remaining


def remaining_after(
    progress: Progress, every: int = 1
) -> Optional[RemainingAfter]:
    """
    残りの秒がまだ無いときに, いつ出るかを求める関数

    Parameters
    ----------
    progress: Progress
        進み具合
    every: int = 1
        検証するエポックの間隔

    Returns
    ----------
    after: Optional[RemainingAfter]
        毎エポック検証するなら epoch, 間を空けるなら valid. 残りが出せる
        ときと, 最初に検証するエポックが予定の最後のエポックで, 終わる
        まで出ないとき (1 エポックだけの学習など) は None
    """
    judged = first_judged_epoch(progress, every)
    if progress.epoch > judged or judged >= progress.total_epochs:
        return None
    after: RemainingAfter = "epoch" if every == 1 else "valid"

    return after


def may_stop_early(config: dict[str, Any]) -> bool:
    """
    実験の config から, 早期終了で予定より早く終わりうるかを求める関数

    Parameters
    ----------
    config: dict[str, Any]
        実験の config.yaml の中身

    Returns
    ----------
    early: bool
        trainer.early_stopping.use が真なら真
    """
    trainer = config.get("trainer")
    early_stopping = (
        trainer.get("early_stopping") if isinstance(trainer, dict) else None
    )
    early = (
        isinstance(early_stopping, dict)
        and early_stopping.get("use") is True
    )

    return early


def decide_state(
    status: str,
    run_status: Optional[RunStatus],
    return_code: Optional[int],
    stop_requested: bool,
    force_count: int,
    evaluations_missing: bool = False,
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
    evaluations_missing: bool = False
        推論パッケージまで出来ていて, 学習の後の評価だけが欠けているか
        (missing_evaluations.py)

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
        # 学習のスクリプトは, できていない評価があると推論パッケージまで作って
        # 終了コード 1 で終わる. 学習は終わっていて次の段階へ進めるので完了に
        # し, 欠けた評価は JobInfo の missing_evaluations で伝える. 状態を
        # 増やさないのは, 値で見分ける ML-Studio と ML-Mobile で, 知らない
        # 状態として扱われないようにするため
        if evaluations_missing:
            state = "completed"
            return state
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
