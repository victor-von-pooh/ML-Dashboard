import os
from pathlib import Path

# ダッシュボードのデータの保存場所を変える環境変数
HOME_ENV = "ML_DASHBOARD_HOME"

# ML-Pathfinder の保存場所を変える環境変数 (ML-Pathfinder と同じ名前)
PATHFINDER_HOME_ENV = "ML_PATHFINDER_HOME"

# ML-Provide の保存場所を変える環境変数 (ML-Provide と同じ名前)
PROVIDE_HOME_ENV = "ML_PROVIDE_HOME"


# 同時に動かせる学習の数の上限を変える環境変数
MAX_JOBS_ENV = "ML_DASHBOARD_MAX_JOBS"

# 同時に動かせる学習の数の既定の上限
DEFAULT_MAX_JOBS = 2


def get_max_jobs() -> int:
    """
    同時に動かせる学習の数の上限を取得する関数

    Parameters
    ----------
    None

    Returns
    ----------
    limit: int
        上限 (1 以上). 環境変数が無いか空なら既定の値

    Raises
    ----------
    ValueError
        環境変数が 1 以上の整数でない場合
    """
    value = os.environ.get(MAX_JOBS_ENV, "").strip()
    if not value:
        return DEFAULT_MAX_JOBS
    try:
        limit = int(value)
    except ValueError:
        limit = 0
    if limit < 1:
        raise ValueError(
            f"環境変数 {MAX_JOBS_ENV} は 1 以上の整数で指定してください: "
            f"{value}"
        )

    return limit


def get_data_dir() -> Path:
    """
    ダッシュボード自身のデータを置くディレクトリを取得する関数

    Parameters
    ----------
    None

    Returns
    ----------
    data_dir: Path
        登録したプロジェクトやジョブの記録を置く場所, 書き込むときに作成
    """
    # 環境変数があればそれを使い, 無ければホームディレクトリの下に設定
    value = os.environ.get(HOME_ENV)
    if value:
        data_dir = Path(value).expanduser().resolve()
    else:
        data_dir = Path.home() / ".ml-dashboard"

    return data_dir


def get_problems_dir() -> Path:
    """
    ML-Pathfinder が問題の設定を保存するディレクトリを取得する関数

    Parameters
    ----------
    None

    Returns
    ----------
    problems_dir: Path
        ML-Pathfinder の保存場所の problems (無いこともある)
    """
    # ML-Pathfinder と同じ決め方 (環境変数か, ホームの下)
    value = os.environ.get(PATHFINDER_HOME_ENV)
    if value:
        home = Path(value).expanduser().resolve()
    else:
        home = Path.home() / ".ml-pathfinder"
    problems_dir = home / "problems"

    return problems_dir


def get_provide_results_dir() -> Path:
    """
    ML-Provide が推論の結果を保存するディレクトリを取得する関数

    Parameters
    ----------
    None

    Returns
    ----------
    results_dir: Path
        ML-Provide の保存場所の results (無いこともある)
    """
    # ML-Provide と同じ決め方 (環境変数か, ホームの下)
    value = os.environ.get(PROVIDE_HOME_ENV)
    if value:
        home = Path(value).expanduser().resolve()
    else:
        home = Path.home() / ".ml-provide"
    results_dir = home / "results"

    return results_dir
