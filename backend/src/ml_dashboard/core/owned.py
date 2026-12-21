"""
問題を消すときに, 問題につながる学習のプロジェクトの場所と, ほかの問題と
共有している場所を決める

このアプリは問題の識別子を持たず, 問題の設定が記録した学習のプロジェクトの
場所でつなぐ. 共有かどうかは, ML-Pathfinder の保存場所のほかの問題の設定が
同じ場所を記録しているかで決める
"""

from pathlib import Path

from ml_dashboard.core.problems import (
    PROBLEM_FILE,
    part_records,
    problem_files,
    resolved_path,
)

# 共有している物が残る理由 (画面の文)
SHARED_REASON = "ほかの問題でも使っているので残ります。"


def is_problem_id(problem_id: str) -> bool:
    """
    問題の識別子が, 保存場所の直下のディレクトリの名前 1 つかを判定する
    関数

    Parameters
    ----------
    problem_id: str
        問題の識別子

    Returns
    ----------
    valid: bool
        保存場所の外を指さない名前かどうか
    """
    # problem_project と同じ決まり (保存場所の外を読まないため)
    valid = problem_id not in ("", ".", "..") and not any(
        mark in problem_id for mark in ("/", "\\", "\0")
    )

    return valid


def recorded_places(path: Path) -> set[str]:
    """
    問題の設定 1 件が, 全ての段で記録した学習のプロジェクトの場所を集める
    関数

    Parameters
    ----------
    path: Path
        problem.yaml

    Returns
    ----------
    places: set[str]
        リンクを辿った場所 (読めない問題の設定は空)
    """
    places = {
        resolved_path(record["project_path"])
        for record, _ in part_records(path, every_part=True)
    }

    return places


def owned_places(
    root: Path, problem_id: str, projects: list[str]
) -> list[str]:
    """
    問題につながる学習のプロジェクトの場所を集める関数

    ML-Studio が渡した場所と, 保存場所の問題の設定が記録した場所を合わせる
    (問題の設定を消す前に呼ぶので, 記録はまだ読める)

    Parameters
    ----------
    root: Path
        ML-Pathfinder の保存場所の problems
    problem_id: str
        問題の識別子
    projects: list[str]
        ML-Studio が渡した学習のプロジェクトの場所

    Returns
    ----------
    places: list[str]
        リンクを辿った場所 (重複を除き, 名前の順)
    """
    # 相対パスは場所として読めないので除く
    places = {
        resolved_path(value) for value in projects
        if Path(value).expanduser().is_absolute()
    }
    if is_problem_id(problem_id):
        path = root / problem_id / PROBLEM_FILE
        if path.is_file():
            places |= recorded_places(path)
    ordered = sorted(places)

    return ordered


def shared_places(root: Path, problem_id: str) -> set[str]:
    """
    ほかの問題の設定が記録した学習のプロジェクトの場所を集める関数

    Parameters
    ----------
    root: Path
        ML-Pathfinder の保存場所の problems
    problem_id: str
        消す問題の識別子 (この問題の設定は除く)

    Returns
    ----------
    places: set[str]
        リンクを辿った場所. 段に分けた問題は全ての段の記録
    """
    # 同じ問題のほかの段が同じ場所を記録していても共有ではない
    files, _ = problem_files(root)
    places: set[str] = set()
    for file in files:
        if file.parent.name != problem_id:
            places |= recorded_places(file)

    return places
