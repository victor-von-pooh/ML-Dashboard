"""
画面の通しのテスト用に, ML-Pathfinder の置き場へ ML-Quest で問題の設定を
書くスクリプト (学習で監視する指標と向きを受け取る確かめ用)

使い方: python make_problems.py <置き場の problems> <記録するプロジェクト>
"""
import sys
from pathlib import Path

import ml_quest


def sample_name(method: str, task: str = "") -> str:
    """
    作り方と, 列の予測のタスクが合う最初の見本の名前を返す関数
    (見本の名前は ML-Quest が決めるので, 名前を写さず答えで選ぶ)

    Parameters
    ----------
    method: str
        作り方 (scratch, pretrained)
    task: str = ""
        タスク (classification, forecasting など. 問わなければ空)

    Returns
    ----------
    name: str
        見本の名前
    """
    value = ml_quest.active_value
    for name in ml_quest.EXAMPLES:
        problem = ml_quest.example_problem(name)
        if value(problem, f"{ml_quest.PART}.method") != method:
            continue
        if value(problem, f"{ml_quest.PART}.role") != "predict":
            continue
        if task and value(problem, f"{ml_quest.PART}.task") != task:
            continue
        return str(name)
    raise LookupError(f"見本がありません: {method}, {task}")


def main() -> None:
    """
    記録のある問題の設定, 記録の無い問題の設定, 既製のモデルの問題の設定を
    書く関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 記録したプロジェクトは, 監視する指標を書かない default の config を持つ
    root, project = Path(sys.argv[1]), Path(sys.argv[2])
    sales = ml_quest.example_problem(sample_name("scratch", "forecasting"))
    sales = ml_quest.answer(sales, f"{ml_quest.PART}.evaluation.metric", "mae")
    sales["name"] = "e2e の売上"
    sales["project"] = {"path": str(project)}
    ml_quest.save_problem(sales, root / "sales")

    # 記録の無いもの (大きいほど良い指標) と, 学習しないもの
    churn = ml_quest.example_problem(sample_name("scratch", "classification"))
    churn = ml_quest.answer(
        churn, f"{ml_quest.PART}.evaluation.metric", "accuracy"
    )
    churn["name"] = "e2e の解約"
    ml_quest.save_problem(churn, root / "churn")
    photo = ml_quest.example_problem(sample_name("pretrained"))
    photo["name"] = "e2e の写真"
    ml_quest.save_problem(photo, root / "photo")


if __name__ == "__main__":
    main()
