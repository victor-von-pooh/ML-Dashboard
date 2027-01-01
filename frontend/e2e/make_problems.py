"""
画面の E2E テスト用に, ML-Pathfinder の保存場所へ ML-Quest で問題の設定を
書くスクリプト (学習で監視する指標と向きを受け取る確認用)

使い方: python make_problems.py <保存場所の problems> <記録するプロジェクト>
"""
import sys
from pathlib import Path

import ml_quest
from ml_quest import find_example


def main() -> None:
    """
    記録のある問題の設定, 記録の無い問題の設定, 選べなくなった作り方の
    答えが残った問題の設定を書く関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 記録したプロジェクトは, 監視する指標を書かない default の config を持つ
    root, project = Path(sys.argv[1]), Path(sys.argv[2])
    sales = ml_quest.example_problem(find_example("scratch", "predict", "forecasting"))
    sales = ml_quest.answer(sales, f"{ml_quest.PART}.evaluation.metric", "mae")
    sales["name"] = "e2e の売上"
    sales["project"] = {"path": str(project)}
    ml_quest.save_problem(sales, root / "sales")

    # 記録の無いもの (大きいほど良い指標) と, 選べなくなった作り方 (学習済みの
    # モデルをそのまま) の答えが残った古いもの (ML-Quest の answer は断るので
    # 答えを直接書く)
    churn = ml_quest.example_problem(find_example("scratch", "predict", "classification"))
    churn = ml_quest.answer(
        churn, f"{ml_quest.PART}.evaluation.metric", "accuracy"
    )
    churn["name"] = "e2e の解約"
    ml_quest.save_problem(churn, root / "churn")
    photo = ml_quest.example_problem(find_example("scratch", "predict", "classification"))
    photo["ml"]["parts"][0]["method"] = "pretrained"
    photo["name"] = "e2e の写真"
    ml_quest.save_problem(photo, root / "photo")


if __name__ == "__main__":
    main()
