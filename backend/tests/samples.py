"""
テストが土台にする ML-Quest の見本の名前

見本の名前は ML-Quest が決めるので, 名前を写さず, 問題の設定の答え
(作り方と受け持ち, タスク) で選ぶ. 見本の名前を変えても,
取り込みのたびにテストが落ちないため
"""
from typing import Optional

import ml_quest


def sample_name(
    method: Optional[str], role: Optional[str] = "predict",
    task: Optional[str] = None
) -> str:
    """
    答えが合う最初の見本の名前を返す関数

    Parameters
    ----------
    method: Optional[str]
        作り方 (scratch, pretrained. 機械学習を使わない見本は None)
    role: Optional[str] = "predict"
        受け持ち
    task: Optional[str] = None
        列の予測のタスク (classification, forecasting など. 問わなければ None)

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
        if value(problem, f"{ml_quest.PART}.role") != role:
            continue
        found_task = value(problem, f"{ml_quest.PART}.task")
        if task is not None and found_task != task:
            continue
        return str(name)
    raise LookupError(f"見本がありません: {method}, {role}, {task}")


# 表の分類, 時系列の予測 (どちらも一から学習する列の予測), 既製のモデルを使う
# 列の予測, 機械学習を使わない見本
CLASSIFICATION_SAMPLE = sample_name("scratch", "predict", "classification")
FORECAST_SAMPLE = sample_name("scratch", "predict", "forecasting")
READY_SAMPLE = sample_name("pretrained", "predict")
NO_ML_SAMPLE = sample_name(None, None)
