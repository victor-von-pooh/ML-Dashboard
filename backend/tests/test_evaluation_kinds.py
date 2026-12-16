"""
画面が評価の種類を引く表 (frontend/src/lib/evaluation-kinds.json) が,
ML-Quest の評価の名前の表と同じかを確かめるテスト

評価の種類は, 名前の表を読めなかったときも評価のカードを選ぶのに使うので,
画面は /api/names から読まずに写しを持つ. 写しが ML-Quest とずれないことを
ここで確かめる
"""

import json
from pathlib import Path

import ml_quest
from ml_quest.evaluation_names import SPLIT_EVALUATIONS

# 画面が持つ評価の種類の写し
KINDS_COPY = (
    Path(__file__).parents[2] / "frontend/src/lib/evaluation-kinds.json"
)


def test_evaluation_kinds_match_ml_quest() -> None:
    """
    分割の付く評価の種類と, 名前のままの評価の種類が, ML-Quest の
    SPLIT_EVALUATIONS と EVALUATION_COLUMN_NAMES と同じかを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    kinds = json.loads(KINDS_COPY.read_text(encoding="utf-8"))

    assert kinds["split"] == list(SPLIT_EVALUATIONS)
    # 名前のままの評価は, 列の名前の表にあって分割の付かない評価
    whole = [
        name
        for name in ml_quest.EVALUATION_COLUMN_NAMES
        if name not in SPLIT_EVALUATIONS
    ]
    assert sorted(kinds["whole"]) == sorted(whole)
    # ML-Quest の evaluation_kind と同じ種類を引けること
    for name in kinds["whole"]:
        assert ml_quest.evaluation_kind(name) == name
    for kind in kinds["split"]:
        assert ml_quest.evaluation_kind(f"{kind}_test") == kind
