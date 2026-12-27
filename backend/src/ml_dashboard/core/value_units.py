"""
回帰と予測の実験の, ずれを数えた値の単位を読む

目的変数に対数などをかけたデータセットで学習すると, 今の学習のスクリプト
(ML-Quest の雛形) は値を元の単位に戻してからずれを数え, 列ごとのずれの表に
目印 (value_unit の列) を書く. 前のスクリプトは書き出したデータセットの値の
まま数えていたので, 並べて比べると, 対数で数えた小さい数の実験が良く見える.
どちらの単位で数えたかを画面で見分けられるようにする
"""

from pathlib import Path
from typing import Any, Optional

from ml_eda import STEP_NAMES
from ml_eda.pipeline import lead_labels
from ml_quest import ORIGINAL_UNIT, target_error_unit

from ml_dashboard.core.briefs import (
    MEAN_RIVALS,
    TARGET_ERRORS_PREFIX,
    TRIVIAL_PREFIX,
    pick,
)
from ml_dashboard.core.class_values import SCALE_STEPS, used_recipe
from ml_dashboard.core.models import Evaluation
from ml_dashboard.core.run_inputs import RECIPE_FILE, read_mapping
from ml_dashboard.unexpected import log_caught


def read_value_unit(
    run_dir: Path, evaluations: list[Evaluation]
) -> Optional[str]:
    """
    実験のずれを数えた値の単位を返す関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    evaluations: list[Evaluation]
        実験の評価

    Returns
    ----------
    unit: Optional[str]
        「元の単位」か「対数変換をかけた後の単位」など. 回帰と予測でない
        実験と, 学習に使った前処理のレシピが分からない実験は None.
        予期しないエラーでも None (補助の情報なので画面を止めない)
    """
    table = pick(evaluations, TARGET_ERRORS_PREFIX)
    # 列ごとのずれの表を書かない前の実験は, 平均値をいつも返す相手と比べた
    # 判定の表で, 回帰と予測の実験だと分かる
    trivial = pick(evaluations, TRIVIAL_PREFIX)
    if table is None and not any(
        str(row.get("trivial_name") or "").startswith(MEAN_RIVALS)
        for row in (trivial.rows if trivial else [])
    ):
        return None
    rows = table.rows if table else []
    unit: str = target_error_unit(rows)
    if unit == ORIGINAL_UNIT:
        return unit

    # 目印の無い実験だけ, 目的変数の単位を変えたかをレシピで確かめる (列の
    # 多いレシピは読むのに時間がかかるため). 変えていなければ元の単位と同じ
    try:
        recipe = (
            read_mapping(run_dir / RECIPE_FILE)[0] or used_recipe(run_dir)
        )
        found = None if not recipe else exported_unit(
            recipe, [str(row.get("column")) for row in rows]
        )
    except Exception as error:
        log_caught(error, "ずれを数えた値の単位を読めません")
        found = None

    return found


def exported_unit(recipe: dict[str, Any], names: list[str]) -> str:
    """
    書き出したデータセットの目的変数の単位の, 画面に出す名前を返す関数

    Parameters
    ----------
    recipe: dict[str, Any]
        ML-EDA のレシピ
    names: list[str]
        正解の列の名前 (空ならレシピから求める)

    Returns
    ----------
    unit: str
        「対数変換をかけた後の単位」など (単位を変えていなければ「元の
        単位」)
    """
    steps, target = recipe.get("steps") or [], recipe.get("target")
    columns = names or lead_labels(steps, target) or (
        recipe.get("targets") or [target]
    )
    # 正解の列が複数なら, どれかにかけた手順を全て並べる
    changes = dict.fromkeys(
        op for name in columns for op in unit_steps(recipe, name)
    )
    unit = (
        f"{'、'.join(STEP_NAMES[op] for op in changes)}をかけた後の単位"
        if changes else ORIGINAL_UNIT
    )

    return unit


def unit_steps(recipe: dict[str, Any], name: str) -> list[str]:
    """
    正解の列の値の単位を変えた手順を, かけた順に返す関数

    学習のスクリプトが元の単位に戻す手順 (ML-Quest の雛形の unit_changes) と
    同じ決め方. 雛形の中の関数で読み込めないので, 写して持つ (ずれは
    tests/test_value_units.py で分かる)

    Parameters
    ----------
    recipe: dict[str, Any]
        ML-EDA のレシピ
    name: str
        正解の列

    Returns
    ----------
    changes: list[str]
        手順の名前 (log など)
    """
    # 1〜N 期先の正解の列は, 先へずらす手順までは元の目的の列
    column = name if name in (recipe.get("targets") or []) else (
        recipe.get("target") or name
    )
    changes: list[str] = []
    for step in recipe.get("steps") or []:
        state = step.get("state") or {}
        if step["op"] == "lead":
            column = name
        elif step["op"] == "condition" and column == (
            step.get("name") or step.get("column")
        ):
            # 値を作り直すので, 前の単位は残らない
            changes = []
        elif step["op"] in SCALE_STEPS:
            # 対数は値を学ばないので, かけた列の名前だけが残る
            touched = state.get("values") if step["op"] != "log" else (
                state.get("columns") or step.get("columns")
            )
            touched = [touched] if isinstance(touched, str) else touched
            changes += [step["op"]] if column in (touched or []) else []

    return changes
