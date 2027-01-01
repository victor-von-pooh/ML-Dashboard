"""
回帰と予測などの実験の, 目的変数の値の単位を読む

目的変数に対数などをかけたデータセットで学習すると, 検証用の値と学習曲線は
かけた後の値で数える. テスト用のずれは, 今の学習のスクリプト (ML-Quest の
テンプレート) なら値を元の単位に戻してから数え, 列ごとのずれの表に目印
(value_unit の
列) を書く. 前のスクリプトは書き出したデータセットの値のまま数えていた.
単位の違う値を並べて比べると, 対数で数えた小さい数の実験が良く見えるので,
どの単位で数えたかを画面で見分けられるようにする
"""

import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple, Optional

from ml_eda import STEP_NAMES
from ml_eda.pipeline import lead_labels
from ml_quest import ORIGINAL_UNIT, REBUILT_UNIT, target_error_unit

from ml_dashboard.core.briefs import (
    MEAN_RIVALS,
    TARGET_ERRORS_PREFIX,
    TRIVIAL_PREFIX,
    pick,
    problem_words,
    read_run_problem,
)
from ml_dashboard.core.class_values import SCALE_STEPS, used_recipe_file
from ml_dashboard.core.models import Evaluation, TargetKind, ValueUnit
from ml_dashboard.core.run_inputs import RECIPE_FILE, read_mapping
from ml_dashboard.unexpected import log_caught

# 目的変数にかけても値の単位が変わらない手順. ここにも SCALE_STEPS にも無い
# 手順は, 値を作り直したとみなす. ML-Quest のテンプレートと同じ決まりで,
# テンプレートの中に
# 書いてあって読み込めないので写して持つ (ずれは tests/test_value_units.py
# で分かる)
SAME_UNIT_STEPS = (
    "aggregate_rows", "fill_dates", "drop_columns", "drop_missing",
    "drop_duplicates", "normalize_text", "filter_rows", "cast", "impute",
    "clip", "one_hot", "datetime_parts", "lag", "neighbor_rows"
)

# 目的変数がクラスか目印で, 値の単位の無い課題 (ML-EDA のレシピの task)
CLASS_TASKS = ("classification", "anomaly")

# 課題を決めずに書き出したレシピの task
NO_TASK = "none"

# 決まった数を引いてから, 決まった数で割るだけの手順と, 割る数の名前.
# 手順が 1 種類でなければ MIXED_SCALE
LINEAR_STEPS = {"standardize": "標準偏差", "minmax": "最大値と最小値の差"}
MIXED_SCALE = "割る数"

# レシピから読んだ単位をキャッシュする数の上限
MAX_RECIPES = 1000

ORIGINAL = ValueUnit(name=ORIGINAL_UNIT, key=ORIGINAL_UNIT)

# 手順と, その手順をかけたときの正解の列の名前の組
TargetStep = tuple[dict[str, Any], str]


class RecipeUnits(NamedTuple):
    # レシピから読んだ目的変数の単位. exported は書き出したデータセットの値,
    # restored は, 戻せる手順 (対数など) を元に戻した値の単位. kind は
    # レシピに書いてある課題で決まる種類 (書いてなければ None), encoded は
    # 目的変数をラベルエンコードで番号に変えたか
    exported: ValueUnit
    restored: ValueUnit
    kind: Optional[TargetKind]
    encoded: bool


def read_target(
    run_dir: Path
) -> tuple[Optional[TargetKind], Optional[ValueUnit]]:
    """
    実験の目的変数の種類と, 検証用の値と学習曲線を数えた値の単位を返す関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    kind: Optional[TargetKind]
        目的変数の種類. 前処理のレシピの課題, 実験の問題の設定の課題の順に
        見る. どちらも分からなければ, ラベルエンコードで番号に変えた目的
        変数はクラスとし, 他は None
    unit: Optional[ValueUnit]
        単位. 課題からクラスと分かる実験と, 学習に使った前処理のレシピが
        分からない実験は None
    """
    units = read_recipe_units(run_dir)
    kind = None if units is None else units.kind
    if kind is None:
        problem = read_run_problem(run_dir)
        kind = kind_of(problem_words(problem)["task"] if problem else None)
    if kind == "class" or units is None:
        return kind, None
    if kind is None and units.encoded:
        kind = "class"

    return kind, units.exported


def kind_of(task: Optional[str]) -> Optional[TargetKind]:
    """
    課題から, 目的変数の種類を返す関数

    Parameters
    ----------
    task: Optional[str]
        ML-EDA のレシピか問題の設定の課題

    Returns
    ----------
    kind: Optional[TargetKind]
        目的変数の種類 (課題が決まっていなければ None)
    """
    if task in (None, NO_TASK):
        return None
    kind: TargetKind = "class" if task in CLASS_TASKS else "value"

    return kind


def read_value_unit(
    run_dir: Path, evaluations: list[Evaluation]
) -> Optional[ValueUnit]:
    """
    実験の, 評価の表のずれを数えた値の単位を返す関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    evaluations: list[Evaluation]
        実験の評価

    Returns
    ----------
    unit: Optional[ValueUnit]
        単位. 回帰と予測でない実験と, 目印が無くて前処理のレシピも分から
        ない実験は None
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

    # 元の単位の目印がある実験は, レシピを読まずに決まる
    mark = target_error_unit(table.rows if table else [])
    if mark == ORIGINAL_UNIT:
        return ORIGINAL
    units = read_recipe_units(run_dir)
    if mark == REBUILT_UNIT:
        unit = ValueUnit(name=REBUILT_UNIT, key=REBUILT_UNIT)
        unit = unit if units is None else units.restored
        return unit
    found = None if units is None else units.exported

    return found


def read_recipe_units(run_dir: Path) -> Optional[RecipeUnits]:
    """
    実験が学習に使った前処理のレシピから, 目的変数の単位を読む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    units: Optional[RecipeUnits]
        単位. 目的変数が無いか, レシピが分からなければ None. 予期しない
        エラーでも None (補助の情報なので画面を止めない)
    """
    try:
        copied = run_dir / RECIPE_FILE
        place = copied if copied.is_file() else used_recipe_file(run_dir)
        if place is None:
            return None
        info = place.stat()
        units = recipe_units(place, info.st_ino, info.st_mtime_ns)
    except Exception as error:
        log_caught(error, "目的変数の値の単位を読めません")
        units = None

    return units


@lru_cache(maxsize=MAX_RECIPES)
def recipe_units(
    place: Path, inode: int, changed: int
) -> Optional[RecipeUnits]:
    """
    前処理のレシピのファイルから, 目的変数の単位を求める関数

    一覧は開いている間に何度も読み直し, 列の多いレシピは読むのに時間が
    かかるので, 結果をキャッシュする

    Parameters
    ----------
    place: Path
        レシピの場所
    inode: int
        ファイルの番号 (changed と合わせて, 書き換えたら読み直すための
        目印)
    changed: int
        更新の時刻 (ナノ秒)

    Returns
    ----------
    units: Optional[RecipeUnits]
        単位 (目的変数が無いか, レシピを読めなければ None)
    """
    recipe = read_mapping(place)[0] or {}
    target = recipe.get("target")
    names = lead_labels(recipe.get("steps") or [], target) or (
        recipe.get("targets") or ([target] if target else [])
    )
    if not names:
        return None

    # 前の値に戻せない手順までを, その後の戻せる手順と分ける
    steps = {name: value_steps(recipe, name) for name in names}
    rebuilt = {
        name: found[:max((
            number for number, (step, _) in enumerate(found, 1)
            if step["op"] not in SCALE_STEPS
        ), default=0)]
        for name, found in steps.items()
    }
    units = RecipeUnits(
        exported=unit_of(steps, rebuilt), restored=unit_of(rebuilt, rebuilt),
        kind=kind_of(recipe.get("task")), encoded=any(
            found[-1][0]["op"] == "label_encode"
            for found in steps.values() if found
        )
    )

    return units


def value_steps(recipe: dict[str, Any], name: str) -> list[TargetStep]:
    """
    正解の列の値の単位を変えたか, 値を作り直した手順を, かけた順に返す関数

    ML-Quest のテンプレートの value_steps と同じ決まり

    Parameters
    ----------
    recipe: dict[str, Any]
        ML-EDA のレシピ
    name: str
        正解の列

    Returns
    ----------
    steps: list[TargetStep]
        手順と, その手順をかけたときの列の名前の組
    """
    # 1〜N 期先の正解の列は, 先へずらす手順までは元の目的の列
    column = name if name in (recipe.get("targets") or []) else (
        recipe.get("target") or name
    )
    steps: list[TargetStep] = []
    for step in recipe.get("steps") or []:
        state = step.get("state") or {}
        if step["op"] == "lead":
            column = name
            continue
        if step["op"] in SAME_UNIT_STEPS:
            continue
        if step["op"] == "condition":
            touched = step.get("name") or step.get("column")
        elif step["op"] in ("standardize", "minmax"):
            touched = list(state.get("values") or {})
        else:
            touched = state.get("columns") or step.get("columns") or []
        if column in ([touched] if isinstance(touched, str) else touched):
            steps.append((step, column))

    return steps


def unit_of(
    steps: dict[str, list[TargetStep]], rebuilt: dict[str, list[TargetStep]]
) -> ValueUnit:
    """
    正解の列にかけた手順から, 単位の名前と, 同じ単位かを比べる値を作る関数

    Parameters
    ----------
    steps: dict[str, list[TargetStep]]
        正解の列ごとの手順 (value_steps)
    rebuilt: dict[str, list[TargetStep]]
        そのうち, 前の値に戻せない手順まで

    Returns
    ----------
    unit: ValueUnit
        単位. 正解の列が複数なら, どれかにかけた手順を全て名前に並べる

    Raises
    ----------
    ValueError
        割る数が正の有限の数でない場合
    """
    if not any(steps.values()):
        return ORIGINAL
    names = "、".join(dict.fromkeys(
        STEP_NAMES[step["op"]] for name, found in steps.items()
        for step, _ in found[len(rebuilt[name]):]
    ))
    if not names:
        text = REBUILT_UNIT
    elif any(rebuilt.values()):
        text = f"前処理で作り直した値に{names}をかけた後の単位"
    else:
        text = f"{names}をかけた後の単位"

    # 最後にかけた標準化などは, 割る数を手順と分けて返す. 行が少し違うだけ
    # の差なら, 画面で同じ単位とみなすため. 引く数はずれの大きさを変えない
    # ので見ない
    marks: dict[str, list[Any]] = {}
    scales = []
    scale_names: set[str] = set()
    for name in sorted(steps):
        found = steps[name]
        start = max((
            number for number, (step, _) in enumerate(found, 1)
            if step["op"] not in LINEAR_STEPS
        ), default=0)
        marks[name] = [step_mark(step, column) for step, column in (
            found[:start]
        )] + [step["op"] for step, _ in found[start:]]
        if start == len(found):
            continue
        scale = math.prod(
            float(step["state"]["values"][column][1])
            for step, column in found[start:]
        )
        if not 0 < scale < math.inf:
            raise ValueError(f"列 {name} を割る数 {scale} を読めません。")
        scales.append(scale)
        scale_names.update(LINEAR_STEPS[step["op"]] for step, _ in (
            found[start:]
        ))

    # 比べる値は, クラスの多いレシピで長くなるのでハッシュ値にする
    key = hashlib.sha256(json.dumps(
        marks, ensure_ascii=False, sort_keys=True, default=str
    ).encode()).hexdigest()[:16]
    unit = ValueUnit(
        name=text, key=key, scales=scales, scale_name=None if not scales
        else scale_names.pop() if len(scale_names) == 1 else MIXED_SCALE
    )

    return unit


def step_mark(step: dict[str, Any], column: str) -> list[Any]:
    """
    同じ手順で同じ単位になるかを比べるための, 手順の中身を返す関数

    Parameters
    ----------
    step: dict[str, Any]
        レシピの手順
    column: str
        手順をかけたときの正解の列

    Returns
    ----------
    mark: list[Any]
        手順の名前か設定と, 正解の列についてデータから決めた値
    """
    state = step.get("state") or {}
    if step["op"] == "log":
        return [step["op"]]
    settings = {
        key: value for key, value in step.items()
        if key not in ("columns", "state")
    }
    learned = {
        key: value[column] for key, value in state.items()
        if isinstance(value, dict) and column in value
    }
    mark = [settings, learned]

    return mark
