"""
番号に変えて学習した実験の, 比べる相手がいつも返す答えを, データに書いて
ある値で読む

前処理でクラスを番号に変えると (ML-EDA の手順 label_encode), 判定の表
(evaluations/trivial_<分割>.json) の相手の答えは番号になる. 問題の答えは
データに書いてある値なので, 番号のまま比べると, 値が 1 と 2 のデータなどで
相手の名前が逆になる. 表のファイルは推論の段階が番号のまま読むので
書き換えず, 画面に返す評価だけを書き換える
"""

import re
from pathlib import Path
from typing import Any, Optional

from ml_dashboard.core.dataset_digest import DATASET_FILE, hash_file
from ml_dashboard.core.models import Evaluation
from ml_dashboard.core.run_inputs import RECIPE_FILE, read_mapping
from ml_dashboard.core.runs import read_source
from ml_dashboard.unexpected import log_caught

# 目的の列の値を書き換え, クラスの名前を変える手順. ML-Inference の
# class_labels と同じ並びで, 読み込むと PyTorch まで読み込むので写して持つ
# (ずれは tests/test_class_values.py で分かる)
LABEL_STEPS = ("condition", "cast", "normalize_text", "label_encode")

# 判定の表の名前の頭
TRIVIAL_PREFIX = "trivial_"

# クラスの名前の入る相手の名前 (ML-Quest の雛形の判定の表の書き方).
# 一番多いクラスを返す相手と, 学習用の割合を返す相手の, クラスごとの割合
CONSTANT_NAME = re.compile(r"常に「(.+)」を返すモデル")
SHARE_NAME = re.compile(r"常に学習用の割合 \(.+\) を返すモデル")
SHARE_CLASS = re.compile(r"(?<=[(、])(\d+)(?= \d+\.\d%)")


def read_class_values(
    run_dir: Path, evaluations: list[Evaluation]
) -> dict[str, str]:
    """
    実験のクラスの番号ごとの, データに書いてある値を読む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    evaluations: list[Evaluation]
        実験の評価 (判定の表の相手の答えに番号があるときだけレシピを読む.
        列の多いレシピは読むのに時間がかかるため)

    Returns
    ----------
    values: dict[str, str]
        番号の文字から, 番号に変える前の値 (番号に変えていないか, 学習に
        使った前処理のレシピが分からなければ空). 予期しないエラーでも空
        (補助の情報なので画面を止めない)
    """
    if not any(
        str(row.get("trivial_answer")).isdigit()
        for evaluation in evaluations
        if evaluation.name.startswith(TRIVIAL_PREFIX)
        for row in evaluation.rows
    ):
        return {}
    try:
        recipe = (
            read_mapping(run_dir / RECIPE_FILE)[0] or used_recipe(run_dir)
        )
        values = class_values(recipe) if recipe else {}
    except Exception as error:
        log_caught(error, "クラスの番号ごとの元の値を読めません")
        values = {}

    return values


def used_recipe(run_dir: Path) -> Optional[dict[str, Any]]:
    """
    推論パッケージの無い実験が学習に使ったレシピを, 元のデータセットから
    読む関数

    評価を書いた後に推論パッケージを作れずに終わった実験は, レシピの
    コピーを持たないため

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    recipe: Optional[dict[str, Any]]
        レシピ. 実験が場所とハッシュ値を記録していない場合と, 書き出し
        直してハッシュ値が変わった場合は None
    """
    source = read_source(run_dir)
    mark = source.dataset if source is not None else None
    if mark is None or mark.path is None or mark.sha256 is None:
        return None

    # 場所はプロジェクトからの相対パス. 出力先の深さは config で変わるので,
    # 上のディレクトリを順に見て, ハッシュ値の合うものだけを使う
    for parent in run_dir.parents:
        folder = parent / mark.path
        if hash_file(folder / DATASET_FILE)[0] == mark.sha256:
            return read_mapping(folder / RECIPE_FILE.name)[0]

    return None


def class_values(recipe: dict[str, Any]) -> dict[str, str]:
    """
    前処理のレシピから, クラスの番号ごとの元の値を求める関数

    Parameters
    ----------
    recipe: dict[str, Any]
        ML-EDA のレシピ

    Returns
    ----------
    values: dict[str, str]
        番号の文字から, 番号に変える前の値. 分類でないか, 目的の列を番号に
        変えていないか, 番号に変えた後に別の手順で書き換えていれば空
    """
    # 目的の列を書き換えた手順を, 後ろから番号に変える手順の間だけ戻す
    values: dict[str, str] = {}
    target, steps = recipe.get("target"), recipe.get("steps")
    if recipe.get("task") != "classification" or not isinstance(steps, list):
        return values
    for step in reversed(steps):
        if not isinstance(step, dict) or not changes_target(step, target):
            continue
        state = step.get("state")
        categories = (
            state.get("categories") if isinstance(state, dict) else None
        )
        if step["op"] != "label_encode" or not isinstance(categories, dict):
            break
        written = {
            str(number): str(value)
            for number, value in enumerate(categories.get(target) or [])
        }
        values = {
            number: written.get(value, value)
            for number, value in values.items()
        } or written

    return values


def changes_target(step: dict[str, Any], target: Any) -> bool:
    """
    前処理の手順が, 目的の列の値を書き換えたかを返す関数

    Parameters
    ----------
    step: dict[str, Any]
        レシピの手順
    target: Any
        目的の列の名前

    Returns
    ----------
    changed: bool
        LABEL_STEPS の手順で, 目的の列にかけていれば True
    """
    if step.get("op") not in LABEL_STEPS:
        return False
    # condition は別の名前の列に書く手順にもなる
    if step["op"] == "condition":
        return step.get("name") in (None, "", target) and (
            step.get("column") == target
        )
    state = step.get("state")
    columns = state.get("columns") if isinstance(state, dict) else None
    changed = isinstance(columns, list) and target in columns

    return changed


def written_positive(
    positive: Optional[str], values: dict[str, str]
) -> Optional[str]:
    """
    問題の当たりのクラスの答えを, データに書いてある値で返す関数

    Parameters
    ----------
    positive: Optional[str]
        問題の答え (無ければ None)
    values: dict[str, str]
        read_class_values の値

    Returns
    ----------
    written: Optional[str]
        答えのままの値. データに無い答えだけは, 番号として読んだ値
        (番号に変えた後の番号で答えた問題もあるため)
    """
    if positive is None or positive in values.values():
        return positive
    written = values.get(positive, positive)

    return written


def written_evaluation(
    evaluation: Evaluation, values: dict[str, str]
) -> Evaluation:
    """
    判定の表の, いつも同じ答えを返す相手の答えと名前を, データに書いてある
    値にする関数

    Parameters
    ----------
    evaluation: Evaluation
        実験の評価
    values: dict[str, str]
        read_class_values の値

    Returns
    ----------
    evaluation: Evaluation
        相手の答え (trivial_answer) と名前 (trivial_name) の番号を元の値に
        した評価. 判定の表でない評価と, 番号に変えていない実験の評価は
        そのまま
    """
    if not values or not evaluation.name.startswith(TRIVIAL_PREFIX):
        return evaluation
    rows = []
    for row in evaluation.rows:
        changed = {}
        answer, name = row.get("trivial_answer"), row.get("trivial_name")
        if str(answer) in values:
            changed["trivial_answer"] = values[str(answer)]
        # 今のやり方などの名前は, ユーザーが付けたものなので変えない
        # (種類の無い古い行は, 名前の書き方だけで見分ける)
        if isinstance(name, str) and row.get("trivial_kind") in (
            None, "constant"
        ):
            changed["trivial_name"] = written_name(name, values)
        rows.append({**row, **changed})
    found = evaluation.model_copy(update={"rows": rows})

    return found


def written_name(name: str, values: dict[str, str]) -> str:
    """
    いつも同じ答えを返す相手の名前の番号を, データに書いてある値にする関数

    Parameters
    ----------
    name: str
        相手の名前 (「常に「0」を返すモデル」など)
    values: dict[str, str]
        read_class_values の値

    Returns
    ----------
    written: str
        「常に「継続」を返すモデル」のような名前 (番号の無い名前はそのまま)
    """
    written = name
    constant = CONSTANT_NAME.fullmatch(name)
    if constant is not None:
        answer = values.get(constant[1], constant[1])
        written = f"常に「{answer}」を返すモデル"
    elif SHARE_NAME.fullmatch(name) is not None:
        written = SHARE_CLASS.sub(
            lambda found: values.get(found[1], found[1]), name
        )

    return written
