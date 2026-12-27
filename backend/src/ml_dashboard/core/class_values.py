"""
番号に変えて学習した実験のクラスを, データに書いてある値で読む

前処理でクラスを番号に変えると (ML-EDA の手順 label_encode), 判定の表
(evaluations/trivial_<分割>.json) の相手の答えは番号になる. 問題の答えは
データに書いてある値なので, 番号のまま比べると, 値が 1 と 2 のデータなどで
相手の名前が逆になる. 表のファイルは推論の段階が番号のまま読むので
書き換えず, 画面に返す評価だけを書き換える

問題の答えを番号として読む学習のスクリプトもある. 値が 1 と 2 のデータで
1 と答えると, 番号の 1 (値の 2) を当たりとして数えるので, 数えた値を画面で
知らせる
"""

import re
from pathlib import Path
from typing import Any, NamedTuple, Optional

from ml_eda import STEP_NAMES

from ml_dashboard.core.briefs import (
    OUTCOMES_PREFIX,
    TRIVIAL_PREFIX,
    class_text,
    count_of,
    part_of,
    pick,
    problem_words,
)
from ml_dashboard.core.dataset_digest import DATASET_FILE, hash_file
from ml_dashboard.core.models import ClassChoice, ClassNote, Evaluation
from ml_dashboard.core.run_inputs import RECIPE_FILE, read_mapping
from ml_dashboard.core.runs import read_source
from ml_dashboard.unexpected import log_caught

# 数の目盛りを変える手順
SCALE_STEPS = ("standardize", "minmax", "log")

# 目的の列の値を書き換え, クラスの名前を変える手順. ML-Inference の
# class_labels と同じ並びで, 読み込むと PyTorch まで読み込むので写して持つ
# (ずれは tests/test_class_values.py で分かる)
LABEL_STEPS = ("condition", "cast", "normalize_text", "label_encode", "clip",
               *SCALE_STEPS)

# 推論パッケージの説明 (ML-Inference の仕様). 意思決定の当たりのクラスを,
# 番号に変えて学習した実験では番号で持つ
BUNDLE_FILE = Path("inference") / "inference.yaml"

# クラスの名前の入る相手の名前 (ML-Quest の雛形の判定の表の書き方).
# 一番多いクラスを返す相手と, 学習用の割合を返す相手の, クラスごとの割合
CONSTANT_NAME = re.compile(r"常に「(.+)」を返すモデル")
SHARE_NAME = re.compile(r"常に学習用の割合 \(.+\) を返すモデル")
SHARE_CLASS = re.compile(r"(?<=[(、])(\d+(?:\.0)?)(?= \d+\.\d%)")


class WrittenRun(NamedTuple):
    # データに書いてある値で読んだ実験. problem は当たりのクラスを, 数えた
    # クラスにした問題の設定, note は数えたクラスが問題の答えと違うときの
    # 知らせ (同じか, 分からなければ None)
    problem: Optional[dict[str, Any]]
    evaluations: list[Evaluation]
    note: Optional[ClassNote]


def read_class_values(
    run_dir: Path, evaluations: list[Evaluation]
) -> Optional[dict[str, str]]:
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
    values: Optional[dict[str, str]]
        番号の文字から, 番号に変える前の値 (番号に変えていなければ空).
        学習に使った前処理のレシピが分からないか, 番号を元の値に戻せな
        ければ None. 予期しないエラーでも None (補助の情報なので画面を
        止めない)
    """
    if not any(
        class_text(row.get("trivial_answer")).isdigit()
        for evaluation in evaluations
        if evaluation.name.startswith(TRIVIAL_PREFIX)
        for row in evaluation.rows
    ):
        return {}
    try:
        recipe = (
            read_mapping(run_dir / RECIPE_FILE)[0] or used_recipe(run_dir)
        )
        values = class_values(recipe) if recipe else None
    except Exception as error:
        log_caught(error, "クラスの番号ごとの元の値を読めません")
        values = None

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
        レシピ (used_recipe_file が None の場合は None)
    """
    place = used_recipe_file(run_dir)
    recipe = None if place is None else read_mapping(place)[0]

    return recipe


def used_recipe_file(run_dir: Path) -> Optional[Path]:
    """
    実験が学習に使った元のデータセットの, レシピの場所を返す関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    place: Optional[Path]
        レシピの場所. 実験が場所とハッシュ値を記録していない場合と, 書き出し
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
            return folder / RECIPE_FILE.name

    return None


def class_values(recipe: dict[str, Any]) -> Optional[dict[str, str]]:
    """
    前処理のレシピから, クラスの番号ごとの元の値を求める関数

    Parameters
    ----------
    recipe: dict[str, Any]
        ML-EDA のレシピ

    Returns
    ----------
    values: Optional[dict[str, str]]
        番号の文字から, 番号に変える前の値. 分類でないか, 目的の列を番号に
        変えていなければ空. 番号を元の値に戻せなければ None
    """
    # 目的の列を書き換えた手順を, 後ろから順に戻す. 型の変換, 表記のゆれ,
    # 外れ値を丸める手順は番号を変えない (0 が 0.0 になるだけで, class_text
    # でそろう)
    values: dict[str, str] = {}
    target, steps = recipe.get("target"), recipe.get("steps")
    if recipe.get("task") != "classification" or not isinstance(steps, list):
        return values
    for step in reversed(steps):
        if not isinstance(step, dict) or not changes_target(step, target):
            continue
        # 条件の手順は値を作り替える. 作った値が数なら, データに書いてある
        # 同じ数と違う行を指すことがある
        if step["op"] == "condition":
            made = (step.get("positive", 1), step.get("negative", 0))
            numbered = any(class_text(value).isdigit() for value in made)
            return None if numbered else values or None
        # 目盛りを変えると, 番号と元の値の並びがずれる (3 つのクラスの番号
        # 0, 1, 2 は, 最小と最大でそろえると 0, 0.5, 1)
        if step["op"] in SCALE_STEPS:
            return None
        if step["op"] != "label_encode":
            continue
        categories = step["state"].get("categories")
        if not isinstance(categories, dict):
            return None
        written = {
            str(number): str(value)
            for number, value in enumerate(categories.get(target) or [])
        }
        values = {
            number: written.get(class_text(value), value)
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
        問題の答え (class_text の文字. 無ければ None)
    values: dict[str, str]
        read_class_values の値

    Returns
    ----------
    written: Optional[str]
        答えと同じ値. データに無い答えだけは, 番号として読んだ値 (番号に
        変えた後の番号で答えた問題もあるため)
    """
    if positive is None:
        return None
    written = values.get(positive, positive)
    for value in values.values():
        if class_text(value) == positive:
            written = value

    return written


def written_evaluation(
    evaluation: Evaluation, values: Optional[dict[str, str]]
) -> Evaluation:
    """
    判定の表の, いつも同じ答えを返す相手の答えと名前を, データに書いてある
    値にする関数

    Parameters
    ----------
    evaluation: Evaluation
        実験の評価
    values: Optional[dict[str, str]]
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
        if class_text(answer) in values:
            changed["trivial_answer"] = values[class_text(answer)]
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
        answer = values.get(class_text(constant[1]), constant[1])
        written = f"常に「{answer}」を返すモデル"
    elif SHARE_NAME.fullmatch(name) is not None:
        written = SHARE_CLASS.sub(
            lambda found: values.get(class_text(found[1]), found[1]), name
        )

    return written


def written_run(
    run_dir: Path, problem: Optional[dict[str, Any]],
    evaluations: list[Evaluation]
) -> WrittenRun:
    """
    実験の問題の答えと評価のクラスを, データに書いてある値にする関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    problem: Optional[dict[str, Any]]
        実験にコピーした問題の設定 (無ければ None)
    evaluations: list[Evaluation]
        実験の評価

    Returns
    ----------
    run: WrittenRun
        問題の設定, 評価, 知らせ. 番号に変えていない実験はそのまま. 当たりの
        クラスは, 学習のスクリプトが数えたクラスにする (判定と要点の文が,
        数えた数と同じクラスのことを言うため). 予期しないエラーでもそのまま
        (補助の情報なので画面を止めない)
    """
    run = WrittenRun(problem, evaluations, None)
    values = read_class_values(run_dir, evaluations)
    if not values:
        return run
    try:
        found = [written_evaluation(item, values) for item in evaluations]
        run = WrittenRun(problem, found, None)
        answer = problem_words(problem)["positive"] if problem else None
        if problem is None or answer is None or not part_of(problem):
            return run
        written = written_positive(answer, values)
        positive = counted_class(run_dir, answer, found, values) or written
        run = WrittenRun(
            with_positive(problem, positive),
            [written_outcomes(item, answer, positive) for item in found],
            None if positive is None or positive == written
            else class_note(answer, positive, problem, values)
        )
    except Exception as error:
        log_caught(error, "当たりとして数えたクラスを読めません")

    return run


def counted_class(
    run_dir: Path, answer: str, evaluations: list[Evaluation],
    values: dict[str, str]
) -> Optional[str]:
    """
    学習のスクリプトが当たりとして数えたクラスを, データに書いてある値で
    返す関数

    問題の答えが, 値として読むか番号として読むかで違うクラスになるときは,
    推論パッケージの当たりのクラスと, 見逃しと空振りの表の数の両方を見る.
    間違った知らせを出さないように, 2 つが食い違えば分からないものとする

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    answer: str
        問題の当たりのクラスの答え (class_text の文字)
    evaluations: list[Evaluation]
        実験の評価 (written_evaluation を通したもの)
    values: dict[str, str]
        read_class_values の値

    Returns
    ----------
    counted: Optional[str]
        数えたクラスの値 (分からなければ None)
    """
    written = written_positive(answer, values)
    other = values.get(answer, written)
    if written is None or other is None or other == written:
        return written
    found = {
        bundle_class(run_dir, values),
        outcomes_class(evaluations, written, other)
        if len(values) == 2 else None,
    } - {None}
    for name in (written, other):
        if found == {name}:
            return name

    return None


def listed_class(
    run_dir: Path, evaluations: list[Evaluation],
    values: Optional[dict[str, str]]
) -> Optional[str]:
    """
    実験の一覧と比較の画面に出す, 当たりとして数えたクラスを返す関数

    問題の答えは, 学習のスクリプトが見逃しと空振りの表に書いたものを使う
    (一覧では問題の設定を読まないため)

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    evaluations: list[Evaluation]
        実験の評価 (written_evaluation を通したもの)
    values: Optional[dict[str, str]]
        read_class_values の値

    Returns
    ----------
    counted: Optional[str]
        数えたクラスの値. 実験どうしで比べるので class_text の文字にする
        (見逃しと空振りの表が無いか, 分からなければ None. 予期しない
        エラーでも None)
    """
    if values is None:
        return None
    try:
        table = pick(evaluations, OUTCOMES_PREFIX)
        answer = table.rows[0].get("positive") if table else None
        counted = counted_class(
            run_dir, class_text(answer), evaluations, values
        ) if answer is not None else None
        counted = None if counted is None else class_text(counted)
    except Exception as error:
        log_caught(error, "当たりとして数えたクラスを読めません")
        counted = None

    return counted


def bundle_class(run_dir: Path, values: dict[str, str]) -> Optional[str]:
    """
    推論パッケージの意思決定の当たりのクラスを, データに書いてある値で返す
    関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    values: dict[str, str]
        read_class_values の値

    Returns
    ----------
    written: Optional[str]
        当たりのクラスの値 (推論パッケージが無いか, 行動を決めない問題なら
        None)
    """
    bundle = read_mapping(run_dir / BUNDLE_FILE)[0] or {}
    decision = bundle.get("decision")
    number = decision.get("positive") if isinstance(decision, dict) else None
    written = values.get(class_text(number))

    return written


def outcomes_class(
    evaluations: list[Evaluation], written: str, other: str
) -> Optional[str]:
    """
    2 クラスの見逃しと空振りの表が, どちらのクラスを当たりとして数えたかを,
    判定の表の行の数と照らして返す関数

    Parameters
    ----------
    evaluations: list[Evaluation]
        実験の評価 (written_evaluation を通したもの)
    written: str
        問題の当たりのクラスの値
    other: str
        もう 1 つのクラスの値

    Returns
    ----------
    counted: Optional[str]
        数えたクラスの値. 同じ分割の 2 つの表がそろわないか, 2 つのクラスが
        同じ数で見分けられなければ None
    """
    names = {class_text(name): name for name in (written, other)}
    for split in ("test", "valid"):
        outcomes = pick(evaluations, OUTCOMES_PREFIX, (split,))
        trivial = pick(evaluations, TRIVIAL_PREFIX, (split,))
        if outcomes is None or trivial is None:
            continue
        # いつも同じクラスを返す相手が当てた数は, そのクラスの行の数
        row, table = trivial.rows[0], outcomes.rows[0]
        rows, right = count_of(row, "rows"), count_of(row, "trivial_correct")
        hit, miss = count_of(table, "hit"), count_of(table, "miss")
        always = names.get(class_text(row.get("trivial_answer")))
        if (
            rows is None or right is None or hit is None or miss is None
            or count_of(table, "rows") != rows or 2 * right == rows
            or always is None
        ):
            continue
        rest = written if always == other else other
        counted = {right: always, rows - right: rest}.get(hit + miss)
        return counted

    return None


def with_positive(
    problem: dict[str, Any], positive: Optional[str]
) -> dict[str, Any]:
    """
    問題の設定の当たりのクラスを替えた写しを返す関数

    Parameters
    ----------
    problem: dict[str, Any]
        実験にコピーした問題の設定 (段が 1 つのコピー)
    positive: Optional[str]
        当たりのクラス

    Returns
    ----------
    replaced: dict[str, Any]
        問題の設定 (渡した設定は書き換えない)
    """
    part = {**part_of(problem), "positive": positive}
    replaced = {**problem, "ml": {**problem["ml"], "parts": [part]}}

    return replaced


def written_outcomes(
    evaluation: Evaluation, answer: str, positive: Optional[str]
) -> Evaluation:
    """
    見逃しと空振りの表の当たりのクラスを, 数えたクラスの値にする関数

    Parameters
    ----------
    evaluation: Evaluation
        実験の評価
    answer: str
        問題の当たりのクラスの答え (表に書いてあるクラス)
    positive: Optional[str]
        数えたクラスの値

    Returns
    ----------
    evaluation: Evaluation
        列 positive と説明の文のクラスを替えた評価. 見逃しと空振りの表で
        ないか, 問題の答えと違うクラスの表はそのまま
    """
    if not evaluation.name.startswith(OUTCOMES_PREFIX) or any(
        class_text(row.get("positive")) != answer for row in evaluation.rows
    ):
        return evaluation
    description = evaluation.description
    found = evaluation.model_copy(update={
        "rows": [{**row, "positive": positive} for row in evaluation.rows],
        "description": description.replace(
            f"当たりのクラス ({answer})", f"当たりのクラス ({positive})"
        ) if description else description,
    })

    return found


def class_note(
    answer: str, counted: str, problem: dict[str, Any],
    values: dict[str, str]
) -> ClassNote:
    """
    問題の答えと違うクラスを当たりとして数えたことの知らせを作る関数

    どちらのクラスを当たりにしたいのかは分からない (番号に合わせて答え
    直した人もいる) ので, 間違いとは言い切らず, クラスごとに次にすることを
    書く. 数えたクラスのほうも問題の答えを直す. 答えを値として読む学習の
    スクリプトに替わると, 当たりが黙って答えのクラスに変わるため

    Parameters
    ----------
    answer: str
        問題の当たりのクラスの答え
    counted: str
        数えたクラスの値
    problem: dict[str, Any]
        実験にコピーした問題の設定
    values: dict[str, str]
        read_class_values の値

    Returns
    ----------
    note: ClassNote
        見出し, 起きたこと, 当たりにしたいクラスごとの次にすること
    """
    target = part_of(problem).get("target")
    column = target.get("column") if isinstance(target, dict) else None
    place = f"列 {column} " if column else "目的変数"
    step = STEP_NAMES["label_encode"]
    number = next(
        key for key, value in values.items() if class_text(value) == answer
    )
    remove = f"「{step}」の手順から{place}を外し、データセットを書き出し直して"
    note = ClassNote(
        title=f"この実験は「{counted}」を当たりとして数えています",
        reason=f"問題の設定の当たりのクラスは「{answer}」です。前処理の"
        f"「{step}」は、{place}の「{answer}」を番号の {number} に、"
        f"「{counted}」を番号の {answer} に変えています。学習のスクリプトは"
        f"答えの「{answer}」を番号の {answer} と読んだので、「{counted}」を"
        "当たりとして数えました。",
        choices=[
            ClassChoice(
                title=f"「{answer}」を当たりにしたい場合",
                text="この実験の数は使わないでください。データの分析の段階で"
                f"{remove}から、もう一度学習してください。"
            ),
            ClassChoice(
                title=f"「{counted}」を当たりにしたい場合",
                text="この実験の数は合っています。ただし問題の答えは"
                f"「{answer}」のままなので、次からの学習では「{answer}」を"
                "数えることがあります。学習する前に、問題の設定の段階で当たりの"
                f"クラスを「{counted}」に直し、学習のプロジェクトを書き出し直して"
                f"ください。データの分析の段階では{remove}ください。"
            ),
        ]
    )

    return note
