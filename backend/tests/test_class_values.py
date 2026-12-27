import hashlib
import json
from pathlib import Path
from typing import Any, Optional

import pytest
import yaml
from fastapi.testclient import TestClient
from ml_inference.class_labels import LABEL_STEPS as INFERENCE_LABEL_STEPS
from ml_quest.skeleton import CLASSIFICATION_METRIC_ROWS
from test_briefs import umbrella_problem, write_problem
from test_evaluation_summary import write_evaluation

from ml_dashboard.core import class_values as module
from ml_dashboard.core.class_values import (
    LABEL_STEPS,
    class_values,
    read_class_values,
    written_evaluation,
    written_name,
    written_run,
)
from ml_dashboard.core.evaluation_summary import summarize_evaluations
from ml_dashboard.core.models import ClassNote, Evaluation
from ml_dashboard.core.results import read_evaluations

from test_api import register

# 番号に変えて学習した実験
RUN = "demo/2026-11-08/10-00-00"

# 目的の列と, それを番号に変える手順. 1 と 2 は, 番号の 1 と値の 1 が違う
# クラスを指す
TARGET = "umbrella"
ENCODE = {
    "op": "label_encode", "columns": [TARGET],
    "state": {"columns": [TARGET], "categories": {TARGET: ["1", "2"]}},
}


def recipe_of(*steps: Any, task: str = "classification") -> dict[str, Any]:
    """
    目的の列が TARGET の前処理のレシピを作る関数

    Parameters
    ----------
    steps: Any
        手順
    task: str = "classification"
        タスク

    Returns
    ----------
    recipe: dict[str, Any]
        ML-EDA のレシピ
    """
    recipe = {
        "format_version": 1, "target": TARGET, "task": task,
        "steps": list(steps),
    }

    return recipe


def cast_step(to: str) -> dict[str, Any]:
    """
    目的の列の型を変える手順を作る関数

    Parameters
    ----------
    to: str
        変えた後の型

    Returns
    ----------
    step: dict[str, Any]
        レシピの手順
    """
    step = {
        "op": "cast", "columns": [TARGET], "to": to,
        "state": {"columns": [TARGET]},
    }

    return step


def encoded_recipe(values: list[str]) -> dict[str, Any]:
    """
    目的の列を番号に変えるレシピを作る関数

    Parameters
    ----------
    values: list[str]
        番号の順の元の値

    Returns
    ----------
    recipe: dict[str, Any]
        ML-EDA のレシピ
    """
    recipe = recipe_of({**ENCODE, "state": {
        "columns": [TARGET], "categories": {TARGET: values}
    }})

    return recipe


def write_recipe(folder: Path, recipe: dict[str, Any]) -> None:
    """
    データセットのディレクトリにレシピを書く関数

    Parameters
    ----------
    folder: Path
        データセットのディレクトリ
    recipe: dict[str, Any]
        ML-EDA のレシピ

    Returns
    ----------
    None
    """
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "recipe.yaml").write_text(
        yaml.safe_dump(recipe, allow_unicode=True), encoding="utf-8"
    )


def write_trivial(run_dir: Path, answer: str) -> None:
    """
    いつも同じクラスを答える相手と比べた判定の表を書く関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    answer: str
        相手がいつも返す答え (データセットのクラス)

    Returns
    ----------
    None
    """
    # 判定に使う行と, 問題の設定で選んだ指標の行 (今のやり方の名前は, 番号の
    # 入った名前でもユーザーが付けたもの)
    empty = {"trivial_answer": None, "trivial_name": None, "metric": None}
    chosen = {
        "rows": 100, "metric": "accuracy", "metric_name": "accuracy",
        "column": TARGET, "value": 0.9, "diff_sd": 0.4,
    }
    write_evaluation(run_dir, "trivial_test", [
        {**dict.fromkeys(chosen), **empty, "rows": 100, "correct": 90,
         "trivial_correct": 60, "trivial_answer": answer,
         "trivial_kind": "constant", "trivial_value": None,
         "diff_mean": None},
        {**empty, **chosen, "correct": 90, "trivial_kind": "constant",
         "trivial_name": f"常に「{answer}」を返すモデル",
         "trivial_value": 0.6, "diff_mean": 0.3},
        {**empty, **chosen, "correct": 90, "trivial_kind": "current",
         "trivial_name": f"常に「{answer}」を返すモデル",
         "trivial_value": 0.5, "diff_mean": 0.4},
    ], baseline=None)


@pytest.mark.parametrize("values, positive, answer, name, written", [
    # 値が 1 と 2 なら, 番号の 1 は値の 2
    (["1", "2"], "1", "1", "いつも傘を持っていかない場合", "2"),
    (["1", "2"], "2", "1", "いつも傘を持っていく場合", "2"),
    (["1", "2"], "1", "0", "いつも傘を持っていく場合", "1"),
    # 文字の値
    (["不要", "必要"], "必要", "1", "いつも傘を持っていく場合", "必要"),
    (["不要", "必要"], "必要", "0", "いつも傘を持っていかない場合", "不要"),
    # データに無い答えは, 番号で答えたものとして読む
    (["不要", "必要"], "1", "1", "いつも傘を持っていく場合", "必要"),
    (["不要", "必要"], "1", "0", "いつも傘を持っていかない場合", "不要"),
    # 番号に変えていない実験
    (None, "1", "1", "いつも傘を持っていく場合", "1"),
    (None, "1", "0", "いつも傘を持っていかない場合", "0"),
])
def test_rival_is_written_value(
    client: TestClient, project_dir: Path, values: Optional[list[str]],
    positive: str, answer: str, name: str, written: str
) -> None:
    """
    番号に変えて学習した実験でも, いつも同じ答えを返す相手を, データに
    書いてある値で読んだ名前で返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    values: Optional[list[str]]
        番号の順の元の値 (番号に変えていなければ None)
    positive: str
        問題の当たりのクラスの答え
    answer: str
        判定の表の相手の答え
    name: str
        判定の文に出る相手の名前
    written: str
        データに書いてある相手の答え

    Returns
    ----------
    None
    """
    run_dir = project_dir / "outputs" / RUN
    problem = umbrella_problem()
    problem["ml"]["parts"][0]["positive"] = positive
    write_problem(run_dir, problem)
    write_trivial(run_dir, answer)
    write_recipe(
        run_dir / "inference" / "dataset",
        recipe_of() if values is None else encoded_recipe(values)
    )
    path = run_dir / "evaluations" / "trivial_test.json"
    before = path.read_bytes()
    project_id = register(client, project_dir)
    url = f"/api/projects/{project_id}/runs/{RUN}"

    # 判定の文と, 列ごとの判定
    body = client.get(f"{url}/results").json()
    assert f"{name} (60.0%) を上回りました" in body["verdict"]["text"]
    shown = f"常に「{written}」を返すモデル"
    assert body["verdict"]["columns"][0]["trivial_name"] == shown

    # 評価の表. 今のやり方の名前は変えない
    [table] = body["evaluations"]
    assert table["rows"][0]["trivial_answer"] == written
    assert table["rows"][1]["trivial_name"] == shown
    assert table["rows"][2]["trivial_name"] == f"常に「{answer}」を返すモデル"

    # 一覧と比較の列の相手の名前
    listed = client.get(url).json()["evaluations"]["values"]
    names = {
        value["rival_name"] for value in listed
        if value["rival_key"] and value["rival_key"].startswith("constant")
    }
    assert names == {shown}

    # 推論の段階が読む表のファイルは番号のまま
    assert path.read_bytes() == before


@pytest.mark.parametrize("recipe, values", [
    (recipe_of(ENCODE), {"0": "1", "1": "2"}),
    # 番号に変える前の手順は, 番号に変える前の値を作っただけ
    (recipe_of({"op": "normalize_text", "state": {"columns": [TARGET]}},
               ENCODE), {"0": "1", "1": "2"}),
    # 後から他の列にかけた手順と, 別の名前の列に書いた手順は関係しない
    (recipe_of(ENCODE, {"op": "cast", "state": {"columns": ["rain"]}},
               {"op": "standardize", "state": {"columns": ["rain"]}},
               {"op": "condition", "column": TARGET, "name": "wet"}),
     {"0": "1", "1": "2"}),
    # 番号をもう一度番号に変えたら, 2 回とも戻す
    (recipe_of({**ENCODE, "state": {
        "columns": [TARGET], "categories": {TARGET: ["不要", "必要"]}
    }}, {**ENCODE, "state": {
        "columns": [TARGET], "categories": {TARGET: ["0", "1"]}
    }}), {"0": "不要", "1": "必要"}),
    # 番号に変えた後の型の変換と表記のゆれは, 番号を変えないので元に戻せる
    (recipe_of(ENCODE, cast_step("float")), {"0": "1", "1": "2"}),
    (recipe_of(ENCODE, cast_step("float"), cast_step("str"),
               {"op": "normalize_text", "state": {"columns": [TARGET]}}),
     {"0": "1", "1": "2"}),
    # 小数の文字にした番号を, もう一度番号に変えた
    (recipe_of(ENCODE, cast_step("float"), cast_step("str"),
               {**ENCODE, "state": {
                   "columns": [TARGET], "categories": {TARGET: ["0.0", "1.0"]}
               }}), {"0": "1", "1": "2"}),
    # 条件の手順が作った 1 と 0 は, データに書いてある値と同じとは限らない
    (recipe_of({"op": "condition", "column": TARGET}), None),
    (recipe_of(ENCODE, {"op": "condition", "column": TARGET}), None),
    (recipe_of(ENCODE, {"op": "condition", "column": TARGET,
                        "name": TARGET}), None),
    (recipe_of({"op": "condition", "column": TARGET}, {**ENCODE, "state": {
        "columns": [TARGET], "categories": {TARGET: ["0", "1"]}
    }}), None),
    (recipe_of(ENCODE, {"op": "condition", "column": TARGET,
                        "positive": "要る", "negative": "不要"}), None),
    (recipe_of({"op": "condition", "column": TARGET, "positive": "要る"},
               {**ENCODE, "state": {
                   "columns": [TARGET], "categories": {TARGET: ["0", "要る"]}
               }}), None),
    # 条件の手順で名前を付けてから番号に変えたら, 付けた名前に戻す
    (recipe_of({"op": "condition", "column": TARGET, "positive": "要る",
                "negative": "不要"}, {**ENCODE, "state": {
        "columns": [TARGET], "categories": {TARGET: ["不要", "要る"]}
    }}), {"0": "不要", "1": "要る"}),
    # 番号に変えた後に目盛りを変えると番号がずれるが, 外れ値を丸めるだけ
    # ならずれない
    *((recipe_of(ENCODE, {"op": op, "state": {"columns": [TARGET]}}), None)
      for op in ("standardize", "minmax", "log")),
    (recipe_of(ENCODE, {"op": "clip", "state": {"columns": [TARGET]}}),
     {"0": "1", "1": "2"}),
    # 番号に変える前に目盛りを変えると, 番号は変えた後の数を指す
    (recipe_of({"op": "minmax", "state": {"columns": [TARGET]}}, ENCODE),
     None),
    # 番号に変えたが, 番号ごとの値の記録が無い
    (recipe_of({"op": "label_encode", "state": {"columns": [TARGET]}}), None),
    # 番号に変えていない, 別の列だけを番号に変えた, 分類でない
    (recipe_of(), {}),
    (recipe_of({"op": "label_encode", "state": {
        "columns": ["rain"], "categories": {"rain": ["no", "yes"]}
    }}), {}),
    (recipe_of(ENCODE, task="regression"), {}),
    # 形の違うレシピ
    ({"task": "classification", "target": TARGET, "steps": "x"}, {}),
    (recipe_of("x", {"op": "label_encode", "state": "x"}), {}),
])
def test_class_values(
    recipe: dict[str, Any], values: Optional[dict[str, str]]
) -> None:
    """
    レシピから, 番号ごとの元の値を求めることを確かめる関数

    Parameters
    ----------
    recipe: dict[str, Any]
        前処理のレシピ
    values: Optional[dict[str, str]]
        番号の文字から元の値 (番号に変えていなければ空, 元の値に戻せなければ
        None)

    Returns
    ----------
    None
    """
    assert class_values(recipe) == values


def evaluation_of(name: str, answer: Any) -> Evaluation:
    """
    相手の答えを 1 つ持つ評価を作る関数

    Parameters
    ----------
    name: str
        評価の名前
    answer: Any
        相手の答え (trivial_answer)

    Returns
    ----------
    evaluation: Evaluation
        1 行の表
    """
    evaluation = Evaluation(
        name=name, split="test", kind="table", columns=["trivial_answer"],
        rows=[{"trivial_answer": answer}], total_rows=1
    )

    return evaluation


def test_used_dataset_recipe(tmp_path: Path) -> None:
    """
    推論パッケージの無い実験は, 学習に使ったデータセットのレシピを読み,
    書き出し直したデータセットのレシピは使わないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 学習のときのデータセットのハッシュ値を記録した実験
    run_dir = tmp_path / "outputs" / RUN
    run_dir.mkdir(parents=True)
    folder = tmp_path / "outputs" / "dataset"
    write_recipe(folder, encoded_recipe(["不要", "必要"]))
    (folder / "dataset.yaml").write_text("created_at: '1'\n")
    digest = hashlib.sha256((folder / "dataset.yaml").read_bytes())
    (run_dir / "source.yaml").write_text(yaml.safe_dump({"dataset": {
        "path": "outputs/dataset", "status": "hashed",
        "sha256": digest.hexdigest(),
    }}))
    trivial = [evaluation_of("trivial_test", "0")]
    values = {"0": "不要", "1": "必要"}
    assert read_class_values(run_dir, trivial) == values

    # 実験に写したレシピがあれば, そちらを使う
    copied = run_dir / "inference" / "dataset"
    write_recipe(copied, encoded_recipe(["1", "2"]))
    assert read_class_values(run_dir, trivial) == {"0": "1", "1": "2"}
    (copied / "recipe.yaml").unlink()

    # 書き出し直したデータセットは, 学習に使ったものか分からない
    (folder / "dataset.yaml").write_text("created_at: '2'\n")
    assert read_class_values(run_dir, trivial) is None


def write_counted(
    run_dir: Path, answer: str, bundle: Optional[str], positives: int,
    split: str = "test", rows: int = 100
) -> None:
    """
    当たりのクラスを数えた, 見逃しと空振りの表と推論パッケージの説明を書く
    関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    answer: str
        表に書く当たりのクラス (問題の答え)
    bundle: Optional[str]
        推論パッケージの意思決定の当たりのクラス (行動を決めない問題なら
        None)
    positives: int
        当たりとして数えた行の数
    split: str = "test"
        分割
    rows: int = 100
        表の行の数

    Returns
    ----------
    None
    """
    write_evaluation(run_dir, f"outcomes_{split}", [{
        "rows": rows, "hit": positives - 5, "miss": 5, "false_alarm": 3,
        "pass": rows - positives - 3, "positive": answer, "threshold": 0.5,
    }], split=split, baseline=None)
    decision = None if bundle is None else {
        "type": "triage", "positive": bundle
    }
    path = run_dir / "inference" / "inference.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"decision": decision}))


def note_of(
    run_dir: Path, answer: str = "1"
) -> tuple[Optional[ClassNote], Any]:
    """
    実験の知らせと, 数えたクラスにした問題の答えを求める関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    answer: str = "1"
        問題の当たりのクラスの答え

    Returns
    ----------
    note: Optional[ClassNote]
        知らせ
    positive: Any
        問題の設定の当たりのクラス
    """
    problem = umbrella_problem()
    problem["ml"]["parts"][0]["positive"] = answer
    found = written_run(run_dir, problem, read_evaluations(run_dir, []))
    assert problem["ml"]["parts"][0]["positive"] == answer
    assert found.problem is not None

    return found.note, found.problem["ml"]["parts"][0]["positive"]


# 相手 (番号の 1 = 値の 2) は 100 行のうち 60 行を当てるので, 値の 1 は 40 行
@pytest.mark.parametrize("bundle, positives, counted", [
    # 答えの 1 を番号として読み, 値の 2 を数えた実験
    ("1", 60, "2"),
    # 答えの 1 を値として読んだ実験
    ("0", 40, "1"),
    # 行動を決めない問題は, 数えた行の数で見分ける
    (None, 60, "2"),
    (None, 40, "1"),
    # 数えた行の数がどちらのクラスとも合わない
    (None, 50, "1"),
    # 推論パッケージと表が食い違えば, 知らせを出さない
    ("1", 40, "1"),
    ("0", 60, "1"),
])
def test_counted_class_note(
    tmp_path: Path, bundle: Optional[str], positives: int, counted: str
) -> None:
    """
    問題の答えと違うクラスを当たりとして数えた実験だけに, 知らせを出す
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    bundle: Optional[str]
        推論パッケージの意思決定の当たりのクラス
    positives: int
        当たりとして数えた行の数
    counted: str
        数えたクラスの値 (分からなければ問題の答え)

    Returns
    ----------
    None
    """
    write_recipe(
        tmp_path / "inference" / "dataset", encoded_recipe(["1", "2"])
    )
    write_trivial(tmp_path, "1")
    write_counted(tmp_path, "1", bundle, positives)
    note, positive = note_of(tmp_path)
    assert positive == counted
    assert (note is None) == (counted == "1")


def test_counted_class_unknown(tmp_path: Path) -> None:
    """
    数えたクラスを見分けられない実験と, 番号として読んでも同じクラスになる
    実験には, 知らせを出さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    folder = tmp_path / "inference" / "dataset"
    write_recipe(folder, encoded_recipe(["1", "2"]))
    write_trivial(tmp_path, "1")
    path = tmp_path / "evaluations" / "trivial_test.json"

    # 表の行の数が違う. 検証用の表しか無い
    write_counted(tmp_path, "1", None, 60, rows=90)
    assert note_of(tmp_path)[0] is None
    (tmp_path / "evaluations" / "outcomes_test.json").unlink()
    write_counted(tmp_path, "1", None, 60, split="valid")
    assert note_of(tmp_path)[0] is None

    # 2 つのクラスが同じ数. 推論パッケージがあれば分かる
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace(
        '"trivial_correct": 60', '"trivial_correct": 50'
    ), encoding="utf-8")
    write_counted(tmp_path, "1", None, 50)
    assert note_of(tmp_path)[0] is None
    write_counted(tmp_path, "1", "1", 50)
    assert note_of(tmp_path)[0] is not None
    path.write_text(text, encoding="utf-8")

    # 3 クラスは, 相手でないクラスの行の数が分からない
    write_recipe(folder, encoded_recipe(["1", "2", "3"]))
    write_counted(tmp_path, "1", None, 60)
    assert note_of(tmp_path)[0] is None
    write_counted(tmp_path, "1", "2", 60)
    assert note_of(tmp_path)[0] is None

    # 0 と 1 は番号も同じ. 文字の値の答えと, 番号で答えた問題も, 指す
    # クラスは 1 つだけ
    for values, answer, positive in (
        (["0", "1"], "1", "1"), (["不要", "必要"], "必要", "必要"),
        (["不要", "必要"], "1", "必要"),
    ):
        write_recipe(folder, encoded_recipe(values))
        write_counted(tmp_path, answer, "1", 60)
        assert note_of(tmp_path, answer) == (None, positive)

    # 番号に変えていない実験
    write_recipe(folder, recipe_of())
    write_counted(tmp_path, "1", "1", 60)
    assert note_of(tmp_path) == (None, "1")


@pytest.mark.parametrize("values, answer, bundle, positives, positive, told", [
    # 学習のスクリプトは, 答えの 1.0 を 1 にそろえてから番号と読む
    (["1", "2"], "1.0", None, 60, "2", True),
    (["1", "2"], "1.0", "0", 40, "1", False),
    # 欠損のある列を, 文字に変えてから番号にした実験
    (["1.0", "2.0"], "1", "1", 60, "2.0", True),
    (["1.0", "2.0"], "1.0", None, 60, "2.0", True),
    (["1.0", "2.0"], "1", "0", 40, "1.0", False),
    # 0 と 1 は番号も同じ. 文字の値の番号でもある
    (["0.0", "1.0"], "1", "1", 60, "1.0", False),
    (["不要", "必要"], "1.0", "1", 60, "必要", False),
])
def test_counted_class_float_answer(
    tmp_path: Path, values: list[str], answer: str, bundle: Optional[str],
    positives: int, positive: str, told: bool
) -> None:
    """
    小数の形で書いた答えと値も, 学習のスクリプトと同じ文字にそろえて比べる
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    values: list[str]
        番号の順の, 番号に変える前の値
    answer: str
        問題の当たりのクラスの答え
    bundle: Optional[str]
        推論パッケージの意思決定の当たりのクラス
    positives: int
        当たりとして数えた行の数
    positive: str
        数えたクラスの値
    told: bool
        知らせを出すか

    Returns
    ----------
    None
    """
    write_recipe(
        tmp_path / "inference" / "dataset", encoded_recipe(values)
    )
    write_trivial(tmp_path, "1")
    # 表には, 学習のスクリプトがそろえた文字が残る
    write_counted(tmp_path, "1", bundle, positives)
    note, found = note_of(tmp_path, answer)
    assert found == positive
    assert (note is not None) == told
    if note is not None:
        assert f"「{positive}」" in note.title


@pytest.mark.parametrize("recipe, answer, rival, bundle", [
    # 番号に変えていない実験
    (recipe_of(), "2.0", "2", "2"),
    # 数えたクラスの値が小数の形の実験
    (encoded_recipe(["1.0", "2.0"]), "1", "1", "1"),
])
def test_float_answer_words(
    client: TestClient, project_dir: Path, recipe: dict[str, Any],
    answer: str, rival: str, bundle: str
) -> None:
    """
    答えか値を小数の形で書いた実験でも, 相手の名前と要点が合うことを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    recipe: dict[str, Any]
        前処理のレシピ
    answer: str
        問題の当たりのクラスの答え
    rival: str
        相手がいつも返す答え
    bundle: str
        推論パッケージの意思決定の当たりのクラス

    Returns
    ----------
    None
    """
    run_dir = project_dir / "outputs" / RUN
    problem = umbrella_problem()
    problem["ml"]["parts"][0]["positive"] = answer
    write_problem(run_dir, problem)
    write_recipe(run_dir / "inference" / "dataset", recipe)
    write_trivial(run_dir, rival)
    write_counted(run_dir, bundle, bundle, 60)
    project_id = register(client, project_dir)
    url = f"/api/projects/{project_id}/runs/{RUN}/results"
    body = client.get(url).json()
    assert "いつも傘を持っていく場合 (60.0%)" in body["verdict"]["text"]
    assert "「2」が正解なのは 60 日" in body["brief"]["lines"][0]


def test_class_note_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    数えたクラスを読む間に予期しないエラーが起きても, 相手の名前は元の値で
    返し, 知らせだけを出さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        数えたクラスを読む関数を差し替える道具

    Returns
    ----------
    None
    """
    def broken(*_: Any) -> None:
        """
        予期しないエラーにする関数

        Parameters
        ----------
        _: Any
            使わない引数

        Returns
        ----------
        None
        """
        raise RuntimeError("読めない推論パッケージ")

    write_recipe(
        tmp_path / "inference" / "dataset", encoded_recipe(["1", "2"])
    )
    write_trivial(tmp_path, "1")
    monkeypatch.setattr(module, "counted_class", broken)
    problem = umbrella_problem()
    run = written_run(tmp_path, problem, read_evaluations(tmp_path, []))
    assert run.problem == problem and run.note is None
    assert run.evaluations[0].rows[0]["trivial_answer"] == "2"


def test_results_class_note(client: TestClient, project_dir: Path) -> None:
    """
    数えたクラスが問題の答えと違う実験の API が, 知らせを返し, 判定と要点と
    表を数えたクラスで書くことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    None
    """
    run_dir = project_dir / "outputs" / RUN
    write_problem(run_dir, umbrella_problem())
    write_recipe(
        run_dir / "inference" / "dataset", encoded_recipe(["1", "2"])
    )
    write_trivial(run_dir, "1")
    write_counted(run_dir, "1", "1", 60)
    path = run_dir / "evaluations" / "outcomes_test.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["description"] = "当たりのクラス (1) について数えた行の数。"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    before = path.read_bytes()
    project_id = register(client, project_dir)
    url = f"/api/projects/{project_id}/runs/{RUN}/results"

    # 間違いとは言い切らず, どちらのつもりでも, することが分かる文
    body = client.get(url).json()
    assert body["class_note"] == {
        "title": "この実験は「2」を当たりとして数えています",
        "reason": "問題の設定の当たりのクラスは「1」です。前処理の「ラベル"
        "エンコード」は、列 umbrella の「1」を番号の 0 に、「2」を番号の 1 に"
        "変えています。学習のスクリプトは答えの「1」を番号の 1 と読んだので、"
        "「2」を当たりとして数えました。",
        "choices": [{
            "title": "「1」を当たりにしたい場合",
            "text": "この実験の数は使わないでください。データの分析の段階で"
            "「ラベルエンコード」の手順から列 umbrella を外し、データセットを"
            "書き出し直してから、もう一度学習してください。",
        }, {
            "title": "「2」を当たりにしたい場合",
            "text": "この実験の数は合っています。ただし問題の答えは「1」のまま"
            "なので、次からの学習では「1」を数えることがあります。学習する前に、"
            "問題の設定の段階で当たりのクラスを「2」に直し、学習のプロジェクトを"
            "書き出し直してください。データの分析の段階では"
            "「ラベルエンコード」の手順から列 umbrella を外し、データセットを"
            "書き出し直してください。",
        }],
    }

    # 要点, 判定の相手の名前, 表は, どれも数えたクラスのことを言う
    assert "「2」が正解なのは 60 日" in body["brief"]["lines"][0]
    assert "いつも傘を持っていく場合 (60.0%)" in body["verdict"]["text"]
    [table] = [
        item for item in body["evaluations"] if item["name"] == "outcomes_test"
    ]
    assert table["rows"][0]["positive"] == "2"
    assert table["description"] == "当たりのクラス (2) について数えた行の数。"
    assert path.read_bytes() == before

    # 損の差で判定した実験の, 判定のカードに添える数の文も同じ
    decision = run_dir / "evaluations" / "decision_test.json"
    write_evaluation(run_dir, "decision_test", [{
        "rows": 100, "value": 28, "trivial_name": "いつも傘を持っていく場合",
        "trivial_kind": "constant", "trivial_value": 40, "diff_mean": -0.12,
        "diff_sd": 1.0, "diff_counts": "[[-1.0, 20], [0.0, 72], [1.0, 8]]",
        "better": "lower", "unit": "日",
    }], baseline=None)
    card = client.get(url).json()["verdict"]
    assert card["measure"] == "decision"
    assert "「2」が正解なのは 60 日" in card["outcomes"]
    decision.unlink()

    # 問題の答えのとおりに数えた実験
    write_counted(run_dir, "1", "0", 40)
    body = client.get(url).json()
    assert body["class_note"] is None
    assert "「1」が正解なのは 40 日" in body["brief"]["lines"][0]
    assert "いつも傘を持っていかない場合 (60.0%)" in body["verdict"]["text"]


def test_brief_is_written_value(
    client: TestClient, project_dir: Path
) -> None:
    """
    番号で答えた問題の要点と見逃しの表を, 評価の表と同じ元の値で書くことと,
    問題と違うクラスの表は使わないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    None
    """
    run_dir = project_dir / "outputs" / RUN
    write_problem(run_dir, umbrella_problem())
    write_recipe(
        run_dir / "inference" / "dataset", encoded_recipe(["不要", "必要"])
    )
    write_trivial(run_dir, "0")
    write_counted(run_dir, "1", "1", 40)
    project_id = register(client, project_dir)
    url = f"/api/projects/{project_id}/runs/{RUN}/results"
    body = client.get(url).json()
    assert body["class_note"] is None
    assert "「必要」が正解なのは 40 日" in body["brief"]["lines"][0]
    [table] = [
        item for item in body["evaluations"] if item["name"] == "outcomes_test"
    ]
    assert table["rows"][0]["positive"] == "必要"

    write_counted(run_dir, "0", "1", 40)
    [line] = client.get(url).json()["brief"]["lines"]
    assert line.startswith("見逃しと空振りの数を出せません")


def test_only_verdict_table_is_written() -> None:
    """
    判定の表だけを読み替え, 相手の種類を書いていない古い行も読み替える
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    values = {"0": "不要", "1": "必要"}
    other = evaluation_of("baseline_test", "1")
    assert written_evaluation(other, values) == other
    trivial = evaluation_of("trivial_test", "1")
    trivial.rows[0]["trivial_name"] = "常に「1」を返すモデル"
    assert written_evaluation(trivial, values).rows == [{
        "trivial_answer": "必要", "trivial_name": "常に「必要」を返すモデル"
    }]


def test_recipe_read_only_for_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    相手の答えに番号が無い実験ではレシピを読まず, 読めないときも評価を
    そのまま返せることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        レシピを読む関数を差し替える道具

    Returns
    ----------
    None
    """
    read: list[Path] = []

    def broken(path: Path) -> None:
        """
        読んだ場所を残して, 予期しないエラーにする関数

        Parameters
        ----------
        path: Path
            レシピの場所

        Returns
        ----------
        None
        """
        read.append(path)
        raise RuntimeError("壊れたレシピ")

    monkeypatch.setattr(module, "read_mapping", broken)
    for name, answer in (
        ("trivial_test", "no"), ("trivial_test", 12.5),
        ("trivial_test", None), ("baseline_test", "1"),
    ):
        assert read_class_values(tmp_path, [evaluation_of(name, answer)]) == {}
    assert read == []
    assert read_class_values(
        tmp_path, [evaluation_of("trivial_test", "1")]
    ) is None
    assert len(read) == 1


# 相手 (番号の 1) は 100 行のうち 60 行を当てる
@pytest.mark.parametrize(
    "values, answer, bundle, positives, trivial, positive", [
        # 答えの 1 を番号として読んだ実験と, 値として読んだ実験
        (["1", "2"], "1", "1", 60, "1", "2"),
        (["1", "2"], "1", "0", 40, "1", "1"),
        (["1", "2"], "1", None, 60, "1", "2"),
        # 番号に変えていない実験. 相手の答えが番号でない実験もある
        ([], "1", "1", 40, "2", "1"),
        ([], "yes", "yes", 40, "no", "yes"),
        # 文字の値の番号で答えた実験
        (["不要", "必要"], "0", "0", 40, "1", "不要"),
        # 小数の形の値は, 番号に変えていない実験と同じ文字にする
        (["1.0", "2.0"], "1", "0", 40, "1", "1"),
        # 推論パッケージと表が食い違うか, 前処理のレシピが分からない
        (["1", "2"], "1", "0", 60, "1", None),
        (None, "1", "1", 60, "1", None),
    ]
)
def test_listed_class(
    tmp_path: Path, values: Optional[list[str]], answer: str,
    bundle: Optional[str], positives: int, trivial: str,
    positive: Optional[str]
) -> None:
    """
    一覧と比較の画面に, 当たりとして数えたクラスを元の値で返すことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    values: Optional[list[str]]
        番号の順の, 番号に変える前の値 (空は番号に変えていない実験, None は
        レシピの無い実験)
    answer: str
        表に書いた当たりのクラス
    bundle: Optional[str]
        推論パッケージの意思決定の当たりのクラス
    positives: int
        当たりとして数えた行の数
    trivial: str
        相手がいつも返す答え
    positive: Optional[str]
        数えたクラス (分からなければ None)

    Returns
    ----------
    None
    """
    if values is not None:
        write_recipe(
            tmp_path / "inference" / "dataset",
            encoded_recipe(values) if values else recipe_of()
        )
    write_trivial(tmp_path, trivial)
    write_counted(tmp_path, answer, bundle, positives)
    summary = summarize_evaluations(tmp_path, None, None)
    assert summary is not None and summary.positive == positive


@pytest.mark.parametrize("steps, rival, bundle, positive, name", [
    # 番号に変えた後に型を変えても, 番号の 1 は値の 2 を指す
    ((ENCODE, cast_step("float")), "0", "1", "2", "常に「1」を返すモデル"),
    ((ENCODE, cast_step("str")), "0", "1", "2", "常に「1」を返すモデル"),
    # 小数の文字にすると, 相手の答えも小数の形になる
    ((ENCODE, cast_step("float"), cast_step("str")), "0.0", "1.0", "2",
     "常に「1」を返すモデル"),
    # 条件の手順の 1 は, 値の 1 と同じ行かが分からない
    (({"op": "condition", "column": TARGET, "value": 2},), "0", "1", None,
     "常に「0」を返すモデル"),
    ((ENCODE, {"op": "condition", "column": TARGET, "value": 1}), "0", "1",
     None, "常に「0」を返すモデル"),
    # 番号に変えた後に目盛りを変えると, どの値を指すかが分からない
    ((ENCODE, {"op": "minmax", "state": {"columns": [TARGET]}}), "0", "1",
     None, "常に「0」を返すモデル"),
])
def test_counted_class_after_other_steps(
    tmp_path: Path, steps: tuple[dict[str, Any], ...], rival: str,
    bundle: str, positive: Optional[str], name: str
) -> None:
    """
    目的の列を番号に変えた後に別の手順をかけた実験でも, 元の値に戻せれば
    数えたクラスを一覧にも詳細にも正しく出し, 戻せなければどちらにも出さ
    ないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    steps: tuple[dict[str, Any], ...]
        目的の列にかけた手順
    rival: str
        相手がいつも返す答え (データセットのクラス)
    bundle: str
        推論パッケージの意思決定の当たりのクラス
    positive: Optional[str]
        数えたクラス (分からなければ None)
    name: str
        詳細の画面に出す, 相手の名前

    Returns
    ----------
    None
    """
    write_recipe(tmp_path / "inference" / "dataset", recipe_of(*steps))
    write_trivial(tmp_path, rival)
    write_counted(tmp_path, "1", bundle, 40)
    summary = summarize_evaluations(tmp_path, None, None)
    assert summary is not None and summary.positive == positive

    # 詳細の知らせと, 判定の表の相手の名前
    note, _ = note_of(tmp_path)
    assert (note is not None) == (positive is not None)
    if note is not None:
        assert note.title == "この実験は「2」を当たりとして数えています"
    found = written_run(tmp_path, None, read_evaluations(tmp_path, []))
    table = next(
        item for item in found.evaluations if item.name == "trivial_test"
    )
    assert table.rows[1]["trivial_name"] == name
    assert f"常に「{table.rows[0]['trivial_answer']}」を返すモデル" == name


def test_listed_class_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    見逃しと空振りの表が無い実験, 表に当たりのクラスを書いていない前の実験,
    予期しないエラーでは, 数えたクラスを分からないとし, 評価は返すことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        数えたクラスを読む関数を差し替える道具

    Returns
    ----------
    None
    """
    def broken(*_: Any) -> None:
        """
        予期しないエラーにする関数

        Parameters
        ----------
        _: Any
            使わない引数

        Returns
        ----------
        None
        """
        raise RuntimeError("読めない推論パッケージ")

    write_recipe(tmp_path / "inference" / "dataset", recipe_of())
    write_trivial(tmp_path, "1")
    summary = summarize_evaluations(tmp_path, None, None)
    assert summary is not None and summary.positive is None
    write_evaluation(tmp_path, "outcomes_test", [{
        "rows": 100, "hit": 35, "miss": 5, "false_alarm": 3, "pass": 57,
    }], baseline=None)
    summary = summarize_evaluations(tmp_path, None, None)
    assert summary is not None and summary.positive is None

    write_counted(tmp_path, "1", "1", 40)
    monkeypatch.setattr(module, "counted_class", broken)
    summary = summarize_evaluations(tmp_path, None, None)
    assert summary is not None and summary.positive is None
    assert summary.notice is None and summary.values


def test_listed_class_follows_bundle(tmp_path: Path) -> None:
    """
    評価より後に推論パッケージが書かれても, 一覧の数えたクラスが分かるように
    なることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    write_recipe(
        tmp_path / "inference" / "dataset", encoded_recipe(["1", "2"])
    )
    write_trivial(tmp_path, "1")
    # 数がどちらのクラスとも合わない表は, 推論パッケージだけで見分ける (番号に
    # 変えた後に小数の文字にすると, パッケージの番号も小数の形になる)
    write_counted(tmp_path, "1", None, 50)
    found = []
    for bundle in (None, "1", "1.0"):
        if bundle is not None:
            (tmp_path / "inference" / "inference.yaml").write_text(
                yaml.safe_dump({"decision": {"positive": bundle}})
            )
        summary = summarize_evaluations(tmp_path, None, None)
        assert summary is not None
        found.append(summary.positive)
    assert found == [None, "2", "2"]


def test_lists_and_detail_agree(
    client: TestClient, project_dir: Path
) -> None:
    """
    実験の一覧と, 比較の画面が読む実験の詳細の API が, 数えたクラスを返す
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    None
    """
    run_dir = project_dir / "outputs" / RUN
    write_problem(run_dir, umbrella_problem())
    write_recipe(
        run_dir / "inference" / "dataset", encoded_recipe(["1", "2"])
    )
    write_trivial(run_dir, "1")
    write_counted(run_dir, "1", "1", 60)
    url = f"/api/projects/{register(client, project_dir)}/runs"
    listed = {run["id"]: run["evaluations"] for run in client.get(url).json()}
    detail = client.get(f"{url}/{RUN}").json()
    assert listed[RUN]["positive"] == "2"
    assert detail["evaluations"]["positive"] == "2"


def test_summary_follows_recipe(tmp_path: Path) -> None:
    """
    評価より後にレシピが書かれても, 一覧の相手の名前が元の値になることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    write_trivial(tmp_path, "1")
    names = []
    for values in (None, ["不要", "必要"]):
        if values is not None:
            write_recipe(
                tmp_path / "inference" / "dataset", encoded_recipe(values)
            )
        summary = summarize_evaluations(tmp_path, None, None)
        assert summary is not None
        names.append({
            value.rival_name for value in summary.values
            if value.rival_key and value.rival_key.startswith("constant")
        })
    assert names == [
        {"常に「1」を返すモデル"}, {"常に「必要」を返すモデル"}
    ]


@pytest.mark.parametrize("name, written", [
    ("常に「0」を返すモデル", "常に「不要」を返すモデル"),
    ("常に「2」を返すモデル", "常に「2」を返すモデル"),
    ("常に学習用の割合 (0 60.0%、1 40.0%) を返すモデル",
     "常に学習用の割合 (不要 60.0%、必要 40.0%) を返すモデル"),
    # 番号を小数の文字に変えた実験
    ("常に「1.0」を返すモデル", "常に「必要」を返すモデル"),
    ("常に学習用の割合 (0.0 60.0%、1.0 40.0%) を返すモデル",
     "常に学習用の割合 (不要 60.0%、必要 40.0%) を返すモデル"),
    ("常に学習用の割合を返すモデル", "常に学習用の割合を返すモデル"),
    ("常に平均値 (0) を返すモデル", "常に平均値 (0) を返すモデル"),
])
def test_written_name(name: str, written: str) -> None:
    """
    相手の名前の中の番号だけを元の値にすることを確かめる関数

    Parameters
    ----------
    name: str
        判定の表の相手の名前
    written: str
        元の値にした名前

    Returns
    ----------
    None
    """
    assert written_name(name, {"0": "不要", "1": "必要"}) == written


def test_name_forms_match_quest() -> None:
    """
    番号を読み替える名前の書き方が, ML-Quest の雛形と同じことを確かめる
    関数 (雛形の書き方が変わると, 番号のままの名前が画面に出るため)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    for text in (
        'f"常に「{label}」を返すモデル"',
        'f"常に学習用の割合{share_text(share, classes)}を"',
        '''f"{classes[index] if index < len(classes) else index} "
            f"{float(value):.1%}"''',
        '''text = f" ({'、'.join(parts)}) "''',
    ):
        assert text in CLASSIFICATION_METRIC_ROWS


def test_label_steps_match_inference() -> None:
    """
    クラスの名前を変える手順の並びが, 推論の段階と同じことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert LABEL_STEPS == INFERENCE_LABEL_STEPS
