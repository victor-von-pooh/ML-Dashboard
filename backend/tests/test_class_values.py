import hashlib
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
)
from ml_dashboard.core.evaluation_summary import summarize_evaluations
from ml_dashboard.core.models import Evaluation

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
               {"op": "standardize", "state": {"columns": [TARGET]}},
               {"op": "condition", "column": TARGET, "name": "wet"}),
     {"0": "1", "1": "2"}),
    # 番号をもう一度番号に変えたら, 2 回とも戻す
    (recipe_of({**ENCODE, "state": {
        "columns": [TARGET], "categories": {TARGET: ["不要", "必要"]}
    }}, {**ENCODE, "state": {
        "columns": [TARGET], "categories": {TARGET: ["0", "1"]}
    }}), {"0": "不要", "1": "必要"}),
    # 番号に変えた後の値を書き換えたら, 番号が元の値を指さない
    (recipe_of(ENCODE, {"op": "cast", "state": {"columns": [TARGET]}}), {}),
    (recipe_of(ENCODE, {"op": "condition", "column": TARGET}), {}),
    (recipe_of(ENCODE, {"op": "condition", "column": TARGET,
                        "name": TARGET}), {}),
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
    recipe: dict[str, Any], values: dict[str, str]
) -> None:
    """
    レシピから, 番号ごとの元の値を求めることを確かめる関数

    Parameters
    ----------
    recipe: dict[str, Any]
        前処理のレシピ
    values: dict[str, str]
        番号の文字から元の値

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
    assert read_class_values(run_dir, trivial) == {}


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
    ) == {}
    assert len(read) == 1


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
