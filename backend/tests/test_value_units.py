import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest
import yaml
from fastapi.testclient import TestClient
from ml_quest import ORIGINAL_UNIT
from ml_quest.skeleton import COVERS, REGRESSION_UNIT
from test_briefs import forecast_problem, write_problem
from test_class_values import write_recipe
from test_evaluation_summary import write_evaluation

from ml_dashboard.core import value_units as module
from ml_dashboard.core.evaluation_summary import summarize_evaluations
from ml_dashboard.core.results import read_evaluations
from ml_dashboard.core.value_units import read_value_unit, unit_steps

from test_api import register

RUN = "demo/2026-11-08/10-00-00"
TARGET = "price"
LOG_UNIT = "対数変換をかけた後の単位"

# 目的の列にかけた手順. 対数は値を学ばないので, 書き出したレシピの state は
# 列の名前だけ
LOG = {"op": "log", "columns": [TARGET], "state": {"columns": [TARGET]}}
STANDARDIZE = {
    "op": "standardize", "columns": [TARGET],
    "state": {"values": {TARGET: [10.0, 2.0]}},
}
MINMAX = {**STANDARDIZE, "op": "minmax"}
OTHER = {
    "op": "standardize", "columns": ["area"],
    "state": {"values": {"area": [50.0, 9.0]}},
}
REMAKE = {"op": "condition", "column": TARGET, "operator": ">", "value": 3}


def lead_step(mode: str) -> dict[str, Any]:
    """
    正解を 2 期先へずらす手順を作る関数

    Parameters
    ----------
    mode: str
        point (2 期先だけ) か range (1 期先と 2 期先)

    Returns
    ----------
    step: dict[str, Any]
        レシピの手順
    """
    return {"op": "lead", "horizon": 2, "mode": mode, "state": {}}


def ahead_step(name: str) -> dict[str, Any]:
    """
    先へずらした後の正解の列を標準化する手順を作る関数

    Parameters
    ----------
    name: str
        正解の列

    Returns
    ----------
    step: dict[str, Any]
        レシピの手順
    """
    return {"op": "standardize", "state": {"values": {name: [1.0, 2.0]}}}


def recipe_of(*steps: Any, **changes: Any) -> dict[str, Any]:
    """
    目的の列が TARGET の回帰のレシピを作る関数

    Parameters
    ----------
    steps: Any
        手順
    changes: Any
        替える項目

    Returns
    ----------
    recipe: dict[str, Any]
        ML-EDA のレシピ
    """
    recipe = {
        "format_version": 1, "target": TARGET, "task": "regression",
        "steps": list(steps), **changes,
    }

    return recipe


def write_errors(
    run_dir: Path, unit: Optional[str] = None, names: tuple[str, ...] = (
        TARGET,
    )
) -> None:
    """
    列ごとのずれの表を書く関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    unit: Optional[str] = None
        値の単位の目印, None の場合は列を書かない (前の学習のスクリプト)
    names: tuple[str, ...] = (TARGET,)
        正解の列

    Returns
    ----------
    None
    """
    write_evaluation(run_dir, "target_errors_test", [
        {"column": name, "mae": 0.25, "trivial_mae": 0.5, "rows": 100}
        | ({} if unit is None else {"value_unit": unit})
        for name in names
    ], baseline=None)


def write_mean_rival(run_dir: Path, name: str) -> None:
    """
    いつも同じ値を返す相手と比べた判定の表を書く関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    name: str
        相手の名前

    Returns
    ----------
    None
    """
    write_evaluation(run_dir, "trivial_test", [{
        "rows": 100, "better_rows": 70, "worse_rows": 30,
        "trivial_answer": 2.5, "trivial_name": name,
    }], baseline=None)


@pytest.mark.parametrize("steps, unit", [
    ((), ORIGINAL_UNIT),
    ((OTHER,), ORIGINAL_UNIT),
    ((LOG,), LOG_UNIT),
    ((OTHER, STANDARDIZE), "標準化をかけた後の単位"),
    ((MINMAX,), "最小最大正規化をかけた後の単位"),
    ((LOG, STANDARDIZE), "対数変換、標準化をかけた後の単位"),
    # 条件の手順は値を作り直すので, 前の単位は残らない
    ((LOG, REMAKE), ORIGINAL_UNIT),
])
def test_unit_without_mark(
    tmp_path: Path, steps: tuple[dict[str, Any], ...], unit: str
) -> None:
    """
    目印の無い前の実験は, 目的変数にかけた手順で単位を見分けることを
    確かめる関数

    目的変数の単位を変えていない前の実験は, 今の実験と比べてよい

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    steps: tuple[dict[str, Any], ...]
        前処理の手順
    unit: str
        画面に出す単位

    Returns
    ----------
    None
    """
    write_recipe(tmp_path / "inference" / "dataset", recipe_of(*steps))
    write_errors(tmp_path)
    summary = summarize_evaluations(tmp_path, None, None)
    assert summary is not None and summary.value_unit == unit


def test_marked_run_skips_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    元の単位の目印がある実験はレシピを読まずに元の単位とし, 目印の無い実験で
    レシピを読めないときは分からないとして, 評価は返すことを確かめる関数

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
    write_errors(tmp_path, ORIGINAL_UNIT)
    summary = summarize_evaluations(tmp_path, None, None)
    assert summary is not None and summary.value_unit == ORIGINAL_UNIT
    assert read == []

    write_errors(tmp_path)
    summary = summarize_evaluations(tmp_path, None, None)
    assert summary is not None and summary.value_unit is None
    assert summary.notice is None and summary.values
    assert len(read) == 1


@pytest.mark.parametrize("name, steps, unit", [
    ("常に平均値 (2.5) を返すモデル", (LOG,), LOG_UNIT),
    ("常に列ごとの平均値 (2.5, 3) を返すモデル", (), ORIGINAL_UNIT),
    # 1〜2 期先を当てる実験. 標準化は先へずらした後の列にかかる
    ("常に列ごとの平均値 (2.5, 3) を返すモデル",
     (lead_step("range"), ahead_step(f"{TARGET}_lead1")),
     "標準化をかけた後の単位"),
    # 分類の実験
    ("常に「1」を返すモデル", (LOG,), None),
])
def test_unit_before_error_table(
    tmp_path: Path, name: str, steps: tuple[dict[str, Any], ...],
    unit: Optional[str]
) -> None:
    """
    列ごとのずれの表を書かない前の実験でも, 平均値をいつも返す相手と比べて
    いれば単位が分かり, 分類の実験には単位を付けないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    name: str
        比べた相手の名前
    steps: tuple[dict[str, Any], ...]
        前処理の手順
    unit: Optional[str]
        画面に出す単位

    Returns
    ----------
    None
    """
    write_recipe(tmp_path / "inference" / "dataset", recipe_of(*steps))
    write_mean_rival(tmp_path, name)
    assert read_value_unit(tmp_path, read_evaluations(tmp_path, [])) == unit


def test_unit_unknown_and_used_dataset(tmp_path: Path) -> None:
    """
    推論パッケージの無い実験は, ハッシュ値の合う元のデータセットのレシピで
    単位が分かり, データセットを書き出し直した後は分からないとすることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    run_dir = tmp_path / "outputs" / RUN
    write_errors(run_dir)
    evaluations = read_evaluations(run_dir, [])
    assert read_value_unit(run_dir, evaluations) is None

    folder = tmp_path / "data" / "sales"
    write_recipe(folder, recipe_of(LOG))
    (folder / "dataset.yaml").write_text("created_at: '1'\n")
    digest = hashlib.sha256((folder / "dataset.yaml").read_bytes())
    (run_dir / "source.yaml").write_text(yaml.safe_dump({"dataset": {
        "path": "data/sales", "status": "hashed",
        "sha256": digest.hexdigest(),
    }}))
    assert read_value_unit(run_dir, evaluations) == LOG_UNIT
    (folder / "dataset.yaml").write_text("created_at: '2'\n")
    assert read_value_unit(run_dir, evaluations) is None


def test_lists_and_brief_agree(
    client: TestClient, project_dir: Path
) -> None:
    """
    実験の一覧と詳細の API が単位を返し, 要点の文が, 対数の値で数えたずれを
    「データの列の値と同じ単位」と言わないことを確かめる関数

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
    write_problem(run_dir, forecast_problem())
    write_recipe(run_dir / "inference" / "dataset", recipe_of(LOG))
    url = f"/api/projects/{register(client, project_dir)}/runs"
    for mark, unit, text in (
        (None, LOG_UNIT, f"{LOG_UNIT}です。データの列の値とはそのまま"
         "比べられません。"),
        (ORIGINAL_UNIT, ORIGINAL_UNIT, "データの列の値と同じ単位です。"),
    ):
        write_errors(run_dir, mark)
        listed = {run["id"]: run for run in client.get(url).json()}
        detail = client.get(f"{url}/{RUN}").json()
        assert listed[RUN]["evaluations"]["value_unit"] == unit
        assert detail["evaluations"]["value_unit"] == unit
        results = client.get(f"{url}/{RUN}/results").json()
        assert results["brief"]["lines"][-1] == (
            f"ずれはテスト用の行で数えた平均で、{text}"
        )


@pytest.mark.parametrize("name, changes", [
    (TARGET, {}),
    (TARGET, {"targets": [TARGET, "rent"]}),
    ("rent", {"targets": [TARGET, "rent"]}),
    (f"{TARGET}_lead1", {}),
    ("列 1", {}),
])
@pytest.mark.parametrize("steps", [
    (), (OTHER,), (LOG,), (LOG, STANDARDIZE), (LOG, REMAKE, MINMAX),
    ({"op": "log", "columns": TARGET},),
    (LOG, lead_step("range"), ahead_step(f"{TARGET}_lead1")),
    (LOG, lead_step("point"), STANDARDIZE),
    (ahead_step("rent"), {"op": "drop_missing", "columns": "auto"}),
])
def test_unit_steps_match_quest(
    name: str, changes: dict[str, Any], steps: tuple[dict[str, Any], ...]
) -> None:
    """
    目的変数の単位を変えた手順の見分け方が, 元の単位に戻す学習のスクリプトと
    同じことを確かめる関数

    Parameters
    ----------
    name: str
        正解の列
    changes: dict[str, Any]
        レシピの替える項目
    steps: tuple[dict[str, Any], ...]
        前処理の手順

    Returns
    ----------
    None
    """
    code = REGRESSION_UNIT[:REGRESSION_UNIT.index("\n\ndef undone(")]
    space: dict[str, Any] = {"Dataset": object, "Optional": Optional}
    exec(COVERS + code, space)
    recipe = recipe_of(*steps, **changes)
    # 雛形は手順の名前でなく, 対数なら None, ほかは引いた値と割った値を返す
    undone = space["unit_changes"](SimpleNamespace(recipe=recipe), name)
    found = unit_steps(recipe, name)
    assert [op == "log" for op in found] == [item is None for item in undone]
