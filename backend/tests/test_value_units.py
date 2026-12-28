import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest
import yaml
from fastapi.testclient import TestClient
from ml_quest import ORIGINAL_UNIT, REBUILT_UNIT
from ml_quest.skeleton import COVERS, REGRESSION_UNIT
from test_briefs import forecast_problem, write_problem
from test_class_values import write_recipe
from test_evaluation_summary import write_evaluation

from ml_dashboard.core import value_units as module
from ml_dashboard.core.class_values import SCALE_STEPS
from ml_dashboard.core.evaluation_summary import summarize_evaluations
from ml_dashboard.core.results import read_evaluations
from ml_dashboard.core.value_units import (
    SAME_UNIT_STEPS,
    read_target,
    read_value_unit,
    value_steps,
)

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
# 条件の結果を別の列に入れる手順と, 別の列の条件で目的の列を作る手順
MAKE_OTHER = {**REMAKE, "name": "high"}
MAKE_TARGET = {**REMAKE, "column": "area", "name": TARGET}
ENCODE = {
    "op": "label_encode", "columns": [TARGET],
    "state": {"categories": {TARGET: ["10", "20"]}},
}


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


def scale_step(center: float, divisor: float) -> dict[str, Any]:
    """
    目的の列を標準化する手順を作る関数

    Parameters
    ----------
    center: float
        引いた値
    divisor: float
        割る数

    Returns
    ----------
    step: dict[str, Any]
        レシピの手順
    """
    step = {
        **STANDARDIZE, "state": {"values": {TARGET: [center, divisor]}},
    }

    return step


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
    ((LOG, REMAKE), REBUILT_UNIT),
    ((LOG, MAKE_OTHER), LOG_UNIT),
    ((MAKE_TARGET,), REBUILT_UNIT),
    ((ENCODE, LOG), "前処理で作り直した値に対数変換をかけた後の単位"),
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
    assert summary is not None and summary.value_unit is not None
    assert summary.value_unit.name == unit
    # 検証用の値も同じ単位
    assert summary.value_unit == read_target(tmp_path)[1]


@pytest.mark.parametrize("steps, target, test", [
    ((LOG,), LOG_UNIT, ORIGINAL_UNIT),
    ((REMAKE,), REBUILT_UNIT, REBUILT_UNIT),
    # 作り直した後の対数だけを戻すので, 対数をかけない実験と同じ単位になる
    ((REMAKE, LOG), "前処理で作り直した値に対数変換をかけた後の単位",
     REBUILT_UNIT),
])
def test_valid_unit_is_not_restored(
    tmp_path: Path, steps: tuple[dict[str, Any], ...], target: str, test: str
) -> None:
    """
    今の学習のスクリプトはテスト用のずれだけを戻せる所まで戻し, 検証用の
    値はデータセットの単位のままなことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    steps: tuple[dict[str, Any], ...]
        前処理の手順
    target: str
        検証用の値の単位
    test: str
        テスト用のずれの単位 (学習のスクリプトが書く目印と同じ)

    Returns
    ----------
    None
    """
    write_recipe(tmp_path / "inference" / "dataset", recipe_of(*steps))
    write_errors(tmp_path, test)
    found = read_target(tmp_path)[1]
    counted = read_value_unit(tmp_path, read_evaluations(tmp_path, []))
    assert found is not None and found.name == target
    assert counted is not None and counted.name == test
    if test == REBUILT_UNIT:
        other = tmp_path / "other"
        write_recipe(other / "inference" / "dataset", recipe_of(REMAKE))
        assert read_target(other)[1] == counted


@pytest.mark.parametrize("one, other, same", [
    ((LOG,), (OTHER, LOG), True),
    # 引いた値は, 標準化の後のずれの大きさを変えない
    ((scale_step(10.0, 200.0),), (scale_step(12.0, 200.0),), True),
    ((scale_step(10.0, 200.0),), (scale_step(10.0, 100.0),), False),
    ((scale_step(10.0, 200.0),), (LOG, scale_step(10.0, 200.0)), False),
    # 対数の前にかけた標準化などは, 引いた値でもずれの大きさが変わる
    ((scale_step(10.0, 200.0), LOG), (scale_step(12.0, 200.0), LOG), False),
    ((REMAKE,), (REMAKE, OTHER), True),
    ((REMAKE,), ({**REMAKE, "value": 5},), False),
    ((ENCODE,), ({**ENCODE, "columns": [TARGET, "area"]},), True),
    ((ENCODE,), ({
        **ENCODE, "state": {"categories": {TARGET: ["20", "10"]}},
    },), False),
    ((REMAKE,), (ENCODE,), False),
])
def test_same_unit(
    tmp_path: Path, one: tuple[dict[str, Any], ...],
    other: tuple[dict[str, Any], ...], same: bool
) -> None:
    """
    名前が同じ単位でも, 割る数や作り直し方が違えば違う単位とし, 目的変数
    と関わらない違いは数えないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    one: tuple[dict[str, Any], ...]
        片方の実験の前処理の手順
    other: tuple[dict[str, Any], ...]
        もう片方の実験の前処理の手順
    same: bool
        同じ単位か

    Returns
    ----------
    None
    """
    units = []
    for name, steps in (("one", one), ("other", other)):
        run_dir = tmp_path / name
        write_recipe(run_dir / "inference" / "dataset", recipe_of(*steps))
        units.append(read_target(run_dir)[1])
    assert None not in units
    assert (units[0] == units[1]) is same


@pytest.mark.parametrize("steps, targets, scales, scale_name", [
    ((LOG,), [TARGET], [], None),
    ((scale_step(10.0, 200.0),), [TARGET], [200.0], "標準偏差"),
    ((LOG, scale_step(10.0, 200.0)), [TARGET], [200.0], "標準偏差"),
    ((MINMAX, scale_step(10.0, 200.0)), [TARGET], [400.0], "割る数"),
    ((scale_step(10.0, 200.0), LOG), [TARGET], [], None),
    ((scale_step(10.0, 200.0), REMAKE, MINMAX), [TARGET], [2.0],
     "最大値と最小値の差"),
    # 正解の列が複数なら, 列の並びによらず名前の順
    ((scale_step(10.0, 200.0), ahead_step("area")), [TARGET, "area"],
     [2.0, 200.0], "標準偏差"),
    ((scale_step(10.0, 200.0), ahead_step("area")), ["area", TARGET],
     [2.0, 200.0], "標準偏差"),
])
def test_scales(
    tmp_path: Path, steps: tuple[dict[str, Any], ...], targets: list[str],
    scales: list[float], scale_name: Optional[str]
) -> None:
    """
    最後にかけた標準化などで割る数と, その数の名前を, 手順の比べ方と分けて
    返すことを確かめる関数

    行が少し違うだけの割る数の差を, 画面で同じ単位とみなすため

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    steps: tuple[dict[str, Any], ...]
        前処理の手順
    targets: list[str]
        正解の列
    scales: list[float]
        割る数
    scale_name: Optional[str]
        割る数の名前

    Returns
    ----------
    None
    """
    write_recipe(
        tmp_path / "inference" / "dataset", recipe_of(*steps, targets=targets)
    )
    unit = read_target(tmp_path)[1]
    assert unit is not None
    assert (unit.scales, unit.scale_name) == (scales, scale_name)


@pytest.mark.parametrize("after, same", [
    ((), True), ((REMAKE,), False), ((LOG,), False),
])
def test_last_scale_is_not_in_key(
    tmp_path: Path, after: tuple[dict[str, Any], ...], same: bool
) -> None:
    """
    最後にかけた標準化の割る数だけが違えば手順は同じとし, その後に対数を
    かけるか値を作り直していれば違うとすることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    after: tuple[dict[str, Any], ...]
        標準化の後の手順
    same: bool
        手順が同じか

    Returns
    ----------
    None
    """
    keys = []
    for divisor in (200.0, 100.0):
        run_dir = tmp_path / str(divisor)
        write_recipe(run_dir / "inference" / "dataset", recipe_of(
            scale_step(10.0, divisor), *after
        ))
        unit = read_target(run_dir)[1]
        assert unit is not None
        keys.append(unit.key)
    assert (keys[0] == keys[1]) is same


@pytest.mark.parametrize("divisor", [0.0, -1.0, float("nan"), float("inf")])
def test_broken_scale_is_unknown(tmp_path: Path, divisor: float) -> None:
    """
    割る数が読めないレシピでは, 単位を分からないとすることを確かめる関数

    数でない値を返すと, 一覧の API が答えを書けずに止まるため

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    divisor: float
        割る数

    Returns
    ----------
    None
    """
    write_recipe(
        tmp_path / "inference" / "dataset", recipe_of(scale_step(1, divisor))
    )
    assert read_target(tmp_path)[1] is None


@pytest.mark.parametrize("steps, task, kind, name", [
    # 問題の設定があれば, その課題で決める
    ((ENCODE,), "classification", "class", None),
    ((), "classification", "class", None),
    ((ENCODE,), "regression", "value", REBUILT_UNIT),
    ((LOG,), "regression", "value", LOG_UNIT),
    # 問題の設定が無ければ, クラスの番号に変えた目的変数をクラスとみなす.
    # 名前が同じ実験から数だと分かることもあるので, 単位も返す
    ((ENCODE,), None, "class", REBUILT_UNIT),
    ((ENCODE, LOG), None, None,
     "前処理で作り直した値に対数変換をかけた後の単位"),
    ((LOG,), None, None, LOG_UNIT),
    # 0 と 1 の数の目的変数は, この実験だけではクラスか数か分からない
    ((), None, None, ORIGINAL_UNIT),
])
@pytest.mark.parametrize("changes", [{"task": "none"}, {"task": None}])
def test_recipe_without_task(
    tmp_path: Path, steps: tuple[dict[str, Any], ...], task: Optional[str],
    kind: Optional[str], name: Optional[str], changes: dict[str, Any]
) -> None:
    """
    課題を決めずに書き出したデータセットで, 目的変数がクラスか数かを返す
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    steps: tuple[dict[str, Any], ...]
        前処理の手順
    task: Optional[str]
        問題の設定の課題, None の場合は問題の設定が無い (途中で止めた実験)
    kind: Optional[str]
        目的変数の種類
    name: Optional[str]
        単位の名前 (付けないなら None)
    changes: dict[str, Any]
        レシピの替える項目

    Returns
    ----------
    None
    """
    write_recipe(
        tmp_path / "inference" / "dataset", recipe_of(*steps, **changes)
    )
    if task is not None:
        problem = forecast_problem()
        problem["ml"]["parts"][0]["task"] = task
        write_problem(tmp_path, problem)
    found, unit = read_target(tmp_path)
    assert found == kind
    assert (None if unit is None else unit.name) == name


@pytest.mark.parametrize("changes, task, kind", [
    ({"task": "classification"}, None, "class"),
    ({"task": "anomaly"}, None, "class"),
    # レシピの課題を, 問題の設定より先に見る
    ({"task": "classification"}, "regression", "class"),
    ({"target": None}, None, None),
    ({"target": None, "task": None}, "anomaly", "class"),
    ({"target": None, "task": None}, None, None),
    # レシピが分からなくても, 問題の設定があれば種類は分かる
    (None, "classification", "class"),
    (None, "regression", "value"),
    (None, None, None),
])
def test_no_unit_without_number(
    tmp_path: Path, changes: Optional[dict[str, Any]], task: Optional[str],
    kind: Optional[str]
) -> None:
    """
    目的変数がクラスの実験と, 目的変数かレシピの分からない実験には単位を
    付けないことを確かめる関数

    ラベルエンコードをかけたかで, 正解率の大小を比べられなくならないように
    するため

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    changes: Optional[dict[str, Any]]
        レシピの替える項目, None の場合はレシピが無い
    task: Optional[str]
        問題の設定の課題, None の場合は問題の設定が無い
    kind: Optional[str]
        目的変数の種類

    Returns
    ----------
    None
    """
    if changes is not None:
        write_recipe(
            tmp_path / "inference" / "dataset", recipe_of(ENCODE, **changes)
        )
    if task is not None:
        problem = forecast_problem()
        problem["ml"]["parts"][0]["task"] = task
        write_problem(tmp_path, problem)
    assert read_target(tmp_path) == (kind, None)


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
    write_recipe(tmp_path / "inference" / "dataset", recipe_of(LOG))
    write_errors(tmp_path, ORIGINAL_UNIT)
    summary = summarize_evaluations(tmp_path, None, None)
    assert summary is not None and summary.value_unit is not None
    assert summary.value_unit.name == ORIGINAL_UNIT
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
    found = read_value_unit(tmp_path, read_evaluations(tmp_path, []))
    assert (None if found is None else found.name) == unit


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
    assert read_target(run_dir)[1] is None

    folder = tmp_path / "data" / "sales"
    write_recipe(folder, recipe_of(LOG))
    (folder / "dataset.yaml").write_text("created_at: '1'\n")
    digest = hashlib.sha256((folder / "dataset.yaml").read_bytes())
    (run_dir / "source.yaml").write_text(yaml.safe_dump({"dataset": {
        "path": "data/sales", "status": "hashed",
        "sha256": digest.hexdigest(),
    }}))
    found = read_value_unit(run_dir, evaluations)
    assert found is not None and found.name == LOG_UNIT
    assert read_target(run_dir)[1] == found
    (folder / "dataset.yaml").write_text("created_at: '2'\n")
    assert read_value_unit(run_dir, evaluations) is None
    assert read_target(run_dir)[1] is None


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
    project = f"/api/projects/{register(client, project_dir)}"
    apart = "です。データの列の値とはそのまま比べられません。"
    for step, mark, target, unit, text in (
        (LOG, None, LOG_UNIT, LOG_UNIT, f"{LOG_UNIT}{apart}"),
        (LOG, ORIGINAL_UNIT, LOG_UNIT, ORIGINAL_UNIT,
         "データの列の値と同じ単位です。"),
        (REMAKE, REBUILT_UNIT, REBUILT_UNIT, REBUILT_UNIT,
         f"{REBUILT_UNIT}{apart}"),
    ):
        write_recipe(run_dir / "inference" / "dataset", recipe_of(step))
        write_errors(run_dir, mark)
        listed, params = (
            next(
                run for run in client.get(f"{project}/{name}").json()
                if run["id"] == RUN
            ) for name in ("runs", "params")
        )
        detail = client.get(f"{project}/runs/{RUN}").json()
        for run in (listed, detail):
            assert run["target_unit"]["name"] == target
            assert run["evaluations"]["value_unit"]["name"] == unit
            assert run["target_kind"] == "value"
        assert params["target_kind"] == "value"
        assert params["target_unit"] == listed["target_unit"]
        assert params["value_unit"] == listed["evaluations"]["value_unit"]
        results = client.get(f"{project}/runs/{RUN}/results").json()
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
    (LOG, MAKE_OTHER), (MAKE_TARGET, LOG),
    ({"op": "log", "columns": TARGET},), (ENCODE, LOG),
    ({"op": "登録した手順", "columns": [TARGET]}, STANDARDIZE),
    (LOG, lead_step("range"), ahead_step(f"{TARGET}_lead1")),
    (LOG, lead_step("point"), STANDARDIZE),
    (ahead_step("rent"), {"op": "drop_missing", "columns": "auto"}),
    ({"op": "clip", "columns": [TARGET], "state": {"columns": [TARGET]}},),
    ({"op": "neighbor_rows", "columns": [TARGET], "offsets": [-1]}, LOG),
])
def test_value_steps_match_quest(
    name: str, changes: dict[str, Any], steps: tuple[dict[str, Any], ...]
) -> None:
    """
    目的変数の単位を変えた手順と値を作り直した手順の見分け方が, 学習の
    スクリプトと同じことを確かめる関数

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
    code = REGRESSION_UNIT[:REGRESSION_UNIT.index("\n\ndef unit_changes(")]
    space: dict[str, Any] = {"Dataset": object}
    exec(COVERS + code, space)
    assert space["SAME_UNIT_STEPS"] == SAME_UNIT_STEPS
    assert set(space["UNIT_STEPS"]) == set(SCALE_STEPS)
    recipe = recipe_of(*steps, **changes)
    expected = space["value_steps"](SimpleNamespace(recipe=recipe), name)
    assert value_steps(recipe, name) == expected
