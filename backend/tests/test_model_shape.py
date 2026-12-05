import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from ml_dashboard.core.model_shape import SHAPE_CACHE, compare_shapes
from ml_dashboard.core.models import ModelShapeCheck
from ml_dashboard.core.requirements import REPORT_CACHE

# 骨組みの型の判定に ML-Quest (追加の依存 problem) を使う
quest = pytest.importorskip("ml_quest")

# データセットとモデルの定義を持つ default の config
SHAPE_CONFIG = """\
experiment:
  name: demo
  output_dir: outputs
data:
  dataset: outputs/dataset
model:
  spec: models/model.yaml
"""

# 入れる先の環境の ML-EDA の代わり (dataset.yaml の test_info をそのまま返す)
FAKE_EDA = """\
from pathlib import Path

import yaml


def model_inputs(path):
    info = yaml.safe_load((Path(path) / "dataset.yaml").read_text())
    return info["test_info"]
"""

# 入れる先の環境の ML-ModelControl の代わり (出力の形を, 入力 x の先頭の
# 次元と全結合の out_features で返す)
FAKE_MODELCONTROL = """\
def infer(spec):
    batch = spec["inputs"]["x"]["shape"][0]
    width = spec["nodes"]["fc"]["params"]["out_features"]
    name = next(iter(spec["outputs"]))
    return {"outputs": {name: {"kind": "tensor", "shape": [batch, width]}}}
"""

# 列を 6 つ使う 2 クラスの分類のデータセット (model_inputs の結果)
CHURN_INFO = {
    "inputs": [{"name": "x", "shape": [None, 6], "dtype": "float32"}],
    "task": "classification",
    "target": "churn",
    "classes": ["no", "yes"],
    "target_kind": None,
    "outputs": 2,
}


@pytest.fixture(autouse=True)
def clear_cache() -> Iterator[None]:
    """
    確かめた結果の覚えをテストごとに捨てる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    REPORT_CACHE.clear()
    SHAPE_CACHE.clear()
    yield
    REPORT_CACHE.clear()
    SHAPE_CACHE.clear()


def model_spec(width: int, classes: int) -> dict[str, Any]:
    """
    入力 x と全結合 1 つのモデルの定義を作る関数

    Parameters
    ----------
    width: int
        入力 x の最後の次元の大きさ
    classes: int
        出力 logits の大きさ

    Returns
    ----------
    spec: dict[str, Any]
        モデルの定義
    """
    spec = {
        "inputs": {"x": {"shape": [8, width]}},
        "nodes": {"fc": {
            "unit": "linear", "inputs": ["x"],
            "params": {"out_features": classes}
        }},
        "outputs": {"logits": "fc"},
    }

    return spec


def make_project(
    tmp_path: Path, project_dir: Path, spec: dict[str, Any],
    example: str = "解約の引き止め", fakes: bool = True
) -> Path:
    """
    問題の設定, データセット, モデルの定義を置き, 入れる先の Python を
    作る関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    project_dir: Path
        プロジェクトのディレクトリ
    spec: dict[str, Any]
        モデルの定義
    example: str = "解約の引き止め"
        problem.yaml にする ML-Quest の見本の名前 (空なら置かない)
    fakes: bool = True
        入れる先の環境に ML-EDA と ML-ModelControl の代わりを入れるか.
        偽なら, 読み込むと ImportError になる ML-EDA の代わりを置く (テストを
        動かす環境に ML-EDA があっても, 無い場合を再現するため)

    Returns
    ----------
    python: Path
        入れる先の Python (ダッシュボードの Python を呼ぶスクリプト)
    """
    (project_dir / "configs" / "default" / "train.yaml").write_text(
        SHAPE_CONFIG, encoding="utf-8"
    )
    if example:
        problem = quest.example_problem(example)
        (project_dir / "problem.yaml").write_text(
            yaml.safe_dump(problem, allow_unicode=True), encoding="utf-8"
        )
    dataset = project_dir / "outputs" / "dataset"
    dataset.mkdir(parents=True)
    (dataset / "dataset.yaml").write_text(
        yaml.safe_dump({"test_info": CHURN_INFO}), encoding="utf-8"
    )
    (project_dir / "models").mkdir()
    (project_dir / "models" / "model.yaml").write_text(
        yaml.safe_dump(spec), encoding="utf-8"
    )

    # 代わりのライブラリは PYTHONPATH で入れる (ダッシュボードの
    # PYTHONPATH は確認のプロセスに引き継がないので, スクリプトの中で)
    library = tmp_path / "fake_libraries"
    (library / "ml_eda").mkdir(parents=True)
    (library / "ml_eda" / "__init__.py").write_text(FAKE_EDA)
    (library / "ml_modelcontrol").mkdir()
    (library / "ml_modelcontrol" / "__init__.py").write_text(
        FAKE_MODELCONTROL
    )
    missing = tmp_path / "missing_libraries"
    (missing / "ml_eda").mkdir(parents=True)
    (missing / "ml_eda" / "__init__.py").write_text(
        'raise ImportError("ML-EDA は入っていません")\n'
    )
    python = tmp_path / "env" / "bin" / "python"
    python.parent.mkdir(parents=True)
    path = f'PYTHONPATH="{library if fakes else missing}" '
    python.write_text(f'#!/bin/sh\n{path}exec "{sys.executable}" "$@"\n')
    python.chmod(0o755)

    return python


def readiness_of(
    client: TestClient, project_dir: Path, python: Path
) -> dict[str, Any]:
    """
    プロジェクトを登録し, 学習の準備を読む関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    python: Path
        学習に使う Python

    Returns
    ----------
    readiness: dict[str, Any]
        学習の準備
    """
    response = client.post(
        "/api/projects",
        json={"path": str(project_dir), "python": str(python)}
    )
    assert response.status_code == 201
    project_id = response.json()["id"]
    readiness: dict[str, Any] = client.get(
        f"/api/projects/{project_id}/readiness"
    ).json()

    return readiness


def test_matching_spec(
    client: TestClient, project_dir: Path, tmp_path: Path
) -> None:
    """
    データセットと形の合う定義は, 合わない所が無く準備ができることを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    python = make_project(tmp_path, project_dir, model_spec(6, 2))
    readiness = readiness_of(client, project_dir, python)

    assert readiness["model_shape"] == {
        "checked": True, "findings": [], "note": None
    }
    assert readiness["ready"] is True


def test_input_width_mismatch(
    client: TestClient, project_dir: Path, tmp_path: Path
) -> None:
    """
    入力の幅がデータセットと違う定義は準備ができていないとし, 直した定義を
    覚えた結果を使わずに確かめ直すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    python = make_project(tmp_path, project_dir, model_spec(16, 2))
    readiness = readiness_of(client, project_dir, python)

    assert readiness["model_shape"]["checked"] is True
    assert readiness["model_shape"]["findings"] == [
        "入力 x の形をデータセットの形 [バッチ, 6] にしてください "
        "(今は [8, 16])."
    ]
    assert readiness["model_spec"]["exists"] is True
    assert readiness["ready"] is False

    # 定義を直すと, ファイルの大きさが変わるので確かめ直す
    (project_dir / "models" / "model.yaml").write_text(
        yaml.safe_dump({**model_spec(6, 2), "note": "fixed"}),
        encoding="utf-8"
    )
    project_id = client.get("/api/projects").json()[0]["id"]
    fixed = client.get(f"/api/projects/{project_id}/readiness").json()
    assert fixed["model_shape"]["findings"] == []
    assert fixed["ready"] is True


def test_class_count_mismatch(
    client: TestClient, project_dir: Path, tmp_path: Path
) -> None:
    """
    出力の大きさがクラスの数と違う定義と, データセットに無い入力を持つ
    定義を, 合わない所として出すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    spec = model_spec(6, 3)
    spec["inputs"]["mask"] = {"shape": [8, 6]}
    python = make_project(tmp_path, project_dir, spec)
    readiness = readiness_of(client, project_dir, python)

    assert readiness["model_shape"]["findings"] == [
        "入力 mask はデータセットにありません.",
        "出力 logits の最後の次元をクラスの数 (2) にしてください (今は 3).",
    ]
    assert readiness["ready"] is False


def test_unchecked_without_eda(
    client: TestClient, project_dir: Path, tmp_path: Path
) -> None:
    """
    入れる先の環境に ML-EDA が無い場合は確認していないとし, 準備を止め
    ないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    python = make_project(
        tmp_path, project_dir, model_spec(16, 3), fakes=False
    )
    readiness = readiness_of(client, project_dir, python)

    shape = readiness["model_shape"]
    assert shape["checked"] is False
    assert shape["findings"] == []
    assert "ML-EDA を読み込めません" in shape["note"]
    assert readiness["ready"] is True


def test_other_skeletons_not_checked(
    client: TestClient, project_dir: Path, tmp_path: Path
) -> None:
    """
    列の予測でない骨組みのプロジェクトは形を比べないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    python = make_project(
        tmp_path, project_dir, model_spec(16, 3),
        example="クーポンを配る相手 (効果の見積もり)"
    )
    readiness = readiness_of(client, project_dir, python)

    assert readiness["model_shape"] is None
    assert readiness["ready"] is True


def test_project_without_problem(
    client: TestClient, project_dir: Path, tmp_path: Path
) -> None:
    """
    問題の設定の無いプロジェクト (自作の学習スクリプトがあり得る) は形を
    比べないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    python = make_project(
        tmp_path, project_dir, model_spec(16, 3), example=""
    )
    readiness = readiness_of(client, project_dir, python)

    assert readiness["model_shape"] is None
    assert readiness["ready"] is True


def test_compare_shapes() -> None:
    """
    確認のスクリプトの結果から合わない所を求める比べ方を, 次元の数の違い,
    決まらない次元, 回帰と 3 次元の出力, 推定できない出力, 壊れた結果で
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    regression = {**CHURN_INFO, "task": "regression", "outputs": 1}
    regression["inputs"] = [
        {"name": "x", "shape": [None, None, 6]},
        {"shape": [None, 2]},
    ]

    # 決まらない次元は比べず, 名前の無い入力は飛ばす
    check = compare_shapes({
        "dataset": regression, "spec_inputs": {"x": [8, 3, 6]},
        "spec_outputs": ["y"],
        "inferred": {"value": {"kind": "tensor", "shape": [8, 3, 1]}},
    })
    assert check.checked is True
    assert check.findings == [
        "出力 y を (件数, 1) か (件数,) の形にしてください (今は [8, 3, 1])."
    ]

    # 回帰は squeeze(-1) で読むので (件数,) も合い, 2 次元は最後の次元で
    # 比べる. 形を省いた入力は比べずに知らせる
    for shape, found in (
        ([8], []),
        ([8, 3], ["出力 y の最後の次元を 1 にしてください (今は 3)."]),
    ):
        check = compare_shapes({
            "dataset": regression, "spec_inputs": {"x": None},
            "spec_outputs": ["y"],
            "inferred": {"value": {"kind": "tensor", "shape": shape}},
        })
        assert check.findings == found
        assert check.note == (
            "入力 x は形を書いていないので, 形は確認していません."
        )

    # 分類の 2 次元でない出力と, 今の形の決まらない次元
    check = compare_shapes({
        "dataset": CHURN_INFO, "spec_inputs": {"x": [None, 16]},
        "spec_outputs": ["logits"],
        "inferred": {"value": {"kind": "tensor", "shape": [4, 2, 1]}},
    })
    assert check.findings == [
        "入力 x の形をデータセットの形 [バッチ, 6] にしてください "
        "(今は [バッチ, 16]).",
        "出力 logits を (件数, クラスの数 (2)) の形にしてください "
        "(今は [4, 2, 1]).",
    ]

    # 次元の数の違いと, 推定できない出力の知らせ
    check = compare_shapes({
        "dataset": regression, "spec_inputs": {"x": [8, 6]},
        "spec_outputs": ["y"], "inferred": {"reason": "壊れています"},
    })
    assert check.findings == [
        "入力 x の形をデータセットの形 [バッチ, 不定, 6] にしてください "
        "(今は [8, 6])."
    ]
    assert check.note == (
        "出力 y の形を推定できないので, 大きさは確認していません: "
        "壊れています."
    )

    # テンソルでない出力と, 比べない条件 (出力が 2 つ)
    check = compare_shapes({
        "dataset": regression, "spec_inputs": {"x": [8, 3, 6]},
        "spec_outputs": ["y"],
        "inferred": {"value": {"kind": "tuple", "shape": None}},
    })
    assert check.findings == []
    assert check.note is not None and "テンソルではありません" in check.note
    check = compare_shapes({
        "dataset": regression, "spec_inputs": {"x": [8, 3, 6]},
        "spec_outputs": ["y", "z"], "inferred": None,
    })
    assert check.findings == [] and check.note is None

    # 壊れた結果は確認していない
    check = compare_shapes({"dataset": [], "spec_inputs": {}})
    assert check.checked is False


def test_forgotten_result_not_kept() -> None:
    """
    覚えを捨てた時刻より前に始めた確認の結果は覚えない (環境のジョブの
    途中の結果を残さない) ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    key = ("/env/bin/python", "spec", 1, 1, "data", 1, 1)
    check = ModelShapeCheck(checked=True)
    started = time.monotonic()
    SHAPE_CACHE.forget("/env/bin/python")
    SHAPE_CACHE.put(key, check, started)
    assert SHAPE_CACHE.get(key) is None
    SHAPE_CACHE.put(key, check, time.monotonic())
    assert SHAPE_CACHE.get(key) == check


def test_output_unchecked_without_modelcontrol(
    client: TestClient, project_dir: Path, tmp_path: Path
) -> None:
    """
    入れる先の環境に ML-ModelControl が無い場合は, 入力だけを比べ, 出力
    を確認していないことを知らせることを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    python = make_project(tmp_path, project_dir, model_spec(6, 3))
    fake = tmp_path / "fake_libraries" / "ml_modelcontrol" / "__init__.py"
    fake.write_text("raise ImportError('no modelcontrol')\n")
    readiness = readiness_of(client, project_dir, python)

    shape = readiness["model_shape"]
    assert shape["checked"] is True
    assert shape["findings"] == []
    assert "ML-ModelControl を読み込めません" in shape["note"]
    assert readiness["ready"] is True
