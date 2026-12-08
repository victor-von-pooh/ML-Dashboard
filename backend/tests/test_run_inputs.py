from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from ml_dashboard.core.run_inputs import read_run_inputs

from test_api import register

# 推論パッケージを持たせる実験
RUN = "demo/2026-11-08/10-00-00"


def write_inputs(run_dir: Path, features: list[str]) -> None:
    """
    推論パッケージに写したデータセットの説明とレシピを書く関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    features: list[str]
        入力の列

    Returns
    ----------
    None
    """
    folder = run_dir / "inference" / "dataset"
    folder.mkdir(parents=True, exist_ok=True)
    dataset = {"features": [{"name": name} for name in features]}
    (folder / "dataset.yaml").write_text(yaml.safe_dump(dataset))
    recipe = {"steps": [
        {"op": "drop_columns", "columns": ["date", "cloud"],
         "state": {"columns": ["date", "cloud"]}},
        {"op": "standardize", "columns": "auto"},
        {"columns": ["x"]},
    ]}
    (folder / "recipe.yaml").write_text(yaml.safe_dump(recipe))


def test_run_inputs(client: TestClient, project_dir: Path) -> None:
    """
    実験の一覧と詳細が, 学習に使った入力の列と前処理の手順を返すことを
    確かめる関数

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
    project_id = register(client, project_dir)
    run_dir = project_dir / "outputs" / RUN
    runs = client.get(f"/api/projects/{project_id}/runs").json()
    assert all(run["inputs"] is None for run in runs)

    # 手順の名前の無い項目は飛ばし, 列を書かない手順は空の列
    write_inputs(run_dir, ["temp_mean", "rain"])
    runs = client.get(f"/api/projects/{project_id}/runs").json()
    found = next(run for run in runs if run["id"] == RUN)
    assert found["inputs"] == {
        "features": ["temp_mean", "rain"],
        "steps": [
            {"op": "drop_columns", "columns": ["date", "cloud"]},
            {"op": "standardize", "columns": []},
        ],
    }
    detail = client.get(f"/api/projects/{project_id}/runs/{RUN}").json()
    assert detail["inputs"]["features"] == ["temp_mean", "rain"]


def test_run_inputs_unreadable(tmp_path: Path) -> None:
    """
    読めない説明とリンクを, 無いものとして扱うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    assert read_run_inputs(tmp_path) is None
    folder = tmp_path / "inference" / "dataset"
    folder.mkdir(parents=True)
    (folder / "dataset.yaml").write_text("[")
    assert read_run_inputs(tmp_path) is None

    # リンクは読まない (実験のディレクトリの外を読まないため)
    outside = tmp_path / "outside.yaml"
    outside.write_text(yaml.safe_dump({"steps": [{"op": "lag"}]}))
    (folder / "recipe.yaml").symlink_to(outside)
    assert read_run_inputs(tmp_path) is None
