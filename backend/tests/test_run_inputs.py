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
        "reading": None,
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


def test_run_inputs_reading(tmp_path: Path) -> None:
    """
    データセットの説明から元のデータの読み方を読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    folder = tmp_path / "inference" / "dataset"
    folder.mkdir(parents=True)
    derive = [{"name": "umbrella", "column": "rain", "compare": ">=",
               "value": "5"}]
    source = {"name": "weather.csv", "loader": "csv",
              "options": {"data_start": 6, "derive": derive}}
    dataset = {"features": [{"name": "temp_mean"}], "source": source}
    (folder / "dataset.yaml").write_text(yaml.safe_dump(dataset))
    inputs = read_run_inputs(tmp_path)
    assert inputs is not None and inputs.reading is not None
    assert inputs.reading.loader == "csv"
    assert inputs.reading.options == {"data_start": 6, "derive": derive}

    # 設定が辞書でなければ空の設定
    source["options"] = "broken"
    (folder / "dataset.yaml").write_text(yaml.safe_dump(dataset))
    inputs = read_run_inputs(tmp_path)
    assert inputs is not None and inputs.reading is not None
    assert inputs.reading.options == {}

    # 読み込みの名前が無い説明 (読み方を記録していない前の実験) は None
    del source["loader"]
    (folder / "dataset.yaml").write_text(yaml.safe_dump(dataset))
    inputs = read_run_inputs(tmp_path)
    assert inputs is not None and inputs.reading is None
    assert inputs.features == ["temp_mean"]

    # 読み方だけ読めれば, 列と手順は None
    (folder / "dataset.yaml").write_text(
        yaml.safe_dump({"source": {"loader": "parquet"}})
    )
    inputs = read_run_inputs(tmp_path)
    assert inputs is not None and inputs.reading is not None
    assert inputs.features is None and inputs.steps is None
    assert inputs.reading.options == {}


def test_run_inputs_reading_unreadable(tmp_path: Path) -> None:
    """
    API で返せない読み方の設定を, 読めないものとして扱うことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    folder = tmp_path / "inference" / "dataset"
    folder.mkdir(parents=True)
    # 文字列でないキーと, UTF-8 で読めないバイト列の値
    for options in ("{1: a}", "{data: !!binary /w==}"):
        (folder / "dataset.yaml").write_text(
            "features: [temp_mean]\n"
            f"source: {{loader: csv, options: {options}}}\n"
        )
        inputs = read_run_inputs(tmp_path)
        assert inputs is not None and inputs.reading is None
        assert inputs.features == ["temp_mean"]
