import errno
import os
import time
from pathlib import Path
from typing import Optional

import pytest
import yaml
from fastapi.testclient import TestClient

from ml_dashboard.core import run_inputs
from ml_dashboard.core.models import RunInputs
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


def counted_loads(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """
    書いた直後のファイルもキャッシュするようにし, 実際に読んだ回数を数える
    ように差し替える関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    loads: list[Path]
        読んだ実験のディレクトリ (読むたびに足す)
    """
    loads: list[Path] = []
    load = run_inputs.load_run_inputs

    def counting(run_dir: Path) -> tuple[Optional[RunInputs], bool]:
        loads.append(run_dir)
        return load(run_dir)

    monkeypatch.setattr(run_inputs, "RACY_NS", 0)
    monkeypatch.setattr(run_inputs, "load_run_inputs", counting)

    return loads


def test_run_inputs_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    読む場所が変わらない間はキャッシュした結果を返し, 変わったら読み直す
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    None
    """
    loads = counted_loads(monkeypatch)
    write_inputs(tmp_path, ["temp_mean"])
    first = read_run_inputs(tmp_path)
    assert first is not None and first.features == ["temp_mean"]

    # 変わらなければ読まない. 返した結果を書き換えてもキャッシュは残る
    first.features.append("rain")
    second = read_run_inputs(tmp_path)
    assert second is not None and second.features == ["temp_mean"]
    assert len(loads) == 1

    # データセットの説明を書き換えたら読み直す
    write_inputs(tmp_path, ["temp_mean", "humidity"])
    third = read_run_inputs(tmp_path)
    assert third is not None and third.features == ["temp_mean", "humidity"]
    assert len(loads) == 2

    # 同じ大きさと更新の時刻のまま書き換えても, 変更の時刻で見分ける.
    # 変更の時刻が前と同じ刻みに入らないよう, 変わるまで待って書き換える
    dataset = tmp_path / run_inputs.DATASET_FILE
    info = dataset.stat()
    text = dataset.read_text().replace("humidity", "pressure")
    for _ in range(100):
        time.sleep(0.01)
        dataset.write_text(text)
        os.utime(dataset, ns=(info.st_atime_ns, info.st_mtime_ns))
        if dataset.stat().st_ctime_ns != info.st_ctime_ns:
            break
    changed = dataset.stat()
    assert changed.st_ctime_ns != info.st_ctime_ns
    assert changed.st_size == info.st_size
    assert changed.st_mtime_ns == info.st_mtime_ns
    fourth = read_run_inputs(tmp_path)
    assert fourth is not None and fourth.features[-1] == "pressure"

    # レシピをリンクに置き換えたら読み直し, リンクは読まない
    recipe = tmp_path / run_inputs.RECIPE_FILE
    outside = tmp_path / "outside.yaml"
    outside.write_text(recipe.read_text())
    recipe.unlink()
    recipe.symlink_to(outside)
    fifth = read_run_inputs(tmp_path)
    assert fifth is not None and fifth.steps is None

    # データセットの説明とレシピを両方消したら無い
    for name in ("dataset.yaml", "recipe.yaml"):
        (tmp_path / "inference" / "dataset" / name).unlink()
    assert read_run_inputs(tmp_path) is None


def test_run_inputs_cache_recent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    書いた直後のファイルはキャッシュせず, キャッシュは上限を超えたら長く
    使っていないものから捨てることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    None
    """
    loads = counted_loads(monkeypatch)
    write_inputs(tmp_path, ["temp_mean"])
    read_run_inputs(tmp_path)
    assert str(tmp_path) in run_inputs.INPUTS_CACHE

    # 書き換えた直後はキャッシュせず, 同じ実験の古い結果も捨てる
    monkeypatch.setattr(run_inputs, "RACY_NS", 10 ** 18)
    write_inputs(tmp_path, ["temp_mean", "rain"])
    read_run_inputs(tmp_path)
    assert str(tmp_path) not in run_inputs.INPUTS_CACHE
    read_run_inputs(tmp_path)
    assert len(loads) == 3

    # 上限を超えたら, 長く使っていない実験から捨てる
    monkeypatch.setattr(run_inputs, "RACY_NS", 0)
    monkeypatch.setattr(run_inputs, "MAX_ENTRIES", 2)
    monkeypatch.setattr(run_inputs, "INPUTS_CACHE", type(
        run_inputs.INPUTS_CACHE
    )())
    runs = [tmp_path / name for name in ("a", "b", "c")]
    for run_dir in runs:
        write_inputs(run_dir, ["x"])
    read_run_inputs(runs[0])
    read_run_inputs(runs[1])
    read_run_inputs(runs[0])
    read_run_inputs(runs[2])
    assert list(run_inputs.INPUTS_CACHE) == [str(runs[0]), str(runs[2])]


def test_run_inputs_cache_transient(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    一時的に読めなかった結果はキャッシュせず, 次に呼んだときに読み直す
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    None
    """
    loads = counted_loads(monkeypatch)
    write_inputs(tmp_path, ["temp_mean"])
    assert read_run_inputs(tmp_path) is not None
    assert str(tmp_path) in run_inputs.INPUTS_CACHE

    # 開けるファイルの数の上限で読めなかった結果は保存しない
    def failing(path: Path, limit: int) -> str:
        raise OSError(errno.EMFILE, "開けるファイルの数の上限")

    read_text = run_inputs.read_plain_text
    monkeypatch.setattr(run_inputs, "read_plain_text", failing)
    # (識別情報を変えずに読み直させるため, キャッシュの識別情報を外す)
    run_inputs.INPUTS_CACHE.pop(str(tmp_path))
    assert read_run_inputs(tmp_path) is None
    assert str(tmp_path) not in run_inputs.INPUTS_CACHE

    # ファイルは変わっていないが, 次は読み直して正しい結果を返す
    monkeypatch.setattr(run_inputs, "read_plain_text", read_text)
    found = read_run_inputs(tmp_path)
    assert found is not None and found.features == ["temp_mean"]
    assert len(loads) == 3
