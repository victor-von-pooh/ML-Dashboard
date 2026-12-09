"""
実験が学習に使った入力の列, 前処理の手順, 元のデータの読み方を読む

学習のスクリプトが推論パッケージにコピーしたデータセットの説明
(inference/dataset/dataset.yaml) と前処理のレシピ (recipe.yaml) を読む.
プロジェクトのデータセットは書き出し直すと上書きされるので, 実験ごとに
コピーしたものを読んで, 条件を変えた実験の違い (列を足した, 手順を
変えた, 目的変数の作り方を変えた) を見分ける
"""

from pathlib import Path
from typing import Any, Optional

import yaml

from ml_dashboard.core.models import RunInputs, RunReading, RunStep
from ml_dashboard.core.run_files import RunFileError, read_plain_text

# 推論パッケージにコピーしたデータセットの説明とレシピ (ML-Inference の仕様)
DATASET_FILE = Path("inference") / "dataset" / "dataset.yaml"
RECIPE_FILE = Path("inference") / "dataset" / "recipe.yaml"

# 読む大きさの上限 (列の名前と手順だけなので小さい)
MAX_INPUT_BYTES = 1024 * 1024


def read_mapping(path: Path) -> Optional[dict[str, Any]]:
    """
    YAML のファイルを辞書で読む関数

    Parameters
    ----------
    path: Path
        ファイルのパス

    Returns
    ----------
    data: Optional[dict[str, Any]]
        中身. ファイルが無い, リンク, 普通のファイルでない, 大きすぎる,
        読めない, 中身が辞書でないときは None
    """
    try:
        data = yaml.safe_load(read_plain_text(path, MAX_INPUT_BYTES))
    except (OSError, RunFileError, UnicodeDecodeError, yaml.YAMLError):
        return None

    return data if isinstance(data, dict) else None


def names_of(value: Any) -> Optional[list[str]]:
    """
    列の名前の並びを取り出す関数

    Parameters
    ----------
    value: Any
        列の名前か {name: ...} の並び

    Returns
    ----------
    names: Optional[list[str]]
        列の名前 (並びでなければ None. 名前の無い項目は飛ばす)
    """
    if not isinstance(value, list):
        return None
    names = []
    for item in value:
        name = item.get("name") if isinstance(item, dict) else item
        if isinstance(name, str) and name:
            names.append(name)

    return names


def reading_of(dataset: Optional[dict[str, Any]]) -> Optional[RunReading]:
    """
    データセットの説明から元のデータの読み方を取り出す関数

    Parameters
    ----------
    dataset: Optional[dict[str, Any]]
        データセットの説明

    Returns
    ----------
    reading: Optional[RunReading]
        読み込みの名前 (loader) と設定 (options). source か loader が
        無い説明 (読み方を記録していない前の実験) は None. options が
        辞書でなければ空の設定. 設定を API で返せない (文字列でない
        キーなど) ときも None
    """
    source = dataset.get("source") if dataset else None
    if not isinstance(source, dict):
        return None
    loader = source.get("loader")
    if not isinstance(loader, str) or not loader:
        return None
    options = source.get("options")
    # 文字列でないキーや JSON にできない値 (YAML の日時, バイト列など)
    # は API で返せないので, 読めない読み方として扱う
    try:
        reading = RunReading(
            loader=loader,
            options=options if isinstance(options, dict) else {},
        )
        reading.model_dump_json()
    except ValueError:
        return None

    return reading


def read_run_inputs(run_dir: Path) -> Optional[RunInputs]:
    """
    実験が学習に使った入力の列, 前処理の手順, 元のデータの読み方を読む
    関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    inputs: Optional[RunInputs]
        入力の列 (features), 手順 (steps), 読み方 (reading). どれも
        読めなければ None (推論パッケージの無い実験など)
    """
    dataset = read_mapping(run_dir / DATASET_FILE)
    recipe = read_mapping(run_dir / RECIPE_FILE)
    features = names_of(dataset.get("features")) if dataset else None
    steps: Optional[list[RunStep]] = None
    raw = recipe.get("steps") if recipe else None
    if isinstance(raw, list):
        steps = []
        for step in raw:
            if not isinstance(step, dict) or not isinstance(
                step.get("op"), str
            ):
                continue
            columns = names_of(step.get("columns")) or []
            steps.append(RunStep(op=step["op"], columns=columns))
    reading = reading_of(dataset)
    if features is None and steps is None and reading is None:
        return None
    inputs = RunInputs(features=features, steps=steps, reading=reading)

    return inputs
