"""
実験が学習に使った入力の列, 前処理の手順, 元のデータの読み方を読む

学習のスクリプトが推論パッケージにコピーしたデータセットの説明
(inference/dataset/dataset.yaml) と前処理のレシピ (recipe.yaml) を読む.
プロジェクトのデータセットは書き出し直すと上書きされるので, 実験ごとに
コピーしたものを読んで, 条件を変えた実験の違い (列を足した, 手順を
変えた, 目的変数の作り方を変えた) を見分ける

実験の一覧は実験ごとにこれを読むので, 読んだ結果をファイルの識別情報が
変わらない間はキャッシュする
"""

import threading
import time
from collections import OrderedDict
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

# YAML の読み方. 番号に変えた値の多いレシピは大きく, 一覧では実験の数だけ
# 読むので, C で書いた速いほうを使う (無い環境では Python のほう)
YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

# 識別情報を見る場所 (推論パッケージ, データセットのディレクトリ, 2 つの
# ファイル. ディレクトリの変更の時刻は中の名前の足し引きで進む)
WATCHED = (
    Path("inference"), Path("inference") / "dataset", DATASET_FILE,
    RECIPE_FILE
)

# キャッシュする実験の数の上限 (超えたら長く使っていないものから捨てる)
MAX_ENTRIES = 1000

# 更新か変更の時刻が今からこの時間以内の場所があれば, キャッシュしない.
# 単位はナノ秒 (タイムスタンプの精度より短い間隔で続けて書き換えられると,
# 識別情報が変わらないことがあるため. ハッシュ値のキャッシュと同じ)
RACY_NS = 2_000_000_000

# 実験のディレクトリごとの, 識別情報と読んだ結果 (古い順)
Identity = tuple[Optional[tuple[int, ...]], ...]
INPUTS_CACHE: OrderedDict[str, tuple[Identity, Optional[RunInputs]]] = (
    OrderedDict()
)
INPUTS_LOCK = threading.Lock()


def read_mapping(path: Path) -> tuple[Optional[dict[str, Any]], bool]:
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
    stable: bool
        ファイルが変わらない間は同じ結果になるか. 無いファイルと, 開けた
        が使えない中身 (リンク, 大きすぎる, 壊れた YAML など) は True.
        他の OSError (権限, 開けるファイルの数の上限など) は一時的な
        失敗かもしれないので False
    """
    try:
        data = yaml.load(
            read_plain_text(path, MAX_INPUT_BYTES), Loader=YAML_LOADER
        )
    except (FileNotFoundError, NotADirectoryError):
        return None, True
    except (RunFileError, UnicodeDecodeError, yaml.YAMLError):
        return None, True
    except OSError:
        return None, False

    return (data if isinstance(data, dict) else None), True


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


def identity_of(run_dir: Path) -> tuple[Identity, int]:
    """
    読む場所の識別情報を集める関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    identity: Identity
        WATCHED の場所ごとの (デバイス, inode, 大きさ, 更新の時刻, 変更の
        時刻, 種類). リンクは辿らない (リンクに置き換えたことも見分ける
        ため). 無いか調べられない場所は None
    recent: int
        更新か変更の時刻のうち最も新しいもの (ナノ秒. 無ければ 0)
    """
    found: list[Optional[tuple[int, ...]]] = []
    recent = 0
    for name in WATCHED:
        try:
            info = (run_dir / name).lstat()
        except OSError:
            found.append(None)
            continue
        found.append((
            info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns,
            info.st_ctime_ns, info.st_mode
        ))
        recent = max(recent, info.st_mtime_ns, info.st_ctime_ns)
    identity = tuple(found)

    return identity, recent


def read_run_inputs(run_dir: Path) -> Optional[RunInputs]:
    """
    実験が学習に使った入力の列, 前処理の手順, 元のデータの読み方を, 読む
    場所が変わらない間はキャッシュした結果で返す関数

    読む場所 (WATCHED) の識別情報が全て同じ間だけ使う. 識別情報は読む前に
    集めるので, 読んでいる間に書き換えられても, 次に呼んだときに読み直す.
    更新か変更の時刻が今に近い (RACY_NS 以内の) 場所があればキャッシュ
    しない

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    inputs: Optional[RunInputs]
        load_run_inputs と同じ (呼ぶ側が書き換えても残らないようコピー)
    """
    identity, recent = identity_of(run_dir)
    # 識別情報を取った直後の時刻 (読む時間で判定が変わらないため)
    now = time.time_ns()
    key = str(run_dir)
    with INPUTS_LOCK:
        cached = INPUTS_CACHE.get(key)
        if cached is not None and cached[0] == identity:
            INPUTS_CACHE.move_to_end(key)
            hit = cached[1]
            return hit.model_copy(deep=True) if hit is not None else None

    # 書いた直後の場所があるか, 一時的に読めなかった場合はキャッシュせず,
    # 同じ実験の古い結果も捨てる
    inputs, stable = load_run_inputs(run_dir)
    if not stable or now - recent < RACY_NS:
        with INPUTS_LOCK:
            INPUTS_CACHE.pop(key, None)
        return inputs
    with INPUTS_LOCK:
        INPUTS_CACHE.pop(key, None)
        INPUTS_CACHE[key] = (
            identity,
            inputs.model_copy(deep=True) if inputs is not None else None
        )
        while len(INPUTS_CACHE) > MAX_ENTRIES:
            INPUTS_CACHE.popitem(last=False)

    return inputs


def load_run_inputs(
    run_dir: Path
) -> tuple[Optional[RunInputs], bool]:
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
    stable: bool
        2 つのファイルのどちらも, 一時的な失敗なく読めたか (偽なら
        キャッシュしない)
    """
    dataset, dataset_stable = read_mapping(run_dir / DATASET_FILE)
    recipe, recipe_stable = read_mapping(run_dir / RECIPE_FILE)
    stable = dataset_stable and recipe_stable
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
        return None, stable
    inputs = RunInputs(features=features, steps=steps, reading=reading)

    return inputs, stable
