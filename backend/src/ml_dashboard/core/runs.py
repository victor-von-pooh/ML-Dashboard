import csv
import io
import json
import math
import os
import re
import socket
import subprocess
import threading
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, cast

from omegaconf import OmegaConf
from pydantic import ValidationError

from ml_dashboard.core.logs import (
    DEFAULT_FORMAT,
    find_message,
    parse_env,
    parse_epoch_metrics,
    parse_log,
    parse_number,
    parse_packages,
)
from ml_dashboard.core.models import (
    BestValue,
    EarlyStop,
    FileKind,
    History,
    LogEntry,
    LrPoint,
    Mode,
    ModelParam,
    OptimizerInfo,
    ParamValue,
    Progress,
    RunDatasetMark,
    RunDetail,
    RunEvaluations,
    RunFile,
    RunModelSpec,
    RunParams,
    RunSource,
    RunStatus,
    RunSummary,
)
from ml_dashboard.core.run_files import (
    MAX_CSV_BYTES,
    MAX_JSON_BYTES,
    MAX_YAML_BYTES,
    open_plain,
    open_plain_text,
    plain_stat,
    read_plain,
    read_plain_text,
)
from ml_dashboard.core.run_inputs import read_run_inputs
from ml_dashboard.unexpected import message_of

# 実験のディレクトリの日付と時刻の名前
DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
TIME_PATTERN = re.compile(r"^(\d{2})-(\d{2})-(\d{2})(?:_(\d+))?$")

# モデルの定義のコピーの中身の SHA-256 (ML-Found の source.yaml. 16 進の小文字)
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")

# ファイルの種類の判定に使う拡張子
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp"}
# 画面の <audio> で再生する音のファイル
AUDIO_SUFFIXES = {".wav", ".mp3", ".ogg", ".flac", ".m4a"}
CHECKPOINT_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors"}
TEXT_SUFFIXES = {".yaml", ".yml", ".csv", ".log", ".patch", ".json", ".txt"}

# run.json の final_weights の値 (final_model.pt の重み)
FINAL_WEIGHTS = ("best", "last", "partial", "begin")

# 更新ごとの学習率をグラフに渡す点の数の上限
MAX_LR_STEPS = 5000

# lr_steps.csv の見出しの行として読む大きさの上限 (バイト)
MAX_HEADER_BYTES = 1024 * 1024

# 詳細の画面に返す model_summary.csv の行数の上限
MAX_MODEL_SUMMARY_ROWS = 2000

# プロセスの起動の時刻を読む ps を待つ秒数
PS_TIMEOUT_SEC = 2.0

# ジョブか実験の開始の時刻から, そのプロセスが始まるまでに許す秒数
# (ジョブはプロセスを作る直前に, 実験は学習のプロセスの中で開始の時刻を
# 取るので, 本物は開始より前か直後に始まる. 時計の合わせ直しで ps の時刻が
# ずれても本物を外さない幅)
PROCESS_START_SLACK_SEC = 60.0

# 学習の記録が変わらないまま, 学習が終わったものにするまでの秒数
# (ML-Found はバッチごとに進み具合を書き直すので, 本物は 1 バッチなどの
# 1 つの処理がこれを超えない限り書く)
JOB_STALL_SEC = 3600.0

# 学習の記録が止まったかを数える間に, 読み直しの間が空いたら数え直す秒数
# (プロセスや VM の一時停止の後, 再開して最初に読んだ 1 回で決めないため)
JOB_STALL_GAP_SEC = 300.0

# 学習中に ML-Found が書き直す実験の記録 (どれかが変われば学習は生きている)
LIVE_FILES = ("progress.json", "run.json", "train.log")

# 実験の記録のファイルごとの (i-node, 大きさ, 更新の時刻), 無ければ None
RunStamp = tuple[Optional[tuple[int, int, int]], ...]

# 学習の記録が止まっている時間の記録 (記録の状態, 変わらなくなった時刻,
# 最後に読んだ時刻. 時刻は単調な時計の値)
StallSeen = tuple[RunStamp, float, float]

# 実験のディレクトリのパスごとに, 学習の記録が止まっている時間を持つ.
# 起動の時刻で同じプロセスかを確認できない実行中の実験だけが対象.
# 一覧と詳細の読み込みは別々のスレッドで動くので, 読み書きはロックの中で行う
RUN_STALLS: dict[str, StallSeen] = {}
RUN_STALLS_LOCK = threading.Lock()


class RunNotFoundError(Exception):
    pass


def is_valid_date(name: str) -> bool:
    """
    日付のディレクトリ名が実在する日付かを判定する関数

    Parameters
    ----------
    name: str
        ディレクトリ名

    Returns
    ----------
    valid: bool
        YYYY-MM-DD の形で実在する日付かどうか
    """
    if not DATE_PATTERN.match(name):
        return False
    try:
        datetime.strptime(name, "%Y-%m-%d")
    except ValueError:
        return False
    valid = True

    return valid


def run_sort_key(run_dir: Path) -> tuple[str, str, int]:
    """
    実験のディレクトリを開始した順に並べるための値を作る関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    key: tuple[str, str, int]
        日付, 時刻, 同じ秒に始めた実験の連番
    """
    match = TIME_PATTERN.match(run_dir.name)
    suffix = int(match.group(4)) if match and match.group(4) else 0
    key = (run_dir.parent.name, run_dir.name[:8], suffix)

    return key


def is_run_dir(path: Path, output_dir: Path) -> bool:
    """
    ML-Found の実験のディレクトリかを判定する関数

    Parameters
    ----------
    path: Path
        判定するディレクトリ
    output_dir: Path
        プロジェクトの出力先

    Returns
    ----------
    valid: bool
        出力先の中にあり, 日付と時刻の名前で config.yaml を持つかどうか
    """
    # シンボリックリンクで出力先の外を指すものは対象外
    try:
        inside = path.resolve().is_relative_to(output_dir.resolve())
    except OSError:
        return False
    valid = (
        inside and path.is_dir() and is_valid_date(path.parent.name)
        and TIME_PATTERN.match(path.name) is not None
        and (path / "config.yaml").is_file()
    )

    return valid


def find_run_dirs(output_dirs: list[Path]) -> list[tuple[Path, Path]]:
    """
    出力先から実験のディレクトリを探す関数

    Parameters
    ----------
    output_dirs: list[Path]
        プロジェクトの出力先 (experiment.output_dir) の候補

    Returns
    ----------
    runs: list[tuple[Path, Path]]
        出力先と実験のディレクトリの組, 新しい順
    """
    # 名前, 日付, 時刻の 3 階層で, ML-Found が書く config があるもの
    runs: list[tuple[Path, Path]] = []
    for output_dir in output_dirs:
        if not output_dir.is_dir():
            continue
        runs.extend(
            (output_dir, path) for path in output_dir.glob("*/*/*")
            if is_run_dir(path, output_dir)
        )
    runs.sort(key=lambda item: run_sort_key(item[1]), reverse=True)

    return runs


def make_run_id(output_dir: Path, run_dir: Path) -> str:
    """
    実験の ID を作る関数

    Parameters
    ----------
    output_dir: Path
        プロジェクトの出力先
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    run_id: str
        <name>/<日付>/<時刻> の形の ID
    """
    run_id = run_dir.relative_to(output_dir).as_posix()

    return run_id


def resolve_run_dir(output_dirs: list[Path], run_id: str) -> Path:
    """
    実験の ID からディレクトリを取得する関数

    Parameters
    ----------
    output_dirs: list[Path]
        プロジェクトの出力先の候補
    run_id: str
        <name>/<日付>/<時刻> の形の ID

    Returns
    ----------
    run_dir: Path
        実験のディレクトリ
    """
    # 3 階層の名前の形を先に確かめ, 出力先の外への移動を拒否
    parts = run_id.split("/")
    valid = (
        len(parts) == 3 and parts[0] not in ("", ".", "..")
        and is_valid_date(parts[1]) and TIME_PATTERN.match(parts[2])
    )
    if valid:
        for output_dir in output_dirs:
            run_dir = output_dir / run_id
            if is_run_dir(run_dir, output_dir):
                return run_dir

    raise RunNotFoundError(f"実験 {run_id} が見つかりません。")


def parse_started_at(run_dir: Path) -> str:
    """
    ディレクトリ名から実験を開始した日時を取得する関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    started_at: str
        ISO 8601 の日時
    """
    started_at = datetime.strptime(
        f"{run_dir.parent.name} {run_dir.name[:8]}", "%Y-%m-%d %H-%M-%S"
    ).isoformat()

    return started_at


def to_float(value: Any) -> Optional[float]:
    """
    CSV や JSON の値を数値に変換する関数

    Parameters
    ----------
    value: Any
        変換する値

    Returns
    ----------
    number: Optional[float]
        数値, 変換できないか nan や inf の場合は None
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    # JSON で表せない値は欠損として扱い
    if not math.isfinite(number):
        return None

    return number


def read_history_csv(path: Path) -> History:
    """
    history.csv を読み込む関数

    Parameters
    ----------
    path: Path
        history.csv のパス

    Returns
    ----------
    history: History
        列の名前とエポックごとの値
    """
    text = read_plain_text(path, MAX_CSV_BYTES)
    reader = csv.DictReader(text.splitlines())
    columns = [str(name) for name in reader.fieldnames or []]

    # 見出しより多い列 (キーが None) は捨て, 見出しの列だけを数値に変換
    # epoch が数値でない行 (壊れた行) は捨てる (エポック数に数えず, 線を
    # 途切れさせないため)
    rows = [
        {key: to_float(row.get(key)) for key in columns} for row in reader
    ]
    if "epoch" in columns:
        rows = [row for row in rows if row.get("epoch") is not None]
    history = History(columns=columns, rows=rows)

    return history


def thin_indices(values: list[float], limit: int) -> list[int]:
    """
    折れ線を間引くときに残す点の番号を選ぶ関数

    等しい幅の区間ごとに最小と最大の点を残すので, 周期の短い変化の山と谷も
    消えない. 最初と最後の点も残す

    Parameters
    ----------
    values: list[float]
        点の値, NaN は比べる対象外
    limit: int
        残す点の数の上限

    Returns
    ----------
    indices: list[int]
        残す点の番号 (小さい順)
    """
    count = len(values)
    if count <= limit:
        return list(range(count))

    # 最初と最後の 2 点を除いた数を, 区間ごとの 2 点で割り振り
    buckets = max((limit - 2) // 2, 1)
    chosen = {0, count - 1}
    for bucket in range(buckets):
        low = bucket * count // buckets
        high = max((bucket + 1) * count // buckets, low + 1)
        span = [
            index for index in range(low, high)
            if not math.isnan(values[index])
        ] or [low]
        chosen.add(min(span, key=lambda index: values[index]))
        chosen.add(max(span, key=lambda index: values[index]))
    indices = sorted(chosen)

    return indices


# 読み込んだ lr_steps.csv の点 (ファイルの更新時刻と大きさが同じ間は再利用)
# 読み込んだ train.log の記録 (ファイルの更新時刻と大きさが同じ間は再利用.
# 学習中は一覧を何度も読み直すので, 大きなログを毎回読まないため). 最近
# 使ったものから, ファイルの大きさの合計が上限に収まるだけを残す
LOG_CACHE: OrderedDict[
    str, tuple[tuple[int, int, str], list[LogEntry]]
] = OrderedDict()

# 残すログのファイルの大きさの合計の上限 (バイト)
MAX_LOG_CACHE_BYTES = 64 * 1024 * 1024

LR_CACHE: dict[str, tuple[tuple[int, int, int], list[LrPoint]]] = {}


# 読み込んだ model_summary.csv (ファイルの更新時刻と大きさが同じ間は再利用)
SummaryResult = tuple[Optional[list[ModelParam]], Optional[int]]
SUMMARY_CACHE: dict[str, tuple[tuple[int, int, int], SummaryResult]] = {}

# model_summary.csv の必須の列
SUMMARY_COLUMNS = (
    "name", "kind", "module", "shape", "dtype", "numel", "requires_grad"
)


def read_model_summary(
    path: Path, limit: int = MAX_MODEL_SUMMARY_ROWS
) -> tuple[Optional[list[ModelParam]], Optional[int]]:
    """
    model_summary.csv (パラメータとバッファの一覧) を読み込む関数

    学習の開始時に 1 回だけ書かれるので, 学習中に詳細を取り直しても
    読み直さないように, 更新時刻と大きさが同じ間は前の結果を使う

    Parameters
    ----------
    path: Path
        model_summary.csv のパス
    limit: int = MAX_MODEL_SUMMARY_ROWS
        返す行数の上限, 超える場合は先頭から

    Returns
    ----------
    rows: Optional[list[ModelParam]]
        一覧, ファイルが無いか空か読めない場合は None
    total: Optional[int]
        ファイルの全体の行数
    """
    # model_summary.csv の無い実験 (リンクと普通でないファイルも) は
    # 表示なし, 同じファイルなら前の結果を使用
    stat = plain_stat(path)
    if stat is None:
        return None, None
    key = (stat.st_mtime_ns, stat.st_size, limit)
    cached = SUMMARY_CACHE.get(str(path))
    if cached is not None and cached[0] == key:
        return cached[1]

    # 必須の列が欠けた行 (書きかけや壊れたファイル) があれば表示なし
    rows: list[ModelParam] = []
    total = 0
    result: SummaryResult
    try:
        with open_plain_text(
            path, MAX_CSV_BYTES, encoding="utf-8-sig"
        ) as file:
            for record in csv.DictReader(file):
                if any(record.get(name) is None for name in SUMMARY_COLUMNS):
                    raise ValueError("model_summary.csv の列が足りません。")
                total += 1
                if len(rows) >= limit:
                    continue
                rows.append(
                    ModelParam(
                        name=record["name"], kind=record["kind"],
                        module=record["module"], shape=record["shape"],
                        dtype=record["dtype"], numel=int(record["numel"]),
                        requires_grad=record["requires_grad"] == "True",
                        same_as=record.get("same_as") or ""
                    )
                )
        result = (rows, total) if total > 0 else (None, None)
    except (OSError, ValueError, TypeError, csv.Error):
        result = (None, None)
    SUMMARY_CACHE[str(path)] = (key, result)

    return result


def cached_log(path: Path, log_format: str) -> list[LogEntry]:
    """
    train.log を記録ごとに分けた結果を, 変わっていなければ再利用する関数

    Parameters
    ----------
    path: Path
        train.log のパス
    log_format: str
        logging の書式

    Returns
    ----------
    entries: list[LogEntry]
        記録 (リストはコピー. 中の記録は共有するので書き換えない)
    """
    # ファイルが無い場合 (リンクと普通でないファイルも) は空, 更新時刻と
    # 大きさと書式が同じなら前の結果
    stat = plain_stat(path)
    if stat is None:
        return []
    key = (stat.st_mtime_ns, stat.st_size, log_format)
    cached = LOG_CACHE.get(str(path))
    if cached is not None and cached[0] == key:
        LOG_CACHE.move_to_end(str(path))
        return list(cached[1])
    entries = parse_log(path, log_format)

    # 上限の半分より大きいログは残さず, 合計が上限を超えたら古いものを捨てる
    LOG_CACHE.pop(str(path), None)
    if stat.st_size <= MAX_LOG_CACHE_BYTES // 2:
        LOG_CACHE[str(path)] = (key, entries)
    while LOG_CACHE and sum(
        item[0][1] for item in LOG_CACHE.values()
    ) > MAX_LOG_CACHE_BYTES:
        LOG_CACHE.popitem(last=False)
    entries = list(entries)

    return entries


def read_lr_steps(
    path: Path, limit: int = MAX_LR_STEPS, column: str = "lr"
) -> list[LrPoint]:
    """
    lr_steps.csv (更新ごとの学習率) を, エポックの軸の上の点にして読み込む関数

    エポック e の更新は, そのエポックの記録の数で e から e + 1 の間に等間隔に
    並べるので, エポックの最初の更新はエポックを始めた時点の学習率と同じ位置

    Parameters
    ----------
    path: Path
        lr_steps.csv のパス
    limit: int = MAX_LR_STEPS
        返す点の数の上限, 超える場合は区間ごとの最小と最大を残して間引く
    column: str = "lr"
        学習率の列 (名前付きの複数の Optimizer の場合は lr_<名前>)

    Returns
    ----------
    points: list[LrPoint]
        エポックの軸の上の位置と学習率, エポックの読めない行は除外
    """
    stat = plain_stat(path)
    if stat is None:
        return []
    key = (stat.st_mtime_ns, stat.st_size, limit)
    cached = LR_CACHE.get(f"{path}#{column}")
    if cached is not None and cached[0] == key:
        return cached[1]

    # 大きなファイルでも軽く済むように, 中身を 1 つの文字列にせず 1 行ずつ
    # 数だけを読み込み
    epochs: list[int] = []
    lrs: list[float] = []
    # (リンク, 普通でないファイル, 上限を超えるファイルは点なし)
    try:
        with open_plain_text(
            path, MAX_CSV_BYTES, encoding="utf-8-sig"
        ) as f:
            reader = csv.reader(f)
            header = next(reader, [])
            if "epoch" not in header or column not in header:
                return []
            epoch_column = header.index("epoch")
            lr_column = header.index(column)
            for row in reader:
                if len(row) <= max(epoch_column, lr_column):
                    continue
                epoch = to_float(row[epoch_column])
                if epoch is None:
                    continue
                lr = to_float(row[lr_column])
                epochs.append(int(epoch))
                lrs.append(math.nan if lr is None else lr)
    except (OSError, csv.Error):
        return []

    # エポックごとの記録の数で位置を決め, 間引いてから返却
    counts: dict[int, int] = {}
    for epoch in epochs:
        counts[epoch] = counts.get(epoch, 0) + 1
    seen: dict[int, int] = {}
    positions = []
    for epoch in epochs:
        index = seen.get(epoch, 0)
        seen[epoch] = index + 1
        positions.append(epoch + index / counts[epoch])
    points = [
        LrPoint(
            x=positions[index],
            lr=None if math.isnan(lrs[index]) else lrs[index]
        )
        for index in thin_indices(lrs, limit)
    ]
    LR_CACHE[f"{path}#{column}"] = (key, points)

    return points


def lr_step_columns(path: Path) -> list[str]:
    """
    lr_steps.csv の学習率の列の名前を返す関数

    Parameters
    ----------
    path: Path
        lr_steps.csv のパス

    Returns
    ----------
    columns: list[str]
        step と epoch 以外の列の名前
    """
    # 見出しの行だけを読み込み (リンクと普通でないファイルは列なし)
    try:
        with open_plain(path, MAX_CSV_BYTES) as file:
            line = file.readline(MAX_HEADER_BYTES).decode(
                "utf-8-sig", errors="replace"
            )
    except OSError:
        return []
    header = next(csv.reader([line]), [])
    columns = [name for name in header if name not in ("step", "epoch")]

    return columns


def x_columns(history: History) -> list[str]:
    """
    学習曲線の横軸に使える列を選ぶ関数

    epoch と, history.csv の列のうち, 名前に / が無く, 学習率と指標でなく,
    全てのエポックに値があり, エポックごとに必ず増える列 (環境のステップ数,
    見たサンプルの数など). 値だけで選ぶので, 経った時間のような列も候補になる

    Parameters
    ----------
    history: History
        列の名前とエポックごとの値

    Returns
    ----------
    columns: list[str]
        横軸に使える列の名前, epoch を先頭に history.csv の列の順
    """
    columns = ["epoch"] if "epoch" in history.columns else []
    for name in history.columns:
        # 指標 (train/ など), 学習率, エポック自身は対象外
        if "/" in name or name in ("epoch", "lr") or name.startswith("lr_"):
            continue
        values = [row.get(name) for row in history.rows]
        # 2 エポック以上の値が全てあり, 前のエポックより大きい列だけ
        # (1 つの値や途中で減る値, 同じ値が続く値は進み具合に使えない)
        if len(values) < 2 or any(value is None for value in values):
            continue
        numbers = cast(list[float], values)
        if all(
            numbers[index] < numbers[index + 1]
            for index in range(len(numbers) - 1)
        ):
            columns.append(name)

    return columns


def read_history(run_dir: Path, entries: list[LogEntry]) -> History:
    """
    実験の指標の推移を読み込む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    entries: list[LogEntry]
        ログの記録

    Returns
    ----------
    history: History
        列の名前とエポックごとの値
    """
    # 学習を終えると history.csv が書かれるので, あればそれを使用
    # (リンク, 普通でないファイル, 大きすぎるファイルは無いものとする)
    path = run_dir / "history.csv"
    found: Optional[History]
    try:
        found = read_history_csv(path)
    except OSError:
        found = None
    if found is not None:
        history = found
        lr_path = run_dir / "lr_steps.csv"
        if plain_stat(lr_path) is not None:
            history.lr_steps = read_lr_steps(lr_path)
            history.named_lr_steps = {
                column: read_lr_steps(lr_path, column=column)
                for column in lr_step_columns(lr_path)
                if column.startswith("lr_")
            }
        history.x_columns = x_columns(history)
        return history

    # 学習中や失敗した実験は, ログのエポックごとの指標から作り直し
    rows = parse_epoch_metrics(entries)
    columns: list[str] = []
    for row in rows:
        columns.extend(key for key in row if key not in columns)
    history = History(columns=columns, rows=rows)
    history.x_columns = x_columns(history)

    return history


# ダッシュボードが読める ML-Found の出力の形式のバージョン (ML-Found の
# docs/FORMAT.md)
KNOWN_FORMAT_VERSIONS = {"run.json": 1, "source.yaml": 1}

def load_yaml(path: Path) -> dict[str, Any]:
    """
    YAML のファイルを辞書で読み込む関数

    Parameters
    ----------
    path: Path
        ファイルのパス

    Returns
    ----------
    config: dict[str, Any]
        ファイルの中身, 無いか辞書でない場合は空の辞書. リンク, 普通で
        ないファイル, 大きすぎるファイルも空の辞書
    """
    try:
        text = read_plain_text(path, MAX_YAML_BYTES)
    except OSError:
        return {}

    loaded = OmegaConf.to_container(
        OmegaConf.load(io.StringIO(text)), resolve=False
    )
    config = (
        {str(key): value for key, value in loaded.items()}
        if isinstance(loaded, dict) else {}
    )

    return config


def read_model_spec(data: Any) -> Optional[RunModelSpec]:
    """
    source.yaml の model_spec (モデルの定義のコピーの記録) を読む関数

    Parameters
    ----------
    data: Any
        source.yaml の model_spec の値

    Returns
    ----------
    spec: Optional[RunModelSpec]
        記録, 辞書でないか中身が無い場合は None. 文字でない path と
        status, SHA-256 の形でない sha256 は None
    """
    if not isinstance(data, dict):
        return None
    path = data.get("path")
    status = data.get("status")
    sha256 = data.get("sha256")
    spec = RunModelSpec(
        path=path if isinstance(path, str) else None,
        status=status if isinstance(status, str) else None,
        sha256=(
            sha256
            if isinstance(sha256, str) and SHA256_PATTERN.fullmatch(sha256)
            else None
        )
    )
    if not any(spec.model_dump().values()):
        return None

    return spec


def read_dataset_mark(data: Any) -> Optional[RunDatasetMark]:
    """
    source.yaml の dataset (データセットのハッシュ値) を読む関数

    Parameters
    ----------
    data: Any
        source.yaml の dataset の値

    Returns
    ----------
    mark: Optional[RunDatasetMark]
        目印, 辞書でないか中身が無い場合は None. 文字でない path と status,
        SHA-256 の形でない sha256 は None
    """
    if not isinstance(data, dict):
        return None
    path = data.get("path")
    status = data.get("status")
    sha256 = data.get("sha256")
    mark = RunDatasetMark(
        path=path if isinstance(path, str) else None,
        status=status if isinstance(status, str) else None,
        sha256=(
            sha256
            if isinstance(sha256, str) and SHA256_PATTERN.fullmatch(sha256)
            else None
        )
    )
    if not any(mark.model_dump().values()):
        return None

    return mark


def read_source(run_dir: Path) -> Optional[RunSource]:
    """
    実験の起動のしかた (ML-Found の source.yaml) を読み込む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    source: Optional[RunSource]
        起動のしかた, ファイルが無いか読めない場合は None
    """
    # 追加の情報なので, 読めないファイルは無いものとして扱い, 実験の他の
    # 表示を妨げない設定
    try:
        data = load_yaml(run_dir / "source.yaml")
    except Exception:
        return None
    if not isinstance(data, dict) or not data:
        return None

    # 文字でない値は分からないもの (None) としての読み込み
    text = {
        key: value if isinstance(value, str) else None
        for key, value in data.items()
        if key in ("script", "default", "experiment")
    }
    overrides = data.get("overrides")
    source = RunSource(
        **text,
        overrides=[str(item) for item in overrides]
        if isinstance(overrides, list) else None,
        model_spec=read_model_spec(data.get("model_spec")),
        dataset=read_dataset_mark(data.get("dataset"))
    )
    if not any(source.model_dump().values()):
        return None

    return source


def read_json(path: Path) -> dict[str, Any]:
    """
    JSON のファイルを辞書で読み込む関数

    Parameters
    ----------
    path: Path
        ファイルのパス

    Returns
    ----------
    data: dict[str, Any]
        ファイルの中身, 無いか壊れている場合は空の辞書. リンク, 普通で
        ないファイル, 大きすぎるファイルも空の辞書
    """
    try:
        loaded = json.loads(read_plain(path, MAX_JSON_BYTES).decode("utf-8"))
    except (OSError, ValueError):
        return {}
    data = loaded if isinstance(loaded, dict) else {}

    return data


def positive_int(value: Any) -> Optional[int]:
    """
    正の整数ならその値を返す関数

    Parameters
    ----------
    value: Any
        config から読んだ値

    Returns
    ----------
    number: Optional[int]
        正の整数ならその値, 他 (真偽値, 小数, 文字など) は None
    """
    # bool は int の子なので先に外す
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    number = value

    return number


def section(config: dict[str, Any], name: str) -> dict[str, Any]:
    """
    config の節を辞書で取得する関数

    Parameters
    ----------
    config: dict[str, Any]
        config
    name: str
        節の名前

    Returns
    ----------
    part: dict[str, Any]
        節の中身, 無いか辞書でない場合は空の辞書
    """
    value = config.get(name)
    part = value if isinstance(value, dict) else {}

    return part


def get_monitor(
    config: dict[str, Any], columns: list[str]
) -> tuple[str, Mode]:
    """
    ベストモデルの判定に使った指標と向きを取得する関数

    Parameters
    ----------
    config: dict[str, Any]
        実験の config
    columns: list[str]
        指標の推移の列の名前

    Returns
    ----------
    monitor: str
        監視する指標
    mode: Mode
        min か max
    """
    # 指定が無い場合は, ML-Found と同じく検証の loss か学習の loss
    trainer = section(config, "trainer")
    monitor = str(trainer.get("monitor") or "")
    if not monitor:
        monitor = "valid/loss" if "valid/loss" in columns else "train/loss"
    mode: Mode = "max" if trainer.get("mode") == "max" else "min"

    return monitor, mode


def compute_best(
    history: History, monitor: str, mode: Mode
) -> Optional[BestValue]:
    """
    指標の推移からベストのエポックを求める関数

    Parameters
    ----------
    history: History
        指標の推移
    monitor: str
        監視する指標
    mode: Mode
        min か max

    Returns
    ----------
    best: Optional[BestValue]
        ベストのエポックと値, 指標が無い場合は None
    """
    # 最初に最良値に達したエポックの選択
    best = None
    for row in history.rows:
        value = row.get(monitor)
        epoch = row.get("epoch")
        if value is None or epoch is None:
            continue
        if best is None or (
            value > best.value if mode == "max" else value < best.value
        ):
            best = BestValue(
                monitor=monitor, mode=mode, epoch=int(epoch), value=value
            )

    return best


def value_at(history: History, monitor: str, epoch: float) -> Optional[float]:
    """
    指定したエポックの指標の値を取得する関数

    Parameters
    ----------
    history: History
        指標の推移
    monitor: str
        指標の名前
    epoch: float
        エポック

    Returns
    ----------
    value: Optional[float]
        値, 無い場合は None
    """
    value = next(
        (
            row.get(monitor) for row in history.rows
            if row.get("epoch") == epoch
        ),
        None
    )

    return value


def last_metrics(
    history: History, valid_every_n_epochs: Any = None
) -> dict[str, Optional[float]]:
    """
    最後のエポックの指標を取得する関数

    Parameters
    ----------
    history: History
        指標の推移
    valid_every_n_epochs: Any
        ML-Found の検証の間隔 (trainer.valid_every_n_epochs. None は 1)

    Returns
    ----------
    metrics: dict[str, Optional[float]]
        指標の名前と値 (epoch は除く). 検証の間隔が 2 以上の場合,
        valid/ と train_eval/ は最後に検証したエポックの値
    """
    metrics = dict(history.rows[-1]) if history.rows else {}
    metrics.pop("epoch", None)

    # 検証の間隔が 2 以上の実験では, 検証しないエポックの valid/ と
    # train_eval/ が空なので, 最後に検証したエポックの値で補完
    # (間隔が 1 の実験の空の値は nan などの欠けなので, そのまま)
    interval = to_float(valid_every_n_epochs)
    if interval is None or interval <= 1:
        return metrics
    # 学習中 (ログから作った推移) の検証しないエポックには valid/ の
    # 項目自体が無いので, 列の名前から選択
    judged = [
        key for key in history.columns
        if key.startswith(("valid/", "train_eval/"))
    ]
    # 最後のエポックで検証した場合はそのまま
    if any(metrics.get(key) is not None for key in judged):
        return metrics

    # 後ろから最後に検証したエポックを探索
    for row in reversed(history.rows):
        if any(row.get(key) is not None for key in judged):
            metrics.update({key: row.get(key) for key in judged})
            break

    return metrics


def judge_status(entries: list[LogEntry]) -> RunStatus:
    """
    ログから実験の状態を判定する関数 (run.json が無い実験で使う)

    Parameters
    ----------
    entries: list[LogEntry]
        ログの記録

    Returns
    ----------
    status: RunStatus
        完了, 失敗, 不明のどれか
    """
    messages = {entry.message for entry in entries}
    if "学習完了" in messages:
        status: RunStatus = "completed"
    elif any(entry.level in ("ERROR", "CRITICAL") for entry in entries):
        status = "failed"
    else:
        status = "unknown"

    return status


def pid_alive(pid: Any) -> bool:
    """
    プロセスが動いているかを確かめる関数

    Parameters
    ----------
    pid: Any
        run.json に書かれたプロセスの ID

    Returns
    ----------
    alive: bool
        動いているかどうか
    """
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    alive = True

    return alive


def process_started(pid: int) -> Optional[datetime]:
    """
    プロセスが始まった時刻を ps で読む関数

    Parameters
    ----------
    pid: int
        プロセスの番号

    Returns
    ----------
    started: Optional[datetime]
        始まった時刻 (秒まで, ローカルのタイムゾーン付き). 読めない環境
        (ps が無い, Windows など) と居ないプロセスは None
    """
    try:
        output = subprocess.run(
            ["ps", "-o", "lstart=", "-p", str(pid)], capture_output=True,
            text=True, timeout=PS_TIMEOUT_SEC, check=False,
            env={**os.environ, "LC_ALL": "C"}
        ).stdout
        started: Optional[datetime] = datetime.strptime(
            " ".join(output.split()), "%a %b %d %H:%M:%S %Y"
        ).astimezone()
    except (OSError, ValueError, subprocess.SubprocessError):
        return None

    return started


def started_by(started: Optional[datetime], since: Any) -> Optional[bool]:
    """
    pid のプロセスが, 記録の開始の時刻に動いていたプロセスかを, プロセスが
    始まった時刻で確認する関数

    pid は記録を書いたプロセスが終わった後に別のプロセスへ使い回される
    ことがあるので, 番号が動いているかだけでは同じプロセスと言えない

    Parameters
    ----------
    started: Optional[datetime]
        process_started で読んだ, プロセスが始まった時刻. 読めない場合は None
    since: Any
        ジョブの created_at か, 実験の run.json の started_at
        (タイムゾーン付きの ISO 8601 の文字列)

    Returns
    ----------
    same: Optional[bool]
        プロセスが開始の時刻から PROCESS_START_SLACK_SEC より後に
        始まっていれば, 記録を書いたプロセスが終わった後に pid を使い回した
        別のプロセスとして False, それ以外は True (本物の pid は本物が
        終わった後にしか使い回されないので, 前に始まったと読める場合 (夏時間の
        重なり, 時計の戻り) も本物を外さない). 確認できない場合 (起動の時刻を
        読めない環境, 居ないプロセス, 開始の時刻を読めない記録) は None
    """
    if started is None or not isinstance(since, str):
        return None
    try:
        created = datetime.fromisoformat(since)
    except ValueError:
        return None
    if created.tzinfo is None:
        return None

    # 開始の時刻から幅を超えて後に始まったものだけを別のものに判定
    gap = (started - created).total_seconds()
    same = gap <= PROCESS_START_SLACK_SEC

    return same


def run_stamp(run_dir: Path) -> RunStamp:
    """
    学習中に ML-Found が書き直す実験の記録の状態を取得する関数

    ML-Found は progress.json と run.json を一時ファイルからの置き換えで
    書く (書くたびに i-node が変わる). train.log は書き足す (大きさと
    更新の時刻が変わる). 時刻の値は比べずに変わったかだけを見るのに使う

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    stamp: RunStamp
        LIVE_FILES の順の (i-node, 大きさ, 更新の時刻), 無いか読めない
        ファイルは None (リンクは辿らない)
    """
    stamps: list[Optional[tuple[int, int, int]]] = []
    for name in LIVE_FILES:
        try:
            info = os.lstat(run_dir / name)
        except OSError:
            stamps.append(None)
            continue
        stamps.append((info.st_ino, info.st_size, info.st_mtime_ns))
    stamp = tuple(stamps)

    return stamp


def count_stall(
    seen: Optional[StallSeen], stamp: RunStamp, now: float
) -> tuple[StallSeen, bool]:
    """
    学習の記録が変わらない間の長さを数え, 止まったかを判定する関数

    記録の時刻の値は時計に頼るので比べず, 単調な時計で記録が変わらない
    間の長さを測る. 読み直しの間が JOB_STALL_GAP_SEC 以上空いた場合は,
    一時停止から再開した直後の 1 回で決めないように数え直す

    Parameters
    ----------
    seen: Optional[StallSeen]
        前に読んだときの記録, 初めて読む場合は None
    stamp: RunStamp
        run_stamp で読んだ今の記録の状態
    now: float
        今の単調な時計の値

    Returns
    ----------
    counted: StallSeen
        更新した記録. 次の読み込みに渡す
    stalled: bool
        学習中に ML-Found が書き直す記録が, どれも変わらないまま
        JOB_STALL_SEC 以上たったかどうか. 初めて読んだ場合, 前に読んだ
        ときから変わった場合, 前に読んでから JOB_STALL_GAP_SEC 以上
        空いた場合は, そこから数え直して False
    """
    if (
        seen is None or seen[0] != stamp
        or now - seen[2] >= JOB_STALL_GAP_SEC
    ):
        counted: StallSeen = (stamp, now, now)
        return counted, False
    counted = (stamp, seen[1], now)
    stalled = now - seen[1] >= JOB_STALL_SEC

    return counted, stalled


def run_clock() -> float:
    """
    実験の学習の記録が止まったかを数える時計の値を取得する関数

    Parameters
    ----------
    None

    Returns
    ----------
    now: float
        単調な時計 (time.monotonic) の値. 時計の合わせ直しで変わらない
    """
    now = time.monotonic()

    return now


def forget_stall(run_dir: Path) -> None:
    """
    実験の学習の記録が止まっている時間の記録を捨てる関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    None
    """
    with RUN_STALLS_LOCK:
        RUN_STALLS.pop(str(run_dir), None)


def forget_missing_stalls() -> None:
    """
    学習の記録が止まっている時間の記録から, 実験のディレクトリが無くなった
    実験の分を捨てる関数

    消した実験の分が残り続けないように, 一覧を読むたびに呼ぶ

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    with RUN_STALLS_LOCK:
        keys = list(RUN_STALLS)
    for key in keys:
        if not Path(key).is_dir():
            forget_stall(Path(key))


def read_progress(run_dir: Path) -> Optional[Progress]:
    """
    progress.json から学習の進み具合を読み込む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    progress: Optional[Progress]
        進み具合, 無い場合は None
    """
    data = read_json(run_dir / "progress.json")
    if not data:
        return None

    # 経過時間はこのプロセスの分なので, 再開した最初のエポックも追加
    start = read_json(run_dir / "run.json").get("start_epoch")
    if isinstance(start, int):
        data["start_epoch"] = start

    try:
        progress = Progress.model_validate(data)
    except ValueError:
        return None

    return progress


class RunData:
    def __init__(self, output_dir: Path, run_dir: Path):
        # 実験のディレクトリと出力先を保存
        self.output_dir = output_dir
        self.run_dir = run_dir

        # config, ML-Found の状態, ログ, 指標の推移の読み込み
        self.config = without_hints(load_yaml(run_dir / "config.yaml"))
        self.status = read_json(run_dir / "run.json")
        log_format = section(self.config, "experiment").get("log_format")
        self.entries = cached_log(
            run_dir / "train.log",
            log_format if isinstance(log_format, str) else DEFAULT_FORMAT
        )
        self.history = read_history(run_dir, self.entries)

    def run_status(self) -> RunStatus:
        """
        実験の状態を判定する関数

        Parameters
        ----------
        None

        Returns
        ----------
        status: RunStatus
            run.json があればその状態, 無ければログから判定した状態
        """
        # 実行中でなくなった実験の, 止まっている時間の記録は不要
        value = self.status.get("status")
        if value != "running":
            forget_stall(self.run_dir)
        if value not in ("running", "completed", "stopped", "failed"):
            status = judge_status(self.entries)
            return status

        # 実行中のまま残っていても, 学習のプロセスが居なければ強制終了の扱い
        if value == "running" and not self.process_alive():
            status = "unknown"
            return status

        status = cast(RunStatus, value)

        return status

    def process_alive(self) -> bool:
        """
        run.json が実行中の実験の, 学習のプロセスがまだ動いているかを
        確認する関数

        ダッシュボードが止まっている間に学習のプロセスが落ち, その pid を
        別のプロセスが使い回すと, 番号が動いているかだけでは落ちたと
        分からない. そこで, ジョブと同じく起動の時刻で同じプロセスかを確認し,
        確認できないときだけ学習の記録が止まったかで決める

        Parameters
        ----------
        None

        Returns
        ----------
        alive: bool
            学習のプロセスがまだ動いているかどうか. pid のプロセスが
            居なければ False. 同じ端末で起動の時刻を確認できる場合は,
            プロセスが started_at から PROCESS_START_SLACK_SEC より後に
            始まっていなければ True. 起動の時刻を確認できない場合 (別の
            端末, 起動の時刻を読めない環境, started_at の無い記録) は,
            学習の記録が JOB_STALL_SEC 以上変わらなければ False, それ以外は
            True
        """
        key = str(self.run_dir)
        pid = self.status.get("pid")
        if not isinstance(pid, int) or not pid_alive(pid):
            forget_stall(self.run_dir)
            return False

        # 同じ端末なら, 起動の時刻で使い回した別のプロセスかを確認
        same = None
        if self.status.get("hostname") == socket.gethostname():
            same = started_by(
                process_started(pid), self.status.get("started_at")
            )
        if same is not None:
            forget_stall(self.run_dir)
            return same

        # 確認できない場合は, 学習の記録が止まったかで判定
        stamp = run_stamp(self.run_dir)
        with RUN_STALLS_LOCK:
            RUN_STALLS[key], stalled = count_stall(
                RUN_STALLS.get(key), stamp, run_clock()
            )
        alive = not stalled

        return alive

    def best(self) -> Optional[BestValue]:
        """
        ベストのエポックと値を求める関数

        Parameters
        ----------
        None

        Returns
        ----------
        best: Optional[BestValue]
            run.json かログの値, 無ければ指標の推移から計算した値.
            ベストモデルを選ばない設定 (select_best: false) の実験は None
        """
        # GAN のように loss で良し悪しを決められない実験には, ベストを出さない
        trainer = section(self.config, "trainer")
        if self.status.get("select_best") is False or (
            trainer.get("select_best") is False
        ):
            return None

        monitor, _ = get_monitor(self.config, self.history.columns)
        if isinstance(self.status.get("monitor"), str):
            monitor = self.status["monitor"]
        mode = self.mode()

        # ML-Found が記録したベストのエポック (同じ値の比べ方も反映済み)
        epoch = to_float(self.status.get("best_epoch"))
        if epoch is None:
            epoch = parse_number(
                find_message(self.entries, "ベストモデルのエポック:")
            )
        if epoch:
            value = value_at(self.history, monitor, epoch)
            if value is None:
                value = to_float(self.status.get("best_value"))
            if value is not None:
                logged = BestValue(
                    monitor=monitor, mode=mode, epoch=int(epoch), value=value
                )
                return logged

        best = compute_best(self.history, monitor, mode)

        return best

    def early_stop(
        self, epoch: Optional[float], trainer: dict[str, Any],
        interval: Any
    ) -> Optional[EarlyStop]:
        """
        Early Stopping で止めた理由の入力データを集める関数

        Parameters
        ----------
        epoch: Optional[float]
            Early Stopping で止めたエポック (止めていなければ None)
        trainer: dict[str, Any]
            config の trainer の節
        interval: Any
            検証の間隔 (config かログから読んだ値. 読めなければ None)

        Returns
        ----------
        early_stop: Optional[EarlyStop]
            止めたエポック, 監視する指標, 待つ検証の回数, 検証の間隔.
            止めていない実験は None
        """
        # 監視する指標は run.json を優先し, 無ければ config から
        if epoch is None:
            return None
        monitor, _ = get_monitor(self.config, self.history.columns)
        if isinstance(self.status.get("monitor"), str):
            monitor = self.status["monitor"]

        # 待つ回数と検証の間隔は, 正の整数だけを使う
        settings = trainer.get("early_stopping")
        patience = (
            settings.get("patience") if isinstance(settings, dict) else None
        )
        every = to_float(interval)
        early_stop = EarlyStop(
            epoch=int(epoch), monitor=monitor or None,
            patience=positive_int(patience),
            interval=int(every) if every and every.is_integer()
            and every > 0 else None,
        )

        return early_stop

    def newer_formats(self) -> list[str]:
        """
        ダッシュボードの知っているバージョンより新しい形式で書かれたファイルを
        集める関数

        Parameters
        ----------
        None

        Returns
        ----------
        names: list[str]
            新しいバージョンのファイルの名前 (run.json, source.yaml)
        """
        # バージョンの無いファイルと読めないファイルは, バージョンを
        # 確かめない設定
        try:
            source = load_yaml(self.run_dir / "source.yaml")
        except Exception:
            source = {}
        names = []
        for name, data in (("run.json", self.status), ("source.yaml", source)):
            version = data.get("format_version")
            known = KNOWN_FORMAT_VERSIONS[name]
            if isinstance(version, int) and version > known:
                names.append(f"{name} (バージョン {version})")

        return names

    def notices(self) -> list[str]:
        """
        読めなかったファイルなど, 表示の値が確かでない理由を集める関数

        Parameters
        ----------
        None

        Returns
        ----------
        notices: list[str]
            画面に注意として出す文
        """
        # run.json があるのに読めない場合は, 状態をログから判断している
        notices = []
        if (self.run_dir / "run.json").is_file() and not self.status:
            notices.append(
                "run.json を読めません (壊れているか空です)。状態とエポック数"
                "はログと指標の記録から判断しています。"
            )
        if (self.run_dir / "config.yaml").is_file() and not self.config:
            notices.append(
                "config.yaml を読めません。「既定との違い」にも「分析」にも"
                "出ません。"
            )
        newer = self.newer_formats()
        if newer:
            notices.append(
                f"{'、'.join(newer)} はこの段階が知っているバージョンより"
                "新しい形の出力です。一部が正しく表示されない場合が"
                "あります (学習・評価の段階のアプリを更新してください)。"
            )

        return notices

    def monitor(self) -> Optional[str]:
        """
        監視する指標の名前を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        monitor: Optional[str]
            run.json の値, 無ければ config と指標の推移から決めた値.
            決まらない場合は None
        """
        # run.json の値を優先, 無ければ config から決めた名前 (記録に列が
        # ある場合だけ)
        if isinstance(self.status.get("monitor"), str):
            return str(self.status["monitor"])
        name, _ = get_monitor(self.config, self.history.columns)
        monitor = name if name in self.history.columns else None

        return monitor

    def mode(self) -> Mode:
        """
        監視する指標の良い向きを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        mode: Mode
            run.json の値, 無ければ config から決めた値
        """
        # config に向きを書かない課題 (書いた式から組み立てる課題など) は,
        # ML-Found が学習のときに決めた向きが run.json にだけ残る
        if self.status.get("mode") in ("min", "max"):
            return cast(Mode, self.status["mode"])
        _, mode = get_monitor(self.config, self.history.columns)

        return mode

    def summary(self) -> RunSummary:
        """
        一覧に表示する実験の概要をまとめる関数

        Parameters
        ----------
        None

        Returns
        ----------
        summary: RunSummary
            実験の概要
        """
        # value_units が runs を読み込むので, 関数の中で読み込み
        from ml_dashboard.core.value_units import read_target

        # 最後のエポックの指標 (検証の値は最後に検証したエポック)
        # 間隔は config.yaml, 無いか読めない場合はログから
        trainer = section(self.config, "trainer")
        interval = trainer.get("valid_every_n_epochs")
        if interval is None:
            interval = parse_number(find_message(self.entries, "検証の間隔:"))
        final_metrics = last_metrics(self.history, interval)

        # 学習時間と Early Stopping で止めたエポックは run.json を優先
        duration = to_float(self.status.get("duration_sec"))
        if duration is None:
            duration = parse_number(find_message(self.entries, "学習時間:"))
        early = to_float(self.status.get("early_stopped_epoch"))
        if early is None:
            early = parse_number(
                find_message(self.entries, "Early Stopping (エポック")
            )

        experiment = section(self.config, "experiment")
        status = self.run_status()
        planned = to_float(
            self.status.get("planned_epochs", trainer.get("epochs"))
        )
        kind, unit = read_target(self.run_dir)
        summary = RunSummary(
            id=make_run_id(self.output_dir, self.run_dir),
            name=str(
                experiment.get("name") or self.run_dir.parent.parent.name
            ),
            started_at=parse_started_at(self.run_dir),
            status=status,
            epochs=len(self.history.rows),
            planned_epochs=int(planned) if planned is not None else None,
            best=self.best(),
            duration_sec=duration,
            early_stopped_epoch=int(early) if early is not None else None,
            early_stop=self.early_stop(early, trainer, interval),
            diff=load_yaml(self.run_dir / "diff.yaml"),
            final_metrics=final_metrics,
            progress=(
                read_progress(self.run_dir) if status == "running" else None
            ),
            error=self.status.get("error") if status == "failed" else None,
            source=read_source(self.run_dir),
            evaluations=self.evaluations(),
            target_kind=kind,
            target_unit=unit,
            inputs=read_run_inputs(self.run_dir)
        )

        return summary

    def evaluations(self) -> Optional[RunEvaluations]:
        """
        一覧と比較に出すテスト用の評価を求める関数

        Parameters
        ----------
        None

        Returns
        ----------
        evaluations: Optional[RunEvaluations]
            値と守る指標の判定. evaluations/ の無い実験は None
        """
        # results が runs を読み込むので, 関数の中で読み込み
        from ml_dashboard.core.evaluation_summary import summarize_evaluations

        evaluations = summarize_evaluations(
            self.run_dir, self.monitor(), self.mode()
        )

        return evaluations

    def detail(self) -> RunDetail:
        """
        詳細の画面に表示する実験の情報をまとめる関数

        Parameters
        ----------
        None

        Returns
        ----------
        detail: RunDetail
            実験の詳細
        """
        # 乱数シードとデバイスは config と run.json を優先, 無ければログを使用
        experiment = section(self.config, "experiment")
        seed = to_float(experiment.get("seed"))
        if seed is None:
            seed = parse_number(find_message(self.entries, "乱数シード:"))
        device = self.status.get("device") or find_message(
            self.entries, "デバイス:"
        )
        params = parse_number(find_message(self.entries, "パラメータ数:"))
        summary_rows, summary_total = read_model_summary(
            self.run_dir / "model_summary.csv"
        )
        detail = RunDetail(
            **self.summary().model_dump(),
            config=self.config,
            seed=int(seed) if seed is not None else None,
            device=str(device) if device else None,
            parameter_count=int(params) if params is not None else None,
            model_structure=find_message(self.entries, "モデルの構造:"),
            optimizer=find_message(self.entries, "Optimizer:"),
            scheduler=find_message(self.entries, "Scheduler:"),
            env=parse_env(self.entries),
            packages=parse_packages(self.entries),
            files=list_files(self.run_dir),
            has_git_diff=(self.run_dir / "git_diff.patch").is_file(),
            final_weights=(
                self.status["final_weights"]
                if self.status.get("final_weights") in FINAL_WEIGHTS
                else None
            ),
            model_summary=summary_rows,
            model_summary_rows=summary_total,
            optimizers=self.optimizers(),
            monitor=self.monitor(),
            notices=self.notices()
        )

        return detail

    def optimizers(self) -> Optional[list[OptimizerInfo]]:
        """
        Optimizer ごとの情報を, run.json の optimizers から決めるメソッド

        Parameters
        ----------
        None

        Returns
        ----------
        optimizers: Optional[list[OptimizerInfo]]
            Optimizer ごとの情報. パラメータの無いモデル (optimizers が空の
            リスト) は空, run.json に書いていないバージョンの ML-Found の実験は
            config の optimizers から作ったもの
        """
        # config の Optimizer を使わないパラメータの無いモデルは, 補わずに空
        optimizers = read_optimizers(self.status)
        if optimizers is None:
            optimizers = optimizers_from_config(self.config)

        return optimizers


def read_optimizers(
    status: dict[str, Any]
) -> Optional[list[OptimizerInfo]]:
    """
    run.json の optimizers (Optimizer ごとの名前, クラス, 担当する部分,
    Scheduler) を読む関数

    Parameters
    ----------
    status: dict[str, Any]
        run.json の内容

    Returns
    ----------
    optimizers: Optional[list[OptimizerInfo]]
        Optimizer ごとの情報 (形の違う行は除く). 空のリスト (パラメータの
        無いモデル) は空, 書いていない場合, リストでない場合, 全ての行の
        形が違う場合は None
    """
    # 形の違う行 (手で書き換えたものなど) だけを除外. 辞書でない
    # Scheduler の引数は行ごと捨てず, 引数だけを無いものとする
    raw = status.get("optimizers")
    if not isinstance(raw, list):
        return None
    if not raw:
        return []
    optimizers = []
    for item in raw:
        if isinstance(item, dict) and not isinstance(
            item.get("scheduler_params"), (dict, type(None))
        ):
            item = {**item, "scheduler_params": None}
        try:
            optimizers.append(OptimizerInfo.model_validate(item))
        except ValidationError:
            continue

    return optimizers if optimizers else None


def optimizers_from_config(
    config: dict[str, Any]
) -> Optional[list[OptimizerInfo]]:
    """
    config の optimizers (名前付きの複数の Optimizer) から, Optimizer ごとの
    情報を作る関数

    run.json に optimizers を書かないバージョンの ML-Found の実験のため

    Parameters
    ----------
    config: dict[str, Any]
        実験の config

    Returns
    ----------
    optimizers: Optional[list[OptimizerInfo]]
        名前ごとの情報, optimizers を書いていない場合は None
    """
    # 形の違う項目は除き, Scheduler は名前があれば使う
    named = config.get("optimizers")
    if not isinstance(named, dict) or not named:
        return None
    optimizers = []
    for name, item in named.items():
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            continue
        modules = item.get("modules")
        scheduler = item.get("scheduler")
        optimizers.append(OptimizerInfo(
            name=str(name), optimizer=item["name"],
            modules=(
                [str(module) for module in modules]
                if isinstance(modules, list) else None
            ),
            scheduler=(
                scheduler["name"] if isinstance(scheduler, dict)
                and isinstance(scheduler.get("name"), str) else None
            )
        ))

    result = optimizers if optimizers else None

    return result


def summarize_run(output_dir: Path, run_dir: Path) -> RunSummary:
    """
    実験の概要をまとめ, 読めない実験は最低限の情報で返す関数

    Parameters
    ----------
    output_dir: Path
        プロジェクトの出力先
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    summary: RunSummary
        一覧に表示する実験の情報
    """
    # 壊れた実験 1 つで一覧全体が読めなくならないように, 理由を残して返却
    try:
        summary = RunData(output_dir, run_dir).summary()
    except Exception as error:
        summary = RunSummary(
            id=make_run_id(output_dir, run_dir),
            name=run_dir.parent.parent.name,
            started_at=parse_started_at(run_dir), status="unknown",
            epochs=0, planned_epochs=None, best=None, duration_sec=None,
            early_stopped_epoch=None, diff={}, final_metrics={},
            progress=None,
            error=message_of(
                error, "実験の読み込みに失敗しました",
                f"読み込めませんでした: {type(error).__name__}: {error}"
            )
        )

    return summary


# 続きから学習できる実験の状態 (中断, 失敗, 記録が残っていない強制終了)
RESUMABLE_STATUSES = ("stopped", "failed", "unknown")


def resume_path(
    project_dir: Path, run_dir: Path, status: RunStatus
) -> Optional[str]:
    """
    続きから学習するときに trainer.resume_from に書く last.pt の場所を
    求める関数

    Parameters
    ----------
    project_dir: Path
        プロジェクトのディレクトリ
    run_dir: Path
        実験のディレクトリ
    status: RunStatus
        実験の状態

    Returns
    ----------
    path: Optional[str]
        last.pt の場所. プロジェクトのディレクトリの中ならそこからの
        相対パス (ML-Found と同じ基準), 外なら絶対パス. 状態が中断,
        失敗, 不明のどれでもない場合と, last.pt が無いかシンボリック
        リンクの場合は None
    """
    # 実行中と完了の実験は, 続きから学習する対象外
    if status not in RESUMABLE_STATUSES:
        return None

    # 一覧のファイルと同じく, シンボリックリンクは辿らない
    checkpoint = run_dir / "last.pt"
    if checkpoint.is_symlink() or not checkpoint.is_file():
        return None

    try:
        path = checkpoint.resolve().relative_to(project_dir.resolve())
    except ValueError:
        return str(checkpoint.resolve())

    return path.as_posix()


def classify_file(path: Path) -> FileKind:
    """
    ファイルの種類を判定する関数

    Parameters
    ----------
    path: Path
        ファイルのパス

    Returns
    ----------
    kind: FileKind
        image, checkpoint, text, other のどれか
    """
    suffix = path.suffix.lower()
    kind: FileKind
    if suffix in IMAGE_SUFFIXES:
        kind = "image"
    elif suffix in CHECKPOINT_SUFFIXES:
        kind = "checkpoint"
    elif suffix in TEXT_SUFFIXES:
        kind = "text"
    else:
        kind = "other"

    return kind


def is_withheld_weights(run_dir: Path, path: Path) -> bool:
    """
    方策パッケージを持つ実験の重みのファイルかを判定する関数

    方策を使ってよいかは画面の外で人が決めるので, 方策パッケージ (policy/) を
    持つ実験では, パッケージの中のファイルと, どこにあっても重み (.pt などの
    チェックポイント. final_model.pt も方策と同じ重み) を返さない

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    path: Path
        実験のディレクトリの中のファイル

    Returns
    ----------
    withheld: bool
        返さないファイルかどうか
    """
    # 大文字と小文字の違いや別名でも同じ場所かを, 辿った先のパスで比較
    policy_dir = run_dir / "policy"
    if not (policy_dir / "policy.json").is_file():
        withheld = False
        return withheld
    resolved = path
    inside = False
    try:
        resolved = path.resolve()
        inside = resolved.is_relative_to(policy_dir.resolve())
    except OSError:
        pass
    suffixes = {path.suffix.lower(), resolved.suffix.lower()}
    withheld = bool(suffixes & CHECKPOINT_SUFFIXES) or (
        inside and resolved.suffix.lower() != ".json"
    )

    return withheld


def list_files(run_dir: Path) -> list[RunFile]:
    """
    実験のディレクトリのファイルを列挙する関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    files: list[RunFile]
        相対パス, 大きさ, 種類, シンボリックリンクは対象外
    """
    files = []
    for root, dirs, names in os.walk(run_dir, followlinks=False):
        dirs.sort()
        for name in sorted(names):
            path = Path(root) / name
            if path.is_symlink() or not path.is_file():
                continue
            relative = path.relative_to(run_dir).as_posix()
            files.append(
                RunFile(
                    path=relative, size=path.stat().st_size,
                    kind=classify_file(path),
                    downloadable=not is_withheld_weights(run_dir, path)
                )
            )

    return files


def resolve_run_file(run_dir: Path, relative: str) -> Path:
    """
    実験のディレクトリの中のファイルのパスを取得する関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    relative: str
        実験のディレクトリからの相対パス

    Returns
    ----------
    path: Path
        ファイルのパス
    """
    # 一覧と同じく, 途中も含めてシンボリックリンクと外への移動を拒否
    parts = Path(relative).parts
    path = run_dir
    for part in parts:
        if part in ("", ".", "..") or Path(part).is_absolute():
            raise RunNotFoundError(f"ファイル {relative} が見つかりません。")
        path = path / part
        if path.is_symlink():
            raise RunNotFoundError(f"ファイル {relative} が見つかりません。")
    if not parts or not path.is_file():
        raise RunNotFoundError(f"ファイル {relative} が見つかりません。")

    return path


def flatten_params(data: Any, prefix: str = "") -> dict[str, ParamValue]:
    """
    入れ子の config を分析に使える平らな辞書にする関数

    Parameters
    ----------
    data: Any
        config の値
    prefix: str = ""
        親の項目名

    Returns
    ----------
    flat: dict[str, ParamValue]
        . でつないだ項目名と, 数値, 文字列, 真偽値, None の値.
        nan と inf も None (欠損) として扱い
    """
    # 辞書は子の項目ごとに平らにして集約 (最上位の空の辞書は項目なし)
    if isinstance(data, dict) and (data or not prefix):
        flat: dict[str, ParamValue] = {}
        for key, item in data.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            flat.update(flatten_params(item, child))
        return flat

    # 値は数値と真偽値はそのまま, 配列や空の辞書は JSON の文字列
    if isinstance(data, bool) or data is None or isinstance(data, str):
        value: ParamValue = data
    elif isinstance(data, (int, float)):
        value = to_float(data)
    else:
        value = json.dumps(data, ensure_ascii=False, default=str)
    flat = {prefix: value}

    return flat


def without_hints(config: dict[str, Any]) -> dict[str, Any]:
    """
    学習を起動する画面で欄の下に出す説明 (hints) を, 実験の config から除く関数

    計算の設定ではないので, 設定の一覧, 実験どうしの違い, 分析の列に出さない.
    同じ名前の節でも, 文でない値があれば, そのプロジェクトが使う設定なので残す

    Parameters
    ----------
    config: dict[str, Any]
        実験の config

    Returns
    ----------
    settings: dict[str, Any]
        説明を除いた config
    """
    hints = config.get("hints")
    told = isinstance(hints, dict) and all(
        isinstance(text, str) for text in flatten_params(hints).values()
    )
    settings = {
        key: value for key, value in config.items()
        if not (told and key == "hints")
    }

    return settings


def collect_params(output_dir: Path, run_dir: Path) -> Optional[RunParams]:
    """
    実験の config と結果を分析用にまとめる関数

    Parameters
    ----------
    output_dir: Path
        プロジェクトの出力先
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    params: Optional[RunParams]
        config の値と結果 (ベスト, 最後の指標, 一覧と比較の評価の値),
        読めない実験は None
    """
    # 壊れた実験は分析から除外
    try:
        data = RunData(output_dir, run_dir)
        summary = data.summary()
        evaluations = summary.evaluations
        params = RunParams(
            id=summary.id, name=summary.name, started_at=summary.started_at,
            status=summary.status, best=summary.best,
            final_metrics=summary.final_metrics,
            params=flatten_params(data.config),
            evaluations=evaluations.values if evaluations else [],
            target_kind=summary.target_kind,
            target_unit=summary.target_unit,
            value_unit=evaluations.value_unit if evaluations else None
        )
    except Exception:
        return None

    return params
