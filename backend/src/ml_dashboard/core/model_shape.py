"""
列の予測のプロジェクトで, モデルの定義の入力と出力の形をデータセットと
比べる

列の予測の学習スクリプトのテンプレートは, データセットの入力をそのままモデルに
渡すので, 形が違えば学習が必ず失敗する. ダッシュボードの環境には ML-EDA と
ML-ModelControl が無いので, 入れる先の Python (学習のスクリプトが使う環境)
で小さな確認のスクリプトを動かして事実を集め, 比べるのはこちらで行う.
比べ方と文は ML-CreateArchitecture の保存の確認とそろえる
"""

import json
import logging
import subprocess
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any, Optional

import ml_quest

from ml_dashboard.core.jobs import child_env
from ml_dashboard.core.models import ModelShapeCheck
from ml_dashboard.core.requirements import (
    CACHE_SECONDS,
    CHECK_TIMEOUT,
    STDERR_CHARS,
    parse_output,
    stop_group,
)
from ml_dashboard.unexpected import KANA, UNEXPECTED_REASON

# 形の確認のプロセスの失敗のログ
LOGGER = logging.getLogger(__name__)

# プロジェクトに書き出した問題の設定のコピー
PROBLEM_FILE = "problem.yaml"

# 入力の形をデータセットで決める骨組みの型 (ML-Quest の skeleton_type)
COLUMN_SKELETON = "column"

# 出力の大きさを比べるタスクと, 数の説明 (回帰と時系列の予測は 1)
COLUMN_TASKS: Mapping[str, str] = MappingProxyType({
    "classification": "クラスの数",
    "regression": "",
    "forecasting": "",
})

# キャッシュする結果の上限 (超えたら全て捨てる)
CACHE_LIMIT = 64

# 入れる先の Python で, データセットの入力と定義の形を集めるスクリプト
# 学習のスクリプトの出力と混ざらないように目印を付けて出力
SHAPE_MARK = "ML_DASHBOARD_MODEL_SHAPE "
SHAPE_SCRIPT = f"""\
import json
import re
import sys
import traceback

COLUMN_TASKS = {tuple(COLUMN_TASKS)!r}

# 想定外の例外の理由と, 日本語の理由の目印 (ml_dashboard.unexpected と同じ)
REASON = {UNEXPECTED_REASON!r}
KANA = re.compile({KANA.pattern!r})


def describe(error):
    return f"{{type(error).__name__}}: {{error}}"


def explain(error, failed, prefix):
    # 想定外の例外は固定の文にし, 種類と場所だけを標準エラー出力に残す
    japanese = (not isinstance(error, KeyError)
                and KANA.search(str(error)) is not None)
    if (type(error).__module__ == "builtins"
            and not isinstance(error, (OSError, ImportError, UnicodeError))
            and not japanese):
        print(type(error).__name__, file=sys.stderr)
        traceback.print_tb(error.__traceback__, file=sys.stderr)
        return failed + "。" + REASON
    return prefix + describe(error)


def collect(spec_path, dataset_path):
    try:
        import yaml
    except ImportError as error:
        return {{"error": "PyYAML を読み込めません: " + describe(error)}}
    try:
        from ml_eda import model_inputs
    except ImportError as error:
        return {{"error": "ML-EDA を読み込めません: " + describe(error)}}
    try:
        info = model_inputs(dataset_path)
    except Exception as error:
        return {{"error": explain(
            error, "データセットの読み込みに失敗しました",
            "データセットを読めません: "
        )}}
    try:
        with open(spec_path, encoding="utf-8") as file:
            spec = yaml.safe_load(file)
    except Exception as error:
        return {{"error": explain(
            error, "モデルの定義の読み込みに失敗しました",
            "モデルの定義を読めません: "
        )}}
    if not isinstance(spec, dict):
        return {{"error": "モデルの定義が辞書の形ではありません"}}
    listed = spec.get("inputs")
    inputs = listed if isinstance(listed, dict) else {{}}
    listed = spec.get("outputs")
    outputs = listed if isinstance(listed, dict) else {{}}
    payload = {{
        "dataset": info,
        "spec_inputs": {{
            str(name): value.get("shape") if isinstance(value, dict)
            else None
            for name, value in inputs.items()
        }},
        "spec_outputs": [str(name) for name in outputs],
        "inferred": None,
    }}
    size = info.get("outputs")
    if (info.get("task") not in COLUMN_TASKS
            or info.get("target_kind") is not None
            or not isinstance(size, int) or isinstance(size, bool)
            or len(outputs) != 1):
        return payload
    try:
        from ml_modelcontrol import infer
    except ImportError as error:
        payload["inferred"] = {{
            "reason": "ML-ModelControl を読み込めません: " + describe(error)
        }}
        return payload
    try:
        result = infer(spec)
    except Exception as error:
        # 形の推定は定義と自作の部品 (ユーザーのコード) を動かすので,
        # 種類と文をそのまま出す
        payload["inferred"] = {{"reason": describe(error)}}
        return payload
    result = result if isinstance(result, dict) else {{}}
    found = result.get("outputs") or {{}}
    name = payload["spec_outputs"][0]
    value = found.get(name) if isinstance(found, dict) else None
    if isinstance(value, dict) and not value.get("error"):
        payload["inferred"] = {{"value": value}}
        return payload

    # 推定できない理由. 出力, 出どころのノード, 推定の上限, 定義のエラー
    # の順 (ML-CreateArchitecture の通知と同じ)
    ref = str(next(iter(outputs.values()))).partition(":")[0]
    nodes = result.get("nodes") or {{}}
    node = nodes.get(ref) if isinstance(nodes, dict) else None
    issues = [
        issue for issue in result.get("issues") or []
        if isinstance(issue, dict)
    ]
    limits = [
        issue.get("message") for issue in issues
        if issue.get("code") == "input_too_large"
    ]
    errors = [
        issue.get("message") for issue in issues
        if issue.get("severity") == "error"
    ]
    estimated = None
    if result.get("estimated_only"):
        estimated = (
            f"パラメータ数 ({{result.get('params')}}) が形の推定の上限を"
            "超えるので, 形を推定しません"
        )
    reasons = [
        value.get("error") if isinstance(value, dict) else None,
        node.get("error") if isinstance(node, dict) else None,
        estimated, *limits, *errors, "形を推定できません",
    ]
    reason = next(str(item) for item in reasons if item)
    payload["inferred"] = {{"reason": reason}}
    return payload


payload = collect(sys.argv[1], sys.argv[2])
print({SHAPE_MARK!r} + json.dumps(payload, ensure_ascii=False, default=str))
sys.stdout.flush()
"""


class ShapeCache:
    def __init__(self) -> None:
        # 鍵ごとの, 確かめた時刻と結果
        self.entries: dict[tuple[Any, ...], tuple[float, ModelShapeCheck]]
        self.entries = {}
        self.lock = threading.Lock()
        # 同じ鍵の確認を 1 つずつにするロック
        self.key_locks: dict[tuple[Any, ...], threading.Lock] = {}
        # Python ごとの, キャッシュした結果を捨てた時刻 (それより前に始めた確認
        # の結果はキャッシュしない)
        self.forgotten: dict[str, float] = {}

    def get(
        self, key: tuple[Any, ...], since: Optional[float] = None
    ) -> Optional[ModelShapeCheck]:
        """
        キャッシュした結果を取り出す関数

        確認できなかった結果と, 一部を確認していない結果 (通知がある
        もの) は CACHE_SECONDS の間だけ使う (環境を直した後に確かめ直す
        ため)

        Parameters
        ----------
        key: tuple[Any, ...]
            入れる先の Python, 定義とデータセットのファイルの様子
        since: Optional[float] = None
            この時刻 (time.monotonic) より後に確かめた結果だけを返す場合に
            指定

        Returns
        ----------
        check: Optional[ModelShapeCheck]
            キャッシュした結果, 無いか古い場合は None
        """
        with self.lock:
            found = self.entries.get(key)
        check = None
        if found is None:
            return check
        checked_at, result = found
        if since is not None:
            fresh = checked_at >= since
        else:
            fresh = (result.checked and result.note is None) or (
                time.monotonic() - checked_at < CACHE_SECONDS
            )
        if fresh:
            check = result

        return check

    def key_lock(self, key: tuple[Any, ...]) -> threading.Lock:
        """
        鍵ごとの確認のロックを取り出す関数

        Parameters
        ----------
        key: tuple[Any, ...]
            入れる先の Python, 定義とデータセットのファイルの様子

        Returns
        ----------
        lock: threading.Lock
            同じ鍵の確認を 1 つずつにするロック
        """
        with self.lock:
            lock = self.key_locks.setdefault(key, threading.Lock())

        return lock

    def put(
        self, key: tuple[Any, ...], check: ModelShapeCheck, started: float
    ) -> None:
        """
        確かめた結果をキャッシュする関数

        Parameters
        ----------
        key: tuple[Any, ...]
            入れる先の Python, 定義とデータセットのファイルの様子
        check: ModelShapeCheck
            確かめた結果
        started: float
            確認を始めた時刻 (time.monotonic). 捨てた時刻より前なら
            キャッシュしない (環境に入れている途中の結果を残さないため)

        Returns
        ----------
        None
        """
        with self.lock:
            forgotten = self.forgotten.get(str(key[0]))
            if forgotten is not None and started < forgotten:
                return
            if len(self.entries) >= CACHE_LIMIT:
                self.entries.clear()
                self.key_locks = {
                    name: lock for name, lock in self.key_locks.items()
                    if lock.locked()
                }
            self.entries[key] = (time.monotonic(), check)

    def forget(self, python: str) -> None:
        """
        ある Python で確かめた結果を捨てる関数 (環境に入れた後など)

        Parameters
        ----------
        python: str
            入れる先の Python

        Returns
        ----------
        None
        """
        with self.lock:
            self.forgotten[python] = time.monotonic()
            for key in [key for key in self.entries if key[0] == python]:
                del self.entries[key]

    def clear(self) -> None:
        """
        キャッシュした結果を全て捨てる関数 (テスト用)

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        with self.lock:
            self.entries.clear()
            self.key_locks.clear()
            self.forgotten.clear()


# プロセスの中で共有する, 確かめた結果
SHAPE_CACHE = ShapeCache()


def is_column_project(project_dir: Path) -> bool:
    """
    プロジェクトの問題の設定の骨組みの型が, 列の予測かを返す関数

    Parameters
    ----------
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    column: bool
        problem.yaml を ML-Quest で読めて, skeleton_type が column の場合は
        True (問題が無いか読めない場合は False)
    """
    # 問題の無いプロジェクトは自作の学習スクリプトがあり得るので対象外
    path = project_dir / PROBLEM_FILE
    if not path.is_file():
        return False
    try:
        kind = ml_quest.skeleton_type(ml_quest.load_problem(path))
    except Exception:
        return False
    column = bool(kind == COLUMN_SKELETON)

    return column


def shape_text(dims: list[Any]) -> str:
    """
    データセットの入力の形を, 画面の文にする関数

    Parameters
    ----------
    dims: list[Any]
        形 (決まらない次元は None)

    Returns
    ----------
    text: str
        決まらない次元を, 先頭なら「バッチ」, 他は「不定」と書いた形
    """
    # ML-CreateArchitecture の通知と同じ書き方
    words = [
        str(dim) if dim is not None else "バッチ" if at == 0 else "不定"
        for at, dim in enumerate(dims)
    ]
    text = f"[{', '.join(words)}]"

    return text


def input_findings(
    inputs: list[Any], spec_inputs: Mapping[str, Any]
) -> tuple[list[str], list[str]]:
    """
    定義の入力の形を, データセットの入力の形と比べる関数

    先頭の次元 (バッチ) と, データセットで決まらない次元は比べない

    Parameters
    ----------
    inputs: list[Any]
        model_inputs の inputs ({name, shape, dtype} の並び)
    spec_inputs: Mapping[str, Any]
        定義の入力の名前ごとの形 (書いていなければ None)

    Returns
    ----------
    found: list[str]
        合わない所の直し方の文
    notes: list[str]
        形を書いていないので比べなかった入力の通知
    """
    # 形を省いた入力は ML-ModelControl で書けるので, 比べずに知らせるだけ
    found = []
    notes = []
    names = set()
    for item in inputs:
        if not isinstance(item, dict) or "name" not in item:
            continue
        name = str(item["name"])
        names.add(name)
        listed = item.get("shape")
        dims: list[Any] = list(listed) if isinstance(listed, list) else []
        shape = spec_inputs.get(name)
        if name in spec_inputs and not isinstance(shape, list):
            notes.append(
                f"入力 {name} は形を書いていないので、形は確認していません。"
            )
            continue
        if not isinstance(shape, list):
            found.append(
                f"データセットの入力 {name} {shape_text(dims)} が定義に"
                "ありません。"
            )
            continue
        same = len(shape) == len(dims) and all(
            at == 0 or dim is None or dim == shape[at]
            for at, dim in enumerate(dims)
        )
        if not same:
            found.append(
                f"入力 {name} の形をデータセットの形 {shape_text(dims)} に"
                f"してください (今は {shape_text(shape)})。"
            )
    found += [
        f"入力 {name} はデータセットにありません。"
        for name in spec_inputs if name not in names
    ]

    return found, notes


def output_findings(
    dataset: Mapping[str, Any], spec_outputs: list[str], inferred: Any
) -> tuple[list[str], Optional[str]]:
    """
    定義の出力の形を, データセットの出す値の数と比べる関数

    分類, 回帰, 時系列の予測で, 出力が 1 つの定義だけを比べる. 学習
    スクリプトのテンプレートは出力を (件数, 数) の形で読むので, 2 次元で最後の
    次元の大きさが数と合うことを求める

    Parameters
    ----------
    dataset: Mapping[str, Any]
        model_inputs の結果
    spec_outputs: list[str]
        定義の出力の名前
    inferred: Any
        確認のスクリプトが求めた出力の形 ({value} か {reason}. 比べない
        場合は None)

    Returns
    ----------
    found: list[str]
        合わない所の直し方の文
    note: Optional[str]
        形を推定できず確認しなかった通知
    """
    # 正解がファイルの組と, 数の決まらないデータセットは確認しない
    task = dataset.get("task")
    size = dataset.get("outputs")
    if (not isinstance(task, str) or task not in COLUMN_TASKS
            or dataset.get("target_kind") is not None
            or not isinstance(size, int) or isinstance(size, bool)
            or len(spec_outputs) != 1 or not isinstance(inferred, dict)):
        return [], None
    name = spec_outputs[0]

    # 推定できない出力は, 理由を添えて確認しない
    value = inferred.get("value")
    reason = inferred.get("reason")
    if reason is None and isinstance(value, dict) and value.get("error"):
        reason = value["error"]
    shape = value.get("shape") if isinstance(value, dict) else None
    kind = value.get("kind") if isinstance(value, dict) else None
    if isinstance(reason, str) and reason.endswith(UNEXPECTED_REASON):
        note = f"出力 {name} の大きさは確認していません。{reason}"
        return [], note
    if reason is not None or not isinstance(value, dict):
        note = (f"出力 {name} の形を推定できないので、大きさは確認して"
                f"いません: {reason or '形を推定できません'}。")
        return [], note
    if kind != "tensor" or not isinstance(shape, list) or not shape:
        why = (f"出力がテンソルではありません (種類 {kind})"
               if kind != "tensor"
               else "出力がバッチの次元が無いテンソルです (形 [])")
        note = f"出力 {name} の大きさは確認していません: {why}。"
        return [], note
    # 回帰と時系列の予測のテンプレートは squeeze(-1) で読むので, (件数,) も合う
    classify = task == "classification"
    if len(shape) == 2 and shape[-1] == size:
        return [], None
    if not classify and len(shape) == 1:
        return [], None
    expected = f"クラスの数 ({size})" if classify else f"{size}"
    if len(shape) == 2:
        # 数字だけの値は前にも空白 (クラスの数は語で始まるので詰める)
        target = f"{expected} " if classify else f" {expected} "
        message = (f"出力 {name} の最後の次元を{target}にしてください "
                   f"(今は {shape[-1]})。")
    elif classify:
        message = (f"出力 {name} を (件数, {expected}) の形にしてください "
                   f"(今は {shape_text(shape)})。")
    else:
        message = (f"出力 {name} を (件数, {expected}) か (件数,) の形に"
                   f"してください (今は {shape_text(shape)})。")

    return [message], None


def compare_shapes(payload: Mapping[str, Any]) -> ModelShapeCheck:
    """
    確認のスクリプトの結果から, 合わない所を求める関数

    Parameters
    ----------
    payload: Mapping[str, Any]
        確認のスクリプトが出した辞書

    Returns
    ----------
    check: ModelShapeCheck
        合わない所. 確かめられない場合は理由
    """
    # 読み込めない, 読めない場合は確認していない
    error = payload.get("error")
    dataset = payload.get("dataset")
    spec_inputs = payload.get("spec_inputs")
    spec_outputs = payload.get("spec_outputs")
    if error is not None or not isinstance(dataset, dict) or not isinstance(
        spec_inputs, dict
    ) or not isinstance(spec_outputs, list):
        unexpected = (isinstance(error, str)
                      and error.endswith(UNEXPECTED_REASON))
        check = ModelShapeCheck(
            checked=False,
            note=(f"形は確認していません。{error}" if unexpected else
                  f"形は確認していません ({error or '結果の形が違います'})。")
        )
        return check
    inputs = dataset.get("inputs")
    found, notes = input_findings(
        inputs if isinstance(inputs, list) else [], spec_inputs
    )
    sized, note = output_findings(
        dataset, [str(name) for name in spec_outputs],
        payload.get("inferred")
    )
    notes += [note] if note is not None else []
    check = ModelShapeCheck(
        checked=True, findings=[*found, *sized],
        note=" ".join(notes) if notes else None
    )

    return check


def run_shape_check(
    python: str, project_dir: Path, spec: Path, dataset: Path
) -> ModelShapeCheck:
    """
    入れる先の Python の別のプロセスで, データセットの入力と定義の形を
    集めて比べる関数

    Parameters
    ----------
    python: str
        入れる先の Python
    project_dir: Path
        プロジェクトのディレクトリ (学習と同じくここから動かす)
    spec: Path
        モデルの定義のファイル
    dataset: Path
        データセットのディレクトリ

    Returns
    ----------
    check: ModelShapeCheck
        合わない所. 確かめられない場合は理由
    """
    try:
        process = subprocess.Popen(
            [python, "-c", SHAPE_SCRIPT, str(spec), str(dataset)],
            cwd=project_dir, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            encoding="utf-8", errors="replace", env=child_env(),
            start_new_session=True
        )
    except OSError as error:
        check = ModelShapeCheck(
            checked=False,
            note=f"プロジェクトの Python を動かせないため、形は確認して"
            f"いません ({error})。"
        )
        return check
    try:
        stdout, stderr = process.communicate(timeout=CHECK_TIMEOUT)
    except subprocess.TimeoutExpired:
        stop_group(process)
        check = ModelShapeCheck(
            checked=False,
            note=f"形の確認が {CHECK_TIMEOUT} 秒で終わらなかったため、形は"
            "確認していません。"
        )
        return check

    # 目印の付いた行が無い場合は, 標準エラー出力の末尾を理由に追加 (古い
    # Python で読めない, 定義の読み込みで落ちたなど, プロジェクトの環境と
    # ユーザーのコードを指すので, そのまま出す)
    payload = parse_output(stdout, SHAPE_MARK)
    if payload is None:
        tail = stderr.strip()[-STDERR_CHARS:]
        check = ModelShapeCheck(
            checked=False,
            note=(
                "プロジェクトの Python で形を確認できませんでした "
                f"(終了コード {process.returncode}"
                + (f": {tail}" if tail else "") + ")."
            )
        )
        return check
    if UNEXPECTED_REASON in json.dumps(payload, ensure_ascii=False):
        LOGGER.error("形の確認で想定外のエラー\n%s", stderr.strip())
    check = compare_shapes(payload)

    return check


def check_model_shape(
    python: str, project_dir: Path, spec: Path, dataset: Path,
    refresh: bool = False
) -> Optional[ModelShapeCheck]:
    """
    列の予測のプロジェクトで, 定義の形がデータセットと合うかを確かめる
    関数 (結果をキャッシュする)

    Parameters
    ----------
    python: str
        入れる先の Python
    project_dir: Path
        プロジェクトのディレクトリ
    spec: Path
        モデルの定義のファイル (あるもの)
    dataset: Path
        データセットのディレクトリ (あるもの)
    refresh: bool = False
        キャッシュした結果を使わずに確かめ直す場合は True

    Returns
    ----------
    check: Optional[ModelShapeCheck]
        確かめた結果. 列の予測でなければ None
    """
    if not is_column_project(project_dir):
        return None
    if not Path(python).is_file():
        check = ModelShapeCheck(
            checked=False,
            note="学習の環境が無いため、形は確認していません。"
        )
        return check

    # 鍵は定義と dataset.yaml の場所, 大きさ, 更新時刻, inode, 変更時刻
    # (同じ大きさと更新時刻で置き換えたファイルも見分けるため)
    try:
        spec_stat = spec.stat()
        dataset_stat = (dataset / "dataset.yaml").stat()
    except OSError:
        check = ModelShapeCheck(
            checked=False,
            note="データセットの dataset.yaml を読めないため、形は確認して"
            "いません。"
        )
        return check
    key = (
        python, str(spec), spec_stat.st_size, spec_stat.st_mtime_ns,
        spec_stat.st_ino, spec_stat.st_ctime_ns, str(dataset),
        dataset_stat.st_size, dataset_stat.st_mtime_ns,
        dataset_stat.st_ino, dataset_stat.st_ctime_ns
    )

    # 同じ鍵の確認は 1 つずつ. 待つ間に他の要求が確かめた結果は,
    # 再確認でもそのまま使用
    started = time.monotonic()
    with SHAPE_CACHE.key_lock(key):
        cached = SHAPE_CACHE.get(key, since=started if refresh else None)
        if cached is not None:
            return cached
        check = run_shape_check(python, project_dir, spec, dataset)
        SHAPE_CACHE.put(key, check, started)

    return check
