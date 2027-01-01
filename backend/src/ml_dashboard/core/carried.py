"""
前の問題で選んだモデルを学習した設定を, 次の問題の始まりの設定として預かる
モジュール

学習の設定は次の問題ではテンプレートの値に戻るので,
前の問題でエポック数などを変えて
いると, 毎回同じに直さないと同じ条件で比べられない. 次の問題はまだ学習の
プロジェクトを持たないので, 設定はこのアプリの保存場所に写しておき, 学習を
始める画面を開いたときに, そのときのテンプレートと比べて入れる. プロジェクトの
ファイルは書き換えない
"""

import json
import logging
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, NamedTuple, Optional

import ml_quest

from ml_dashboard.core.env_refs import flatten, uses_env
from ml_dashboard.core.parts import part_names
from ml_dashboard.core.runs import load_yaml

LOGGER = logging.getLogger(__name__)

# Optimizer と Scheduler の引数の頭
OPTIMIZER_PARAMS, SCHEDULER_PARAMS = "optimizer.params.", "scheduler.params."
PARAM_HEADS = (OPTIMIZER_PARAMS, SCHEDULER_PARAMS)

# 引き継ぐ設定 (結果に関わり, 使う人が変えるもの. 画面に出す順). Optimizer と
# Scheduler の引数は全て引き継ぐ. 答えの画面で違いを知らせる設定 (ML-Studio)
# と同じにする
CARRIED_KEYS = (
    "trainer.epochs",
    "optimizer.name",
    "data.batch_size",
    "trainer.early_stopping.use",
    "trainer.early_stopping.patience",
    "trainer.early_stopping.min_delta",
    "scheduler.name",
    "scheduler.interval",
    "scheduler.warmup_steps",
    "scheduler.warmup_ratio",
    "scheduler.warmup_start_factor",
    "trainer.restore_best",
    "trainer.select_best",
    "trainer.valid_every_n_epochs",
    "trainer.grad_clip_norm",
    "trainer.accumulate_grad_batches",
    "trainer.precision",
    "trainer.ema.decay",
    "trainer.ema.use_buffers",
    "trainer.manual_optimization",
    "experiment.seed",
    "trainer.valid_seed",
    "model.width",
    "model.hidden_dim",
    "model.dropout",
)

# 使っていなければ効かない設定の頭と, 使うかを決める項目
SWITCHES = {
    "trainer.early_stopping.": "trainer.early_stopping.use",
    "trainer.ema.": "trainer.ema.decay",
}

# 計算の速さだけに関わる, Optimizer の引数
SPEED_PARAMS = {
    f"{OPTIMIZER_PARAMS}{name}"
    for name in ("capturable", "differentiable", "foreach", "fused")
}

# ML-Found が決めている節. CARRIED_KEYS に無い項目は, 監視する指標とファイルを
# 指すものを除いて, 結果に関わらない (出力先, 記録や保存の仕方, 進捗の表示など)
FOUND_SECTIONS = (
    "experiment.", "trainer.", "optimizer.", "scheduler.", "optimizers."
)

# 問題の答えから決まる, 監視する指標とその向き
MONITOR_KEYS = {
    "trainer.monitor", "trainer.mode", "trainer.monitor_tiebreak",
    "trainer.monitor_tiebreak_mode"
}

# 前の問題のファイルを指す設定 (書いてあると, 学習の始まりの重みが変わる)
FILE_KEYS = ("trainer.init_weights.path", "trainer.resume_from")

# 問題ごとに決まる場所, 仮のモデルで学習することの目印, 使うライブラリ
FIXED_KEYS = {
    "data.dataset", "data.source", "model.spec", "model.placeholder",
    "requires"
}

# 全てを引き継がなかった理由 (画面では「前の問題「…」の学習の設定は、1 つも
# 引き継いでいません。」の後に出す)
NO_RUN = (
    "どの学習で作ったモデルかが分からないためです（学習・評価の段階を使わずに"
    "学習したときなど）。"
)
NO_PROJECT = "前の問題の学習のプロジェクトを開けないためです。"
LOST_RUN = "そのモデルを作った実験が残っていないためです。"
UNREAD = "そのモデルを作った実験の設定を読めないためです。"
CHAINED = "段に分けた問題では、学習の設定を引き継がないためです。"
POLICY = "強化学習では、学習の設定を引き継がないためです。"
UNSURE_BEFORE = (
    "前の問題の設定に直すところがあり、同じ種類の問題かを確かめられないため"
    "です。"
)
UNSURE = (
    "今の問題の設定では、前と同じ種類の問題かを確かめられないためです。問題の"
    "設定を直すと、引き継げるかをもう一度確かめます。"
)

# 次の問題の答えで変わると全てを引き継がない項目と, その理由. 項目は sorts_of
# の鍵
CHANGED = {
    "kind": "問題の種類が前と違うためです。",
    "method": (
        "モデルの作り方（一から学習するか、学習済みの重みを使うか）が前と違うため"
        "です。"
    ),
}

# 一部の設定を引き継がなかった理由 (画面では設定の名前と値の後に出す)
ANSWERED = "問題の設定の答えに合わせて決まります"
ABSENT = "今の問題のテンプレートに無い項目です"
REBASED = "テンプレートの値が、前の問題のテンプレートと違います"
OTHER_FILE = "前の問題のファイルを使う設定です"
NAMED_OPTIMIZERS = "モデルの部分ごとに Optimizer を分ける設定です"


# 実験から写した設定か, 引き継がなかった理由 (どちらか一方だけを持つ).
# settings は引き継ぐ設定の値, changed はほかに前のテンプレートから変えてあった
# 設定の
# 値 (value) と, 前のテンプレートの値 (default. テンプレートに無ければ鍵も無い)
class Copied(NamedTuple):
    settings: dict[str, Any]
    changed: dict[str, dict[str, Any]]
    reason: Optional[str]


# 入れる設定 (項目, 値, 今のテンプレートの値)
class Entry(NamedTuple):
    key: str
    value: Any
    template: Any


# 引き継がなかった設定 (項目, 前の値, 今のテンプレートの値, 理由)
class Skipped(NamedTuple):
    key: str
    value: Any
    template: Any
    reason: str


# 次の問題ごとに, 預かった設定を 1 つのファイルに残すもの
class CarriedStore:
    def __init__(self, data_dir: Path) -> None:
        # ファイルを置くディレクトリ (書き込むときに作成) と, 書く間のロック
        self.root = data_dir / "carried"
        self.lock = threading.Lock()

    def place(self, problem_id: str) -> Path:
        """
        次の問題の識別子から, 預かった設定のファイルを求める関数

        Parameters
        ----------
        problem_id: str
            次の問題の識別子 (ディレクトリの名前 1 つと確かめたもの)

        Returns
        ----------
        path: Path
            ファイル (無いこともある)
        """
        path = self.root / f"{problem_id}.json"

        return path

    def read(self, problem_id: str) -> Optional[dict[str, Any]]:
        """
        預かった設定の記録を読む関数

        Parameters
        ----------
        problem_id: str
            次の問題の識別子 (ディレクトリの名前 1 つと確かめたもの)

        Returns
        ----------
        record: Optional[dict[str, Any]]
            keep で残した記録 (頼まれていないか, 読めなければ None)
        """
        try:
            text = self.place(problem_id).read_text(encoding="utf-8")
            record = json.loads(text)
        except FileNotFoundError:
            return None
        except (OSError, ValueError, RecursionError) as error:
            LOGGER.warning("預かった学習の設定を読めません", exc_info=error)
            return None
        if not isinstance(record, dict):
            return None

        return record

    def keep(self, problem_id: str, record: dict[str, Any]) -> None:
        """
        預かった設定の記録を, 前の記録と入れ替える関数

        Parameters
        ----------
        problem_id: str
            次の問題の識別子 (ディレクトリの名前 1 つと確かめたもの)
        record: dict[str, Any]
            path (次の問題の problem.yaml), created (次の問題を作った時刻),
            name (前の問題の名前), sorts (前の問題の sorts_of の値) と,
            Copied の値

        Returns
        ----------
        None

        Raises
        ----------
        OSError
            書けない場合
        """
        text = json.dumps(record, ensure_ascii=False, default=str)
        with self.lock:
            # 一時ファイルに書いてから置き換え, 書きかけを読まれないように設定
            self.root.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                "w", dir=self.root, suffix=".tmp", delete=False,
                encoding="utf-8"
            ) as file:
                file.write(text)
            try:
                os.replace(file.name, self.place(problem_id))
            finally:
                Path(file.name).unlink(missing_ok=True)

    def drop(self, problem_id: str) -> None:
        """
        預かった設定の記録を消す関数 (無ければ何もしない)

        残っても使われず, 次に預かるときに片付くので, 消せなくても問題を消す
        処理は止めない

        Parameters
        ----------
        problem_id: str
            次の問題の識別子 (ディレクトリの名前 1 つと確かめたもの)

        Returns
        ----------
        None
        """
        try:
            with self.lock:
                self.place(problem_id).unlink(missing_ok=True)
        except OSError as error:
            LOGGER.warning("預かった学習の設定を消せません", exc_info=error)

    def sweep(self, problems_dir: Path) -> None:
        """
        もう無い問題のために預かった設定の記録を消す関数

        Parameters
        ----------
        problems_dir: Path
            問題の設定の保存場所 (あることを確かめたもの)

        Returns
        ----------
        None
        """
        # 問題の保存場所を替えて起動することもあるので, 今の保存場所の問題の
        # 記録だけを見る
        root = problems_dir.resolve()
        for path in sorted(self.root.glob("*.json")):
            record = self.read(path.stem) or {}
            problem = Path(str(record.get("path")))
            if problem.parent.parent == root and not problem.exists():
                self.drop(path.stem)


def same_value(first: Any, second: Any) -> bool:
    """
    設定の値が同じかを判定する関数

    Parameters
    ----------
    first: Any
        値
    second: Any
        もう一方の値

    Returns
    ----------
    same: bool
        同じなら True. 1 と 1.0 は同じで, 1 と真は違う
    """
    kinds = [isinstance(value, bool) for value in (first, second)]
    same = bool(kinds[0] == kinds[1] and first == second)

    return same


def is_place(value: Any) -> bool:
    """
    設定の値が, 手元のファイルの場所かを判定する関数

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    place: bool
        絶対パスか, ホームからの場所なら True
    """
    place = isinstance(value, str) and value.startswith(("/", "~"))

    return place


def carried_settings(config: dict[str, Any]) -> dict[str, Any]:
    """
    実験の設定から, 引き継ぐ設定の値を取り出す関数

    Parameters
    ----------
    config: dict[str, Any]
        . でつないだ項目と値の, 実験の設定

    Returns
    ----------
    settings: dict[str, Any]
        CARRIED_KEYS の項目と, Optimizer と Scheduler の引数の値 (使って
        いなければ効かないものは除く)
    """
    unused = tuple(
        head for head, switch in SWITCHES.items() if not config.get(switch)
    )
    settings = {}
    for key in CARRIED_KEYS:
        used = not key.startswith(unused) or key in SWITCHES.values()
        if key in config and used:
            settings[key] = config[key]
        # 引数は, クラスの名前のすぐ後に並べる
        head = f"{key.removesuffix('name')}params."
        if head in PARAM_HEADS:
            settings.update({
                name: value for name, value in config.items()
                if name.startswith(head) and name not in SPEED_PARAMS
            })

    return settings


def is_noted(key: str, config: dict[str, Any]) -> bool:
    """
    前のテンプレートから変えてあれば, 入れるか,
    入れないことを知らせる設定かを判定する
    関数

    Parameters
    ----------
    key: str
        設定の項目
    config: dict[str, Any]
        . でつないだ項目と値の, 実験の設定

    Returns
    ----------
    noted: bool
        CARRIED_KEYS のほかで, 結果に関わる設定なら True
    """
    if key not in config or key in FIXED_KEYS or key in CARRIED_KEYS:
        return False
    if key in FILE_KEYS:
        return config[key] is not None
    noted = key in MONITOR_KEYS or not key.startswith(FOUND_SECTIONS)

    return noted


def copy_settings(run_dir: Path) -> Copied:
    """
    実験に残っている学習の設定から, 引き継ぐものを写す関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    copied: Copied
        写した設定か, 引き継がなかった理由
    """
    try:
        config = flatten(load_yaml(run_dir / "config.yaml"))
        diff = load_yaml(run_dir / "diff.yaml")
    except Exception as error:
        LOGGER.warning("前の問題の実験の設定を読めません", exc_info=error)
        return Copied({}, {}, UNREAD)
    if not config:
        return Copied({}, {}, UNREAD)

    # 引き継ぐ設定は値を全て写し, 今のテンプレートと違うものを入れる.
    # ほかの設定には
    # 問題の答えから決まるものもあるので,
    # 前のテンプレートから変えたものだけを写す
    changed = {}
    for key, sides in diff.items():
        if isinstance(sides, dict) and is_noted(key, config):
            changed[key] = {
                "value": config[key], "default": sides.get("default")
            }
    if any(key.startswith("optimizers.") for key in config):
        changed["optimizers"] = {"value": None, "default": None}
    copied = Copied(carried_settings(config), changed, None)

    return copied


def sorts_of(problem: dict[str, Any]) -> Optional[dict[str, str]]:
    """
    設定を引き継げるかを決める, 問題の種類と作り方を取り出す関数

    Parameters
    ----------
    problem: dict[str, Any]
        段が 1 つの問題の設定

    Returns
    ----------
    sorts: Optional[dict[str, str]]
        CHANGED の鍵ごとの, 比べるための文字と, 強化学習か (policy). 答えが
        揃わず, 受け渡しの値を作れなければ None
    """
    try:
        stages = ml_quest.handoff(problem)
        part, data = stages["part"], stages["data"]
        values = {
            "kind": [
                part.get("role"), part.get("unit"), part.get("output"),
                part.get("target_kind"), data.get("task")
            ],
            "method": part.get("method"),
            "policy": stages.get("policy") is not None,
        }
    except Exception as error:
        LOGGER.warning("問題の種類が分かりません: %s", type(error).__name__)
        return None
    sorts = {
        key: json.dumps(value, ensure_ascii=False, default=str)
        for key, value in values.items()
    }

    return sorts


def refused_before(
    problem: dict[str, Any], sorts: Optional[dict[str, str]]
) -> Optional[str]:
    """
    前の問題の形から, 設定を引き継がない理由を求める関数

    Parameters
    ----------
    problem: dict[str, Any]
        前の問題の設定
    sorts: Optional[dict[str, str]]
        前の問題の sorts_of の値

    Returns
    ----------
    reason: Optional[str]
        引き継がない理由 (引き継げれば None)
    """
    if part_names(problem):
        return CHAINED
    if sorts is None:
        return UNSURE_BEFORE
    reason = POLICY if sorts["policy"] == "true" else None

    return reason


def changed_reason(sorts: Any, after: dict[str, Any]) -> Optional[str]:
    """
    次の問題の今の答えで, 設定を全て引き継がない理由を求める関数

    Parameters
    ----------
    sorts: Any
        前の問題の sorts_of の値
    after: dict[str, Any]
        次の問題の設定

    Returns
    ----------
    reason: Optional[str]
        引き継がない理由 (引き継げれば None. 比べられないときも理由を返す)
    """
    if part_names(after):
        return CHAINED
    now = sorts_of(after)
    if now is None or not isinstance(sorts, dict):
        return UNSURE
    reason = next(
        (text for key, text in CHANGED.items()
         if now.get(key) != sorts.get(key)), None
    )

    return reason


def entries_of(
    settings: dict[str, Any], template: dict[str, Any]
) -> tuple[list[Entry], list[Skipped]]:
    """
    引き継ぐ設定を, 今のテンプレートと比べて入れるものと入れないものに分ける関
    数

    Parameters
    ----------
    settings: dict[str, Any]
        carried_settings の値
    template: dict[str, Any]
        . でつないだ項目と値の, 今のテンプレートの設定

    Returns
    ----------
    entries: list[Entry]
        今のテンプレートと値が違うので入れる設定
    skipped: list[Skipped]
        入れない設定 (今のテンプレートと値が同じものは除く)
    """
    # クラスが違うと ML-Found はテンプレートの引数を使わないので,
    # 値が同じ引数も入れる
    names = {head: f"{head.removesuffix('params.')}name"
             for head in PARAM_HEADS}
    renamed = tuple(
        head for head, name in names.items()
        if not same_value(settings.get(name), template.get(name))
    )
    entries, skipped = [], []
    for key, value in settings.items():
        now = template.get(key)
        if same_value(value, now) and not key.startswith(renamed):
            continue
        if is_place(value):
            skipped.append(Skipped(key, value, now, OTHER_FILE))
        elif key not in template and not key.startswith(PARAM_HEADS):
            skipped.append(Skipped(key, value, None, ABSENT))
        else:
            entries.append(Entry(key, value, now))

    return entries, skipped


def split_changed(
    changed: dict[str, dict[str, Any]], template: dict[str, Any]
) -> tuple[list[Entry], list[Skipped]]:
    """
    前のテンプレートから変えてあったほかの設定を,
    入れるものと入れないものに分ける
    関数

    Parameters
    ----------
    changed: dict[str, dict[str, Any]]
        Copied の changed
    template: dict[str, Any]
        . でつないだ項目と値の, 今のテンプレートの設定

    Returns
    ----------
    entries: list[Entry]
        入れる設定 (前と今のテンプレートで, 元の値が同じもの)
    skipped: list[Skipped]
        入れない設定 (今のテンプレートと値が同じものは除く)
    """
    entries, skipped = [], []
    for key, sides in changed.items():
        value, now = sides["value"], template.get(key)
        if key in template and same_value(value, now):
            continue
        if key == "optimizers":
            reason = NAMED_OPTIMIZERS
        elif key in MONITOR_KEYS:
            reason = ANSWERED
        elif key in FILE_KEYS or is_place(value):
            reason = OTHER_FILE
        elif key not in template:
            reason = ABSENT
        elif uses_env(now) or not same_value(sides["default"], now):
            reason = REBASED
        else:
            entries.append(Entry(key, value, now))
            continue
        skipped.append(Skipped(key, value, now, reason))

    return entries, skipped
