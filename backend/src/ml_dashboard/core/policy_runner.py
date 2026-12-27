"""
方策を環境で動かすか, 環境のファイルをコピーするスクリプト

ダッシュボードが, プロジェクトの Python で別のプロセスとして動かす
(環境のコードとライブラリは, そこにしか無いため). 引数は指示のファイル
(JSON) の場所. ダッシュボードのモジュールは読み込まない

- trials: 書き出した方策を, 種を 1 つずつ進めながら動かし, 1 回ごとの結果を
  rows.jsonl に 1 行ずつ足す. 全て終わったら info.json を書く
- copy: 環境を作って初めの状態にし, 読んだファイルを environment_copy.py で
  コピーする

失敗したら error.json に, 画面に出す文を書く. ダッシュボードが終わったら,
途中でも自分から終わる
"""
import fcntl
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
import random
import shutil
import signal
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

# ダッシュボードが動いているかを見る間隔 (秒)
WATCH_INTERVAL = 0.5

# 安全上の制約で途中で止めた (元の制御に引き渡したものを含む) 終わり方
STOP_ENDS = ("stop", "handover")

# 環境が, 学習のときと違うファイルを使うときの文
CHANGED_FILE = (
    "環境が読む {name} の中身が学習したときと違うので、動かせません。学習した"
    "ときの中身に戻すか、今の環境で学習し直してください。"
)
UNKNOWN_FILE = (
    "環境が読む {name} が学習したときと同じ中身かを確かめられないので、動かせ"
    "ません。今の環境で学習し直すと、このファイルも確かめられるようになります。"
)
MOVING_FILE = (
    "動かしている間に {name} が書き換えられたので、止めました。書き換えが"
    "終わってから、もう一度始めてください。"
)
SHARED_FILE = (
    "環境が {name} を読んだうえで書き換えるので、2 つの方策を同じ条件で動かせ"
    "ません。env.py と同じフォルダからの場所で読み書きするように直して、学習し"
    "直してください。"
)


class TrialError(Exception):
    # 画面にそのまま出せる文のエラー
    pass


class UsedFiles:
    def __init__(self, order: dict[str, Any]):
        # コピーを並べた場所と, コピー元のプロジェクト
        self.copier = load_copier(order["copier"])
        self.place = Path(os.getcwd())
        self.project = Path(order["project"])

        # コピーしたファイルの sha256 と, コピーしなかったファイルの一覧
        self.files: dict[str, str] = order["files"]
        self.left = {item["path"]: item for item in order["left_out"]}

        # 開いたファイルと開いたときの状態, 学習のときと同じ中身だったもの,
        # 確かめなくてよいもの, 環境が書いたもの
        self.fresh: set[tuple[str, tuple[int, int]]] = set()
        self.same: dict[str, tuple[int, int]] = {}
        self.ignored: set[str] = set()
        self.written: set[str] = set()

        # 鍵が入っていそうで確かめられないものと, 続けられない理由
        self.unsure: set[str] = set()
        self.refused: Optional[TrialError] = None

        # 環境が動いている間だけ記録する. 記録の中で開いたものは除く
        self.active = False
        self.busy = threading.local()
        sys.addaudithook(self.note)

    def __enter__(self) -> "UsedFiles":
        """
        記録を始める関数

        Parameters
        ----------
        None

        Returns
        ----------
        self: UsedFiles
            この記録
        """
        self.active = True

        return self

    def __exit__(self, kind: Any, error: Any, trace: Any) -> None:
        """
        記録を止め, 開いたファイルを確かめる関数

        Parameters
        ----------
        kind: Any
            with の中の例外の型 (使わない)
        error: Any
            with の中の例外 (使わない)
        trace: Any
            with の中の例外の場所 (使わない)

        Returns
        ----------
        None

        Raises
        ----------
        TrialError
            学習のときと違うファイルを使った場合. 環境が例外を受け止めて
            いても, 別の例外になっていても, こちらを伝える
        """
        self.active = False
        self.check()

    def note(self, event: str, args: tuple[Any, ...]) -> None:
        """
        環境が開いたファイルを記録する関数 (Python が開く前に呼ぶ)

        Parameters
        ----------
        event: str
            出来事の名前 (ファイルを開いたときは open)
        args: tuple[Any, ...]
            出来事の引数 (open は場所, モード, フラグ)

        Returns
        ----------
        None
        """
        if (event != "open" or not self.active
                or getattr(self.busy, "now", False)):
            return
        path, _, flags = args
        if not isinstance(path, (str, bytes)):
            return
        self.busy.now = True
        try:
            name = os.path.abspath(os.fsdecode(path))
            makes = flags & (os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
            if not makes:
                self.before_read(name)
            if makes or flags & os.O_RDWR:
                self.before_write(name, bool(makes))
        finally:
            self.busy.now = False

    def before_write(self, name: str, makes: bool) -> None:
        """
        環境がファイルを書く前に, 元のファイルとほかの方策を守る関数

        Parameters
        ----------
        name: str
            ファイルの絶対の場所
        makes: bool
            書くためだけに開くか, 新しく作るか. 読み書き両方で開くだけの
            もの (np.memmap の既定など) は, 書き換えたかを後で見る

        Returns
        ----------
        None

        Raises
        ----------
        TrialError
            2 つの方策が同じファイルを読み書きする場合
        """
        # コピーしなかったファイルへのリンクは, 書く前に写しに替える
        path = Path(name)
        if path.is_relative_to(self.place):
            if path.is_symlink():
                self.check()
                self.same.pop(name, None)
                source = path.resolve()
                path.unlink()
                shutil.copy2(source, path)
            return
        if not makes:
            return
        self.check()
        if name in self.same:
            self.refuse(SHARED_FILE, name)
        self.written.add(name)

    def before_read(self, name: str) -> None:
        """
        環境が読むファイルを, 後で確かめるために残す関数

        Parameters
        ----------
        name: str
            ファイルの絶対の場所

        Returns
        ----------
        None

        Raises
        ----------
        TrialError
            2 つの方策が同じファイルを読み書きする場合
        """
        # 方策ごとに並べたコピーと, 環境が自分で作ったファイルは確かめない
        path = Path(name)
        if name in self.ignored or not path.is_file():
            return
        if path.is_relative_to(self.place) and not path.is_symlink():
            return
        if name in self.written:
            if self.is_listed(path):
                self.refuse(SHARED_FILE, name)
            return
        state = self.copier.file_state(path)
        if self.same.get(name) != state:
            self.fresh.add((name, state))

    def is_listed(self, path: Path) -> bool:
        """
        環境のコピーの一覧にあるファイルかを返す関数

        Parameters
        ----------
        path: Path
            コピーの外のファイル

        Returns
        ----------
        listed: bool
            一覧にあるか
        """
        real = path.resolve()
        name = (real.relative_to(self.project).as_posix()
                if real.is_relative_to(self.project) else str(real))
        listed = name in self.files or name in self.left

        return listed

    def refuse(self, text: str, name: str) -> None:
        """
        続けられない理由を残して, 例外にする関数

        Parameters
        ----------
        text: str
            画面の文 ({name} にファイルの場所が入る)
        name: str
            ファイルの場所

        Returns
        ----------
        None

        Raises
        ----------
        TrialError
            いつも
        """
        self.refused = TrialError(text.format(name=name))
        raise self.refused

    def check(self) -> None:
        """
        開いたファイルが, 学習のときと同じ中身かを確かめる関数

        Parameters
        ----------
        None

        Returns
        ----------
        None

        Raises
        ----------
        TrialError
            違うか, 確かめられないか, 途中で書き換えられた場合
        """
        if self.refused is not None:
            raise self.refused
        fresh, self.fresh = self.fresh, set()
        for name, state in [*sorted(fresh), *self.same.items()]:
            if self.copier.file_state(Path(name)) != state:
                self.refuse(MOVING_FILE, name)
        for name, state in sorted(fresh):
            if self.compare(Path(name)):
                self.same[name] = state
            else:
                self.ignored.add(name)

    def compare(self, path: Path) -> bool:
        """
        1 つのファイルを, 学習のときの一覧と比べる関数

        Parameters
        ----------
        path: Path
            環境が読んだファイル (コピーの中なら, コピーしなかった
            ファイルへのリンク)

        Returns
        ----------
        same: bool
            同じ中身か. 確かめなくてよいもの (ライブラリなど) と, 鍵が
            入っていそうで確かめられないものは False

        Raises
        ----------
        TrialError
            違うか, 確かめられない場合
        """
        # 一覧にある名前と, 読んだファイル (.pyc なら元のファイル)
        copied = path.is_relative_to(self.place)
        root = self.place if copied else self.project
        inside, outside = self.copier.split_read(root, {str(path)})
        if not inside and not outside:
            return False
        real = root / inside[0] if inside else outside[0]
        name = inside[0].as_posix() if inside else str(real)
        shown = f"プロジェクトの {name}" if inside else name

        # コピーしたファイルを, 元の場所から読んだとき
        digest = None if copied else self.files.get(name)
        if digest is not None:
            if file_digest(real) != digest:
                self.refuse(CHANGED_FILE, shown)
            return True

        # コピーしなかったファイル
        item = self.left.get(name)
        secret = (item["reason"] == "secret" if item
                  else self.copier.may_hold_secret(Path(name) if inside
                                                   else Path(real.name)))
        if item is not None and not is_changed(real, item):
            return True
        if secret:
            self.unsure.add(name)
            return False
        known = item is not None and item["sha256"] is not None
        self.refuse(CHANGED_FILE if known else UNKNOWN_FILE, shown)

        return False


class RandomPolicy:
    # 何も学習していない, 行動の範囲からでたらめに選んで動くだけの方策
    def __init__(self, space: Any):
        """
        行動の空間を読む関数

        Parameters
        ----------
        space: Any
            環境の行動の空間 (Discrete か Box の形)

        Returns
        ----------
        None
        """
        import numpy as np
        from ml_found.rl import space_to_dict

        # 番号の数と始まりか, 値の範囲
        self.spec = space_to_dict(space)
        self.low = self.high = np.zeros(0)
        if self.spec["type"] == "box":
            self.low, self.high = (
                np.asarray(bound, dtype=np.float64)
                for bound in (space.low, space.high)
            )
        self.begin(0)

    def begin(self, seed: int) -> None:
        """
        1 回分の乱数を用意する関数

        Parameters
        ----------
        seed: int
            この回の種

        Returns
        ----------
        None
        """
        import numpy as np

        # 環境も同じ種から乱数を作るので, 始まりの状態と行動がそろわないように
        # 別の列にする
        self.rng = np.random.default_rng([seed, 1])

    def act(self, observation: Any) -> dict[str, Any]:
        """
        観測を見ずに, 行動をでたらめに選ぶ関数

        Parameters
        ----------
        observation: Any
            観測 (使わない)

        Returns
        ----------
        result: dict[str, Any]
            ML-Found の方策の結果と同じ形 (action, status, reasons). 範囲の
            端が無い向きは, Gymnasium の sample と同じ選び方にする
        """
        import numpy as np

        if self.spec["type"] == "discrete":
            action: Any = int(self.rng.integers(self.spec["n"]))
            action += self.spec["start"]
        else:
            below, above = np.isfinite(self.low), np.isfinite(self.high)
            low = np.where(below, self.low, 0.0)
            high = np.where(above, self.high, 0.0)
            shape = low.shape
            far = self.rng.exponential(size=shape)
            action = np.select(
                [below & above, below, above],
                [low + (high - low) * self.rng.random(shape), low + far,
                 high - far],
                self.rng.normal(size=shape)
            ).astype(np.float32)
            action = np.clip(action, self.low, self.high, dtype=np.float32,
                             casting="same_kind")
        result = {"action": action, "status": "ok", "reasons": []}

        return result


class WatchedPolicy:
    def __init__(self, policy: Any):
        # 方策と, 最後の行動で安全上の制約が働いた理由
        self.policy = policy
        self.reasons: list[str] = []

    def begin(self, seed: int) -> None:
        """
        1 回分を始める前に, でたらめに動く方策の乱数を用意する関数

        Parameters
        ----------
        seed: int
            この回の種

        Returns
        ----------
        None
        """
        if isinstance(self.policy, RandomPolicy):
            self.policy.begin(seed)

    def act(self, observation: Any) -> dict[str, Any]:
        """
        方策に行動を選ばせて, 制約が働いた理由を残す関数

        Parameters
        ----------
        observation: Any
            観測

        Returns
        ----------
        result: dict[str, Any]
            ML-Found の方策の結果 (action, status, reasons)
        """
        result: dict[str, Any] = self.policy.act(observation)
        self.reasons = list(result.get("reasons") or [])

        return result


class WatchedEnv:
    def __init__(self, env: Any, success_key: Optional[str]):
        # 環境と, 成功を知らせる info の名前を保存
        self.env = env
        self.success_key = success_key

        # 今のエピソードの, 成功したか, 初めの観測の印, 観測と報酬の並びの印
        self.success: Optional[bool] = None
        self.start = ""
        self.digest = hashlib.sha256()

    def __getattr__(self, name: str) -> Any:
        """
        ほかの属性を環境から返す関数

        Parameters
        ----------
        name: str
            属性の名前

        Returns
        ----------
        value: Any
            環境の属性
        """
        value = getattr(self.env, name)

        return value

    def add(self, value: Any) -> None:
        """
        観測か報酬を, 並びの印に足す関数

        Parameters
        ----------
        value: Any
            観測か報酬

        Returns
        ----------
        None
        """
        import numpy as np

        self.digest.update(np.asarray(value).tobytes())

    def reset(self, **options: Any) -> tuple[Any, Any]:
        """
        初めの状態に戻し, 印を取り直す関数

        Parameters
        ----------
        **options: Any
            環境の reset の引数 (seed など)

        Returns
        ----------
        result: tuple[Any, Any]
            初めの観測と info
        """
        observation, info = self.env.reset(**options)
        self.success = None
        self.digest = hashlib.sha256()
        self.add(observation)
        self.start = self.digest.hexdigest()
        result = (observation, info)

        return result

    def step(self, action: Any) -> tuple[Any, Any, Any, Any, Any]:
        """
        1 歩進め, 観測と報酬の印と, 成功の信号を残す関数

        Parameters
        ----------
        action: Any
            行動

        Returns
        ----------
        result: tuple[Any, Any, Any, Any, Any]
            観測, 報酬, 終了, 打ち切り, info
        """
        # 成功は, ML-Found の学習中の検証と同じく最後の歩の値で決まる
        result = self.env.step(action)
        observation, reward, terminated, truncated, info = result
        self.add(observation)
        self.add(reward)
        told = (isinstance(info, dict) and self.success_key is not None
                and self.success_key in info)
        self.success = bool(info[self.success_key]) if told else None

        return observation, reward, terminated, truncated, info


def file_digest(path: Path) -> str:
    """
    ファイルの sha256 を返す関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    digest: str
        16 進の文字列 (64 文字)
    """
    # (プロジェクトの Python は 3.10 のこともあり, hashlib.file_digest が無い)
    total = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(1024 ** 2):
            total.update(block)
    digest = total.hexdigest()

    return digest


def is_changed(place: Path, item: dict[str, Any]) -> bool:
    """
    コピーしなかったファイルが, 学習の後に変わったかを返す関数

    Parameters
    ----------
    place: Path
        元の場所
    item: dict[str, Any]
        一覧の left_out の 1 件

    Returns
    ----------
    changed: bool
        無くなったか, 中身が違うか. ハッシュの無いもの (鍵が入っていそうな
        ファイルと, 環境が使うか分からないファイル) は, 大きさと更新した
        時刻で決める
    """
    if not place.is_file():
        return True
    state = place.stat()
    if (state.st_size, state.st_mtime_ns) == (item["size"], item["modified"]):
        return False
    changed = (item["sha256"] is None
               or file_digest(place) != item["sha256"])

    return changed


def read_record(path: Path) -> Any:
    """
    JSON のファイルを読む関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    record: Any
        中身 (無いか壊れていれば None)
    """
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        record = None

    return record


def write_whole(path: Path, text: str) -> None:
    """
    ファイルを, 途中の中身を残さずに書く関数

    Parameters
    ----------
    path: Path
        書く場所
    text: str
        中身

    Returns
    ----------
    None
    """
    draft = path.with_name(path.name + ".tmp")
    draft.write_text(text, encoding="utf-8")
    os.replace(draft, path)


def read_rows(
    path: Path, first: int, count: Optional[int] = None
) -> list[dict[str, Any]]:
    """
    1 回ごとの結果を, 初めから決めた回数まで読む関数

    Parameters
    ----------
    path: Path
        rows.jsonl
    first: int
        始めの種
    count: Optional[int] = None
        回数 (None なら全て)

    Returns
    ----------
    rows: list[dict[str, Any]]
        結果 (書きかけの行より前まで). 種が 1 つずつ並んでいないか, 途中の
        行が壊れていれば, 何が混ざったか分からないので空
    """
    rows: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8") as file:
            for line in file:
                if len(rows) == count or not line.endswith("\n"):
                    break
                row = json.loads(line)
                if row["seed"] != first + len(rows):
                    return []
                rows.append(row)
    except (OSError, ValueError, KeyError, TypeError):
        return []

    return rows


def watch_parent(parent: int) -> None:
    """
    ダッシュボードが終わったら, このプロセスも終わらせる関数

    環境が 1 歩の途中で止まらなくなっても終われるように, 別のスレッドで見る

    Parameters
    ----------
    parent: int
        ダッシュボードのプロセスの番号

    Returns
    ----------
    None
    """
    def look() -> None:
        while os.getppid() == parent:
            time.sleep(WATCH_INTERVAL)

        # 環境が起動したプロセスも残さない
        if os.getpgrp() == os.getpid():
            os.killpg(os.getpid(), signal.SIGKILL)
        os._exit(1)

    threading.Thread(target=look, daemon=True).start()


def make_environment(order: dict[str, Any]) -> Any:
    """
    指示の環境を作る関数

    Parameters
    ----------
    order: dict[str, Any]
        指示 (env_id に Gymnasium の登録名か, entry_point に「モジュール:
        クラス」)

    Returns
    ----------
    env: Any
        環境
    """
    if order["env_id"]:
        from ml_found.rl import make_env

        env = make_env(order["env_id"])
        return env
    module, name = order["entry_point"].split(":")
    env = getattr(importlib.import_module(module), name)()

    return env


def space_shape(space: dict[str, Any]) -> tuple[Any, ...]:
    """
    空間の説明から, 方策が合うかを決める種類と大きさを取り出す関数

    Parameters
    ----------
    space: dict[str, Any]
        ML-Found の space_to_dict の値

    Returns
    ----------
    shape: tuple[Any, ...]
        種類, 形, 番号の数と始まり (値の範囲は違ってよい)
    """
    shape = (space.get("type"), str(space.get("shape")), space.get("n"),
             space.get("start"))

    return shape


def load_policy(place: Path, env: Any) -> Any:
    """
    書き出した方策を読み, 環境に合うかを確かめる関数

    Parameters
    ----------
    place: Path
        方策パッケージ (policy/)
    env: Any
        環境

    Returns
    ----------
    policy: Any
        安全上の制約を当てた方策

    Raises
    ----------
    TrialError
        観測か行動の形が環境と違う場合. 違うまま動かすと, 方策は全ての
        観測で「外れたときの動き」になり, 正しい結果に見えてしまう
    """
    from ml_found.rl import load_policy as load
    from ml_found.rl import read_policy_spec, space_to_dict
    from ml_modelcontrol import build_model

    spec = read_policy_spec(place)
    for key, name in (("observation_space", "観測"),
                      ("action_space", "行動")):
        found = space_to_dict(getattr(env, key))
        if space_shape(found) != space_shape(spec[key]):
            raise TrialError(
                f"方策と環境で{name}の形が違うので、この環境では動かせません。"
            )
    definition = place / spec["metadata"]["model"]["spec"]
    policy = load(place, build_model(definition, seed=0, load_weights=False))

    return policy


def run_trial(
    policy: WatchedPolicy, env: WatchedEnv, used: UsedFiles, seed: int,
    max_steps: Optional[int]
) -> dict[str, Any]:
    """
    方策を 1 回動かす関数

    Parameters
    ----------
    policy: WatchedPolicy
        方策
    env: WatchedEnv
        環境
    used: UsedFiles
        環境が使ったファイルの記録
    seed: int
        この回の種
    max_steps: Optional[int]
        歩数の上限 (None なら環境に任せる)

    Returns
    ----------
    row: dict[str, Any]
        ML-Found の evaluate_policy の行と, success (環境が知らせなければ
        None), reasons (途中で止めた理由), start と trace (初めの観測と,
        観測と報酬の並びの印), unsure (同じ中身かを確かめていないファイル)
    """
    import numpy as np
    import torch
    from ml_found.rl import evaluate_policy

    # 渡した種ではなく全体の乱数を使う環境でも, 同じ条件にそろえる
    random.seed(seed)
    np.random.seed(seed % 2 ** 32)
    torch.manual_seed(seed)
    policy.begin(seed)
    with used:
        row = evaluate_policy(
            policy, env, 1, seed=seed, max_steps=max_steps
        )[0]
    if not math.isfinite(row["reward"]):
        raise TrialError(
            f"報酬の和が数になりませんでした (乱数の種 {seed})。環境の報酬の"
            "計算を確かめてください。"
        )
    row = {**row, "success": env.success, "start": env.start,
           "reasons": policy.reasons if row["end"] in STOP_ENDS else [],
           "trace": env.digest.hexdigest(), "unsure": sorted(used.unsure)}
    row.pop("episode", None)

    return row


def run_trials(order: dict[str, Any]) -> None:
    """
    決めた回数まで方策を動かし, 1 回ごとに結果を書く関数

    Parameters
    ----------
    order: dict[str, Any]
        指示 (policy, rows, versions, info, lock, fresh, seed, episodes,
        max_steps, success_key, packages, parent と, 環境のコピーの copier,
        project, files, left_out). policy が None なら, 行動をでたらめに選ぶ

    Returns
    ----------
    None
    """
    import torch

    # 観測を 1 件ずつ入れる小さなモデルなので, 並列にするとかえって遅い
    torch.set_num_threads(1)
    used = UsedFiles(order)
    with used:
        env = WatchedEnv(make_environment(order), order["success_key"])
    policy = WatchedPolicy(
        RandomPolicy(env.action_space) if order["policy"] is None
        else load_policy(Path(order["policy"]), env)
    )
    versions = versions_of(order["packages"])

    # 同じ結果に書くプロセスは 1 つだけ (同じ保存先のダッシュボードが 2 つ
    # あるときや, 前のものが終わりきっていないとき). どこまで済んだかは,
    # 順番が来てから見る. ロックはこのプロセスが終わると外れる
    with open(order["lock"], "a", encoding="utf-8") as lock:
        fcntl.lockf(lock, fcntl.LOCK_EX)
        rows = kept_rows(order, versions)
        with open(order["rows"], "a", encoding="utf-8") as file:
            for index in range(len(rows), order["episodes"]):
                row = run_trial(policy, env, used, order["seed"] + index,
                                order["max_steps"])

                # ダッシュボードが終わっていれば, 続きは次に動かす
                if os.getppid() != order["parent"]:
                    return
                rows.append(row)
                file.write(json.dumps(row) + "\n")
                file.flush()

        # 同じ種でもう一度動かし, 同じ動きになるか
        again = run_trial(policy, env, used, order["seed"],
                          order["max_steps"])
        env.close()
        write_whole(Path(order["info"]), json.dumps({
            "versions": versions,
            "repeated": again["trace"] == rows[0]["trace"],
            "measured_at": datetime.now().astimezone().isoformat(),
        }))


def kept_rows(
    order: dict[str, Any], versions: dict[str, Optional[str]]
) -> list[dict[str, Any]]:
    """
    続きから動かせる前の結果を選び, 書きかけの行を除く関数

    Parameters
    ----------
    order: dict[str, Any]
        指示 (rows, versions, info, fresh, seed)
    versions: dict[str, Optional[str]]
        ライブラリの今のバージョン

    Returns
    ----------
    rows: list[dict[str, Any]]
        前の結果. 途中までと違うバージョンなら, 1 つの結果に混ぜない
        ように消して空
    """
    place = Path(order["versions"])
    rows = [] if order["fresh"] or read_record(place) != versions else (
        read_rows(Path(order["rows"]), order["seed"])
    )
    if not rows:
        Path(order["info"]).unlink(missing_ok=True)
    write_whole(Path(order["rows"]),
                "".join(json.dumps(row) + "\n" for row in rows))
    write_whole(place, json.dumps(versions))

    return rows


def versions_of(names: list[str]) -> dict[str, Optional[str]]:
    """
    ライブラリの今のバージョンを返す関数

    Parameters
    ----------
    names: list[str]
        ライブラリの名前

    Returns
    ----------
    versions: dict[str, Optional[str]]
        バージョン (入っていなければ None)
    """
    versions: dict[str, Optional[str]] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None

    return versions


def load_copier(path: str) -> Any:
    """
    学習のときと同じ, ML-Quest の環境のコピーの処理を読み込む関数

    Parameters
    ----------
    path: str
        environment_copy.py の場所

    Returns
    ----------
    copier: Any
        モジュール
    """
    spec = importlib.util.spec_from_file_location("environment_copy", path)
    assert spec is not None and spec.loader is not None
    copier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(copier)

    return copier


def copy_environment(order: dict[str, Any]) -> None:
    """
    今のプロジェクトの環境を作り, 使うファイルをコピーする関数

    Parameters
    ----------
    order: dict[str, Any]
        指示 (copier に environment_copy.py, project, place, details,
        results, seed)

    Returns
    ----------
    None
    """
    copier = load_copier(order["copier"])
    read = copier.ReadFiles()
    with read:
        env = make_environment(order)
        read.add_classes(env)
        env.reset(seed=order["seed"])
    copier.copy_environment(
        Path(order["project"]), Path(order["place"]), read, order["details"],
        [Path(place) for place in order["results"]]
    )
    env.close()


def error_text(error: Exception, entry_point: Optional[str]) -> str:
    """
    例外を画面の文にする関数

    Parameters
    ----------
    error: Exception
        例外
    entry_point: Optional[str]
        自作の環境の場所 (Gymnasium の登録名の環境なら None)

    Returns
    ----------
    text: str
        画面の文
    """
    # 環境のコードのエラーは使う人が直すので, 例外の文もそのまま出す
    if isinstance(error, TrialError):
        return str(error)
    if isinstance(error, ModuleNotFoundError):
        if entry_point and error.name == entry_point.split(":")[0]:
            return f"環境のファイル {error.name}.py が無いので、動かせません。"
        return (f"学習に使う Python に {error.name} が無いので、環境を動かせ"
                "ません。")
    text = ("環境を動かしている間にエラーが出ました "
            f"({type(error).__name__}: {error})。")

    return text


def main() -> None:
    """
    指示のファイルを読んで動かす関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 環境のモジュールは, このスクリプトの隣ではなく今の場所から読み込む
    order = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    sys.path[0] = os.getcwd()
    watch_parent(order["parent"])
    try:
        if order["mode"] == "copy":
            copy_environment(order)
        else:
            run_trials(order)
    except Exception as error:
        traceback.print_exc()
        Path(order["error"]).write_text(
            json.dumps({"error": error_text(error, order["entry_point"])},
                       ensure_ascii=False), encoding="utf-8"
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
