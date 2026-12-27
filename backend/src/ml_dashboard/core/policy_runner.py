"""
方策を環境で動かすか, 環境のファイルをコピーするスクリプト

ダッシュボードが, プロジェクトの Python で別のプロセスとして動かす
(環境のコードとライブラリは, そこにしか無いため). 引数は指示のファイル
(JSON) の場所. ダッシュボードのモジュールは読み込まない

- trials: 書き出した方策を, 種を 1 つずつ進めながら動かし, 1 回ごとの結果を
  rows.jsonl に 1 行ずつ足す. 全て終わったら info.json を書く
- copy: 環境を作って初めの状態にし, 読んだファイルを environment_copy.py で
  コピーする

失敗したら error.json に, 画面に出す文を書く
"""
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
import random
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Optional


class TrialError(Exception):
    # 画面にそのまま出せる文のエラー
    pass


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
    policy: Any, env: WatchedEnv, seed: int, max_steps: Optional[int]
) -> dict[str, Any]:
    """
    方策を 1 回動かす関数

    Parameters
    ----------
    policy: Any
        方策
    env: WatchedEnv
        環境
    seed: int
        この回の種
    max_steps: Optional[int]
        歩数の上限 (None なら環境に任せる)

    Returns
    ----------
    row: dict[str, Any]
        ML-Found の evaluate_policy の行と, success (環境が知らせなければ
        None), start と trace (初めの観測と, 観測と報酬の並びの印)
    """
    import numpy as np
    import torch
    from ml_found.rl import evaluate_policy

    # 渡した種ではなく全体の乱数を使う環境でも, 同じ条件にそろえる
    random.seed(seed)
    np.random.seed(seed % 2 ** 32)
    torch.manual_seed(seed)
    row = evaluate_policy(policy, env, 1, seed=seed, max_steps=max_steps)[0]
    if not math.isfinite(row["reward"]):
        raise TrialError(
            f"報酬の和が数になりませんでした (種 {seed})。環境の報酬の計算を"
            "確かめてください。"
        )
    row = {**row, "success": env.success, "start": env.start,
           "trace": env.digest.hexdigest()}
    row.pop("episode", None)

    return row


def run_trials(order: dict[str, Any]) -> None:
    """
    決めた回数まで方策を動かし, 1 回ごとに結果を書く関数

    Parameters
    ----------
    order: dict[str, Any]
        指示 (policy, rows, versions, info, seed, episodes, done,
        max_steps, success_key, packages, parent)

    Returns
    ----------
    None
    """
    import torch

    # 観測を 1 件ずつ入れる小さなモデルなので, 並列にするとかえって遅い
    torch.set_num_threads(1)
    env = WatchedEnv(make_environment(order), order["success_key"])
    policy = load_policy(Path(order["policy"]), env)
    versions = versions_of(order["packages"])
    done = keep_same_versions(order, versions)
    first = None
    if done:
        with open(order["rows"], encoding="utf-8") as file:
            first = json.loads(file.readline())
    with open(order["rows"], "a", encoding="utf-8") as file:
        for index in range(done, order["episodes"]):
            # ダッシュボードが終わっていれば, 結果を受け取る相手がいない
            if os.getppid() != order["parent"]:
                return
            row = run_trial(policy, env, order["seed"] + index,
                            order["max_steps"])
            first = first or row
            file.write(json.dumps(row) + "\n")
            file.flush()

    # 同じ種でもう一度動かし, 同じ動きになるか
    assert first is not None
    again = run_trial(policy, env, first["seed"], order["max_steps"])
    info = {"versions": versions,
            "repeated": again["trace"] == first["trace"],
            "measured_at": datetime.now().astimezone().isoformat()}
    env.close()
    Path(order["info"]).write_text(json.dumps(info), encoding="utf-8")


def keep_same_versions(
    order: dict[str, Any], versions: dict[str, Optional[str]]
) -> int:
    """
    続きから動かしてよいかを決め, 今のバージョンを残す関数

    Parameters
    ----------
    order: dict[str, Any]
        指示 (rows, versions, info, done)
    versions: dict[str, Optional[str]]
        ライブラリの今のバージョン

    Returns
    ----------
    done: int
        終えた回数. 途中までと違うバージョンなら, 1 つの結果に混ぜない
        ように前の結果を消して 0 から
    """
    place = Path(order["versions"])
    done: int = order["done"]
    if done and (not place.is_file() or json.loads(
        place.read_text(encoding="utf-8")
    ) != versions):
        Path(order["info"]).unlink(missing_ok=True)
        Path(order["rows"]).write_text("", encoding="utf-8")
        done = 0
    place.write_text(json.dumps(versions), encoding="utf-8")

    return done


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
    # 学習のときと同じ, ML-Quest のコピーの処理
    spec = importlib.util.spec_from_file_location(
        "environment_copy", order["copier"]
    )
    assert spec is not None and spec.loader is not None
    copier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(copier)
    read = copier.ReadFiles()
    with read:
        env = make_environment(order)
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
