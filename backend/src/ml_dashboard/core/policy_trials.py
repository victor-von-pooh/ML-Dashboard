"""
2 つの方策を 1 つの環境で同じ条件から動かし, 測った結果と答えを返すモジュール

テーマのことは知らない. 呼ぶ側 (ML-Studio) が, ML-Quest の形の評価と問いと,
比べる方策を渡す. 返す値は ML-Provide の測った結果と同じ形にする. 1 回ごとの
結果は方策と環境ごとに残し, 同じ条件なら動かし直さない. 答えは残さずに毎回
求める (答えの決まりが後で変わったときに, 前の言葉の答えを返さないため)

使ってよい線と比べる問いでは, 行動をでたらめに選ぶだけの方策も同じ条件で動かす.
線が低すぎて, 何も学習していなくても届くことに気付けるようにするため
"""

import atexit
import csv
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal, Optional

import ml_quest
from ml_quest import environment_copy
from ml_quest.conclusion import Choice, Usable, environment_limits
from ml_quest.theme import has_evaluation_shape, has_question_shape
from omegaconf import OmegaConf
from pydantic import BaseModel, Field

from ml_dashboard.core import policy_runner
from ml_dashboard.core.jobs import child_env, now_iso
from ml_dashboard.core.policy_runner import (
    STOP_ENDS,
    file_digest,
    is_changed,
    read_rows,
)
from ml_dashboard.core.requirements import stop_group
from ml_dashboard.core.results import is_plain_file, read_policy
from ml_dashboard.core.runs import pid_alive, read_json
from ml_dashboard.unexpected import message_of

# 実験に残した環境のコピーのディレクトリ (ML-Quest の train.py が書く)
ENVIRONMENT_DIR = "environment"

# 読める一覧の形のバージョン
COPY_VERSION = 1

# 自作の環境の場所と, 成功を知らせる info の名前の既定 (ML-Quest
# のテンプレート.
# 環境のコピーが無い, 前に学習した実験に使う)
ENTRY_POINT = "env:ProjectEnv"
SUCCESS_KEY = "is_success"

# 評価の既定. 種は, テンプレートが学習に 0, 検証に 10000 から,
# 安全上の制約を付けた
# 評価に 20000 からを使うので, その先から
FIRST_SEED = 30000
SEED_STEP = 10000
EPISODES = 100

# 決まらなかったときに 1 度だけ増やす回数. 何度も増やすと, 差が無いのに
# 差があると出やすくなる
MORE_EPISODES = 400

# 回数の上限 (書き間違いで終わらなくならないように)
MAX_EPISODES = 10000

# 測れる項目と, 数の種類
METRICS = {"success": "rate", "reward": "ratio"}

# でたらめに動く方策の呼び方と, 1 回ごとの結果の名前に入れる印 (行動の選び方を
# 変えたら替える)
SIMPLE_NAME = "行動をでたらめに選ぶ方策"
SIMPLE_MARK = "random-1"

# 環境のコピーを作る処理を待つ秒数
COPY_TIMEOUT = 300

# 画面に出す文
NOT_CONFIRMED = (
    "環境を動かす前に、シミュレータだけで動き、実機につながらないことを"
    "確かめてください。"
)
BAD_EVALUATION = (
    "評価の形が違います。測り方 (method) は environment にし、主な項目と、"
    "データ (data) の環境の場所 (source)、始めの乱数の種 (seed)、回数 "
    "(episodes) を書いてください。"
)
NO_SOURCE = (
    "この実験には環境のコピーがまだ無いので、動かせません。環境が実機につなが"
    "らないことを確かめてから、今の環境をコピーしてください。"
)
BAD_METRIC = (
    "環境で動かして測れるのは、成功 (success) と報酬の和 (reward) です。"
    "「{name}」は測れません。"
)
BAD_QUESTION = (
    "問いの形が違います。文 (text) と問い方 (kind) を書いてください。線と気に"
    "しない差の範囲を書くときは、数にしてください。"
)
NO_OTHER = "「どれにするか」に答えるには、比べる方策が必要です。"
NO_ANSWER = "この問い方には、測った結果だけでは答えられません。"
NO_COPY = "環境のコピーが {place} にありません。"
NEW_COPY = (
    "環境のコピーが新しい形で書かれているので、読めません。ML-Dashboard を"
    "新しくしてください。"
)
NO_POLICY = (
    "この実験には方策パッケージが無いので、動かせません。強化学習で方策を"
    "学習した実験を選んでください。"
)
BROKEN_POLICY = "方策パッケージを読めないので、動かせません。{reason}"
CHANGED_WEIGHTS = (
    "方策の重みのファイルが、書き出した後に変わっているか消えているので、動か"
    "せません。"
)
NO_DEFINITION = (
    "方策パッケージにモデルの定義が無いので、動かせません。学習し直すと、"
    "定義も書き出します。"
)
OTHER_SPACE = (
    "2 つの方策で{name}の形が違うので、同じ環境では比べられません。"
)
SEED_USED = (
    "乱数の種 {first} から {last} は、この方策の学習か検証に使ったものと重なっ"
    "ています。始めの乱数の種を {free} にしてください。"
)
NO_SUCCESS = (
    "環境が成功を知らせないので、成功の回数を数えられません。報酬の和 "
    "(reward) で比べてください。"
)
UNTOLD = (
    "環境が成功を知らせなかった {count} 回は、成功しなかったと数えています。"
)
NOT_MOVED = (
    "実験 {run_id} の方策は、{total} 回とも、自分で選んだ行動では 1 歩も動いて"
    "いないので、測れていません。{reason}方策の重みが壊れているか、安全上の制約"
    "の範囲が狭すぎるかもしれません。実験の画面で、学習中の loss や報酬が数に"
    "なっているかと、方策のタブの安全上の制約の範囲を確かめてください。"
)
STOP_REASON = "理由の例: {reason}。"
STOPPED = "{total} 回のうち {count} 回は、安全上の制約で途中で止めました。"
HANDED_OVER = (
    "{total} 回のうち {count} 回は、安全上の制約で途中から元の制御に引き渡し"
    "ました。"
)
FELL_BACK = (
    "{total} 回のうち {count} 回で、安全上の制約から外れたときの動きを使い"
    "ました。"
)
NOT_COUNTED = "これらの回は、成功に数えていません。"
REST_REWARD = "報酬の和は、止めずに終えた {count} 回だけの平均です。"
NO_REWARD = "全て途中で止めたので、報酬の和の平均は出せません。"
STOPPED_REWARD = (
    "安全上の制約で途中で止めた回があるので、報酬の和では比べられません。早く"
    "止めるほど、減点を受けずに終わるためです。"
)
USE_SUCCESS = (
    "この環境は成功を知らせるので、成功率 (success) で比べてください。"
)
TELL_SUCCESS = (
    "env.py で、成功したかを info の {key} に入れて学習し直すと、成功率で比べ"
    "られます。"
)
SEE_GUARDS = (
    "止めた原因は、実験の方策のタブにある安全上の制約の範囲で確かめられます。"
)
ALIKE = (
    "何回動かしても同じ動きになるので、1 回分のことしか分かりません。始まりの"
    "状態が乱数の種ごとに変わる環境で学習し直すと、言い切れるようになります。"
)
ALIKE_GAP = "何回動かしても同じ動きになるので、差の信頼区間を出せません。"
LOST_FILES = (
    "環境が読む {names} が、学習の後に変わったか無くなっているので、動かせま"
    "せん。学習したときの中身に戻すか、今の環境で学習し直してください。"
)
SECRET_FILES = (
    "環境が読む {names} は、鍵や認証の情報が入っているかもしれないので中身を"
    "記録していません。学習したときと同じ中身かは確かめられません。"
)
UNSURE_CHANGED = (
    "{names} は学習の後に変わっています。環境がこのファイルを使っているかは"
    "分かりません。使っていれば、学習したときの環境とは違います。"
)
MISSING_JOB = "方策を動かした記録 {name} が見つかりません。"
INTERRUPTED = (
    "ML-Dashboard が途中で終わったので、止まっています。もう一度始めると、"
    "続きから動かします。"
)
LOST = (
    "動かした結果が残っていません。もう一度始めると、足りない回数を動かし"
    "ます。"
)

TrialStatus = Literal[
    "waiting", "running", "done", "failed", "stopped", "interrupted"
]


class PolicyRef(BaseModel):
    # 方策を学習した実験 (run_id は <名前>/<日付>/<時刻>)
    project_id: str
    run_id: str


class PolicyMeasurementRequest(BaseModel):
    # 評価と問い (ML-Quest の theme_of の evaluation と question の形).
    # 環境のコピーの場所と条件は, 評価の data に書く
    evaluation: dict[str, Any]
    question: Optional[dict[str, Any]] = None
    # 測る方策と, 比べる方策 (前の方策)
    policy: PolicyRef
    other: Optional[PolicyRef] = None
    # シミュレータだけで動くことを, 使う人が確かめたか
    simulator: bool = False
    # 同じ種で比べてきた方策の数 (前の問いで比べたものも含む) と, 1 度で
    # 決まらずに回数を増やしたか. 答えの限界に書く
    compared: int = Field(default=2, ge=1)
    extended: bool = False


class TrialProgress(BaseModel):
    # どの方策か (結果の measurement か other か simple) と, 終えた回数
    role: Literal["measurement", "other", "simple"]
    done: int
    total: int


class PolicyMeasurement(BaseModel):
    # 方策を動かした記録
    id: str
    status: TrialStatus
    started_at: str
    finished_at: Optional[str] = None
    progress: list[TrialProgress] = []
    # 動かせなかった理由
    error: Optional[str] = None
    # 測った結果, 差, 答え (result_view の値. 終わるまでは None)
    result: Optional[dict[str, Any]] = None


class EnvironmentCopy(BaseModel):
    # 実験に残した環境のコピー. path を評価の data の source に渡す
    path: str
    # Gymnasium の登録名 (自作の環境なら None)
    env_id: Optional[str]
    # 学習が終わった後にコピーしたか
    copied_late: bool
    # 環境が読むのにコピーしなかったファイル
    left_out: list[str]


class PolicySimulation(BaseModel):
    # 環境のコピー (前に学習した実験で, まだ無ければ None)
    environment: Optional[EnvironmentCopy]
    # 環境が成功を知らせるか (学習中の検証の記録から)
    success: bool
    # そのまま渡せる評価 (環境のコピーが無ければ, data の source は None)
    evaluation: dict[str, Any]


@dataclass(frozen=True)
class Policy:
    # 測る方策. mark は重みと定義と安全上の制約の印, spaces は観測と行動の形
    run_dir: Path
    weights: str
    mark: str
    spaces: dict[str, tuple[Any, ...]]


@dataclass(frozen=True)
class Surroundings:
    # 環境のコピーの一覧と, 学習のときの中身の印, コピーの sha256
    record: dict[str, Any]
    folder: Path
    mark: str
    files: dict[str, str]
    # 学習の途中か後に変わったもの, 変わっていて動かせないもの, 鍵が入って
    # いそうで確かめられないもの, 知らせる文
    changed: list[str]
    lost: list[str]
    secrets: list[str]
    notes: list[str]


def digest_of(content: Any) -> str:
    """
    JSON にできる値の sha256 を返す関数

    Parameters
    ----------
    content: Any
        値

    Returns
    ----------
    digest: str
        16 進の文字列 (64 文字)
    """
    text = json.dumps(content, ensure_ascii=False, sort_keys=True)
    digest = hashlib.sha256(text.encode()).hexdigest()

    return digest


def write_json(path: Path, content: Any) -> None:
    """
    JSON を, 途中のファイルを見せずに書く関数

    Parameters
    ----------
    path: Path
        書く場所
    content: Any
        中身

    Returns
    ----------
    None
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, suffix=".tmp", delete=False, encoding="utf-8"
    ) as file:
        json.dump(content, file, ensure_ascii=False, indent=2)
    os.replace(file.name, path)


def original_place(record: dict[str, Any], item: dict[str, Any]) -> Path:
    """
    コピーしなかったファイルの, 元の場所を返す関数

    Parameters
    ----------
    record: dict[str, Any]
        環境のコピーの一覧
    item: dict[str, Any]
        一覧の left_out の 1 件

    Returns
    ----------
    place: Path
        元の場所 (プロジェクトの外のファイルは, 絶対の場所が書いてある)
    """
    place = Path(str(record["project_dir"])) / str(item["path"])

    return place


def lost_files(record: dict[str, Any]) -> list[str]:
    """
    環境が読むのにコピーしなかったファイルのうち, 変わったものを返す関数

    Parameters
    ----------
    record: dict[str, Any]
        環境のコピーの一覧

    Returns
    ----------
    names: list[str]
        学習のときと中身が違うか, 無くなったもの (鍵が入っていそうなものは,
        中身を記録していないので除く)
    """
    names = [item["path"] for item in record["left_out"]
             if item["read"] and item["reason"] != "secret"
             and is_changed(original_place(record, item), item)]

    return names


def read_copy(folder: Path) -> dict[str, Any]:
    """
    環境のコピーの一覧を読む関数

    Parameters
    ----------
    folder: Path
        環境のコピーのディレクトリ

    Returns
    ----------
    record: dict[str, Any]
        一覧 (ML-Quest の environment_copy.py が書く形)

    Raises
    ----------
    ValueError
        コピーが無いか, 読める形でない場合
    """
    record = read_json(folder / environment_copy.COPY_LIST)
    if not isinstance(record.get("files"), list):
        raise ValueError(NO_COPY.format(place=folder))
    if record.get("format_version") != COPY_VERSION:
        raise ValueError(NEW_COPY)

    return record


def read_surroundings(folder: Path) -> Surroundings:
    """
    環境のコピーを読み, 学習の後に変わったものを調べる関数

    Parameters
    ----------
    folder: Path
        環境のコピーのディレクトリ

    Returns
    ----------
    found: Surroundings
        一覧と, 中身の印と, 変わったもの

    Raises
    ----------
    ValueError
        コピーが無いか, 一覧にあるファイルが足りない場合
    """
    record = read_copy(folder)
    files = {}
    changed = []
    for item in record["files"]:
        name = item["path"]
        place = folder / environment_copy.COPY_DIR / name
        if not place.is_file():
            raise ValueError(
                f"環境のコピーに {name} がないので、動かせません。"
            )
        files[name] = file_digest(place)
        if item["rewritten"] or item["sha256"] not in (None, files[name]):
            changed.append(name)

    # コピーしなかったファイルは, 学習のときと同じ中身だけを使うので, 学習の
    # ときの印を残す. 鍵が入っていそうなものは確かめられないので, 今の状態
    parts: list[list[Any]] = [[name, digest] for name, digest in files.items()]
    unsure, secrets = [], []
    for item in record["left_out"]:
        name = item["path"]
        place = original_place(record, item)
        state = [item["size"], item["modified"]]
        if not item["read"]:
            if item["reason"] != "secret" and is_changed(place, item):
                unsure.append(name)
            continue
        if item["reason"] == "secret" and is_changed(place, item):
            secrets.append(name)
            state = list(environment_copy.file_state(place))
        parts.append([name, item["sha256"] or state])
        if item["rewritten"]:
            changed.append(name)
    mark = digest_of([record["env_id"], record["entry_point"], parts])
    notes = [UNSURE_CHANGED.format(
        names=environment_copy.shown_names(unsure)
    )] if unsure else []
    found = Surroundings(record, folder, mark, files, changed,
                         lost_files(record), secrets, notes)

    return found


def used_seeds(run_dir: Path) -> Optional[list[range]]:
    """
    実験が学習と検証に使った種を, config から読む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    seeds: Optional[list[range]]
        種の範囲 (config から分からなければ None)
    """
    try:
        cfg = OmegaConf.load(run_dir / "config.yaml")
        rows = [
            (OmegaConf.select(cfg, first), 1 if count is None
             else OmegaConf.select(cfg, count))
            for first, count in (
                ("experiment.seed", None),
                ("env.valid_seed", "evaluation.episodes"),
                ("evaluation.guarded_seed", "evaluation.guarded_episodes"),
            )
        ]
        seeds = [range(int(first), int(first) + int(count))
                 for first, count in rows]
    except Exception:
        # config を読めないか, テンプレートと違う形のとき
        return None

    return seeds


def free_seed(used: list[range], first: int, count: int) -> int:
    """
    使った種と重ならない, 始めの種を返す関数

    Parameters
    ----------
    used: list[range]
        使った種の範囲
    first: int
        初めに試す種
    count: int
        使う種の数

    Returns
    ----------
    seed: int
        重ならない始めの種
    """
    seed = first
    while any(seed < item.stop and item.start < seed + count
              for item in used):
        seed += SEED_STEP

    return seed


def tells_success(run_dir: Path) -> bool:
    """
    環境が成功を知らせるかを, 学習中の検証の記録から決める関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    told: bool
        history.csv に成功の割合 (valid/success) の数があるか
    """
    try:
        with (run_dir / "history.csv").open(encoding="utf-8") as file:
            told = any(row.get("valid/success") not in (None, "", "nan")
                       for row in csv.DictReader(file))
    except (OSError, ValueError, csv.Error):
        told = False

    return told


def describe_simulation(run_dir: Path) -> PolicySimulation:
    """
    実験の環境のコピーと, そのまま渡せる評価を返す関数 (環境は動かさない)

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    simulation: PolicySimulation
        環境のコピー, 成功を知らせるか, 評価
    """
    folder = run_dir / ENVIRONMENT_DIR
    try:
        record: Optional[dict[str, Any]] = read_copy(folder)
    except ValueError:
        record = None
    copy = None if record is None else EnvironmentCopy(
        path=str(folder), env_id=record["env_id"],
        copied_late=bool(record.get("copied_late")),
        left_out=[item["path"] for item in record["left_out"]
                  if item["read"]]
    )

    # 1 回の長さは学習と同じ. 成功を知らせなければ, 報酬の和の平均
    success = tells_success(run_dir)
    name = "success" if success else "reward"
    max_steps = (record or copy_details(run_dir))["max_episode_steps"]
    evaluation = {
        "method": "environment",
        "metric": {"name": name, "better": "higher", "form": METRICS[name]},
        "data": {
            "source": None if copy is None else copy.path,
            "options": {
                "seed": free_seed(used_seeds(run_dir) or [], FIRST_SEED,
                                  MORE_EPISODES),
                "episodes": EPISODES, "max_steps": max_steps,
            },
        },
    }
    simulation = PolicySimulation(
        environment=copy, success=success, evaluation=evaluation
    )

    return simulation


def copy_details(run_dir: Path) -> dict[str, Any]:
    """
    前に学習した実験の config から, 環境の名前と条件を読む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    details: dict[str, Any]
        環境のコピーの一覧に残す名前と条件
    """
    try:
        cfg = OmegaConf.load(run_dir / "config.yaml")
    except Exception:
        cfg = OmegaConf.create({})
    env_id = OmegaConf.select(cfg, "env.id")
    details = {
        "env_id": env_id, "entry_point": None if env_id else ENTRY_POINT,
        "max_episode_steps": OmegaConf.select(cfg, "env.max_episode_steps"),
        "success_key": OmegaConf.select(cfg, "success_key") or SUCCESS_KEY,
        "copied_late": True,
    }

    return details


def copy_late(
    python: str, project_dir: Path, run_dir: Path, results: list[Path]
) -> None:
    """
    前に学習した実験に, 今のプロジェクトの環境をコピーする関数

    Parameters
    ----------
    python: str
        プロジェクトの Python
    project_dir: Path
        プロジェクトのディレクトリ
    run_dir: Path
        実験のディレクトリ (コピーが既にあれば何もしない)
    results: list[Path]
        実験の結果を置くディレクトリ

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        環境を動かせなかった場合
    """
    if (run_dir / ENVIRONMENT_DIR).exists():
        return

    # 途中のコピーが残らないように, 隣で作ってから名前を変える
    with tempfile.TemporaryDirectory(
        dir=run_dir, prefix=".environment-"
    ) as text:
        place = Path(text)
        details = copy_details(run_dir)
        write_json(place / "order.json", {
            "mode": "copy", "env_id": details["env_id"],
            "entry_point": details["entry_point"], "seed": FIRST_SEED,
            "copier": environment_copy.__file__, "project": str(project_dir),
            "place": str(place / ENVIRONMENT_DIR), "details": details,
            "results": [str(folder) for folder in results],
            "error": str(place / "error.json"), "parent": os.getpid(),
        })
        process = start_runner(python, place / "order.json", project_dir,
                               place / "output.log")
        try:
            process.wait(COPY_TIMEOUT)
        except subprocess.TimeoutExpired as error:
            stop_group(process)
            raise ValueError(
                f"環境を作る処理が {COPY_TIMEOUT} 秒で終わらなかったので、"
                "コピーしていません。"
            ) from error
        if process.returncode != 0:
            raise ValueError(failure_of(place))
        os.replace(place / ENVIRONMENT_DIR, run_dir / ENVIRONMENT_DIR)


def start_runner(
    python: str, order: Path, place: Path, log: Path
) -> subprocess.Popen[str]:
    """
    方策を動かすスクリプトを, プロジェクトの Python で起動する関数

    Parameters
    ----------
    python: str
        プロジェクトの Python
    order: Path
        指示のファイル
    place: Path
        動かす場所 (環境のファイルがあるディレクトリ)
    log: Path
        出力を書くファイル

    Returns
    ----------
    process: subprocess.Popen[str]
        プロセス (別のグループ)

    Raises
    ----------
    ValueError
        Python を動かせない場合
    """
    try:
        with log.open("ab") as output:
            process = subprocess.Popen(
                [python, "-B", str(policy_runner.__file__), str(order)],
                cwd=place, stdin=subprocess.DEVNULL, stdout=output,
                stderr=subprocess.STDOUT, text=True, env=child_env(),
                start_new_session=True
            )
    except OSError as error:
        raise ValueError(
            f"プロジェクトの Python を動かせません ({error})。学習の準備で"
            "環境を作ってください。"
        ) from error

    return process


def failure_of(place: Path) -> str:
    """
    スクリプトが失敗した理由を返す関数

    Parameters
    ----------
    place: Path
        error.json と output.log のあるディレクトリ

    Returns
    ----------
    text: str
        画面の文
    """
    error = read_json(place / "error.json").get("error")
    text = str(error) if error else (
        "方策を動かす処理が途中で終わりました。環境のコードが Python ごと"
        "止まったか、メモリが足りなくなったかもしれません。"
    )

    return text


def read_target(run_dir: Path) -> Policy:
    """
    実験の方策パッケージを確かめて, 測る方策にする関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    policy: Policy
        測る方策

    Raises
    ----------
    ValueError
        方策パッケージが無いか, 読めないか, 重みが違う場合
    """
    found = read_policy(run_dir)
    if found is None:
        raise ValueError(NO_POLICY)
    if found.error is not None:
        raise ValueError(BROKEN_POLICY.format(reason=found.error))
    if found.weights_status != "match" or found.weights_sha256 is None:
        raise ValueError(CHANGED_WEIGHTS)
    folder = run_dir / found.path
    model = found.metadata.get("model")
    name = model.get("spec") if isinstance(model, dict) else None
    if not isinstance(name, str) or not is_plain_file(folder / name):
        raise ValueError(NO_DEFINITION)

    # 同じ重みでも, 安全上の制約が違えば違う動きになる
    mark = digest_of([found.weights_sha256, file_digest(folder / name),
                      found.guards and found.guards.model_dump()])
    spec = read_json(folder / "policy.json")
    spaces = {
        name: policy_runner.space_shape(spec[key])
        for key, name in (("observation_space", "観測"),
                          ("action_space", "行動"))
    }
    policy = Policy(run_dir, found.weights_sha256, mark, spaces)

    return policy


def check_request(body: PolicyMeasurementRequest) -> dict[str, Any]:
    """
    動かす前に, 渡された評価と問いの形を確かめる関数

    Parameters
    ----------
    body: PolicyMeasurementRequest
        要求

    Returns
    ----------
    data: dict[str, Any]
        source, seed, episodes, max_steps

    Raises
    ----------
    ValueError
        形が違うか, 測れない項目か, 実機につながらないと確かめていない場合
    """
    if not body.simulator:
        raise ValueError(NOT_CONFIRMED)
    evaluation = body.evaluation
    data = evaluation.get("data")
    options = data.get("options") if isinstance(data, dict) else None
    if isinstance(data, dict) and data.get("source", "") is None:
        raise ValueError(NO_SOURCE)
    if (not has_evaluation_shape(evaluation)
            or evaluation["method"] != "environment"
            or not isinstance(data, dict) or not isinstance(options, dict)
            or not isinstance(data.get("source"), str)):
        raise ValueError(BAD_EVALUATION)
    seed, episodes, max_steps = (
        options.get(key) for key in ("seed", "episodes", "max_steps")
    )
    counts = [(seed, 0, None), (episodes, 1, MAX_EPISODES)]
    counts += [] if max_steps is None else [(max_steps, 1, None)]
    for value, low, high in counts:
        if (not isinstance(value, int) or isinstance(value, bool)
                or value < low or (high is not None and value > high)):
            raise ValueError(BAD_EVALUATION)
    for entry in [evaluation["metric"], *(evaluation.get("guards") or [])]:
        if entry["name"] not in METRICS:
            raise ValueError(BAD_METRIC.format(name=entry["name"]))
    if body.question is not None:
        if not has_question_shape(body.question):
            raise ValueError(BAD_QUESTION)
        if body.question["kind"] == "choose" and body.other is None:
            raise ValueError(NO_OTHER)
    found = {"source": data["source"], "seed": seed, "episodes": episodes,
             "max_steps": max_steps}

    return found


def is_stopped(row: dict[str, Any]) -> bool:
    """
    安全上の制約で途中で止めたか, 元の制御に引き渡した回かを返す関数

    Parameters
    ----------
    row: dict[str, Any]
        1 回の結果

    Returns
    ----------
    stopped: bool
        実際に使うときも, 方策が仕事を終えていない回か
    """
    stopped = row["end"] in STOP_ENDS

    return stopped


def is_won(row: dict[str, Any]) -> bool:
    """
    成功に数える回かを返す関数

    Parameters
    ----------
    row: dict[str, Any]
        1 回の結果

    Returns
    ----------
    won: bool
        環境が成功を知らせ, 途中で止めていないか
    """
    won = bool(row["success"]) and not is_stopped(row)

    return won


def notes_of(rows: list[dict[str, Any]], counted: list[str]) -> list[str]:
    """
    1 つの方策の数のそばに出す, 数え方の注意の文を作る関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        1 回ごとの結果
    counted: list[str]
        測る項目の名前

    Returns
    ----------
    notes: list[str]
        途中で止めた回, 引き渡した回, 外れたときの動きを使った回, 環境が
        成功を知らせなかった回の数 (無ければ書かない)
    """
    total = len(rows)
    stopped = [row for row in rows if is_stopped(row)]
    notes = []
    for end, text in (("stop", STOPPED), ("handover", HANDED_OVER)):
        count = sum(row["end"] == end for row in rows)
        if count:
            notes.append(text.format(total=total, count=count))
    if stopped:
        notes += [NOT_COUNTED] if "success" in counted else []
        notes += ([STOP_REASON.format(reason=stopped[0]["reasons"][0])]
                  if stopped[0]["reasons"] else [])
    if stopped and "reward" in counted:
        notes.append(REST_REWARD.format(count=total - len(stopped))
                     if len(stopped) < total else NO_REWARD)
    used = sum(row["fallback"] > 0 for row in rows)
    if used:
        notes.append(FELL_BACK.format(total=total, count=used))
    untold = sum(row["success"] is None and not is_stopped(row)
                 for row in rows)
    if "success" in counted and untold:
        notes.append(UNTOLD.format(count=untold))

    return notes


def items_of(
    rows: list[dict[str, Any]], alike: bool
) -> list[dict[str, Any]]:
    """
    1 回ごとの結果を, ML-Quest の 1 件ごとの数にする関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        1 回ごとの結果
    alike: bool
        全ての回が同じ動きだったか. 何回動かしても 1 回分しか分からない
        ので, 全ての回を 1 つのまとまりにする

    Returns
    ----------
    items: list[dict[str, Any]]
        1 件ごとの数 (識別子は種). 途中で止めた回の報酬は, 終わりまで
        動かした回と比べられないので, 測れなかったものにする
    """
    items = [{
        "id": str(row["seed"]),
        "groups": {"動き": "同じ"} if alike else {},
        "values": {"success": [int(is_won(row)), 1],
                   "reward": None if is_stopped(row) else [row["reward"], 1]},
    } for row in rows]

    return items


def told_value(make: Callable[[], Any]) -> tuple[Any, Optional[str]]:
    """
    値か, 求められない理由を返す関数

    Parameters
    ----------
    make: Callable[[], Any]
        値を求める関数 (求められなければ理由の文の ValueError)

    Returns
    ----------
    found: tuple[Any, Optional[str]]
        値と理由 (どちらかが None)
    """
    try:
        value = make()
    except ValueError as error:
        return None, str(error)

    return value, None


def answer_of(
    question: dict[str, Any], result: dict[str, Any],
    other: Optional[dict[str, Any]], limits: list[str],
    blocked: Sequence[str] = (), alike: bool = False,
    simple: Optional[dict[str, Any]] = None
) -> dict[str, Any]:
    """
    測った結果から, 問いの答えを求める関数

    Parameters
    ----------
    question: dict[str, Any]
        問い
    result: dict[str, Any]
        測った結果
    other: Optional[dict[str, Any]]
        比べる方策を測った結果
    limits: list[str]
        環境で動かしたことの限界の文
    blocked: Sequence[str] = ()
        測れた数からは答えられない理由と, 次にすること. あれば, 数がどう
        でも「まだ分からない」にする
    alike: bool = False
        全ての回が同じ動きだったか
    simple: Optional[dict[str, Any]] = None
        でたらめに動く方策を測った結果

    Returns
    ----------
    answer: dict[str, Any]
        ML-Provide の答えと同じ形 (kind, reasons, missing, limits と,
        「使ってよいか」は level と label, 「どれにするか」は answer と gap.
        first が result, second が other)

    Raises
    ----------
    ValueError
        答えの無い問い方の場合
    """
    kind = question["kind"]
    found: Choice | Usable
    if kind == "choose" and other is not None:
        found = ml_quest.judge_choice(result, other, question.get("margin"))
        key = "answer"
    elif kind == "usable":
        found = ml_quest.judge_usable(result, question.get("line"),
                                      simple=simple)
        key = "level"
    else:
        raise ValueError(NO_ANSWER)
    if blocked:
        found = replace(found, **{key: "unknown"}, reasons=[],
                        missing=list(blocked))
    elif alike and getattr(found, key) == "unknown":
        found = replace(found, missing=[ALIKE])
    answer = {"kind": kind, **asdict(found)}
    if isinstance(found, Usable):
        answer["label"] = found.label()
    answer["limits"] = [*answer["limits"], *limits]

    return answer


def blocked_by_stops(
    rows: list[dict[str, Any]], job: dict[str, Any]
) -> list[str]:
    """
    途中で止めた回があって報酬の和では比べられない理由と, 次にすることを返す
    関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        答えに使う方策の, 1 回ごとの結果
    job: dict[str, Any]
        動かした記録

    Returns
    ----------
    texts: list[str]
        理由と, 次にすること (止めた回が無ければ空)
    """
    if not any(is_stopped(row) for row in rows):
        return []
    texts = [STOPPED_REWARD]
    if any(row["success"] is not None for row in rows):
        texts.append(USE_SUCCESS)
    elif job["success_key"]:
        texts.append(TELL_SUCCESS.format(key=job["success_key"]))
    texts.append(SEE_GUARDS)

    return texts


def is_across(result: dict[str, Any], line: Optional[float]) -> bool:
    """
    信頼区間が, 使ってよい線かしきい値をまたいでいるかを返す関数

    Parameters
    ----------
    result: dict[str, Any]
        測った結果
    line: Optional[float]
        使ってよい線 (無ければ None)

    Returns
    ----------
    across: bool
        またいでいる項目があるか (回数を増やすと, はっきりすることがある)
    """
    main, *guards = result["metrics"]
    pairs = [(main, line), *((entry, entry["line"]) for entry in guards)]
    across = any(edge is not None and entry["low"] is not None
                 and entry["low"] <= edge <= entry["high"]
                 for entry, edge in pairs)

    return across


def gap_of(result: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
    """
    比べる方策との差を求める関数

    Parameters
    ----------
    result: dict[str, Any]
        測った結果
    other: dict[str, Any]
        比べる方策を測った結果

    Returns
    ----------
    gap: dict[str, Any]
        差 (result - other) と信頼区間, 双方の値, 知らせる文 (ML-Provide の
        差と同じ形)
    """
    main = result["metrics"][0]
    interval = ml_quest.difference(result, other, main["name"], main["form"])
    gap = {
        **asdict(interval), "measurement": main["value"],
        "other": other["metrics"][0]["value"], "notes": [],
    }

    return gap


def result_view(
    body: PolicyMeasurementRequest, job: dict[str, Any], root: Path
) -> dict[str, Any]:
    """
    動かした結果から, 返す値, 差, 答えをまとめる関数

    Parameters
    ----------
    body: PolicyMeasurementRequest
        要求
    job: dict[str, Any]
        動かした記録 (job.json の中身)
    root: Path
        1 回ごとの結果を置くディレクトリ

    Returns
    ----------
    view: dict[str, Any]
        ML-Provide の測った結果と同じ項目 (measurement, current, simple,
        other, answer, answer_reason, gap, gap_reason, whole, whole_current,
        left_out_effect. 環境では測らないものは None. simple は, 線と比べる
        問いででたらめに動く方策を測った measurement, 測れなかった reason,
        その方策との差の gap と gap_reason) と, trials
        (episodes, starts: 始まりの状態が何通りか, repeated: 同じ種で同じ
        動きになったか, only_measurement と only_other: 片方だけが成功した
        回数, more_episodes: 増やして測り直すならその回数)

    Raises
    ----------
    ValueError
        自分で選んだ行動で 1 歩も動かなかった方策があるか, 成功を数える
        のに, 環境が成功を知らせていない場合
    """
    # 動かした結果
    evaluation = body.evaluation
    options = evaluation["data"]["options"]
    episodes = options["episodes"]
    trials = [read_rows(root / key / "rows.jsonl", options["seed"], episodes)
              for key in job["keys"]]
    infos = [read_json(root / key / "info.json") for key in job["keys"]]
    counted = [entry["name"] for entry in
               [evaluation["metric"], *(evaluation.get("guards") or [])]]
    refs = [ref for ref in (body.policy, body.other) if ref is not None]
    for rows, ref in zip(trials, refs, strict=True):
        # (外れたときの動きだけで続けた回は, その動きを測ったもので, 方策を
        # 測ったことにならない)
        if all(row["fallback"] >= row["length"] for row in rows):
            reasons = rows[0]["reasons"]
            raise ValueError(NOT_MOVED.format(
                run_id=ref.run_id, total=episodes,
                reason=STOP_REASON.format(reason=reasons[0]) if reasons else ""
            ))
    ended = [row for rows in trials for row in rows if not is_stopped(row)]
    if ("success" in counted and ended
            and all(row["success"] is None for row in ended)):
        raise ValueError(NO_SUCCESS)

    # 測った結果
    alike = all(len({row["trace"] for row in rows}) == 1 for rows in trials)
    contents = []
    for rows, info, ref, weights in zip(
        trials, infos, refs, job["weights"], strict=True
    ):
        # (ライブラリが違えば同じ環境ではないので, 印に入れる)
        content = ml_quest.measured(
            evaluation,
            {"kind": "policy", **ref.model_dump(), "weights_sha256": weights},
            items_of(rows, alike), "回", info["measured_at"],
            digest_of([job["environment"], info["versions"]]),
            learned_checked=job["learned_checked"]
        )
        contents.append((content, notes_of(rows, counted) + job["notes"]))
    result = contents[0][0]
    other = contents[1][0] if len(contents) > 1 else None
    simple = simple_content(body, job, root)

    # 答え
    starts = len({row["start"] for row in trials[0]})
    repeated = all(info["repeated"] for info in infos)
    limits = environment_limits(
        episodes, compared=body.compared, starts=starts,
        extended=body.extended, repeated=repeated,
        copied_late=job["copied_late"],
        changed=job["changed"] + changed_versions(job["packages"], infos)
    )
    secrets = sorted({*job["secrets"], *(name for rows in trials
                                         for row in rows
                                         for name in row["unsure"])})
    if secrets:
        limits.append(SECRET_FILES.format(
            names=environment_copy.shown_names(secrets)
        ))

    # 途中で止めた回があれば, 報酬の和では答えない. 「使ってよいか」には,
    # 比べる方策を使わない
    question = body.question
    alone = question is not None and question["kind"] == "usable"
    blocked = [] if "reward" not in counted else blocked_by_stops(
        [row for rows in trials[:1 if alone else None] for row in rows], job
    )
    answer, answer_reason = (None, None) if question is None else told_value(
        lambda: answer_of(question, result, other, limits, blocked, alike,
                          simple)
    )
    gap, gap_reason = (None, None) if other is None else told_value(
        lambda: gap_of(result, other)
    )
    if (gap is not None and counted[0] == "reward"
            and any(is_stopped(row) for rows in trials for row in rows)):
        gap, gap_reason = None, STOPPED_REWARD
    elif gap is not None and alike:
        gap["reason"] = ALIKE_GAP

    # 片方だけが成功した回数と, 増やして測り直すか. 全ての回が同じ動きか,
    # 途中で止めた回があって答えられないなら, 増やしても変わらない
    wins = [sum(is_won(first) and not is_won(second)
                for first, second in zip(*pair, strict=True))
            for pair in ((trials[0], trials[-1]), (trials[-1], trials[0]))]
    open_answer = answer is not None and (
        answer.get("answer") == "unknown"
        or (answer.get("level") == "unknown"
            and is_across(result, (question or {}).get("line")))
    )
    unsure = (open_answer and not alike and not blocked
              and not body.extended and episodes < MORE_EPISODES)
    shown = [shown_content(*pair) for pair in contents]
    view = {
        "measurement": shown[0], "current": None,
        "simple": simple_view(result, simple, job),
        "other": None if other is None
        else {"measurement": shown[1], "reason": None},
        "answer": answer, "answer_reason": answer_reason,
        "gap": gap, "gap_reason": gap_reason,
        "whole": None, "whole_current": None, "left_out_effect": None,
        "trials": {
            "episodes": episodes, "starts": starts, "repeated": repeated,
            "only_measurement": wins[0] if other and "success" in counted
            else None,
            "only_other": wins[1] if other and "success" in counted
            else None,
            "more_episodes": MORE_EPISODES if unsure else None,
        },
    }

    return view


def shown_content(content: dict[str, Any], notes: list[str]) -> dict[str, Any]:
    """
    測った結果を, 返す形にする関数

    Parameters
    ----------
    content: dict[str, Any]
        測った結果 (ml_quest.measured の値)
    notes: list[str]
        数え方の注意

    Returns
    ----------
    shown: dict[str, Any]
        番号と注意を足し, 1 件ごとの数を除いた結果
    """
    shown = {"id": digest_of(content), "notes": notes,
             **{key: value for key, value in content.items()
                if key != "items"}}

    return shown


def simple_content(
    body: PolicyMeasurementRequest, job: dict[str, Any], root: Path
) -> Optional[dict[str, Any]]:
    """
    でたらめに動く方策の 1 回ごとの結果を, 測った結果にする関数

    Parameters
    ----------
    body: PolicyMeasurementRequest
        要求
    job: dict[str, Any]
        動かした記録
    root: Path
        1 回ごとの結果を置くディレクトリ

    Returns
    ----------
    content: Optional[dict[str, Any]]
        測った結果. 動かさない問いか, 動かせなかったなら None
    """
    key = job.get("simple")
    if key is None or job.get("simple_error") is not None:
        return None
    options = body.evaluation["data"]["options"]
    rows = read_rows(root / key / "rows.jsonl", options["seed"],
                     options["episodes"])
    info = read_json(root / key / "info.json")
    content: dict[str, Any] = ml_quest.measured(
        body.evaluation, {"kind": "simple", "name": SIMPLE_NAME},
        items_of(rows, len({row["trace"] for row in rows}) == 1), "回",
        info["measured_at"], digest_of([job["environment"], info["versions"]]),
        learned_checked=job["learned_checked"]
    )

    return content


def simple_view(
    result: dict[str, Any], simple: Optional[dict[str, Any]],
    job: dict[str, Any]
) -> Optional[dict[str, Any]]:
    """
    でたらめに動く方策を測った結果と, その方策との差を返す形にする関数

    Parameters
    ----------
    result: dict[str, Any]
        方策を測った結果
    simple: Optional[dict[str, Any]]
        でたらめに動く方策を測った結果
    job: dict[str, Any]
        動かした記録

    Returns
    ----------
    view: Optional[dict[str, Any]]
        measurement, reason (動かせなかった理由), gap (方策 - でたらめに動く
        方策), gap_reason. 動かさない問いなら None
    """
    if job.get("simple") is None:
        return None
    gap, gap_reason = (None, None) if simple is None else told_value(
        lambda: gap_of(result, simple)
    )
    view = {
        "measurement": None if simple is None else shown_content(simple, []),
        "reason": job.get("simple_error"), "gap": gap,
        "gap_reason": gap_reason,
    }

    return view


def changed_versions(
    packages: dict[str, str], infos: list[dict[str, Any]]
) -> list[str]:
    """
    学習のときとバージョンが違うライブラリを返す関数

    Parameters
    ----------
    packages: dict[str, str]
        環境のコピーに残した, 学習のときのバージョン
    infos: list[dict[str, Any]]
        動かしたときの記録

    Returns
    ----------
    names: list[str]
        名前とバージョンの変わり方
    """
    versions = infos[0]["versions"]
    names = [f"{name} ({before} から {versions[name]})"
             for name, before in packages.items()
             if versions.get(name) not in (None, before)]

    return names


def ran_keys(job: dict[str, Any]) -> list[str]:
    """
    記録に使う, 1 回ごとの結果の名前を並べる関数

    Parameters
    ----------
    job: dict[str, Any]
        動かした記録

    Returns
    ----------
    keys: list[str]
        測る方策, 比べる方策, でたらめに動く方策 (動かさない問いか, 動かせな
        かったなら入れない) の順
    """
    keys = [*job["keys"]]
    if job.get("simple") is not None and job.get("simple_error") is None:
        keys.append(job["simple"])

    return keys


class PolicyTrials:
    def __init__(self, data_dir: Path):
        # 1 回ごとの結果 (方策と環境ごと) と, 動かした記録を置くディレクトリ
        self.trials = data_dir / "policy_trials"
        self.jobs = data_dir / "policy_measurements"

        # 動いているスレッドとプロセス, 止める要求, アプリが終わるところか,
        # 排他のロック
        self.threads: dict[str, threading.Thread] = {}
        self.processes: dict[str, list[subprocess.Popen[str]]] = {}
        self.stopping: set[str] = set()
        self.closing = False
        self.lock = threading.Lock()

        # 同じ方策を 2 つの記録から同時に動かさないように, 1 つずつ動かす
        self.turn = threading.Lock()

    def start(
        self, body: PolicyMeasurementRequest, run_dirs: list[Path],
        python: str
    ) -> PolicyMeasurement:
        """
        方策を動かし始める関数. 同じ要求が動いていれば, それを返す

        Parameters
        ----------
        body: PolicyMeasurementRequest
            要求
        run_dirs: list[Path]
            policy と other の, 実験のディレクトリ
        python: str
            policy のプロジェクトの Python. ライブラリの違いを差に混ぜない
            ように, どちらの方策もこの Python で動かす

        Returns
        ----------
        found: PolicyMeasurement
            動かした記録 (前に同じ条件で動かしていれば, 終わったもの)

        Raises
        ----------
        ValueError
            動かせない要求の場合
        """
        # 時間のかかる処理の前に, 動かせないものを断る
        data = check_request(body)
        policies = [read_target(run_dir) for run_dir in run_dirs]
        for name, shape in policies[0].spaces.items():
            if policies[-1].spaces[name] != shape:
                raise ValueError(OTHER_SPACE.format(name=name))
        checked = check_seeds(policies, data)
        around = read_surroundings(Path(data["source"]).expanduser())
        record = around.record
        keys = [digest_of([policy.mark, around.mark, data["seed"],
                           data["max_steps"], record["success_key"]])
                for policy in policies]
        job = {
            "id": digest_of(body.model_dump())[:32], "status": "waiting",
            "started_at": now_iso(), "finished_at": None, "error": None,
            "request": body.model_dump(), "keys": keys,
            "weights": [policy.weights for policy in policies],
            "environment": around.mark, "learned_checked": checked,
            "changed": around.changed, "notes": around.notes,
            "copied_late": bool(record.get("copied_late")),
            "packages": record["packages"],
            "success_key": record["success_key"] if record["entry_point"]
            else None,
            "secrets": around.secrets, "simple": None, "simple_error": None,
        }
        question = body.question or {}
        if question.get("kind") == "usable" and (
            question.get("line") is not None
        ):
            # 方策によらないので, 同じ環境ならどの方策と比べるときも使い回す
            job["simple"] = digest_of([
                SIMPLE_MARK, around.mark, data["seed"], data["max_steps"],
                record["success_key"]
            ])

        # 前に動かした結果は学習のときの環境のものなので, 今のファイルが
        # 変わっていても使える
        if around.lost and not self.ready(job):
            lost = LOST_FILES.format(
                names=environment_copy.shown_names(around.lost)
            )
            job["simple_error"] = job["simple"] and lost
            if not self.ready(job):
                raise ValueError(lost)

        # 全てそろっていれば動かさない
        with self.lock:
            if self.running(job["id"]):
                return self.describe(self.read(job["id"]))
            before = self.read(job["id"])
            if (before is not None and before["status"] == "done"
                    and before["keys"] == keys
                    and before.get("simple") == job["simple"]
                    and self.ready(before)):
                return self.describe(before)
            self.write(job)
            self.stopping.discard(job["id"])
            thread = threading.Thread(
                target=self.run, args=(job, policies, python, around, data),
                daemon=True
            )
            if not self.threads:
                atexit.register(self.close)
            self.threads[job["id"]] = thread
            thread.start()
        found = self.describe(job)

        return found

    def run(
        self, job: dict[str, Any], policies: list[Policy], python: str,
        around: Surroundings, data: dict[str, Any]
    ) -> None:
        """
        方策を動かし, 終わりを記録する関数 (スレッドで動く)

        Parameters
        ----------
        job: dict[str, Any]
            動かした記録
        policies: list[Policy]
            動かす方策
        python: str
            プロジェクトの Python
        around: Surroundings
            環境
        data: dict[str, Any]
            source, seed, episodes, max_steps

        Returns
        ----------
        None
        """
        status, error = "done", None
        try:
            # 順番を待つ間に止められることもある
            while not self.turn.acquire(timeout=0.2):
                self.check_stop(job["id"])
            try:
                self.change(job, status="running")
                ran = self.run_all(job, policies, python, around, data)

                # 前に動かした結果とライブラリが違えば, 全てを動かし直す
                if self.is_mixed(ran_keys(job)):
                    ran = self.run_all(job, policies, python, around, data,
                                       fresh=True)

                # シミュレータが直に読むファイルは, 動かしている間の記録に
                # 出ないので, 終わった後にもう一度見る
                lost = lost_files(around.record) if ran else []
                if lost:
                    for key in ran_keys(job):
                        (self.trials / key / "rows.jsonl").unlink(
                            missing_ok=True
                        )
                    raise ValueError(LOST_FILES.format(
                        names=environment_copy.shown_names(lost)
                    ))
            finally:
                self.turn.release()
        except StopRequested:
            status = "stopped"
        except Exception as raised:
            status = "failed"
            error = message_of(raised, "方策を動かせませんでした", str(raised))

        # アプリが終わるところなら, 続きから動かせる記録のまま残す
        if self.closing and status != "done":
            return
        self.change(job, status=status, error=error, finished_at=now_iso())

    def check_stop(self, job_id: str) -> None:
        """
        使う人が止めたか, アプリが終わるところなら, 例外にする関数

        Parameters
        ----------
        job_id: str
            記録の番号

        Returns
        ----------
        None

        Raises
        ----------
        StopRequested
            止める場合
        """
        if job_id in self.stopping or self.closing:
            raise StopRequested

    def is_mixed(self, keys: list[str]) -> bool:
        """
        方策を違うバージョンのライブラリで動かしていたかを返す関数

        Parameters
        ----------
        keys: list[str]
            1 回ごとの結果の名前

        Returns
        ----------
        mixed: bool
            バージョンが違う結果があるか
        """
        versions = [read_json(self.trials / key / "info.json").get("versions")
                    for key in keys]
        mixed = any(found != versions[0] for found in versions)

        return mixed

    def run_all(
        self, job: dict[str, Any], policies: list[Policy], python: str,
        around: Surroundings, data: dict[str, Any], fresh: bool = False
    ) -> bool:
        """
        足りない回数だけ, 方策ごとのプロセスを同時に動かす関数

        Parameters
        ----------
        job: dict[str, Any]
            動かした記録
        policies: list[Policy]
            動かす方策
        python: str
            プロジェクトの Python
        around: Surroundings
            環境
        data: dict[str, Any]
            source, seed, episodes, max_steps
        fresh: bool = False
            前の結果を捨てて, 初めから動かすか

        Returns
        ----------
        ran: bool
            動かしたか (前の結果が全てそろっていれば False)

        Raises
        ----------
        ValueError
            方策か環境を動かせなかった場合
        StopRequested
            使う人が止めた場合
        """
        # 同じ保存先のダッシュボードが 2 つあっても, 動いているものの
        # ファイルを消さないように, プロセスごとのディレクトリを使う
        place = self.jobs / job["id"] / str(os.getpid())
        for old in place.parent.glob("[0-9]*"):
            if old == place or not pid_alive(int(old.name)):
                shutil.rmtree(old, ignore_errors=True)
        started = []
        targets: list[tuple[str, Optional[Policy]]] = [
            *zip(job["keys"], policies, strict=True)
        ]
        if job["simple"] is not None and job["simple_error"] is None:
            targets.append((job["simple"], None))
        try:
            for index, (key, policy) in enumerate(targets):
                # (同じ方策どうしを渡されたら, 1 度だけ動かす)
                if key in job["keys"][:index] or not fresh and self.finished(
                    key, data
                ):
                    continue
                self.check_stop(job["id"])
                work = place / str(index)
                order = self.write_order(work, key, policy, around, data,
                                         fresh)
                process = start_runner(
                    python, order, work / "files", work / "output.log"
                )
                started.append((work, process, policy is None))
                with self.lock:
                    self.processes.setdefault(job["id"], []).append(process)
            self.check_stop(job["id"])
            for work, process, simple in started:
                process.wait()
                self.check_stop(job["id"])
                if process.returncode != 0 and simple:
                    # でたらめな行動で環境が止まっても, 方策を測った結果は返す
                    self.change(job, simple_error=failure_of(work))
                elif process.returncode != 0:
                    raise ValueError(failure_of(work))
        finally:
            # 1 つが失敗したか止めたときは, ほかも止める
            for _, process, _ in started:
                if process.poll() is None:
                    stop_group(process)
            with self.lock:
                self.processes.pop(job["id"], None)
            for work, _, _ in started:
                shutil.rmtree(work / "files", ignore_errors=True)
        ran = bool(started)

        return ran

    def write_order(
        self, work: Path, key: str, policy: Optional[Policy],
        around: Surroundings, data: dict[str, Any], fresh: bool
    ) -> Path:
        """
        環境のファイルを並べ, スクリプトへの指示を書く関数

        Parameters
        ----------
        work: Path
            この方策を動かすディレクトリ
        key: str
            1 回ごとの結果の名前
        policy: Optional[Policy]
            動かす方策. None なら, でたらめに動く方策
        around: Surroundings
            環境
        data: dict[str, Any]
            seed, episodes, max_steps
        fresh: bool
            前の結果を捨てて, 初めから動かすか

        Returns
        ----------
        order: Path
            指示のファイル
        """
        # 環境が書くファイルで, 残したコピーとほかの方策の環境を変えないように,
        # 方策ごとに動かすたびに並べる. コピーしなかったファイルは, 元の場所の
        # ものを使う
        files = work / "files"
        record = around.record
        source = around.folder / environment_copy.COPY_DIR
        if source.is_dir():
            shutil.copytree(source, files)
        files.mkdir(parents=True, exist_ok=True)
        for item in record["left_out"]:
            original = original_place(record, item)
            target = files / item["path"]
            if (item["reason"] != "outside" and original.is_file()
                    and not target.exists()):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(original)

        # 途中まで動かしてあれば続きから動かすが, どこまで済んだかは,
        # スクリプトが結果に書く順番を取ってから見る
        folder = self.trials / key
        folder.mkdir(parents=True, exist_ok=True)
        order = work / "order.json"
        write_json(order, {
            "mode": "trials", "env_id": record["env_id"],
            "entry_point": record["entry_point"],
            "success_key": record["success_key"],
            "policy": policy and str(policy.run_dir / "policy"),
            "rows": str(folder / "rows.jsonl"),
            "versions": str(folder / "versions.json"),
            "info": str(folder / "info.json"),
            "lock": str(folder / "lock"), "fresh": fresh,
            "error": str(work / "error.json"),
            "seed": data["seed"], "episodes": data["episodes"],
            "max_steps": data["max_steps"],
            "packages": list(record["packages"]), "parent": os.getpid(),
            "copier": environment_copy.__file__, "files": around.files,
            "project": record["project_dir"], "left_out": record["left_out"],
        })

        return order

    def finished(self, key: str, data: dict[str, Any]) -> bool:
        """
        方策を決めた回数だけ動かしてあるかを返す関数

        Parameters
        ----------
        key: str
            1 回ごとの結果の名前
        data: dict[str, Any]
            seed, episodes

        Returns
        ----------
        finished: bool
            結果と, 終わりの記録がそろっているか
        """
        folder = self.trials / key
        rows = read_rows(folder / "rows.jsonl", data["seed"],
                         data["episodes"])
        finished = (len(rows) == data["episodes"]
                    and bool(read_json(folder / "info.json")))

        return finished

    def ready(self, job: dict[str, Any]) -> bool:
        """
        記録の結果が全て残っているかを返す関数

        Parameters
        ----------
        job: dict[str, Any]
            動かした記録

        Returns
        ----------
        ready: bool
            残っているか
        """
        options = job["request"]["evaluation"]["data"]["options"]
        ready = all(self.finished(key, options) for key in ran_keys(job))

        return ready

    def read(self, job_id: str) -> Optional[dict[str, Any]]:
        """
        動かした記録を読む関数

        Parameters
        ----------
        job_id: str
            記録の番号

        Returns
        ----------
        job: Optional[dict[str, Any]]
            記録 (無ければ None)
        """
        job = read_json(self.jobs / f"{job_id}.json") or None

        return job

    def write(self, job: dict[str, Any]) -> None:
        """
        動かした記録を書く関数

        Parameters
        ----------
        job: dict[str, Any]
            記録

        Returns
        ----------
        None
        """
        write_json(self.jobs / f"{job['id']}.json", job)

    def change(self, job: dict[str, Any], **values: Any) -> None:
        """
        動かした記録の一部を書き換える関数

        Parameters
        ----------
        job: dict[str, Any]
            記録 (この値も書き換える)
        **values: Any
            書き換える項目

        Returns
        ----------
        None
        """
        with self.lock:
            job.update(values)
            self.write(job)

    def running(self, job_id: str) -> bool:
        """
        記録がこのプロセスで動いているかを返す関数

        Parameters
        ----------
        job_id: str
            記録の番号

        Returns
        ----------
        alive: bool
            動いているか, 順番を待っているか
        """
        thread = self.threads.get(job_id)
        alive = thread is not None and thread.is_alive()

        return alive

    def get(self, job_id: str) -> PolicyMeasurement:
        """
        動かした記録と, 終わっていれば結果を返す関数

        Parameters
        ----------
        job_id: str
            記録の番号

        Returns
        ----------
        found: PolicyMeasurement
            記録

        Raises
        ----------
        LookupError
            記録が無い場合
        """
        with self.lock:
            job = self.read(job_id) if job_id.isalnum() else None
            if job is None:
                raise LookupError(MISSING_JOB.format(name=job_id))
            if (job["status"] in ("waiting", "running")
                    and not self.running(job_id)):
                job.update(status="interrupted", error=INTERRUPTED)
                self.write(job)
        found = self.describe(job)

        return found

    def describe(self, job: Optional[dict[str, Any]]) -> PolicyMeasurement:
        """
        動かした記録を, 返す形にする関数

        Parameters
        ----------
        job: Optional[dict[str, Any]]
            記録

        Returns
        ----------
        found: PolicyMeasurement
            進み具合と, 終わっていれば結果を付けた記録
        """
        assert job is not None
        body = PolicyMeasurementRequest.model_validate(job["request"])
        options = body.evaluation["data"]["options"]
        episodes = options["episodes"]
        roles: tuple[Literal["measurement", "other"], ...] = (
            "measurement", "other"
        )
        targets: list[
            tuple[str, Literal["measurement", "other", "simple"]]
        ] = [*zip(job["keys"], roles, strict=False)]
        targets += [(key, "simple") for key in ran_keys(job)[len(targets):]]
        progress = [
            TrialProgress(role=role, total=episodes, done=len(read_rows(
                self.trials / key / "rows.jsonl", options["seed"], episodes
            ))) for key, role in targets
        ]
        found = PolicyMeasurement(
            id=job["id"], status=job["status"],
            started_at=job["started_at"], finished_at=job["finished_at"],
            progress=progress, error=job["error"]
        )

        # 動かせても数えられなければ (環境が成功を知らせないなど), 失敗と
        # して理由を伝える
        if found.status == "done" and not self.ready(job):
            found.status, found.error = "interrupted", LOST
        elif found.status == "done":
            found.result, found.error = told_value(
                lambda: result_view(body, job, self.trials)
            )
            found.status = "done" if found.error is None else "failed"

        return found

    def stop(self, job_id: str) -> PolicyMeasurement:
        """
        動いている方策を止める関数 (終えた回の結果は残す)

        Parameters
        ----------
        job_id: str
            記録の番号

        Returns
        ----------
        found: PolicyMeasurement
            記録

        Raises
        ----------
        LookupError
            記録が無い場合
        """
        self.get(job_id)
        with self.lock:
            thread = self.threads.get(job_id)
            if self.running(job_id):
                self.stopping.add(job_id)
            processes = list(self.processes.get(job_id, []))
        for process in processes:
            stop_group(process)
        if thread is not None:
            thread.join(timeout=10)
        found = self.get(job_id)

        return found


    def close(self) -> None:
        """
        アプリの終わりに, 動いている方策を止める関数 (終えた回の結果は残り,
        次に続きから動かせる)

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        self.closing = True
        with self.lock:
            processes = [process for items in self.processes.values()
                         for process in items]
        for process in processes:
            stop_group(process)


class StopRequested(Exception):
    # 使う人が止めたか, アプリが終わるところ
    pass


def check_seeds(policies: list[Policy], data: dict[str, Any]) -> bool:
    """
    動かす種が, 学習と検証に使った種と重ならないかを確かめる関数

    Parameters
    ----------
    policies: list[Policy]
        動かす方策
    data: dict[str, Any]
        seed, episodes

    Returns
    ----------
    checked: bool
        全ての方策で確かめられたか

    Raises
    ----------
    ValueError
        重なっている場合. 学習で見た条件では, 実際より良い数になる
    """
    seeds = [used_seeds(policy.run_dir) for policy in policies]
    known = [item for ranges in seeds for item in ranges or []]
    first, count = data["seed"], data["episodes"]
    free = free_seed(known, first, count)
    if free != first:
        raise ValueError(SEED_USED.format(
            first=first, last=first + count - 1, free=free
        ))
    checked = all(ranges is not None for ranges in seeds)

    return checked
