import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import pytest
import torch
import yaml
from fastapi.testclient import TestClient
from ml_found.rl import export_policy, make_guards
from ml_modelcontrol import build_model
from ml_quest.environment_copy import copy_environment

from ml_dashboard.app import cookie_name, create_app
from ml_dashboard.core.policy_runner import RandomPolicy

# 点を 0 に寄せる環境. 初めの位置と押す力は種で決まり, 10 歩の後に 0 に近ければ
# 成功. Gymnasium が無くても動くように, 空間は属性だけを持つ
ENV = '''from types import SimpleNamespace

import numpy as np
from floor import FRICTION


class ProjectEnv:
    def __init__(self):
        self.observation_space = SimpleNamespace(
            shape=(2,), low=np.full(2, -np.inf), high=np.full(2, np.inf)
        )
        self.action_space = SimpleNamespace(n=3, start=0)

    def observe(self):
        return np.array([self.x, 1.0], dtype=np.float32)

    def reset(self, seed=None, options=None):
        rng = np.random.default_rng(seed)
        self.x = float(rng.uniform(-2, 2))
        self.steps = 0
        return self.observe(), {}

    def step(self, action):
        self.x = FRICTION * self.x + 0.1 * (int(action) - 1)
        self.steps += 1
        info = {"is_success": abs(self.x) < 0.25}
        return self.observe(), -abs(self.x), False, self.steps >= 10, info

    def close(self):
        pass
'''
FLOOR = "FRICTION = 0.95\n"

# 方策の頭 (観測の 2 つの要素から, 行動ごとのスコア)
DEFINITION = {
    "format_version": 1, "name": "policy",
    "inputs": {"observation": {"shape": [1, 2]}},
    "nodes": {"head": {
        "unit": "nn.Linear", "inputs": "observation",
        "params": {"in_features": 2, "out_features": 3}
    }},
    "outputs": {"action": "head"},
}

# 0 に向けて押す方策と, 右にだけ押す方策の重み (行が行動)
TO_CENTER = [[1.0, 0.0], [0.0, 0.05], [-1.0, 0.0]]
TO_RIGHT = [[0.0, 0.0], [0.0, 0.0], [0.0, 1.0]]

QUESTION = {"text": "報酬を変えたら前より良くなるか", "kind": "choose"}


def write_policy_run(
    project: Path, clock: str, weights: list[list[float]],
    copied: bool = True, size: int = 2, **guards: Any
) -> str:
    """
    方策パッケージと環境のコピーのある実験を作る関数

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ
    clock: str
        時刻のディレクトリ名
    weights: list[list[float]]
        方策の重み
    copied: bool = True
        環境のコピーを残すか
    size: int = 2
        観測の要素の数
    **guards: Any
        安全上の制約 (make_guards の引数)

    Returns
    ----------
    run_id: str
        実験の ID
    """
    run_dir = project / "outputs" / "reach" / "2026-12-01" / clock
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump({
        "experiment": {"name": "reach", "seed": 0},
        "env": {"id": None, "valid_seed": 10000, "max_episode_steps": None},
        "evaluation": {"episodes": 10, "guarded_episodes": 10,
                       "guarded_seed": 20000},
    }), encoding="utf-8")
    (run_dir / "history.csv").write_text(
        "epoch,valid/reward,valid/success\n1,-1.0,0.5\n", encoding="utf-8"
    )

    # 方策パッケージ (ML-Quest の train.py と同じ形)
    definition: dict[str, Any] = json.loads(json.dumps(DEFINITION))
    definition["inputs"]["observation"]["shape"] = [1, size]
    definition["nodes"]["head"]["params"]["in_features"] = size
    place = run_dir / "policy"
    source = project / f"{clock}.yaml"
    source.write_text(yaml.safe_dump(definition), encoding="utf-8")
    model = build_model(source, seed=0, load_weights=False)
    values = torch.zeros(3, size)
    values[:, :2] = torch.tensor(weights)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(values if parameter.dim() == 2
                            else torch.zeros(3))
    spaces = (
        SimpleNamespace(shape=(size,), low=np.full(size, -np.inf),
                        high=np.full(size, np.inf)),
        SimpleNamespace(n=3, start=0)
    )
    export_policy(place, model, *spaces, make_guards(*spaces, **guards),
                  metadata={"model": {"spec": "model.yaml"}})
    source.rename(place / "model.yaml")
    if copied:
        keep_environment(project, run_dir)
    run_id = run_dir.relative_to(project / "outputs").as_posix()

    return run_id


def keep_environment(project: Path, run_dir: Path) -> None:
    """
    学習のときと同じ形で, 実験に環境のコピーを残す関数

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    None
    """
    names = [name for name in ("env.py", "floor.py", "wind.csv", "count.txt",
                               "api_key.txt")
             if (project / name).exists()]
    read: Any = SimpleNamespace(
        paths={str(project / name) for name in names}, loaded=set(sys.modules)
    )
    copy_environment(project, run_dir / "environment", read, {
        "env_id": None, "entry_point": "env:ProjectEnv",
        "max_episode_steps": None, "success_key": "is_success",
        "copied_late": False,
    }, [project / "outputs"])


def write_env(project: Path, code: str = ENV) -> None:
    """
    プロジェクトに環境を書く関数

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ
    code: str = ENV
        env.py の中身

    Returns
    ----------
    None
    """
    (project / "env.py").write_text(code, encoding="utf-8")
    (project / "floor.py").write_text(FLOOR, encoding="utf-8")


def add_project(client: TestClient, project: Path) -> str:
    """
    プロジェクトを登録する関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    project_id: str
        プロジェクトの ID
    """
    response = client.post("/api/projects", json={
        "path": str(project), "python": sys.executable
    })
    assert response.status_code == 201
    project_id: str = response.json()["id"]

    return project_id


def request_of(
    client: TestClient, project_id: str, run_id: str,
    other: Optional[str] = None, episodes: int = 40, **changes: Any
) -> dict[str, Any]:
    """
    前の方策の実験が返した評価から, 動かす要求を作る関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_id: str
        プロジェクトの ID
    run_id: str
        測る方策の実験
    other: Optional[str] = None
        比べる方策の実験 (環境のコピーもここから. 無ければ run_id から)
    episodes: int = 40
        回数
    **changes: Any
        要求の項目の差し替え

    Returns
    ----------
    body: dict[str, Any]
        要求
    """
    simulation = client.get(
        f"/api/projects/{project_id}/runs/{other or run_id}/simulation"
    ).json()
    evaluation = simulation["evaluation"]
    evaluation["data"]["options"]["episodes"] = episodes
    body = {
        "evaluation": evaluation, "question": QUESTION,
        "policy": {"project_id": project_id, "run_id": run_id},
        "other": other and {"project_id": project_id, "run_id": other},
        "simulator": True, **changes
    }

    return body


def measure(client: TestClient, body: dict[str, Any]) -> dict[str, Any]:
    """
    方策を動かし, 終わるまで待つ関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    body: dict[str, Any]
        要求

    Returns
    ----------
    found: dict[str, Any]
        動かした記録
    """
    response = client.post("/api/policy-measurements", json=body)
    assert response.status_code == 201, response.text
    found: dict[str, Any] = response.json()
    limit = time.monotonic() + 120
    while found["status"] in ("waiting", "running"):
        assert time.monotonic() < limit
        time.sleep(0.1)
        found = client.get(f"/api/policy-measurements/{found['id']}").json()

    return found


def play_by_hand(
    rule: str, seed: int, limit: Optional[float] = None, stops: bool = True,
    shift: float = 0.0
) -> SimpleNamespace:
    """
    環境と方策と安全上の制約の式を直に計算して, 1 回分の結果を求める関数

    Parameters
    ----------
    rule: str
        center (0 に向けて押す) か right (右に押す)
    seed: int
        種
    limit: Optional[float] = None
        位置がこれを超えたら, 外れたときの動きにする
    stops: bool = True
        外れたときの動きが, 止めるか引き渡すか. False なら左に押す
    shift: float = 0.0
        初めの位置のずれ

    Returns
    ----------
    played: SimpleNamespace
        near (最後に 0 に近いか), stopped, won (0 に近く, 途中で止めて
        いないか), fell (外れたときの動きを使ったか), reward
    """
    x = float(np.random.default_rng(seed).uniform(-2, 2)) + shift
    stopped, fell, steps, reward = False, False, 0, 0.0
    while steps < 10 and not stopped:
        push = 1
        if rule == "center":
            push = 0 if abs(x) < 0.05 else -int(np.sign(x))
        if limit is not None and x > limit:
            stopped, fell, push = stops, not stops, -1
        if not stopped:
            x = 0.95 * x + 0.1 * push
            steps, reward = steps + 1, reward - abs(x)
    near = abs(x) < 0.25
    played = SimpleNamespace(near=near, stopped=stopped, fell=fell,
                             won=near and not stopped, reward=reward)

    return played


def count_by_hand(rule: str, episodes: int) -> list[bool]:
    """
    環境と方策の式を直に計算して, 種ごとの成功を数える関数

    Parameters
    ----------
    rule: str
        center (0 に向けて押す) か right (右に押す)
    episodes: int
        回数

    Returns
    ----------
    won: list[bool]
        種 30000 からの成功したか
    """
    won = [play_by_hand(rule, seed).won
           for seed in range(30000, 30000 + episodes)]

    return won


def test_two_policies(client: TestClient, project_dir: Path) -> None:
    """
    プロジェクトの環境を書き換えた後でも, 2 つの方策を前の環境で同じ種から
    動かし, 手で数えた成功の回数と差が合うことを確かめる関数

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
    write_env(project_dir)
    before = write_policy_run(project_dir, "10-00-00", TO_RIGHT)
    after = write_policy_run(project_dir, "11-00-00", TO_CENTER)
    (project_dir / "env.py").write_text("raise ValueError('今の環境')\n")
    project_id = add_project(client, project_dir)
    body = request_of(client, project_id, after, before)
    assert body["evaluation"]["metric"]["name"] == "success"
    assert body["evaluation"]["data"]["options"]["seed"] == 30000
    found = measure(client, body)
    assert (found["status"], found["error"]) == ("done", None)
    assert found["progress"] == [
        {"role": "measurement", "done": 40, "total": 40},
        {"role": "other", "done": 40, "total": 40}
    ]

    # 手で数えた数
    center, right = (count_by_hand(rule, 40) for rule in ("center", "right"))
    assert sum(right) < sum(center) < 40
    result = found["result"]
    main = result["measurement"]["metrics"][0]
    other = result["other"]["measurement"]["metrics"][0]
    assert main["value"] == pytest.approx(sum(center) / 40)
    assert other["value"] == pytest.approx(sum(right) / 40)
    assert result["gap"]["value"] == pytest.approx(
        (sum(center) - sum(right)) / 40
    )
    trials = result["trials"]
    assert trials["only_measurement"] == sum(
        one and not two for one, two in zip(center, right, strict=True)
    )
    assert trials["only_other"] == sum(
        two and not one for one, two in zip(center, right, strict=True)
    )
    assert (trials["starts"], trials["repeated"]) == (40, True)

    # ML-Provide と同じ項目と, 答えと限界
    assert set(result) == {
        "measurement", "current", "simple", "other", "answer",
        "answer_reason", "gap", "gap_reason", "whole", "whole_current",
        "left_out_effect", "trials"
    }
    assert result["measurement"]["unit"] == "回"
    assert result["measurement"]["learned_checked"] is True
    assert result["answer"]["answer"] == "first"
    assert trials["more_episodes"] is None
    limits = "".join(result["answer"]["limits"])
    assert "実際の現場でも" in limits and "学習し直しても" in limits
    assert "変わっている" not in limits

    # もう一度頼んでも動かし直さない
    rows = sorted(client_home(project_dir).glob("policy_trials/*/rows.jsonl"))
    times = [path.stat().st_mtime_ns for path in rows]
    again = client.post("/api/policy-measurements", json=body).json()
    assert again["status"] == "done" and again["result"] == result
    assert len(rows) == 2
    assert [path.stat().st_mtime_ns for path in rows] == times


def client_home(project_dir: Path) -> Path:
    """
    client のデータの保存場所を返す関数

    Parameters
    ----------
    project_dir: Path
        プロジェクトのディレクトリ (同じ一時ディレクトリの中にある)

    Returns
    ----------
    home: Path
        保存場所
    """
    home = project_dir.parent.parent / "home"

    return home


def test_more_episodes(client: TestClient, project_dir: Path) -> None:
    """
    差がはっきりしなければ増やす回数を返し, 増やしたときは続きだけを動かして
    限界に書くことを確かめる関数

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
    # 重みの少しだけ違う, ほとんど同じ動きの方策
    write_env(project_dir)
    before = write_policy_run(project_dir, "10-00-00", TO_CENTER)
    near = [[1.0, 0.0], [0.0, 0.06], [-1.0, 0.0]]
    after = write_policy_run(project_dir, "11-00-00", near)
    project_id = add_project(client, project_dir)
    first = measure(client, request_of(client, project_id, after, before))
    assert first["result"]["answer"]["answer"] == "unknown"
    assert first["result"]["trials"]["more_episodes"] == 400
    rows = sorted(client_home(project_dir).glob("policy_trials/*/rows.jsonl"))
    heads = [path.read_text(encoding="utf-8") for path in rows]

    second = measure(client, request_of(
        client, project_id, after, before, 60, extended=True, compared=3
    ))
    texts = [path.read_text(encoding="utf-8") for path in rows]
    assert all(text.startswith(head) and len(text.splitlines()) == 60
               for text, head in zip(texts, heads, strict=True))
    assert second["result"]["trials"]["more_episodes"] is None
    limits = "".join(second["result"]["answer"]["limits"])
    assert "60 回に増やして" in limits and "3 個の方策" in limits


def test_changed_library(
    client: TestClient, project_dir: Path
) -> None:
    """
    前に動かしたときとライブラリのバージョンが違えば, 続きを足さずに初めから
    動かし直し, 結果が消えた記録はもう一度始められると伝えるのを確かめる関数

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
    write_env(project_dir)
    run_id = write_policy_run(project_dir, "10-00-00", TO_CENTER)
    project_id = add_project(client, project_dir)
    first = measure(client, request_of(
        client, project_id, run_id, question=None
    ))
    folder = next(client_home(project_dir).glob("policy_trials/*"))

    # 前の結果が, 違うバージョンで動かしたものだったことにする
    rows = (folder / "rows.jsonl").read_text(encoding="utf-8")
    (folder / "rows.jsonl").write_text(
        rows.replace('"reward": -', '"reward": -9'), encoding="utf-8"
    )
    (folder / "versions.json").write_text('{"numpy": "1.0"}')
    more = measure(client, request_of(
        client, project_id, run_id, episodes=50, question=None
    ))
    assert more["status"] == "done"
    text = (folder / "rows.jsonl").read_text(encoding="utf-8")
    assert text.startswith(rows) and len(text.splitlines()) == 50

    (folder / "rows.jsonl").unlink()
    found = client.get(f"/api/policy-measurements/{first['id']}").json()
    assert (found["status"], found["result"]) == ("interrupted", None)
    assert "もう一度始める" in found["error"]


def test_untold_success(client: TestClient, project_dir: Path) -> None:
    """
    環境が成功を知らせなければ, 成功では数えずに理由を返し, 報酬の和では
    比べられることを確かめる関数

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
    write_env(project_dir, ENV.replace(
        'info = {"is_success": abs(self.x) < 0.25}', "info = {}"
    ))
    before = write_policy_run(project_dir, "10-00-00", TO_RIGHT)
    after = write_policy_run(project_dir, "11-00-00", TO_CENTER)
    project_id = add_project(client, project_dir)
    body = request_of(client, project_id, after, before)
    found = measure(client, body)
    assert found["status"] == "failed" and found["result"] is None
    assert "成功を知らせない" in found["error"]
    body["evaluation"]["metric"] = {
        "name": "reward", "better": "higher", "form": "ratio"
    }
    result = measure(client, body)["result"]
    assert result["answer"]["answer"] == "first"
    assert result["trials"]["only_measurement"] is None


def test_success_told_only_when_reached(
    client: TestClient, project_dir: Path
) -> None:
    """
    成功したときだけ知らせる環境では, 知らせなかった回を成功しなかったと
    数え, そのことを伝えるのを確かめる関数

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
    write_env(project_dir, ENV.replace(
        'info = {"is_success": abs(self.x) < 0.25}',
        'info = {"is_success": True} if abs(self.x) < 0.25 else {}'
    ))
    run_id = write_policy_run(project_dir, "10-00-00", TO_CENTER)
    project_id = add_project(client, project_dir)
    result = measure(client, request_of(
        client, project_id, run_id, question=None
    ))["result"]
    won = sum(count_by_hand("center", 40))
    measurement = result["measurement"]
    assert measurement["metrics"][0]["value"] == pytest.approx(won / 40)
    assert f"{40 - won} 回は、成功しなかったと" in measurement["notes"][0]
    assert result["other"] is None and result["answer"] is None


@pytest.mark.parametrize("line, starts, repeated, word", [
    # 毎回同じ状態から始まる環境では, 何回動かしても 1 回分しか分からない
    ("float(np.random.default_rng(0).uniform(-2, 2))", 1, True,
     "1 通りしか無い"),
    # 渡した種を使わない環境は, 同じ種でも違う動きになる
    ("float(np.random.default_rng().uniform(-2, 2))", 40, False,
     "動かすたびに結果が変わる")
])
def test_starting_states(
    client: TestClient, project_dir: Path, line: str, starts: int,
    repeated: bool, word: str
) -> None:
    """
    始まりの状態がいつも同じ環境と, 種どおりに動かない環境を見分けて, 限界に
    書くことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    line: str
        初めの位置を決める式
    starts: int
        始まりの状態の数
    repeated: bool
        同じ種で同じ動きになるか
    word: str
        限界の文にある言葉

    Returns
    ----------
    None
    """
    write_env(project_dir, ENV.replace(
        "float(rng.uniform(-2, 2))", line
    ))
    before = write_policy_run(project_dir, "10-00-00", TO_RIGHT)
    after = write_policy_run(project_dir, "11-00-00", TO_CENTER)
    project_id = add_project(client, project_dir)
    result = measure(client, request_of(
        client, project_id, after, before
    ))["result"]
    trials = result["trials"]
    assert (trials["starts"], trials["repeated"]) == (starts, repeated)
    assert word in "".join(result["answer"]["limits"])
    if starts == 1:
        assert result["answer"]["answer"] == "unknown"
        assert result["gap"]["low"] is None
        assert trials["more_episodes"] is None
        assert "乱数の種ごとに変わる環境で" in result["answer"]["missing"][0]


def test_refused_requests(client: TestClient, project_dir: Path) -> None:
    """
    動かしてはいけない要求を, 動かす前に理由を付けて断ることを確かめる関数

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
    write_env(project_dir)
    before = write_policy_run(project_dir, "10-00-00", TO_RIGHT)
    after = write_policy_run(project_dir, "11-00-00", TO_CENTER)
    wide = write_policy_run(project_dir, "12-00-00", TO_CENTER, size=3)
    project_id = add_project(client, project_dir)
    body = request_of(client, project_id, after, before)
    evaluation = body["evaluation"]
    cases: list[tuple[dict[str, Any], str]] = [
        ({"simulator": False}, "実機につながらないことを"),
        ({"other": None}, "比べる方策が必要"),
        ({"other": {"project_id": project_id, "run_id": wide}},
         "観測の形が違う"),
        ({"question": {"kind": "choose"}}, "問いの形が違います"),
        ({"evaluation": {**evaluation, "method": "fixed"}}, "評価の形が"),
        ({"evaluation": {**evaluation, "metric": {
            "name": "accuracy", "better": "higher"
        }}}, "「accuracy」は測れません"),
        ({"evaluation": {**evaluation, "data": {
            **evaluation["data"], "source": str(project_dir / "none")
        }}}, "環境のコピーが"),
        ({"evaluation": {**evaluation, "data": {
            **evaluation["data"], "source": None
        }}}, "環境のコピーがまだ無い"),
    ]
    for options, word in [
        # 検証に使った種と重なる
        ({"seed": 9990, "episodes": 40, "max_steps": None},
         "始めの乱数の種を 29990 に"),
        ({"seed": 30000, "episodes": 0, "max_steps": None}, "評価の形が"),
        ({"seed": 30000, "episodes": 40, "max_steps": 0}, "評価の形が")
    ]:
        cases.append(({"evaluation": {**evaluation, "data": {
            **evaluation["data"], "options": options
        }}}, word))
    for changes, word in cases:
        response = client.post("/api/policy-measurements",
                               json={**body, **changes})
        assert response.status_code == 400, word
        assert word in response.json()["detail"]
    assert not (client_home(project_dir) / "policy_trials").exists()

    # 無い実験と, 方策の無い実験, 重みを書き換えた方策
    missing = {**body, "policy": {
        "project_id": project_id, "run_id": "reach/2026-12-01/09-00-00"
    }}
    assert client.post("/api/policy-measurements",
                       json=missing).status_code == 404
    plain = {**body, "policy": {
        "project_id": project_id, "run_id": "demo/2026-11-08/10-00-00"
    }}
    response = client.post("/api/policy-measurements", json=plain)
    assert "方策パッケージが無い" in response.json()["detail"]
    weights = project_dir / "outputs" / after / "policy" / "policy.pt"
    weights.write_bytes(weights.read_bytes() + b"0")
    response = client.post("/api/policy-measurements", json=body)
    assert "重みのファイルが" in response.json()["detail"]


@pytest.mark.parametrize("code, word", [
    ("import no_such_simulator\n" + ENV, "no_such_simulator が無いので"),
    (ENV.replace("self.steps += 1", "raise RuntimeError('壊れた')"),
     "RuntimeError: 壊れた"),
    (ENV.replace("-abs(self.x), False", "float('nan'), False"),
     "報酬の和が数になりません"),
    (ENV.replace("n=3", "n=4"), "行動の形が違う")
])
def test_broken_environment(
    client: TestClient, project_dir: Path, code: str, word: str
) -> None:
    """
    環境を動かせなければ, 直す所の分かる理由を返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    code: str
        env.py の中身
    word: str
        理由にある言葉

    Returns
    ----------
    None
    """
    write_env(project_dir, code)
    run_id = write_policy_run(project_dir, "10-00-00", TO_CENTER)
    project_id = add_project(client, project_dir)
    found = measure(client, request_of(client, project_id, run_id,
                                       question=None))
    assert found["status"] == "failed" and word in found["error"]


def test_changed_files_are_refused(
    client: TestClient, project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    コピーしなかったファイルは元の場所のものを使い, 学習の後に変わっていれば
    動かさずに名前を伝えること, 前に動かした結果は見られることを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    monkeypatch: pytest.MonkeyPatch
        コピーする大きさの上限の差し替えに使用

    Returns
    ----------
    None
    """
    # 上限を下げて, 風のデータをコピーに入らない大きさにする
    write_env(project_dir, ENV.replace("self.steps = 0", (
        "self.steps = 0\n        self.x += float(open('wind.csv').readline())"
    )))
    wind = project_dir / "wind.csv"
    wind.write_text("0.0\n" + "0" * 20000, encoding="utf-8")
    monkeypatch.setattr("ml_quest.environment_copy.COPY_LIMIT", 10000)
    before = write_policy_run(project_dir, "10-00-00", TO_RIGHT)
    after = write_policy_run(project_dir, "11-00-00", TO_CENTER)
    project_id = add_project(client, project_dir)
    simulation = client.get(
        f"/api/projects/{project_id}/runs/{before}/simulation"
    ).json()
    assert simulation["environment"]["left_out"] == ["wind.csv"]
    body = request_of(client, project_id, after, before)
    first = measure(client, body)["result"]
    assert first["answer"]["answer"] == "first"

    # 中身を変えると, 足りない回数は動かさない. 終えた分は学習のときの環境の
    # 結果なので, そのまま返す
    wind.write_text("0.3\n" + "0" * 20000, encoding="utf-8")
    more = request_of(client, project_id, after, before, 50)
    refused = client.post("/api/policy-measurements", json=more)
    assert refused.status_code == 400
    assert "wind.csv が、学習の後に変わったか" in refused.json()["detail"]
    assert measure(client, body)["result"] == first

    # 元の中身に戻せば, 続きから動かせる
    wind.write_text("0.0\n" + "0" * 20000, encoding="utf-8")
    second = measure(client, more)["result"]
    assert second["measurement"]["metrics"][0]["value"] == pytest.approx(
        sum(count_by_hand("center", 50)) / 50
    )


@pytest.mark.parametrize("code, name, content, changed", [
    # 絶対の場所
    (ENV.replace("self.steps = 0", (
        "self.steps = 0\n        "
        "self.x += float(open('PROJECT/wind.csv').readline())"
    )), "wind.csv", "0.0\n", "0.3\n"),
    # モジュールを探す場所に足した, 元のプロジェクト (環境が使うか分からない
    # としてコピーしたもの)
    ("import sys\nsys.path.insert(0, 'PROJECT/lib')\n"
     + ENV.replace("from floor import", "from slope import"),
     "lib/slope.py", FLOOR, "FRICTION = 0.5\n"),
    # 今いる場所を元のプロジェクトに変えた後の, 相対の場所. 環境が例外を
    # 受け止めても見逃さない
    ("import os\nos.chdir('PROJECT')\n" + ENV.replace("self.steps = 0", (
        "self.steps = 0\n        try:\n            "
        "self.x += float(open('wind.csv').readline())\n        "
        "except Exception:\n            pass"
    )), "wind.csv", "0.0\n", "zero\n"),
    # 環境が使うか分からないとして, 名前だけを残したファイル
    (ENV.replace("self.steps = 0", (
        "self.steps = 0\n        "
        "self.x += float(open('floor.dat').readline())"
    )), "floor.dat", "0.0\n", "0.30\n"),
    # 学習のときには無かったファイル
    ("import os\n" + ENV.replace("self.steps = 0", (
        "self.steps = 0\n        if os.path.exists('PROJECT/new.csv'):\n"
        "            self.x += float(open('PROJECT/new.csv').readline())"
    )), "new.csv", None, "0.3\n"),
])
def test_files_outside_the_copy(
    client: TestClient, project_dir: Path, code: str, name: str,
    content: Optional[str], changed: str
) -> None:
    """
    環境がコピーの外のファイルを読んだとき, 学習のときと同じ中身ならそのまま
    動かし, 違うか確かめられなければ, 名前を伝えて断ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    code: str
        env.py の中身 (PROJECT はプロジェクトの場所)
    name: str
        読むファイル
    content: Optional[str]
        学習のときの中身 (無かったなら None)
    changed: str
        学習の後に変えた中身

    Returns
    ----------
    None
    """
    write_env(project_dir, code.replace("PROJECT", str(project_dir.resolve())))
    place = project_dir / name
    place.parent.mkdir(exist_ok=True)
    if content is not None:
        place.write_text(content, encoding="utf-8")
    run_id = write_policy_run(project_dir, "10-00-00", TO_CENTER)
    project_id = add_project(client, project_dir)
    first = measure(client, request_of(client, project_id, run_id,
                                       question=None))
    assert first["error"] is None
    assert first["result"]["measurement"]["metrics"][0][
        "value"
    ] == pytest.approx(sum(count_by_hand("center", 40)) / 40)

    place.write_text(changed, encoding="utf-8")
    body = request_of(client, project_id, run_id, episodes=50, question=None)
    second = measure(client, body)
    assert second["status"] == "failed", second
    assert f"プロジェクトの {name} " in second["error"]
    assert second["progress"][0]["done"] == 40


def test_rewriting_environment(
    client: TestClient, project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    自分のファイルを書き換える環境でも, どちらの方策も学習のときの中身から
    始まり, 残したコピーと元のファイルが変わらないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    monkeypatch: pytest.MonkeyPatch
        コピーする大きさの上限の差し替えに使用

    Returns
    ----------
    None
    """
    # 動かすたびに 2 つの数を増やし, 初めの位置をずらす. 片方は大きくて
    # コピーに入らない
    code = "from pathlib import Path\n" + ENV.replace("self.steps = 0", (
        "self.steps = 0\n"
        "        for name in ('count.txt', 'wind.csv'):\n"
        "            place = Path(__file__).parent / name\n"
        "            count = int(place.read_text().split()[0])\n"
        "            self.x += 0.01 * count\n"
        "            place.write_text(f'{count + 1} ' + '0' * 20000)"
    ))
    write_env(project_dir, code)
    wind, count = project_dir / "wind.csv", project_dir / "count.txt"
    wind.write_text("0 " + "0" * 20000, encoding="utf-8")
    count.write_text("0 ", encoding="utf-8")
    monkeypatch.setattr("ml_quest.environment_copy.COPY_LIMIT", 10000)
    before = write_policy_run(project_dir, "10-00-00", TO_RIGHT)
    after = write_policy_run(project_dir, "11-00-00", TO_CENTER)
    project_id = add_project(client, project_dir)
    result = measure(client, request_of(
        client, project_id, after, before
    ))["result"]
    for rule, found in (("center", result["measurement"]),
                        ("right", result["other"]["measurement"])):
        won = sum(play_by_hand(rule, 30000 + index, shift=0.02 * index).won
                  for index in range(40))
        assert found["metrics"][0]["value"] == pytest.approx(won / 40)
    kept = project_dir / "outputs" / before / "environment" / "files"
    assert (kept / "count.txt").read_text(encoding="utf-8") == "0 "
    assert wind.read_text(encoding="utf-8").startswith("0 ")

    # 絶対の場所で書き換えると 2 つの方策が混ざるので, 書く前に断る
    write_env(project_dir, code.replace("Path(__file__).parent", (
        f"Path('{project_dir.resolve()}')"
    )))
    shared = write_policy_run(project_dir, "12-00-00", TO_CENTER)
    found = measure(client, request_of(client, project_id, after, shared))
    assert found["status"] == "failed" and "書き換える" in found["error"]
    assert count.read_text(encoding="utf-8") == "0 "


def test_secret_files_are_told(
    client: TestClient, project_dir: Path
) -> None:
    """
    鍵が入っていそうなファイルは中身を残していないので, 変わっていても断らず,
    確かめられないことを限界に書くのを確かめる関数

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
    write_env(project_dir, ENV.replace(
        "self.steps = 0", "self.steps = 0\n        open('api_key.txt').read()"
    ))
    (project_dir / "api_key.txt").write_text("one", encoding="utf-8")
    before = write_policy_run(project_dir, "10-00-00", TO_RIGHT)
    after = write_policy_run(project_dir, "11-00-00", TO_CENTER)
    project_id = add_project(client, project_dir)
    body = request_of(client, project_id, after, before)
    first = measure(client, body)["result"]
    assert "api_key.txt" not in "".join(first["answer"]["limits"])
    (project_dir / "api_key.txt").write_text("second", encoding="utf-8")
    second = measure(client, body)["result"]
    assert "api_key.txt は、鍵や認証" in "".join(second["answer"]["limits"])


@pytest.mark.parametrize("fallback, word", [
    ("stop", "途中で止めました"), ("handover", "元の制御に引き渡しました")
])
def test_stopped_episodes(
    client: TestClient, project_dir: Path, fallback: str, word: str
) -> None:
    """
    安全上の制約で途中で止めた回を成功に数えず, 報酬の和ではどちらにするかを
    答えないことを, 手で計算した値と比べて確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    fallback: str
        外れたときの動き
    word: str
        数のそばの文にある言葉

    Returns
    ----------
    None
    """
    # 右にだけ押す方策は 0.1 を超えた所で止まるので, 止めた回の多くは成功の
    # 印が付いたまま終わる
    write_env(project_dir)
    before = write_policy_run(project_dir, "10-00-00", TO_CENTER)
    after = write_policy_run(
        project_dir, "11-00-00", TO_RIGHT, observation_high=[0.1, None],
        fallback=fallback
    )
    project_id = add_project(client, project_dir)
    played = [play_by_hand("right", seed, 0.1)
              for seed in range(30000, 30040)]
    stopped = sum(one.stopped for one in played)
    won = sum(one.won for one in played)
    assert 0 < won < 40 - stopped
    assert any(one.near and one.stopped for one in played)

    # 成功率
    body = request_of(client, project_id, after, before)
    result = measure(client, body)["result"]
    main = result["measurement"]
    assert main["metrics"][0]["value"] == pytest.approx(won / 40)
    assert result["other"]["measurement"]["metrics"][0][
        "value"
    ] == pytest.approx(sum(count_by_hand("center", 40)) / 40)
    assert result["answer"]["answer"] == "second"
    notes = "".join(main["notes"])
    assert f"40 回のうち {stopped} 回は、安全上の制約で" in notes
    assert word in notes and "範囲の外" in notes
    assert result["other"]["measurement"]["notes"] == []

    # 報酬の和
    body["evaluation"]["metric"] = {
        "name": "reward", "better": "higher", "form": "ratio"
    }
    result = measure(client, body)["result"]
    rewards = [one.reward for one in played if not one.stopped]
    main = result["measurement"]
    assert main["metrics"][0]["value"] == pytest.approx(
        sum(rewards) / len(rewards), rel=1e-5
    )
    assert f"止めずに終えた {len(rewards)} 回だけ" in "".join(main["notes"])
    answer = result["answer"]
    assert (answer["answer"], answer["reasons"]) == ("unknown", [])
    assert "報酬の和では比べられません" in answer["missing"][0]
    assert "成功率 (success) で" in answer["missing"][1]
    assert result["gap"] is None
    assert result["gap_reason"] == answer["missing"][0]
    assert result["trials"]["more_episodes"] is None

    # 「使ってよいか」にも, 止めた回の無いほうの方策だけなら答える
    line = {"text": "使ってよいか", "kind": "usable", "line": -100}
    levels = [measure(client, {
        **body, "question": line, "policy": body[one], "other": body[two]
    })["result"]["answer"]["level"]
        for one, two in (("policy", "other"), ("other", "policy"))]
    assert levels[0] == "unknown" and levels[1] != "unknown"


def test_fallback_is_told(client: TestClient, project_dir: Path) -> None:
    """
    外れたときの動きで続けた回は数に入れ, 使った回の数を伝えることを確かめる
    関数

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
    write_env(project_dir)
    run_id = write_policy_run(
        project_dir, "10-00-00", TO_RIGHT, observation_high=[0.1, None],
        fallback="action", fallback_action=0
    )
    project_id = add_project(client, project_dir)
    played = [play_by_hand("right", seed, 0.1, stops=False)
              for seed in range(30000, 30040)]
    main = measure(client, request_of(
        client, project_id, run_id, question=None
    ))["result"]["measurement"]
    assert main["metrics"][0]["value"] == pytest.approx(
        sum(one.won for one in played) / 40
    )
    count = sum(one.fell for one in played)
    assert 0 < count < 40
    assert main["notes"][0].startswith(f"40 回のうち {count} 回で、")


@pytest.mark.parametrize("options", [
    {}, {"fallback": "action", "fallback_action": 0}
])
def test_policy_that_never_moves(
    client: TestClient, project_dir: Path, options: dict[str, Any]
) -> None:
    """
    重みが壊れていて自分では 1 歩も動けない方策を, 外れたときの動きで続けられ
    ても, 測れたことにしないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    options: dict[str, Any]
        外れたときの動き (無ければ止まる)

    Returns
    ----------
    None
    """
    write_env(project_dir)
    before = write_policy_run(project_dir, "10-00-00", TO_CENTER)
    broken = write_policy_run(project_dir, "11-00-00",
                              [[float("nan")] * 2] * 3, **options)
    project_id = add_project(client, project_dir)
    body = request_of(client, project_id, broken, before)
    for metric in (body["evaluation"]["metric"], {
        "name": "reward", "better": "higher", "form": "ratio"
    }):
        body["evaluation"]["metric"] = metric
        found = measure(client, body)
        assert found["status"] == "failed" and found["result"] is None
        assert f"実験 {broken} の方策は、40 回とも" in found["error"]
        assert "重みが壊れている" in found["error"]


def test_usable_asks_for_more(client: TestClient, project_dir: Path) -> None:
    """
    「使ってよいか」でも, 信頼区間が線をまたげば回数を増やすよう勧め, 線が
    決まっていないだけなら勧めないことを確かめる関数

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
    write_env(project_dir)
    run_id = write_policy_run(project_dir, "10-00-00", TO_CENTER)
    project_id = add_project(client, project_dir)
    rate = sum(count_by_hand("center", 40)) / 40
    for line, more in ((rate, 400), (0.01, None), (None, None)):
        result = measure(client, request_of(
            client, project_id, run_id,
            question={"text": "使ってよいか", "kind": "usable", "line": line}
        ))["result"]
        assert result["trials"]["more_episodes"] == more, line
        assert (result["answer"]["level"] == "unknown") == (line != 0.01)


def random_by_hand(episodes: int) -> list[bool]:
    """
    行動をでたらめに選んだときの動きを直に計算して, 種ごとの成功を数える関数

    Parameters
    ----------
    episodes: int
        回数

    Returns
    ----------
    won: list[bool]
        種 30000 からの成功したか
    """
    won = []
    for seed in range(30000, 30000 + episodes):
        x = float(np.random.default_rng(seed).uniform(-2, 2))
        for push in np.random.default_rng([seed, 1]).integers(3, size=10):
            x = 0.95 * x + 0.1 * (push - 1)
        won.append(abs(x) < 0.25)

    return won


def test_random_policy_for_a_line(
    client: TestClient, project_dir: Path
) -> None:
    """
    線と比べる問いでは, でたらめに動く方策も同じ種で動かし, 手で数えた回数と
    差が合い, 線が低すぎれば「条件付き」にすることを確かめる関数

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
    write_env(project_dir)
    before = write_policy_run(project_dir, "10-00-00", TO_RIGHT)
    after = write_policy_run(project_dir, "11-00-00", TO_CENTER)
    project_id = add_project(client, project_dir)
    center, chance = count_by_hand("center", 40), random_by_hand(40)
    assert 0 < sum(chance) < sum(center) - 10

    # どちらにするかの問いと, 線の無い問いでは動かさない
    unlined = {"text": "使ってよいか", "kind": "usable", "line": None}
    for question in (QUESTION, unlined, None):
        found = measure(client, request_of(client, project_id, after, before,
                                           question=question))
        assert found["result"]["simple"] is None, question
        assert len(found["progress"]) == 2, question

    # 学習した方策だけが届く線と, でたらめに動いても届く線
    levels = []
    for line in (0.4, 0.01):
        found = measure(client, request_of(
            client, project_id, after, before,
            question={**unlined, "line": line}
        ))
        assert (found["status"], found["error"]) == ("done", None)
        assert found["progress"][2:] == [
            {"role": "simple", "done": 40, "total": 40}
        ]
        simple = found["result"]["simple"]
        assert simple["reason"] is None and simple["gap_reason"] is None
        assert simple["measurement"]["subject"]["kind"] == "simple"
        assert simple["measurement"]["metrics"][0]["value"] == pytest.approx(
            sum(chance) / 40
        )
        assert simple["gap"]["value"] == pytest.approx(
            (sum(center) - sum(chance)) / 40
        )
        levels.append(found["result"]["answer"]["level"])
    assert levels == ["good", "unclear"]

    # 線を変えても, 比べる方策が無くても動かし直さない
    rows = sorted(client_home(project_dir).glob("policy_trials/*/rows.jsonl"))
    times = [path.stat().st_mtime_ns for path in rows]
    assert len(rows) == 3
    alone = measure(client, request_of(
        client, project_id, after, question={**unlined, "line": 0.3}
    ))
    assert [one["role"] for one in alone["progress"]] == [
        "measurement", "simple"
    ]
    assert alone["result"]["simple"]["gap"] == simple["gap"]
    assert [path.stat().st_mtime_ns for path in rows] == times

    # でたらめに動く方策を動かしていなかった頃の記録は, 足りない分を動かす
    path = client_home(project_dir) / "policy_measurements"
    record = path / f"{alone['id']}.json"
    content = json.loads(record.read_text(encoding="utf-8"))
    del content["simple"], content["simple_error"]
    record.write_text(json.dumps(content))
    url = f"/api/policy-measurements/{alone['id']}"
    assert client.get(url).json()["result"]["simple"] is None
    again = measure(client, content["request"])
    assert again["result"] == alone["result"]


def test_random_policy_breaks_environment(
    client: TestClient, project_dir: Path
) -> None:
    """
    でたらめな行動で環境が止まっても, 方策を測った結果は返し, 動かせなかった
    理由を伝えることを確かめる関数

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
    write_env(project_dir, ENV.replace(
        "        self.steps += 1\n",
        "        self.steps += 1\n        if int(action) == 0:\n"
        "            raise ValueError('左には押せません')\n"
    ))
    run_id = write_policy_run(project_dir, "10-00-00", TO_RIGHT)
    project_id = add_project(client, project_dir)
    body = request_of(client, project_id, run_id, question={
        "text": "使ってよいか", "kind": "usable", "line": 0.01
    })
    found = measure(client, body)
    assert (found["status"], found["error"]) == ("done", None)
    assert [one["role"] for one in found["progress"]] == ["measurement"]
    result = found["result"]
    simple = result["simple"]
    assert (simple["measurement"], simple["gap"]) == (None, None)
    assert "左には押せません" in simple["reason"]
    assert result["measurement"]["metrics"][0]["value"] == pytest.approx(
        sum(count_by_hand("right", 40)) / 40
    )
    assert result["answer"]["level"] == "unclear"
    again = client.post("/api/policy-measurements", json=body).json()
    assert (again["status"], again["result"]) == ("done", result)


@pytest.mark.parametrize("low, high, middle", [
    (-1.0, 3.0, 1.0), (2.0, np.inf, 3.0), (-np.inf, -2.0, -3.0),
    (-np.inf, np.inf, 0.0)
])
def test_random_actions_in_a_range(
    low: float, high: float, middle: float
) -> None:
    """
    値の行動を, 範囲を外れず, 決まった平均のまわりで選び, 同じ種なら同じ行動に
    なることを確かめる関数

    Parameters
    ----------
    low: float
        下の端
    high: float
        上の端
    middle: float
        選んだ値の平均

    Returns
    ----------
    None
    """
    space = SimpleNamespace(
        shape=(2, 3), low=np.full((2, 3), low, dtype=np.float32),
        high=np.full((2, 3), high, dtype=np.float32)
    )
    policy = RandomPolicy(space)
    policy.begin(30000)
    actions = [policy.act(None)["action"] for _ in range(2000)]
    policy.begin(30000)
    assert np.array_equal(policy.act(None)["action"], actions[0])
    values = np.stack(actions)
    assert (values.shape, values.dtype) == ((2000, 2, 3), np.float32)
    assert ((values >= low) & (values <= high)).all()
    assert values.mean() == pytest.approx(middle, abs=0.1)
    assert values.std() > 0.5


# 別のプロセスのアプリで方策を動かし始め, 標準入力が閉じたら終わる
OTHER_APP = """
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from ml_dashboard.app import cookie_name, create_app

client = TestClient(
    create_app(Path(sys.argv[1]), token="test-token",
               allowed_hosts=["testserver"]),
    cookies={cookie_name("test-token"): "test-token"}
)
started = client.post("/api/policy-measurements", content=sys.argv[2],
                      headers={"Content-Type": "application/json"})
print(started.status_code, flush=True)
sys.stdin.read()
"""


@pytest.mark.parametrize("way", ["exit", "kill", "together"])
def test_app_ends_while_running(
    client: TestClient, project_dir: Path, tmp_path: Path, way: str
) -> None:
    """
    環境が止まらなくなっている間にアプリが終わってもプロセスが残らず, すぐに
    続きから動かせることと, 同じ保存先のアプリ 2 つから動かしても結果が
    混ざらないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    way: str
        アプリの終わり方 (exit は普通に終わる, kill は強制的に終わる,
        together は終わらずに 2 つで動かす)

    Returns
    ----------
    None
    """
    # 目印のファイルがある間は, 4 回目の 1 歩から先に進まない環境. 始めるたびに
    # プロセスの番号と種を残す
    hang, log = tmp_path / "hang", tmp_path / "log"
    write_env(project_dir, "import os\nimport time\n" + ENV.replace(
        "self.steps += 1",
        "self.steps += 1\n"
        f"        while self.seed == 30003 and os.path.exists('{hang}'):\n"
        "            pass"
    ).replace(
        "self.steps = 0",
        "self.steps, self.seed = 0, seed\n"
        f"        open('{log}', 'a').write(f'{{os.getpid()}} {{seed}}\\n')\n"
        "        time.sleep(0.05)"
    ))
    run_id = write_policy_run(project_dir, "10-00-00", TO_CENTER)
    project_id = add_project(client, project_dir)
    body = request_of(client, project_id, run_id, question=None)
    if way != "together":
        hang.touch()
    app = subprocess.Popen(
        [sys.executable, "-c", OTHER_APP, str(client_home(project_dir)),
         json.dumps(body)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    try:
        assert app.stdout is not None
        assert app.stdout.readline() == "201\n"
        rows = client_home(project_dir) / "policy_trials"
        limit = time.monotonic() + 60
        while not any(len(path.read_text().splitlines()) >= 3
                      for path in rows.glob("*/rows.jsonl")):
            assert time.monotonic() < limit
            time.sleep(0.05)
        if way == "kill":
            app.kill()
        elif way == "exit":
            app.communicate("")

        # 強制的に終わったときも, 動かしていたプロセスは自分で終わる
        if way != "together":
            app.wait(20)
            limit = time.monotonic() + 10
            while is_running(int(log.read_text().split()[-2])):
                assert time.monotonic() < limit
                time.sleep(0.05)
            hang.unlink()
            place = client_home(project_dir) / "policy_measurements"
            record = json.loads(next(place.glob("*.json")).read_text())
            found = client.get(f"/api/policy-measurements/{record['id']}")
            assert found.json()["status"] == "interrupted"
            assert found.json()["progress"][0]["done"] == 3
        finished = measure(client, body)

        # 2 つで動かしても, 同じ種を 2 度は動かさない (初めの種は, 同じ動きに
        # なるかを見るためにもう一度動かす)
        seeds = [seed for seed in log.read_text().split()[1::2]
                 if seed != "30000"]
        assert way != "together" or len(seeds) == len(set(seeds)) == 39
    finally:
        app.kill()
        app.communicate()
    assert finished["status"] == "done", finished["error"]
    assert finished["result"]["measurement"]["metrics"][0][
        "value"
    ] == pytest.approx(sum(count_by_hand("center", 40)) / 40)
    text = next(rows.glob("*/rows.jsonl")).read_text(encoding="utf-8")
    assert [json.loads(line)["seed"] for line in text.splitlines()] == list(
        range(30000, 30040)
    )


def is_running(pid: int) -> bool:
    """
    プロセスが残っているかを返す関数

    Parameters
    ----------
    pid: int
        プロセスの番号

    Returns
    ----------
    running: bool
        残っているか
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False

    return True


@pytest.mark.parametrize("name, text", [
    # 同じ種の行が重なったもの, 途中の行が壊れたもの, 書きかけの記録
    ("rows.jsonl", "{first}{first}{second}"),
    ("rows.jsonl", "{first}{{\"seed\": 30\n{second}"),
    ("versions.json", "{{"), ("info.json", "{{")
])
def test_broken_trials_are_redone(
    client: TestClient, project_dir: Path, name: str, text: str
) -> None:
    """
    前に動かした結果が壊れていても, もう一度始めれば動かし直して答えが出る
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    name: str
        壊すファイル
    text: str
        壊した中身 (first と second は初めの 2 行)

    Returns
    ----------
    None
    """
    write_env(project_dir)
    run_id = write_policy_run(project_dir, "10-00-00", TO_CENTER)
    project_id = add_project(client, project_dir)
    measure(client, request_of(client, project_id, run_id, episodes=5,
                               question=None))
    folder = next(client_home(project_dir).glob("policy_trials/*"))
    first, second, *_ = (folder / "rows.jsonl").read_text(
        encoding="utf-8"
    ).splitlines(keepends=True)
    (folder / name).write_text(text.format(first=first, second=second),
                               encoding="utf-8")
    for episodes in (5, 40):
        found = measure(client, request_of(
            client, project_id, run_id, episodes=episodes, question=None
        ))
        assert found["status"] == "done", found["error"]
        assert found["result"]["measurement"]["metrics"][0][
            "value"
        ] == pytest.approx(sum(count_by_hand("center", episodes)) / episodes)


def test_late_copy(client: TestClient, project_dir: Path) -> None:
    """
    環境のコピーが無い前の実験を開け, 使う人が確かめた後だけ今の環境を
    コピーして方策を動かし, そのことを限界に書くのを確かめる関数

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
    write_env(project_dir)
    before = write_policy_run(project_dir, "10-00-00", TO_RIGHT, copied=False)
    after = write_policy_run(project_dir, "11-00-00", TO_CENTER, copied=False)
    project_id = add_project(client, project_dir)
    url = f"/api/projects/{project_id}/runs/{before}"
    assert client.get(url).status_code == 200
    simulation = client.get(f"{url}/simulation").json()
    assert simulation["environment"] is None
    assert simulation["evaluation"]["data"]["source"] is None

    # 確かめるまでは動かさない
    refused = client.post(f"{url}/simulation")
    assert refused.status_code == 400
    assert "実機につながらない" in refused.json()["detail"]
    run_dir = project_dir / "outputs" / before
    assert not (run_dir / "environment").exists()
    copied = client.post(f"{url}/simulation", params={"simulator": True})
    assert copied.status_code == 200, copied.text
    assert copied.json()["environment"]["copied_late"] is True
    files = run_dir / "environment" / "files"
    assert (files / "floor.py").read_text(encoding="utf-8") == FLOOR
    assert not list(run_dir.glob(".environment-*"))
    result = measure(client, request_of(
        client, project_id, after, before
    ))["result"]
    assert result["answer"]["answer"] == "first"
    assert "学習が終わった後にコピー" in "".join(result["answer"]["limits"])

    # 後からもう一度頼んでも, 残したコピーは変えない
    (project_dir / "floor.py").write_text("FRICTION = 0.1\n")
    client.post(f"{url}/simulation", params={"simulator": True})
    assert (files / "floor.py").read_text(encoding="utf-8") == FLOOR


def test_late_copy_without_environment(
    client: TestClient, project_dir: Path
) -> None:
    """
    環境のファイルが無ければ, 理由を返して途中のものを残さないことを確かめる
    関数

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
    run_id = write_policy_run(project_dir, "10-00-00", TO_RIGHT, copied=False)
    project_id = add_project(client, project_dir)
    response = client.post(
        f"/api/projects/{project_id}/runs/{run_id}/simulation",
        params={"simulator": True}
    )
    assert response.status_code == 400
    assert "env.py が無い" in response.json()["detail"]
    run_dir = project_dir / "outputs" / run_id
    assert not list(run_dir.glob("*environment*"))


def test_stop_and_continue(
    client: TestClient, project_dir: Path, tmp_path: Path
) -> None:
    """
    動いている方策を止めても終えた回が残り, もう一度始めると続きから動かす
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 目印のファイルがある間だけ, 1 回に時間のかかる環境
    slow = tmp_path / "slow"
    slow.touch()
    write_env(project_dir, "import os\nimport time\n" + ENV.replace(
        "self.steps = 0",
        f"self.steps = 0\n        time.sleep(0.2 * os.path.exists('{slow}'))"
    ))
    run_id = write_policy_run(project_dir, "10-00-00", TO_CENTER)
    project_id = add_project(client, project_dir)
    body = request_of(client, project_id, run_id, question=None)
    started = client.post("/api/policy-measurements", json=body).json()
    url = f"/api/policy-measurements/{started['id']}"
    limit = time.monotonic() + 60
    while client.get(url).json()["progress"][0]["done"] < 2:
        assert time.monotonic() < limit
        time.sleep(0.1)

    # 動いている間に同じ要求を送っても, 2 つ目は始めない
    same = client.post("/api/policy-measurements", json=body).json()
    assert (same["id"], same["status"]) == (started["id"], "running")
    stopped = client.post(f"{url}/stop").json()
    assert stopped["status"] == "stopped" and stopped["result"] is None
    done = stopped["progress"][0]["done"]
    assert 2 <= done < 40

    # 途中でアプリが終わった記録は, 動いているとは見せない
    path = client_home(project_dir) / "policy_measurements"
    record = path / f"{started['id']}.json"
    content = json.loads(record.read_text(encoding="utf-8"))
    record.write_text(json.dumps({**content, "status": "running"}))
    restarted = TestClient(
        create_app(client_home(project_dir), token="test-token",
                   allowed_hosts=["testserver"]),
        cookies={cookie_name("test-token"): "test-token"}
    )
    found = restarted.get(url).json()
    assert found["status"] == "interrupted" and "続きから" in found["error"]

    # 続きから動かす
    slow.unlink()
    rows = next(client_home(project_dir).glob("policy_trials/*/rows.jsonl"))
    head = rows.read_text(encoding="utf-8")
    finished = measure(restarted, body)
    assert finished["status"] == "done"
    text = rows.read_text(encoding="utf-8")
    assert text.startswith(head) and len(text.splitlines()) == 40
    assert restarted.get("/api/policy-measurements/none").status_code == 404
