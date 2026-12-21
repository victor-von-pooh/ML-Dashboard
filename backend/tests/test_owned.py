import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from test_batches import SLEEP_TRAIN
from test_jobs import wait_for
from test_problems import write_problem

from ml_dashboard.api.owned import (
    BATCH_BUSY,
    ENVIRONMENT_BUSY,
    JOB_BUSY,
)
from ml_dashboard.core.jobs import Job, now_iso
from ml_dashboard.core.models import BatchCandidate
from ml_dashboard.core.notes import RunNote
from ml_dashboard.core.owned import SHARED_REASON

from conftest import api_app
from test_api import register, wait_started

# 一緒に消える物の名前と数 (記録を 1 つずつ置いたプロジェクト 1 件)
ALL_ONE = [
    {"label": "学習のプロジェクトの登録", "count": 1},
    {"label": "学習のジョブ", "count": 1},
    {"label": "候補のまとまり", "count": 1},
    {"label": "実験のメモ", "count": 1},
    {"label": "環境のジョブ", "count": 1},
]


def fill_records(client: TestClient, project_id: str) -> dict[str, Path]:
    """
    プロジェクトの保存場所の中に, 終わったジョブ, 終わった候補のまとまり,
    メモ, 環境のジョブの記録を 1 つずつ置く関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_id: str
        プロジェクトの ID

    Returns
    ----------
    paths: dict[str, Path]
        置いた記録の場所 (jobs, batches, notes, environments)
    """
    state = api_app(client).state
    jobs = state.jobs
    job_id = jobs.create()
    jobs.save(Job(
        id=job_id, project_id=project_id, script="train.py",
        config="experiment.yaml", created_at=now_iso(), pid=None,
        status="finished", return_code=0, run_id=None, finished_at=now_iso(),
        stop_requested=False
    ))
    batch = state.batches.create(project_id, "train.py", None, [(
        BatchCandidate(
            path="models/a.yaml", name="a", sha256="0" * 64,
            state="finished", job_id=job_id
        ),
        "{}\n"
    )])
    state.notes.save(project_id, "demo/2026-11-08/10-00-00", RunNote(
        note="メモ"
    ))
    environment = state.environments.job_dir(project_id)
    environment.mkdir(parents=True)
    (environment / "job.json").write_text(json.dumps({"status": "failed"}))
    paths = {
        "jobs": jobs.job_dir(job_id),
        "batches": state.batches.batch_dir(batch.id),
        "notes": state.notes.path(project_id),
        "environments": environment,
    }

    return paths


def owned_body(project_dir: Path, problem: str = "p1") -> dict[str, Any]:
    """
    数える API と消す API に渡す値を作る関数

    Parameters
    ----------
    project_dir: Path
        学習のプロジェクトのフォルダ
    problem: str = "p1"
        問題の識別子

    Returns
    ----------
    body: dict[str, Any]
        問題の識別子, problem.yaml の場所, 学習のプロジェクトの場所
    """
    body = {
        "problem_id": problem,
        "problem_file": f"/somewhere/{problem}/problem.yaml",
        "projects": [str(project_dir)],
    }

    return body


def test_owned_count_and_delete(
    client: TestClient, project_dir: Path, pathfinder_home: Path,
    tmp_path: Path
) -> None:
    """
    問題につながる保存場所の中の物を数えて消し, 学習のプロジェクトの
    フォルダ (実験) と, ほかのプロジェクトの物は消さないことを確かめる
    関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        学習のプロジェクトのフォルダ
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    write_problem(pathfinder_home, "p1", {
        "format_version": 3, "name": "傘",
        "project": {"path": str(project_dir)}
    }, 1_000)
    project_id = register(client, project_dir)
    paths = fill_records(client, project_id)

    # ほかの問題につながらないプロジェクト
    other_dir = tmp_path / "other"
    shutil.copytree(project_dir, other_dir)
    other_id = register(client, other_dir)
    other_paths = fill_records(client, other_id)

    # 数えるだけでは何も変えない
    counted = client.post("/api/problems/owned", json=owned_body(project_dir))
    assert counted.status_code == 200
    assert counted.json() == {"remove": ALL_ONE, "keep": [], "busy": None}
    assert all(path.exists() for path in paths.values())

    # ML-Studio が場所を渡さなくても, 問題の設定の記録から引く
    body = owned_body(project_dir) | {"projects": []}
    assert client.post("/api/problems/owned", json=body).json()["remove"] == (
        ALL_ONE
    )

    # 消すと, 消した物の数を返し, 保存場所の中の記録だけが消える
    deleted = client.post(
        "/api/problems/owned/delete", json=owned_body(project_dir)
    )
    assert deleted.status_code == 200
    assert deleted.json() == counted.json()
    assert not any(path.exists() for path in paths.values())
    ids = [item["id"] for item in client.get("/api/projects").json()]
    assert ids == [other_id]

    # 学習のプロジェクトのフォルダと実験, ほかのプロジェクトの物は残る
    assert (project_dir / "outputs" / "demo" / "2026-11-08").is_dir()
    assert (project_dir / "train.py").is_file()
    assert all(path.exists() for path in other_paths.values())

    # 消した後は何もつながっていない
    after = client.post("/api/problems/owned", json=owned_body(project_dir))
    assert after.json() == {"remove": [], "keep": [], "busy": None}


def test_owned_nothing(client: TestClient, tmp_path: Path) -> None:
    """
    登録していない場所, 相対パス, 保存場所の外を指す識別子では何も
    つながらないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    empty = {"remove": [], "keep": [], "busy": None}
    for body in (
        {"problem_id": "p1", "projects": [str(tmp_path / "none")]},
        {"problem_id": "p1", "projects": ["relative"]},
        {"problem_id": "../p1", "projects": []},
    ):
        counted = client.post("/api/problems/owned", json=body)
        assert counted.json() == empty
        deleted = client.post("/api/problems/owned/delete", json=body)
        assert deleted.json() == empty


def test_owned_shared(
    client: TestClient, project_dir: Path, pathfinder_home: Path
) -> None:
    """
    ほかの問題も記録した場所の物は消さずに, 理由と一緒に残る物として
    返すことを確かめる関数. 同じ問題のほかの段の記録は共有と見ない

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        学習のプロジェクトのフォルダ
    pathfinder_home: Path
        ML-Pathfinder の保存場所

    Returns
    ----------
    None
    """
    write_problem(pathfinder_home, "p1", {
        "format_version": 3, "name": "傘",
        "project": {"path": str(project_dir)}
    }, 1_000)
    write_problem(pathfinder_home, "p2", {
        "format_version": 3, "name": "傘のコピー",
        "project": {"path": str(project_dir)}
    }, 2_000)
    project_id = register(client, project_dir)
    paths = fill_records(client, project_id)

    kept = [
        {"label": item["label"], "count": 1, "reason": SHARED_REASON}
        for item in ALL_ONE
    ]
    counted = client.post("/api/problems/owned", json=owned_body(project_dir))
    assert counted.json() == {"remove": [], "keep": kept, "busy": None}
    deleted = client.post(
        "/api/problems/owned/delete", json=owned_body(project_dir)
    )
    assert deleted.status_code == 200
    assert deleted.json() == counted.json()
    assert all(path.exists() for path in paths.values())
    assert [item["id"] for item in client.get("/api/projects").json()] == [
        project_id
    ]

    # もう 1 つの問題を消した後は, 残った問題だけのもの
    (pathfinder_home / "problems" / "p2" / "problem.yaml").unlink()
    counted = client.post("/api/problems/owned", json=owned_body(project_dir))
    assert counted.json()["remove"] == ALL_ONE


def test_owned_busy(
    client: TestClient, project_dir: Path, pathfinder_home: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    学習のジョブ, 候補のまとまり, 環境のジョブが途中なら, 数える API は
    理由を返し, 消す API は 409 で何も消さないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        学習のプロジェクトのフォルダ
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    monkeypatch: pytest.MonkeyPatch
        環境のジョブの状態の差し替え

    Returns
    ----------
    None
    """
    write_problem(pathfinder_home, "p1", {
        "format_version": 3, "name": "傘",
        "project": {"path": str(project_dir)}
    }, 1_000)
    (project_dir / "train.py").write_text(SLEEP_TRAIN)
    project_id = register(client, project_dir)
    paths = fill_records(client, project_id)
    state = api_app(client).state
    body = owned_body(project_dir)

    def refused(reason: str) -> None:
        # 数える API は理由を返し, 消す API は 409 で何も消さない
        counted = client.post("/api/problems/owned", json=body).json()
        assert counted["busy"] == reason
        deleted = client.post("/api/problems/owned/delete", json=body)
        assert deleted.status_code == 409
        assert deleted.json()["detail"] == reason
        assert all(path.exists() for path in paths.values())
        assert client.get(f"/api/projects/{project_id}").status_code == 200

    # 学習のジョブが実行中
    job = client.post(
        f"/api/projects/{project_id}/jobs",
        json={"script": "train.py", "config_text": "{}\n"}
    ).json()
    wait_started(project_dir / "started")
    refused(JOB_BUSY)
    client.post(f"/api/jobs/{job['id']}/stop", json={"force": True})
    wait_for(client, job["id"], "status", "finished")

    # 候補のまとまりを進めている途中
    batch = state.batches.create(project_id, "train.py", None, [(
        BatchCandidate(path="models/a.yaml", name="a", sha256="0" * 64),
        "{}\n"
    )])
    refused(BATCH_BUSY)
    state.batches.stop(batch.id, lambda job_id: None)

    # 環境のジョブが動いている
    monkeypatch.setattr(
        state.environments, "running", lambda project_id: True
    )
    refused(ENVIRONMENT_BUSY)
    monkeypatch.undo()

    # 途中の処理が無くなれば消せる
    deleted = client.post("/api/problems/owned/delete", json=body)
    assert deleted.status_code == 200
    assert client.get(f"/api/projects/{project_id}").status_code == 404
