import hashlib
import os
import sys
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote

import ml_quest
import pytest
import yaml
from fastapi.testclient import TestClient
from test_chain_verdicts import UNCLEAR_COPY, write_result, write_umbrella
from test_evaluation_summary import write_evaluation

from test_api import register

# 問題の識別子 (12 桁の 16 進)
NAME = "0123456789ab"

# 一覧の確認に使う, 別の段階の保存場所
URL = "/api/progress"


def sha(text: str) -> str:
    """
    文字の sha256 を返す関数

    Parameters
    ----------
    text: str
        文字

    Returns
    ----------
    digest: str
        16 進の sha256
    """
    digest = hashlib.sha256(text.encode()).hexdigest()

    return digest


def put_problem(
    home: Path, project: Optional[Path], name: str = NAME,
    extra: Optional[dict[str, Any]] = None
) -> Path:
    """
    保存場所に問題の設定を書く関数

    Parameters
    ----------
    home: Path
        ML-Pathfinder の保存場所
    project: Optional[Path]
        記録する学習のプロジェクト (None なら記録しない)
    name: str = NAME
        識別子
    extra: Optional[dict[str, Any]] = None
        足す項目

    Returns
    ----------
    path: Path
        problem.yaml
    """
    body: dict[str, Any] = {"format_version": 2, "name": "課題"}
    if project is not None:
        body["project"] = {"path": str(project)}
    body.update(extra or {})
    path = home / "problems" / name / "problem.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(body, allow_unicode=True))

    return path


def set_config(project: Path, text: str) -> None:
    """
    default の config を書き換える関数

    Parameters
    ----------
    project: Path
        プロジェクト
    text: str
        config の文 (experiment の項目は残す)

    Returns
    ----------
    None
    """
    (project / "configs" / "default" / "train.yaml").write_text(
        "experiment:\n  name: demo\n  output_dir: outputs\n" + text
    )


def make_dataset(project: Path, text: str = "a") -> Path:
    """
    データセットのディレクトリを作る関数

    Parameters
    ----------
    project: Path
        プロジェクト
    text: str = "a"
        dataset.yaml の中身

    Returns
    ----------
    path: Path
        データセットのディレクトリ
    """
    path = project / "dataset"
    path.mkdir(exist_ok=True)
    (path / "dataset.yaml").write_text(text)

    return path


def finish(
    run_dir: Path, status: str = "completed",
    model: Optional[str] = None, dataset: Optional[str] = None
) -> None:
    """
    実験に run.json と source.yaml を書く関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    status: str = "completed"
        run.json の状態
    model: Optional[str] = None
        source.yaml のモデルの定義の sha256
    dataset: Optional[str] = None
        source.yaml のデータセットの sha256

    Returns
    ----------
    None
    """
    (run_dir / "run.json").write_text(
        f'{{"format_version": 1, "status": "{status}"}}'
    )
    source: dict[str, Any] = {"script": "train.py"}
    if model is not None:
        source["model_spec"] = {
            "path": "m.yaml", "status": "copied", "sha256": model
        }
    if dataset is not None:
        source["dataset"] = {
            "path": "dataset", "status": "hashed", "sha256": dataset
        }
    (run_dir / "source.yaml").write_text(yaml.safe_dump(source))


@pytest.fixture
def project(project_dir: Path) -> Path:
    """
    実験が完了していない状態のプロジェクト

    Parameters
    ----------
    project_dir: Path
        2 つの実験を持つプロジェクト

    Returns
    ----------
    project: Path
        run.json の無い (完了と数えない) プロジェクト
    """
    return project_dir


def get(
    client: TestClient, name: str = NAME
) -> dict[str, Any]:
    """
    進みを読む関数

    Parameters
    ----------
    client: TestClient
        クライアント
    name: str = NAME
        識別子

    Returns
    ----------
    body: dict[str, Any]
        応答の JSON
    """
    response = client.get(URL, params={"problem": name})
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()

    return body


def test_skip(
    client: TestClient, project: Path, pathfinder_home: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    train の要否が偽なら, 前提が足りなくても skip を返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    project: Path
        プロジェクト
    pathfinder_home: Path
        保存場所
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    None
    """
    put_problem(pathfinder_home, None)
    needs = {
        "data": {"needed": True}, "model": {"needed": True},
        "train": {"needed": False}
    }
    monkeypatch.setattr(ml_quest, "stage_needs", lambda problem: needs)
    body = get(client)
    assert body["state"] == "skip" and body["back"] is None
    assert body["next"] is None
    assert body["summary"] == "この問題では学習・評価の段階は不要です。"

    # 要らない理由の文があれば, その文を出す (合うテンプレートの無い問題)
    reason = "コードを自分で用意する問題なので、必要ありません。"
    needs["train"] = {"needed": False, "reason": reason}
    assert get(client)["summary"] == reason

    # 要否を読めない問題 (ValueError) は 422 の固定の文
    def fail(problem: dict[str, Any]) -> dict[str, Any]:
        raise ValueError("読めない")

    monkeypatch.setattr(ml_quest, "stage_needs", fail)
    response = client.get(URL, params={"problem": NAME})
    assert response.status_code == 422
    assert "読めない" not in response.text


def test_blocked(
    client: TestClient, project: Path, pathfinder_home: Path,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    blocked の各条件と back (最も前の段階) を確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    project: Path
        プロジェクト
    pathfinder_home: Path
        保存場所
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    None
    """
    # 記録が無い, 記録の場所にプロジェクトが無い
    put_problem(pathfinder_home, None)
    body = get(client)
    assert (body["state"], body["back"]) == ("blocked", "problem")
    assert body["next"] is None
    put_problem(pathfinder_home, tmp_path / "none")
    assert get(client)["back"] == "problem"
    put_problem(pathfinder_home, project)
    assert get(client)["state"] == "none"

    # データセット (書いていなければ止めない)
    set_config(project, "data:\n  dataset: dataset\n")
    body = get(client)
    assert (body["state"], body["back"]) == ("blocked", "data")
    make_dataset(project)
    assert get(client)["state"] == "none"

    # モデルの定義. 仮のモデルの目印があれば止めない
    set_config(project, "model:\n  spec: models/a.yaml\n")
    body = get(client)
    assert (body["state"], body["back"]) == ("blocked", "model")
    set_config(
        project, "model:\n  spec: models/a.yaml\n  placeholder: true\n"
    )
    assert get(client)["state"] == "none"
    set_config(project, "model:\n  spec: ''\n  placeholder: true\n")
    assert get(client)["state"] == "none"

    # 両方足りなければ最も前の段階
    set_config(
        project,
        "data:\n  dataset: nothing\nmodel:\n  spec: models/a.yaml\n"
    )
    assert get(client)["back"] == "data"

    # 要らない段階の物は, config に場所を書いていても前提にしない
    needs = {
        "data": {"needed": False}, "model": {"needed": True},
        "train": {"needed": True}
    }
    monkeypatch.setattr(ml_quest, "stage_needs", lambda problem: needs)
    assert get(client)["back"] == "model"
    needs["model"] = {"needed": False}
    assert get(client)["state"] == "none"


def test_running(
    client: TestClient, project: Path, pathfinder_home: Path
) -> None:
    """
    登録したプロジェクトのジョブが実行中なら running を返すことを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    project: Path
        プロジェクト
    pathfinder_home: Path
        保存場所

    Returns
    ----------
    None
    """
    from ml_dashboard.core.jobs import Job, now_iso

    from conftest import api_app

    put_problem(pathfinder_home, project)
    project_id = register(client, project)
    manager = api_app(client).state.jobs
    job = Job(
        id="a" * 12, project_id=project_id, script="train.py",
        config="c.yaml", created_at=now_iso(), pid=os.getpid(),
        status="running", return_code=None, run_id=None,
        finished_at=None, stop_requested=False
    )
    job_id = manager.create()
    job.id = job_id
    manager.save(job)
    body = get(client)
    assert body["state"] == "running" and body["next"] is None
    job.status = "finished"
    manager.save(job)
    assert get(client)["state"] == "none"

    # プロセスが死んだのに running のまま残った記録は動いていない物と
    # して扱い, 実験の状態 (完了が無ければ none) で決める
    job.pid = 2**22 + 12345
    manager.save(job)
    assert get(client)["state"] == "none"

    # 動いたまま残った記録があっても, 読むだけで job.json を書かない
    job.pid = os.getpid()
    job.status = "running"
    manager.save(job)
    files = list(manager.jobs_dir.rglob("*"))
    before = {str(item): item.stat().st_mtime_ns for item in files}
    get(client)
    after = {
        str(item): item.stat().st_mtime_ns
        for item in manager.jobs_dir.rglob("*")
    }
    assert before == after


def test_environment_running(
    client: TestClient, project: Path, pathfinder_home: Path
) -> None:
    """
    学習に使う環境を作るジョブが動いている間は, 学習のジョブと同じ形で
    running を返し, 失敗か中断で終わった後は今までどおり次の 1 手を返す
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    project: Path
        プロジェクト
    pathfinder_home: Path
        保存場所

    Returns
    ----------
    None
    """
    from ml_dashboard.core.jobs import now_iso
    from ml_dashboard.core.models import EnvironmentJob

    from conftest import api_app

    put_problem(pathfinder_home, project)
    project_id = register(client, project)
    environments = api_app(client).state.environments
    waiting = get(client)["next"]
    assert waiting["detail"] == (
        "学習に使う環境がまだありません。"
        "この PC で学習する場合は、「学習を開始」で環境を作ってから始めます。"
    )

    # 起動の画面の「学習を開始」から始めた環境のジョブが動いている間は,
    # 学習のジョブと同じ形の running で, 終わると学習が始まると伝える
    environments.starting.add(project_id)
    job = EnvironmentJob(
        project_id=project_id, status="running", started_at=now_iso(),
        then_kind="job"
    )
    environments.save(job)
    body = get(client)
    assert body == {
        "state": "running",
        "summary": "学習に使う環境を作っています。"
        "終わると学習が始まります。",
        "back": None, "next": None
    }

    # 成功で記録した後, 預かった学習を起動し終えるまでも同じ (この間に
    # バーが「学習を開始」に戻ると, 同じ学習が 2 つ動くため)
    job.status = "succeeded"
    job.finished_at = now_iso()
    job.return_code = 0
    environments.save(job)
    assert get(client) == body
    job.status = "running"
    job.finished_at = job.return_code = None

    # 学習を起動しない環境のジョブ (足りないものを入れるだけ) と, 記録を
    # 書く前の確認の間は, 終わった後に始められると伝える
    job.then_kind = None
    environments.save(job)
    alone = {
        "state": "running",
        "summary": "学習に使う環境を整えています。"
        "終わると学習を始められます。",
        "back": None, "next": None
    }
    assert get(client) == alone
    (environments.job_dir(project_id) / "job.json").unlink()
    assert get(client) == alone

    # 失敗して終わったジョブは running にせず, 今までの次の 1 手のまま
    environments.starting.discard(project_id)
    job.status = "failed"
    job.finished_at = now_iso()
    job.return_code = 1
    job.then_kind = "job"
    environments.save(job)
    body = get(client)
    assert body["state"] == "none" and body["next"] == waiting

    # 動かしたスレッドが居ない running の記録 (中断) も同じ
    job.status = "running"
    job.finished_at = job.return_code = None
    environments.save(job)
    body = get(client)
    assert body["state"] == "none" and body["next"] == waiting


def test_done_stale(
    client: TestClient, project: Path, pathfinder_home: Path
) -> None:
    """
    none, done, stale (定義, データセット, 両方), 目印が無い実験を確かめる
    関数

    Parameters
    ----------
    client: TestClient
        クライアント
    project: Path
        プロジェクト
    pathfinder_home: Path
        保存場所

    Returns
    ----------
    None
    """
    put_problem(pathfinder_home, project)
    set_config(
        project, "data:\n  dataset: dataset\nmodel:\n  spec: m.yaml\n"
    )
    make_dataset(project, "a")
    (project / "m.yaml").write_text("m1")
    assert get(client)["state"] == "none"

    # 完了していない新しい実験は数えず, 目印の無い完了は新しさ不明
    old = project / "outputs" / "demo" / "2026-11-08" / "10-00-00"
    finish(old)
    body = get(client)
    assert body["state"] == "done" and "分かりません" in body["summary"]

    # 目印が同じなら done (新しさは分かる)
    finish(old, model=sha("m1"), dataset=sha("a"))
    body = get(client)
    assert body["state"] == "done" and "分かりません" not in body["summary"]

    # 失敗した新しい実験は数えない
    finish(project / "outputs" / "demo" / "2026-11-08" / "11-00-00", "failed")
    assert get(client)["state"] == "done"

    # モデルの定義だけ, データセットだけ, 両方が変わる
    (project / "m.yaml").write_text("m2")
    body = get(client)
    assert (body["state"], body["back"]) == ("stale", "model")
    make_dataset(project, "b")
    body = get(client)
    assert (body["state"], body["back"]) == ("stale", "data")
    (project / "m.yaml").write_text("m1")
    assert get(client)["back"] == "data"

    # データセットの欄が無い実験は, データセットが変わっても古いと出さない
    finish(old, model=sha("m1"))
    body = get(client)
    assert body["state"] == "done" and "データセット" in body["summary"]
    (project / "m.yaml").write_text("m2")
    assert get(client)["back"] == "model"

    # hashed でない目印は比べない
    finish(old)
    source = yaml.safe_load((old / "source.yaml").read_text())
    source["dataset"] = {"path": "dataset", "status": "missing"}
    (old / "source.yaml").write_text(yaml.safe_dump(source))
    assert get(client)["state"] == "done"


def test_done_by_older_run(
    client: TestClient, project: Path, pathfinder_home: Path
) -> None:
    """
    前の実験のコピーから前の定義で学習し直しても, 今の定義とデータセットで
    完了した実験があれば done で, どの実験も合わなければ最も新しい実験で
    戻る段階を決めて stale になることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    project: Path
        プロジェクト
    pathfinder_home: Path
        保存場所

    Returns
    ----------
    None
    """
    from conftest import write_run

    put_problem(pathfinder_home, project)
    set_config(
        project, "data:\n  dataset: dataset\nmodel:\n  spec: m.yaml\n"
    )
    make_dataset(project, "a")
    (project / "m.yaml").write_text("m2")
    day = project / "outputs" / "demo" / "2026-11-08"

    # 今の定義で学習した後に, 前の実験のコピー (前の定義) から学習し直す
    current = day / "10-00-00"
    finish(current, model=sha("m2"), dataset=sha("a"))
    copied = day / "11-00-00"
    finish(copied, model=sha("m1"), dataset=sha("a"))
    body = get(client)
    assert body["state"] == "done" and "分かりません" not in body["summary"]

    # 前の定義に戻せば, 最も新しい実験が合うので done のまま
    (project / "m.yaml").write_text("m1")
    assert get(client)["state"] == "done"

    # どの実験とも違う定義なら, 最も新しい実験の比べで stale
    (project / "m.yaml").write_text("m3")
    body = get(client)
    assert (body["state"], body["back"]) == ("stale", "model")

    # データセットも変われば戻る段階は data
    (project / "m.yaml").write_text("m2")
    make_dataset(project, "b")
    body = get(client)
    assert (body["state"], body["back"]) == ("stale", "data")

    # 合わない実験の他に目印の無い実験があれば, 新しさ不明の done
    write_run(project, "09-00-00")
    finish(day / "09-00-00")
    body = get(client)
    assert body["state"] == "done" and "分かりません" in body["summary"]


def test_next(
    client: TestClient, project: Path, pathfinder_home: Path
) -> None:
    """
    none と stale の次の 1 手 (登録, 環境, 起動, 学習し直し) と, done の
    null を確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    project: Path
        プロジェクト
    pathfinder_home: Path
        保存場所

    Returns
    ----------
    None
    """
    put_problem(pathfinder_home, project)
    set_config(
        project, "data:\n  dataset: dataset\nmodel:\n  spec: m.yaml\n"
    )
    make_dataset(project, "a")
    (project / "m.yaml").write_text("m1")

    # 登録していなければ, 段階を開いたときに登録して起動の画面へ移る
    body = get(client)
    assert body["state"] == "none"
    assert body["next"] == {
        "label": "学習を開始",
        "detail": "開くと学習のプロジェクトを登録し、"
        "学習を始める画面へ移ります。",
        "path": None
    }

    # 登録したが入れる先の環境が無ければ, 起動の画面の「学習を開始」が作る
    project_id = register(client, project)
    launch = f"/projects/{project_id}/launch"
    step = get(client)["next"]
    assert (step["label"], step["path"]) == ("学習を開始", launch)
    assert step["detail"] == (
        "学習に使う環境がまだありません。"
        "この PC で学習する場合は、「学習を開始」で環境を作ってから始めます。"
    )
    assert ".venv" not in step["detail"]

    # 環境があれば起動の画面
    python = project / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("")
    step = get(client)["next"]
    assert (step["label"], step["path"]) == ("学習を開始", launch)

    # 完了した実験が新しければ次の 1 手は無い
    old = project / "outputs" / "demo" / "2026-11-08" / "10-00-00"
    finish(old, model=sha("m1"), dataset=sha("a"))
    body = get(client)
    assert body["state"] == "done" and body["next"] is None

    # 古ければ同じ起動の画面で学習し直す (理由は変わった物)
    (project / "m.yaml").write_text("m2")
    step = get(client)["next"]
    assert (step["label"], step["path"]) == ("学習を開始", launch)
    assert "モデルの定義" in step["detail"]
    make_dataset(project, "b")
    step = get(client)["next"]
    assert (step["label"], step["path"]) == ("学習を開始", launch)
    assert "データセット" in step["detail"]

    # 環境が無くなれば, 学習し直すときに作る
    python.unlink()
    step = get(client)["next"]
    assert (step["label"], step["path"]) == ("学習を開始", launch)
    assert "環境を作って" in step["detail"]


def test_next_red_verdict(
    client: TestClient, project: Path, pathfinder_home: Path
) -> None:
    """
    完了した最新の実験の判定が赤なら, state は done のまま次の 1 手で
    直し方を見せ, 黄と判定できない場合は null のままにすることを確かめる
    関数

    Parameters
    ----------
    client: TestClient
        クライアント
    project: Path
        プロジェクト
    pathfinder_home: Path
        保存場所

    Returns
    ----------
    None
    """
    put_problem(pathfinder_home, project)
    run_id = "demo/2026-11-08/10-00-00"
    run_dir = project / "outputs" / run_id
    finish(run_dir)

    # 判定できない (数の記録が無い) なら次の 1 手は無い
    body = get(client)
    assert body["state"] == "done" and body["next"] is None

    # 赤で登録していなければ, 開くと登録して実験の画面へ移る
    write_evaluation(
        run_dir, "trivial_test",
        [{"rows": 12, "correct": 5, "trivial_correct": 9}]
    )
    body = get(client)
    assert body["state"] == "done"
    assert body["next"]["label"] == "直し方を見る"
    assert body["next"]["path"] is None
    assert "開くと学習のプロジェクトを登録します" in body["next"]["detail"]

    # 登録していれば実験の画面で直し方を見る
    project_id = register(client, project)
    body = get(client)
    assert body["state"] == "done"
    assert body["next"] == {
        "label": "直し方を見る",
        "detail": "最新の学習が比べる相手を明らかに下回りました。"
        "直し方を確認してから進みます。",
        "path": f"/projects/{project_id}/runs/{run_id}"
    }

    # 黄なら次の 1 手は無い
    write_evaluation(
        run_dir, "trivial_test",
        [{"rows": 12, "correct": 8, "trivial_correct": 9}]
    )
    assert get(client)["next"] is None


def test_next_chain_verdict(
    client: TestClient, project: Path, pathfinder_home: Path,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    段に分けた問題の最後の段の実験は, 推論の段階が数えた段をつないだ判定の
    コピーがあれば, その色 (判定のカードの見出しと同じ色) で直し方を見せるか
    を決めることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    project: Path
        プロジェクト
    pathfinder_home: Path
        保存場所
    tmp_path: Path
        元の問題の設定と推論の段階の保存場所を置くディレクトリ
    monkeypatch: pytest.MonkeyPatch
        推論の段階の保存場所の環境変数を替える

    Returns
    ----------
    None
    """
    home = tmp_path / "provide"
    monkeypatch.setenv("ML_PROVIDE_HOME", str(home))
    put_problem(pathfinder_home, project)
    run_id = "demo/2026-11-08/10-00-00"
    run_dir = project / "outputs" / run_id
    finish(run_dir)
    register(client, project)
    write_umbrella(run_dir, tmp_path / "problems", "傘")

    # この段だけの判定が赤でも, 段をつないだ判定が緑なら止めない
    write_evaluation(
        run_dir, "trivial_test",
        [{"rows": 12, "correct": 5, "trivial_correct": 9}]
    )
    assert get(client)["next"]["label"] == "直し方を見る"
    write_result(home / "results", "a-good", "2026-12-11T10:00:00+09:00", {
        **UNCLEAR_COPY, "level": "good", "verdict": "reliable",
        "label": "当てになる", "heading": "当てにできる理由",
    })
    assert get(client)["next"] is None

    # この段だけの判定が黄でも, 段をつないだ判定が赤なら直し方を見せる
    write_evaluation(
        run_dir, "trivial_test",
        [{"rows": 12, "correct": 8, "trivial_correct": 9}]
    )
    write_result(home / "results", "b-bad", "2026-12-12T10:00:00+09:00", {
        **UNCLEAR_COPY, "level": "bad", "verdict": "unreliable",
        "label": "当てにならない", "heading": "なぜ当てにできないか",
    })
    assert get(client)["next"]["label"] == "直し方を見る"

    # 一番新しい結果にコピーが無ければ, この段だけの判定 (黄) で決める
    write_result(home / "results", "c-plain", "2026-12-13T10:00:00+09:00",
                 None)
    assert get(client)["next"] is None


def test_next_failed_job(
    client: TestClient, project: Path, pathfinder_home: Path
) -> None:
    """
    最も新しいジョブが失敗していれば, 状態を変えずに次の 1 手をその実験
    かジョブの画面へ向け, 失敗の後に直していれば起動の画面に戻すことを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    project: Path
        プロジェクト
    pathfinder_home: Path
        保存場所

    Returns
    ----------
    None
    """
    from ml_dashboard.core.jobs import Job

    from conftest import api_app

    put_problem(pathfinder_home, project)
    set_config(
        project, "data:\n  dataset: dataset\nmodel:\n  spec: m.yaml\n"
    )
    make_dataset(project, "a")
    (project / "m.yaml").write_text("m1")
    project_id = register(client, project)
    python = project / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("")
    manager = api_app(client).state.jobs
    launch = f"/projects/{project_id}/launch"
    lead = "前の学習が失敗しました。"
    # ファイルを書いた後に終わったジョブ (直していない失敗)
    ended = "2200-01-01T00:00:00+09:00"

    def add(
        created_at: str, return_code: Optional[int],
        run_id: Optional[str] = None, stop_requested: bool = False,
        finished_at: str = ended, job_id: Optional[str] = None
    ) -> str:
        job = Job(
            id=job_id or manager.create(), project_id=project_id,
            script="train.py", config="c.yaml", created_at=created_at,
            pid=None, status="finished", return_code=return_code,
            run_id=run_id, finished_at=finished_at,
            stop_requested=stop_requested
        )
        if job_id is not None:
            manager.job_dir(job_id).mkdir(parents=True, exist_ok=True)
        manager.save(job)
        return job.id

    # 実験の前に止まった (実験が無い) なら, ジョブの画面とその出力の文
    failed = add("2026-11-08T10:00:00+09:00", 1)
    body = get(client)
    assert body["state"] == "none"
    assert body["next"] == {
        "label": "失敗した学習を確認する",
        "detail": lead
        + "ジョブの出力でエラーを確認してから、学習し直します。",
        "path": f"/jobs/{failed}",
    }

    # 実験があれば, その実験の画面と実験の記録の文 (時刻は時差を読んで
    # 比べる. 同じ時刻の 09:00 は 10:00+09:00 の後)
    finish(
        project / "outputs" / "demo" / "2026-11-08" / "11-00-00", "failed",
        model=sha("m1"), dataset=sha("a")
    )
    add("2026-11-08T02:00:00+00:00", 2, run_id="demo/2026-11-08/11-00-00")
    step = get(client)["next"]
    assert step["path"] == (
        f"/projects/{project_id}/runs/demo/2026-11-08/11-00-00"
    )
    assert step["detail"] == (
        lead + "実験の記録でエラーを確認してから、学習し直します。"
    )

    # 失敗の後にモデルの定義かデータセットが変わっていれば (直した),
    # 失敗を案内せずに起動の画面
    (project / "m.yaml").write_text("m2")
    step = get(client)["next"]
    assert (step["label"], step["path"]) == ("学習を開始", launch)
    (project / "m.yaml").write_text("m1")
    make_dataset(project, "b")
    assert get(client)["next"]["path"] == launch
    make_dataset(project, "a")
    assert get(client)["next"]["label"] == "失敗した学習を確認する"

    # ユーザーが中断した物は失敗に数えない
    add("2026-11-08T12:00:00+09:00", -2, stop_requested=True)
    step = get(client)["next"]
    assert (step["label"], step["path"]) == ("学習を開始", launch)

    # 実験の無い失敗の後に config かファイルを書き換えていれば直した物
    early = "2026-11-08T13:00:00+09:00"
    add(early, 1, finished_at=early)
    step = get(client)["next"]
    assert (step["label"], step["path"]) == ("学習を開始", launch)
    late = add("2026-11-08T14:00:00+09:00", 1)
    assert get(client)["next"]["path"] == f"/jobs/{late}"
    future = 7289654400  # 2201-01-01 (終わった時刻より後)
    config = project / "configs" / "default" / "train.yaml"
    os.utime(config, (future, future))
    assert get(client)["next"]["path"] == launch
    os.utime(config, (0, 0))

    # 同じ起動の時刻なら, 終わった時刻, 次に ID の新しい物
    same = "2026-11-08T15:00:00+09:00"
    add(same, 0, finished_at="2200-01-01T01:00:00+09:00", job_id="b" * 12)
    add(same, 1, finished_at=ended, job_id="c" * 12)
    assert get(client)["next"]["path"] == launch
    add(same, 1, finished_at="2200-01-01T01:00:00+09:00", job_id="d" * 12)
    assert get(client)["next"]["path"] == f"/jobs/{'d' * 12}"

    # 読めない時刻のジョブは最も古い物とし, 最も新しいジョブが成功して
    # いれば前の失敗は案内しない
    add("いつか", 1)
    add("2026-11-08T16:00:00+09:00", 0)
    step = get(client)["next"]
    assert (step["label"], step["path"]) == ("学習を開始", launch)


def test_next_failed_memory(
    client: TestClient, project: Path, pathfinder_home: Path
) -> None:
    """
    最も新しいジョブの実験がメモリ不足か強制終了で止まっていれば, 次の
    1 手の文に理由と下げるバッチサイズを書くことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    project: Path
        プロジェクト
    pathfinder_home: Path
        保存場所

    Returns
    ----------
    None
    """
    from ml_dashboard.core.jobs import Job

    from conftest import api_app

    put_problem(pathfinder_home, project)
    project_id = register(client, project)
    python = project / ".venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("")
    manager = api_app(client).state.jobs
    run_dir = project / "outputs" / "demo" / "2026-11-08" / "11-00-00"
    finish(run_dir, "failed")

    def add(created_at: str, return_code: int, output: str = "") -> None:
        job = Job(
            id=manager.create(), project_id=project_id, script="train.py",
            config="c.yaml", created_at=created_at, pid=None,
            status="finished", return_code=return_code,
            run_id="demo/2026-11-08/11-00-00",
            finished_at="2200-01-01T00:00:00+09:00", stop_requested=False
        )
        manager.save(job)
        (manager.job_dir(job.id) / "output.log").write_text(output)

    def detail() -> str:
        step = get(client)["next"]
        assert step["label"] == "失敗した学習を確認する"
        assert step["path"] == (
            f"/projects/{project_id}/runs/demo/2026-11-08/11-00-00"
        )
        text: str = step["detail"]
        return text

    # 実験のエラーが CUDA のメモリ不足なら, 今の値の半分
    (run_dir / "run.json").write_text(
        '{"format_version": 1, "status": "failed", "error": '
        '"OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB"}'
    )
    (run_dir / "config.yaml").write_text("data:\n  batch_size: 32\n")
    add("2026-11-08T10:00:00+09:00", 1)
    assert detail() == (
        "メモリ不足で止まりました。"
        "バッチサイズを 32 から 16 に下げてください。"
    )

    # 値が 1 なら下げられないので, モデルを小さくする
    (run_dir / "config.yaml").write_text("data:\n  batch_size: 1\n")
    assert detail() == (
        "メモリ不足で止まりました。バッチサイズは 1 なので、"
        "モデルを小さくしてください。"
    )

    # data.batch_size の無いスクリプトは, 学習の設定の中身で書く
    (run_dir / "config.yaml").write_text("trainer:\n  epochs: 3\n")
    assert detail() == (
        "メモリ不足で止まりました。学習の設定の中身で、"
        "バッチサイズにあたる値を下げてください。"
    )

    # 実験のエラーが無く OS に止められた (終了コード -9) なら, 強制終了
    (run_dir / "config.yaml").write_text("data:\n  batch_size: 7\n")
    finish(run_dir, "running")
    add("2026-11-08T11:00:00+09:00", -9, output="epoch 3\n")
    assert detail() == (
        "メモリ不足で OS に強制終了されたかもしれません。"
        "バッチサイズを 3 に下げてください。"
    )

    # 出力の末尾のメモリ不足の文 (MPS) でも見分ける
    add(
        "2026-11-08T12:00:00+09:00", 1,
        output="RuntimeError: MPS backend out of memory (MPS allocated)\n"
    )
    assert detail().startswith("メモリ不足で止まりました。")

    # ほかの原因なら, 今まで通りの文
    add(
        "2026-11-08T13:00:00+09:00", 1,
        output='KeyError: "[\'rain\'] not in index"\n'
    )
    assert detail() == (
        "前の学習が失敗しました。"
        "実験の記録でエラーを確認してから、学習し直します。"
    )


def test_next_other_environment(
    client: TestClient, project: Path, pathfinder_home: Path,
    tmp_path: Path
) -> None:
    """
    ユーザーが選んだ別の環境 (プロジェクトの .venv でない) は, 環境を作る
    手を出さずに学習を開始する手を返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    project: Path
        プロジェクト
    pathfinder_home: Path
        保存場所
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    put_problem(pathfinder_home, project)

    # プロジェクトの外の Python を選んで登録する
    other = tmp_path / "other" / "bin" / "python"
    other.parent.mkdir(parents=True)
    other.write_text("")
    other.chmod(0o755)
    response = client.post(
        "/api/projects", json={"path": str(project), "python": str(other)}
    )
    assert response.status_code == 201, response.text
    project_id = response.json()["id"]
    assert not (project / ".venv").exists()
    step = get(client)["next"]
    assert (step["label"], step["path"]) == (
        "学習を開始", f"/projects/{project_id}/launch"
    )

    # 選んだ環境が無くなっても, 画面から作れないので作る手は出さない
    other.unlink()
    step = get(client)["next"]
    assert (step["label"], step["path"]) == (
        "学習を開始", f"/projects/{project_id}/launch"
    )


@pytest.mark.parametrize("name", [
    "nothing000000", "0123456789", "0123456789ABC", "0123456789abc", "..",
    "../0123456789ab", "0123456789a/",
])
def test_not_found(
    client: TestClient, pathfinder_home: Path, project: Path, name: str
) -> None:
    """
    保存場所に無い, 形の違う識別子が 404 になることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        保存場所
    project: Path
        プロジェクト
    name: str
        識別子

    Returns
    ----------
    None
    """
    put_problem(pathfinder_home, project)
    response = client.get(URL, params={"problem": name})
    assert response.status_code == 404


def test_not_found_kinds(
    client: TestClient, pathfinder_home: Path, project: Path, tmp_path: Path
) -> None:
    """
    problem.yaml がリンクか, 保存場所の外へのリンクのディレクトリは 404 に
    なることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        保存場所
    project: Path
        プロジェクト
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    real = put_problem(pathfinder_home, project, "aaaaaaaaaaaa")
    link = pathfinder_home / "problems" / NAME
    link.mkdir()
    (link / "problem.yaml").symlink_to(real)
    assert client.get(URL, params={"problem": NAME}).status_code == 404
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "problem.yaml").write_text("format_version: 2\n")
    (pathfinder_home / "problems" / "bbbbbbbbbbbb").symlink_to(outside)
    assert client.get(
        URL, params={"problem": "bbbbbbbbbbbb"}
    ).status_code == 404


@pytest.mark.parametrize("text", ["[", "- a\n", "name: x\n", "\xff"])
def test_broken_problem(
    client: TestClient, pathfinder_home: Path, text: str
) -> None:
    """
    壊れた問題と問題でないファイルが 422 になることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        保存場所
    text: str
        problem.yaml の中身

    Returns
    ----------
    None
    """
    path = pathfinder_home / "problems" / NAME / "problem.yaml"
    path.parent.mkdir(parents=True)
    path.write_bytes(text.encode("latin-1"))
    response = client.get(URL, params={"problem": NAME})
    assert response.status_code == 422
    assert str(path) not in response.text


def test_new_version(client: TestClient, pathfinder_home: Path) -> None:
    """
    知らない新しいバージョンの問題が 422 になることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        保存場所

    Returns
    ----------
    None
    """
    put_problem(pathfinder_home, None, extra={"format_version": 99})
    assert client.get(URL, params={"problem": NAME}).status_code == 422


def test_digest_cache_recent_file(tmp_path: Path) -> None:
    """
    書き換えたばかりのファイルはキャッシュせず, 毎回求めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    from ml_dashboard.core.digest_cache import DigestCache

    cache = DigestCache()
    path = tmp_path / "a.txt"
    path.write_text("a")
    calls: list[str] = []

    def compute(target: Path) -> str:
        calls.append(target.read_text())
        return calls[-1]

    # 同じ大きさの書き換えがタイムスタンプの精度の範囲で続いても, 新しい値
    assert cache.digest(path, compute) == "a"
    path.write_text("b")
    assert cache.digest(path, compute) == "b"
    assert not cache.entries

    # 十分に古くなった後のキャッシュ (ctime は戻せないので racy_ns を 0 にする)
    cache.racy_ns = 0
    assert cache.digest(path, compute) == "b"
    assert cache.digest(path, compute) == "b"
    assert len(calls) == 3


@pytest.mark.skipif(os.geteuid() == 0, reason="root は権限を無視する")
def test_permission(
    client: TestClient, pathfinder_home: Path, project: Path
) -> None:
    """
    読めない問題と, 調べられないデータセットが 422 になり, 理由の文に
    パスを含めないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        保存場所
    project: Path
        プロジェクト

    Returns
    ----------
    None
    """
    path = put_problem(pathfinder_home, project)
    path.chmod(0)
    try:
        response = client.get(URL, params={"problem": NAME})
        assert response.status_code == 422
        assert str(path) not in response.text
    finally:
        path.chmod(0o644)

    # データセットの場所を調べられない
    outputs = project / "locked"
    outputs.mkdir()
    set_config(project, "data:\n  dataset: locked/dataset\n")
    outputs.chmod(0)
    try:
        response = client.get(URL, params={"problem": NAME})
        assert response.status_code == 422
        assert str(project) not in response.text
    finally:
        outputs.chmod(0o755)


def test_shape_error_is_not_swallowed(
    client: TestClient, pathfinder_home: Path, project: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    形のエラー (KeyError など) を 422 にせず 500 にすることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        保存場所
    project: Path
        プロジェクト
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    None
    """
    from ml_dashboard.core import progress

    put_problem(pathfinder_home, project)

    def broken(dirs: Any) -> Any:
        raise KeyError("形")

    monkeypatch.setattr(progress, "find_run_dirs", broken)
    quiet = TestClient(client.app, raise_server_exceptions=False, headers={
        key: value for key, value in client.headers.items()
    })
    quiet.cookies.update(client.cookies)
    response = quiet.get(URL, params={"problem": NAME})
    assert response.status_code == 500


def test_get_does_not_write(
    client: TestClient, pathfinder_home: Path, project: Path
) -> None:
    """
    進みを読んでも問題の保存場所とプロジェクトのファイルを変えないことを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        保存場所
    project: Path
        プロジェクト

    Returns
    ----------
    None
    """
    put_problem(pathfinder_home, project)

    def snapshot() -> dict[str, float]:
        return {
            str(item): item.stat().st_mtime
            for base in (pathfinder_home, project) for item in base.rglob("*")
        }

    before = snapshot()
    get(client)
    assert snapshot() == before


def test_nul_record(client: TestClient, pathfinder_home: Path) -> None:
    """
    NUL を含む記録を, 記録無し (blocked, problem) にすることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        保存場所

    Returns
    ----------
    None
    """
    path = pathfinder_home / "problems" / NAME / "problem.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(
        'format_version: 2\nname: x\nproject:\n  path: "/tmp/a\\0b"\n'
    )
    body = get(client)
    assert (body["state"], body["back"]) == ("blocked", "problem")


def test_broken_config(
    client: TestClient, pathfinder_home: Path, project: Path
) -> None:
    """
    default の config を読めないプロジェクトが blocked (problem) になる
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        保存場所
    project: Path
        プロジェクト

    Returns
    ----------
    None
    """
    put_problem(pathfinder_home, project)
    (project / "configs" / "default" / "train.yaml").write_text("a: [\n")
    body = get(client)
    assert (body["state"], body["back"]) == ("blocked", "problem")


def test_found_not_importable(
    client: TestClient, pathfinder_home: Path, project: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    ML-Found を読み込めなくても, データセットのハッシュ値を求めて実験と
    比べることを確かめる関数 (進捗では ML-Found を読み込まないため)

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        保存場所
    project: Path
        プロジェクト
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    None
    """
    put_problem(pathfinder_home, project)
    set_config(project, "data:\n  dataset: dataset\n")
    make_dataset(project, "a")
    run = project / "outputs" / "demo" / "2026-11-08" / "10-00-00"
    finish(run, dataset=sha("zzz"))

    monkeypatch.setitem(sys.modules, "ml_found", None)
    body = get(client)
    assert (body["state"], body["back"]) == ("stale", "data")
    finish(run, dataset=sha("a"))
    body = get(client)
    assert body["state"] == "done" and "データセット" not in body["summary"]


def test_dataset_sha_cache(
    client: TestClient, pathfinder_home: Path, project: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    データセットのファイルを, 変わらない間は読み直さず, 書き換えると新しい値に
    なることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        保存場所
    project: Path
        プロジェクト
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    None
    """
    from ml_dashboard.core import digest_cache, progress

    # 読み込んだ回数
    original = progress.hash_file
    reads: list[Path] = []

    def counting(path: Path) -> tuple[Optional[str], Optional[str]]:
        reads.append(path)
        return original(path)

    monkeypatch.setattr(progress, "hash_file", counting)
    monkeypatch.setattr(digest_cache, "RACY_NS", 0)
    monkeypatch.setattr(progress, "DATASET_DIGESTS", progress.DigestCache())

    put_problem(pathfinder_home, project)
    set_config(project, "data:\n  dataset: table.csv\n")
    table = project / "table.csv"
    table.write_text("a")
    finish(
        project / "outputs" / "demo" / "2026-11-08" / "10-00-00",
        dataset=sha("a")
    )

    # 変わらない間は 1 回しか読み込まない
    for _ in range(3):
        assert get(client)["state"] == "done"
    assert len(reads) == 1

    # 大きさと更新の時刻が同じ書き換えでも新しい値 (古いと判定)
    before = table.stat()
    table.write_text("b")
    os.utime(table, ns=(before.st_atime_ns, before.st_mtime_ns))
    body = get(client)
    assert (body["state"], body["back"]) == ("stale", "data")
    assert len(reads) == 2

    # 元の中身に戻せば古くない
    table.write_text("a")
    assert get(client)["state"] == "done"
    assert len(reads) == 3


def test_digest_cache_limit(tmp_path: Path) -> None:
    """
    キャッシュする数が上限を超えたら, 消えたファイルと古いものを捨てることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    from ml_dashboard.core.digest_cache import DigestCache

    cache = DigestCache(limit=3)
    cache.racy_ns = 0
    paths = []
    for index in range(5):
        path = tmp_path / f"{index}.txt"
        path.write_text(str(index))
        paths.append(path)

    # 消えたファイルの分の破棄
    for path in paths[:3]:
        cache.digest(path, lambda target: target.name)
    paths[1].unlink()
    cache.digest(paths[3], lambda target: target.name)
    assert [Path(key).name for key in cache.entries] == [
        "0.txt", "2.txt", "3.txt"
    ]

    # 消えたファイルが無ければ古い順の破棄
    cache.digest(paths[4], lambda target: target.name)
    assert [Path(key).name for key in cache.entries] == [
        "2.txt", "3.txt", "4.txt"
    ]


@pytest.mark.skipif(os.geteuid() == 0, reason="root は権限を無視する")
def test_unreadable_place(
    client: TestClient, pathfinder_home: Path, project: Path
) -> None:
    """
    問題のディレクトリを読めない場合が, 404 でなく 422 になることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        保存場所
    project: Path
        プロジェクト

    Returns
    ----------
    None
    """
    path = put_problem(pathfinder_home, project)
    path.parent.chmod(0)
    try:
        response = client.get(URL, params={"problem": NAME})
        assert response.status_code == 422
        assert NAME not in response.text
    finally:
        path.parent.chmod(0o755)


def test_parts_progress(
    client: TestClient, project: Path, pathfinder_home: Path
) -> None:
    """
    段ごとの進みが, 段の順に各段の進みと同じ状態を返し, 選んだ段を返す
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    project: Path
        プロジェクト
    pathfinder_home: Path
        保存場所

    Returns
    ----------
    None
    """
    url = URL + "/parts"

    # 段が 1 つの問題は空
    put_problem(pathfinder_home, project)
    response = client.get(url, params={"problem": NAME})
    assert response.status_code == 200, response.text
    assert response.json() == {"current": None, "parts": []}

    # 1 段目だけに学習のプロジェクトを記録した 2 段の問題
    name = ml_quest.find_example("scratch", "predict", "forecasting")
    problem = ml_quest.add_part(ml_quest.example_problem(name), "判定")
    problem["ml"]["parts"][0]["project"] = {"path": str(project)}
    ml_quest.save_problem(problem, pathfinder_home / "problems" / NAME)
    response = client.get(
        url, params={"problem": NAME},
        headers={"x-ml-part": quote("判定")}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["current"] == "判定"
    assert [part["name"] for part in body["parts"]] == ["1 段目", "判定"]
    for part in body["parts"]:
        single = client.get(
            URL, params={"problem": NAME, "part": part["name"]}
        ).json()
        assert part["state"] == single["state"]
        assert part["summary"] == single["summary"]

    # 問題に無い段を選んだときは, 選んだ段を返さない
    response = client.get(
        url, params={"problem": NAME},
        headers={"x-ml-part": quote("無い段")}
    )
    assert response.status_code == 200, response.text
    assert response.json()["current"] is None

    # 名前の無い段は, 学習を始められない段として載せる
    problem["ml"]["parts"][1]["id"] = 3
    path = pathfinder_home / "problems" / NAME / "problem.yaml"
    path.write_text(yaml.safe_dump(problem, allow_unicode=True))
    body = client.get(url, params={"problem": NAME}).json()
    assert body["parts"][1]["name"] == "2 段目"
    assert body["parts"][1]["state"] == "blocked"
    assert body["parts"][1]["selectable"] is False

    # 無い問題は 404
    assert client.get(url, params={"problem": "ffffffffffff"}).status_code \
        == 404


def test_parts_progress_reads_once(
    client: TestClient, project: Path, pathfinder_home: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    段ごとの進みが, 問題の設定を 1 度だけ読み, 同じ学習のプロジェクトの
    ジョブの一覧を段の間で使い回すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    project: Path
        プロジェクト
    pathfinder_home: Path
        保存場所
    monkeypatch: pytest.MonkeyPatch
        読んだ回数を数えるための差し替え

    Returns
    ----------
    None
    """
    from ml_dashboard.api import routes

    # 2 つの段に同じ学習のプロジェクトを記録した問題
    name = ml_quest.find_example("scratch", "predict", "forecasting")
    problem = ml_quest.add_part(ml_quest.example_problem(name), "判定")
    for part in problem["ml"]["parts"]:
        part["project"] = {"path": str(project)}
    ml_quest.save_problem(problem, pathfinder_home / "problems" / NAME)

    calls = {"problem": 0, "jobs": 0}
    read, jobs = routes.read_progress_problem, routes.place_jobs

    def count_read(*args: Any, **kwargs: Any) -> Any:
        calls["problem"] += 1
        return read(*args, **kwargs)

    def count_jobs(*args: Any, **kwargs: Any) -> Any:
        calls["jobs"] += 1
        return jobs(*args, **kwargs)

    monkeypatch.setattr(routes, "read_progress_problem", count_read)
    monkeypatch.setattr(routes, "place_jobs", count_jobs)
    response = client.get(URL + "/parts", params={"problem": NAME})
    assert response.status_code == 200, response.text
    assert len(response.json()["parts"]) == 2
    assert calls == {"problem": 1, "jobs": 1}
