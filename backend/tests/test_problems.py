import os
import shutil
from pathlib import Path
from typing import Any
from urllib.parse import quote

import ml_quest as quest
import pytest
import yaml
from fastapi.testclient import TestClient
from samples import CLASSIFICATION_SAMPLE, FORECAST_SAMPLE, NO_ML_SAMPLE
from test_evaluation_summary import write_evaluation

from ml_dashboard.api import routes
from ml_dashboard.core import problems as problems_module
from ml_dashboard.core.projects import ProjectError

from conftest import write_run
from test_api import register


def write_problem(
    home: Path, key: str, body: dict[str, object], stamp: float
) -> Path:
    """
    ML-Pathfinder の保存場所の形で問題の設定を書く関数

    Parameters
    ----------
    home: Path
        ML-Pathfinder の保存場所
    key: str
        問題の設定の識別子 (ディレクトリの名前)
    body: dict[str, object]
        問題の設定
    stamp: float
        更新時刻 (並びを決めるため)

    Returns
    ----------
    path: Path
        書いた problem.yaml
    """
    path = home / "problems" / key / "problem.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(body, allow_unicode=True))
    os.utime(path, (stamp, stamp))

    return path


def test_recorded_projects(
    client: TestClient, project_dir: Path, tmp_path: Path
) -> None:
    """
    問題の設定に記録された, 今あり登録していないプロジェクトだけを, 新しい
    順に 1 件ずつ並べ, 選んで登録すると一覧から外れることを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        pytest が用意する一時ディレクトリ (ML-Pathfinder の保存場所は
        conftest の pathfinder_home で, この下の pathfinder)

    Returns
    ----------
    None
    """
    # 保存場所が無ければ空
    home = tmp_path / "pathfinder"
    url = "/api/problems/projects"
    response = client.get(url)
    assert response.status_code == 200, response.text
    assert response.json() == {
        "root": str(home.resolve() / "problems"), "projects": [],
        "skipped": [], "error": None
    }

    # 同じプロジェクトを記録した 2 つ, 消したプロジェクト, config の無い
    # 場所, 記録の無いもの, 相対パス, 読めないもの, 新しいバージョン
    other = tmp_path / "plain"
    other.mkdir()
    write_problem(home, "old", {
        "format_version": 2, "name": "古い",
        "project": {"path": str(project_dir)}
    }, 1_000)
    newer = write_problem(home, "new", {
        "format_version": 2, "name": "売上",
        "project": {"path": str(project_dir)}
    }, 2_000)
    write_problem(home, "gone", {
        "format_version": 2, "name": "消した",
        "project": {"path": str(tmp_path / "gone")}
    }, 3_000)
    write_problem(home, "plain", {
        "format_version": 2, "project": {"path": str(other)}
    }, 3_000)
    write_problem(home, "draft", {"format_version": 2, "name": "下書き"}, 0)
    write_problem(home, "relative", {
        "format_version": 2, "project": {"path": "workspace/demo_task"}
    }, 0)
    broken = home / "problems" / "broken" / "problem.yaml"
    broken.parent.mkdir()
    broken.write_text("name: [\n")
    future = write_problem(home, "future", {
        "format_version": 4, "project": {"path": str(project_dir)}
    }, 0)
    body = client.get(url).json()
    assert body["projects"] == [{
        "path": str(project_dir.resolve()), "name": "demo_task",
        "problem": "売上", "problem_path": str(newer),
        "updated_at": body["projects"][0]["updated_at"]
    }]
    assert body["projects"][0]["updated_at"]
    assert len(body["skipped"]) == 1 and "「future」" in body["skipped"][0]
    assert str(future) not in body["skipped"][0]

    # 登録すると一覧から外れる
    register(client, project_dir)
    assert client.get(url).json()["projects"] == []


def test_problem_trainings(client: TestClient, tmp_path: Path) -> None:
    """
    問題の設定ごとの学習で監視する指標と向きを ML-Quest の受け渡しから
    受け取り, 渡せないものは理由と一緒に新しい順に並べることを確かめる
    関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ (ML-Pathfinder の保存場所は
        conftest の pathfinder_home で, この下の pathfinder)

    Returns
    ----------
    None
    """
    # 保存場所が無ければ空
    home = tmp_path / "pathfinder"
    url = "/api/problems/training"
    response = client.get(url)
    assert response.status_code == 200, response.text
    assert response.json() == {
        "root": str(home.resolve() / "problems"), "problems": [],
        "error": None
    }

    # 学習する見本 (記録したプロジェクトの場所付き. リンクの場所で記録),
    # 選べなくなった学習済みのモデルをそのまま使う作り方の答えが残った古い問題,
    # 機械学習を使わない見本, 読めないもの
    (tmp_path / "own").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "own")
    project = str((tmp_path / "own").resolve())
    sales = quest.example_problem(FORECAST_SAMPLE)
    sales["project"] = {"path": str(tmp_path / "link")}
    pretrained = quest.example_problem(CLASSIFICATION_SAMPLE)
    pretrained["ml"]["parts"][0]["method"] = "pretrained"
    no_ml = quest.example_problem(NO_ML_SAMPLE)
    for key, problem, stamp in [
        ("sales", sales, 400), ("pretrained", pretrained, 300),
        ("no_ml", no_ml, 200)
    ]:
        path = home / "problems" / key / "problem.yaml"
        quest.save_problem(problem, path)
        os.utime(path, (stamp, stamp))
    broken = home / "problems" / "broken" / "problem.yaml"
    broken.parent.mkdir(parents=True)
    broken.write_text("format_version: [\n")
    os.utime(broken, (100, 100))

    # 値は ML-Quest の受け渡しと同じ (ML-Found の trainer.monitor と mode)
    result = client.get(url).json()
    problems = result["problems"]
    assert [item["problem"] for item in problems] == [
        sales["name"], pretrained["name"], no_ml["name"], "broken"
    ]
    expected = quest.handoff(sales)["training"]
    first = problems[0]
    assert (first["monitor"], first["mode"]) == (
        expected["monitor"], expected["mode"]
    )
    assert first["monitor"] and first["mode"] in ("min", "max")
    assert first["project_path"] == project
    assert first["reason"] is None
    assert first["problem_path"].endswith("sales/problem.yaml")
    assert first["updated_at"] is not None

    # 渡せないものは値が無く, 理由がある
    for item in problems[1:]:
        assert item["monitor"] is None and item["mode"] is None
    assert "選べなくなりました" in problems[1]["reason"]
    assert "後続の段階に渡せません" in problems[2]["reason"]
    assert "読めません" in problems[3]["reason"]


def test_problem_training_distance(tmp_path: Path) -> None:
    """
    学習しない距離に基づく異常スコアの問題の設定は値が無く, 学習しない理由
    を返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 表の分類の見本の列で, 異常の検知に答え直した問題 (正解の列を異常の
    # 正解の列に)
    problem = quest.example_problem(CLASSIFICATION_SAMPLE)
    part = problem["ml"]["parts"][0]
    label = part["target"]["column"]
    part.update(target={"source": "few", "kind": "anomaly"}, output="value")
    for key in ("task", "positive"):
        part.pop(key, None)
    part["anomaly"] = {
        "score": "distance", "label": label,
        "columns": problem["information"]["known"][:2], "capacity": 10
    }
    path = tmp_path / "anomaly" / "problem.yaml"
    quest.save_problem(problem, path)

    training = problems_module.training_of(path)
    assert training.monitor is None and training.mode is None
    assert training.reason is not None
    assert "距離に基づく異常スコア" in training.reason
    assert "学習済みのモデル" not in training.reason


def test_problem_training_own(tmp_path: Path) -> None:
    """
    合うテンプレートの無い問題の設定は値が無く,
    監視する指標を自分の学習のコードで
    決めるという理由を返すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    problem = quest.example_problem(CLASSIFICATION_SAMPLE)
    for key, value in {"keeps": ["representation"], "role": "own"}.items():
        problem = quest.answer(problem, f"ml.parts.0.{key}", value)
    path = tmp_path / "own" / "problem.yaml"
    quest.save_problem(problem, path)

    training = problems_module.training_of(path)
    assert training.monitor is None and training.mode is None
    assert training.reason is not None
    assert "学習のコードを自分で用意する" in training.reason
    assert "距離" not in training.reason


def test_problem_training_decided_by_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    監視する指標を書き出した学習のコードが決める問題の設定 (書いた式から組み
    立てる課題など) を, 学習しない問題と伝えないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        受け渡しの値を差し替えるもの (式から組み立てる役割を持たない
        ML-Quest でも確かめるため)

    Returns
    ----------
    None
    """
    path = tmp_path / "composed" / "problem.yaml"
    quest.save_problem(quest.example_problem(CLASSIFICATION_SAMPLE), path)
    monkeypatch.setattr(problems_module.ml_quest, "handoff", lambda _: {
        "training": {"metric": None, "monitor": None, "mode": None,
                     "role": "compose", "target_kind": None},
        "form": None
    })

    training = problems_module.training_of(path)
    assert training.monitor is None and training.mode is None
    assert training.reason is not None
    assert "書き出した学習のコードが決めます" in training.reason
    assert "学習しない" not in training.reason


def test_problem_project(
    client: TestClient, project_dir: Path, tmp_path: Path
) -> None:
    """
    識別子の問題の設定 1 件を読み, 記録したプロジェクトの場所と登録の ID,
    開けない理由を返し, 保存場所の外と無い識別子を 404 にすることを確かめる
    関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        pytest が用意する一時ディレクトリ (ML-Pathfinder の保存場所は
        conftest の pathfinder_home で, この下の pathfinder)

    Returns
    ----------
    None
    """
    home = tmp_path / "pathfinder"
    sales = write_problem(home, "sales", {
        "format_version": 2, "name": "売上",
        "project": {"path": str(project_dir)}
    }, 1_000)

    # 登録していなければ場所だけ, 登録すると登録の ID も返す
    url = "/api/problems/sales/project"
    response = client.get(url)
    assert response.status_code == 200, response.text
    assert response.json() == {
        "id": "sales", "problem": "売上", "problem_path": str(sales),
        "project_path": str(project_dir.resolve()), "project_id": None,
        "reason": None
    }
    project_id = register(client, project_dir)
    assert client.get(url).json()["project_id"] == project_id

    # 記録の無いもの, 記録の場所が無いもの, 新しいバージョン, 読めないものは
    # 理由を返す
    write_problem(home, "draft", {"format_version": 2, "name": "下書き"}, 0)
    write_problem(home, "gone", {
        "format_version": 2, "name": "消した",
        "project": {"path": str(tmp_path / "gone")}
    }, 0)
    write_problem(home, "future", {
        "format_version": 4, "project": {"path": str(project_dir)}
    }, 0)
    broken = home / "problems" / "broken" / "problem.yaml"
    broken.parent.mkdir()
    broken.write_text("name: [\n")
    for key, word in (
        ("draft", "記録がありません"), ("gone", "無いか"),
        ("future", "新しいバージョン"), ("broken", "読めません")
    ):
        body = client.get(f"/api/problems/{key}/project").json()
        assert body["project_path"] is None and body["project_id"] is None
        assert word in body["reason"], body
    # 記録が無くても名前は problem.yaml の name
    draft = client.get("/api/problems/draft/project").json()
    assert draft["problem"] == "下書き"

    # 保存場所の外を指すリンクは読まない
    outside = tmp_path / "outside"
    write_problem(outside, "linked", {
        "format_version": 2, "name": "外",
        "project": {"path": str(project_dir)}
    }, 0)
    (home / "problems" / "linked").symlink_to(outside / "problems" / "linked")
    assert client.get("/api/problems/linked/project").status_code == 404

    # 無い識別子と保存場所の外を指す識別子は 404
    (home / "outside.yaml").write_text("format_version: 2\n")
    for key in ("missing", "..", "%2E%2E", "sales%2F..", "sales%5C.."):
        response = client.get(f"/api/problems/{key}/project")
        assert response.status_code == 404, key
    assert client.get("/api/problems/missing/project").json()["detail"] == (
        "問題 missing が見つかりません。"
    )


def test_register_problem_project(
    client: TestClient, project_dir: Path, tmp_path: Path
) -> None:
    """
    問題の設定が記録したプロジェクトを登録し, 何度呼んでも登録を 1 つに
    すること, 開けない問題を 409, 無い識別子を 404 にすることを確かめる
    関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        pytest が用意する一時ディレクトリ (ML-Pathfinder の保存場所は
        この下の pathfinder)

    Returns
    ----------
    None
    """
    home = tmp_path / "pathfinder"
    write_problem(home, "sales", {
        "format_version": 2, "name": "売上",
        "project": {"path": str(project_dir)}
    }, 1_000)

    # 登録していなければ登録し, 選んだ問題の対応にも ID が入る
    url = "/api/problems/sales/project"
    response = client.post(url)
    assert response.status_code == 200, response.text
    created = response.json()
    assert created["path"] == str(project_dir.resolve())
    assert client.get(url).json()["project_id"] == created["id"]

    # 既に登録していれば, 登録し直さずに同じプロジェクトを返す
    again = client.post(url).json()
    assert again["id"] == created["id"]
    assert len(client.get("/api/projects").json()) == 1

    # 記録の無い問題は 409 で理由を, 無い識別子は 404 を返す
    write_problem(home, "draft", {"format_version": 2, "name": "下書き"}, 0)
    response = client.post("/api/problems/draft/project")
    assert response.status_code == 409
    assert "記録がありません" in response.json()["detail"]
    assert client.post("/api/problems/missing/project").status_code == 404


def test_project_problem_and_part(
    client: TestClient, project_dir: Path, tmp_path: Path
) -> None:
    """
    登録したプロジェクトの行に, 場所を記録した問題の識別子と段の名前が
    付き, 選んだ段 (ヘッダー x-ml-part) では絞らないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        pytest が用意する一時ディレクトリ (ML-Pathfinder の保存場所は
        この下の pathfinder)

    Returns
    ----------
    None
    """
    # 段ごとに学習のプロジェクトを記録した 2 段の問題と, 記録の無い
    # プロジェクト
    places = [project_dir.parent / name for name in ("first", "second")]
    for place in places:
        shutil.copytree(project_dir, place)
    name = quest.find_example("scratch", "predict", "forecasting")
    problem = quest.add_part(quest.example_problem(name), "判定")
    for entry, place in zip(problem["ml"]["parts"], places, strict=True):
        entry["project"] = {"path": str(place)}
    quest.save_problem(problem, tmp_path / "pathfinder" / "problems" / "p1")
    os.utime(
        tmp_path / "pathfinder" / "problems" / "p1" / "problem.yaml",
        (1_000, 1_000)
    )
    parts = [entry["id"] for entry in problem["ml"]["parts"]]
    ids = [register(client, place) for place in places]
    alone = register(client, project_dir)

    # 段を選んでも選ばなくても, 全ての段のプロジェクトに問題の識別子と段の
    # 名前が付く
    for headers in ({}, {"x-ml-part": quote(parts[1])}):
        rows = {
            row["id"]: row
            for row in client.get("/api/projects", headers=headers).json()
        }
        for project_id, part in zip(ids, parts, strict=True):
            assert rows[project_id]["problem_id"] == "p1"
            assert rows[project_id]["part"] == part
        assert rows[alone]["problem_id"] is None
        assert rows[alone]["part"] is None

    # 1 件の詳細にも同じ値
    detail = client.get(f"/api/projects/{ids[0]}").json()
    assert (detail["problem_id"], detail["part"]) == ("p1", parts[0])


def test_project_problem_newest(
    client: TestClient, project_dir: Path, tmp_path: Path
) -> None:
    """
    段が 1 つの問題では part が null で, 同じ場所を複数の問題が記録した
    ときは更新が最も新しい 1 件になることを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        pytest が用意する一時ディレクトリ (ML-Pathfinder の保存場所は
        この下の pathfinder)

    Returns
    ----------
    None
    """
    home = tmp_path / "pathfinder"
    project_id = register(client, project_dir)

    def row() -> tuple[str, str]:
        found = next(
            item for item in client.get("/api/projects").json()
            if item["id"] == project_id
        )
        return found["problem_id"], found["part"]

    # 段が 1 つの問題は, 問題の識別子だけが入る
    write_problem(home, "sales", {
        "format_version": 2, "name": "売上",
        "project": {"path": str(project_dir)}
    }, 1_000)
    assert row() == ("sales", None)

    # 別の問題が同じプロジェクトを後から記録すると, そちらになる
    write_problem(home, "churn", {
        "format_version": 2, "name": "解約",
        "project": {"path": str(project_dir)}
    }, 2_000)
    assert row() == ("churn", None)

    # 段に分けた問題の段が同じプロジェクトを更に後から記録すると, その段
    name = quest.find_example("scratch", "predict", "forecasting")
    problem = quest.add_part(quest.example_problem(name), "引き止め方")
    problem["ml"]["parts"][1]["project"] = {"path": str(project_dir)}
    quest.save_problem(problem, home / "problems" / "parted")
    os.utime(home / "problems" / "parted" / "problem.yaml", (3_000, 3_000))
    assert row() == ("parted", "引き止め方")

    # 古い方の更新を最も新しくすると, そちらに戻る
    os.utime(home / "problems" / "sales" / "problem.yaml", (4_000, 4_000))
    assert row() == ("sales", None)


def test_problem_places_cache(
    project_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    全ての段の記録の場所の対応を, 問題の設定のファイルが変わらない間は
    キャッシュから返し, 変わったら読み直すことを確かめる関数

    Parameters
    ----------
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        読み直しの数え上げ

    Returns
    ----------
    None
    """
    root = tmp_path / "cache_home"
    write_problem(root, "sales", {
        "format_version": 2, "name": "売上",
        "project": {"path": str(project_dir)}
    }, 1_000)
    problems = root / "problems"
    # 書いた直後は変更の時刻 (ctime) が今に近いのでキャッシュしない. 時刻の
    # 判定を先へ進めて確かめる
    monkeypatch.setattr(problems_module, "RACY_NS", 0)
    calls = []
    original = problems_module.problem_ids_by_place

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(problems_module, "problem_ids_by_place", counted)
    place = str(project_dir.resolve())
    first = problems_module.problem_ids_every_part(problems)
    assert first[place] == ("sales", None)
    assert problems_module.problem_ids_every_part(problems) == first
    assert len(calls) == 1

    # 中身を書き換えると読み直す
    path = problems / "sales" / "problem.yaml"
    path.write_text(yaml.safe_dump({
        "format_version": 2, "name": "売上",
        "project": {"path": str(tmp_path / "other")}
    }, allow_unicode=True))
    os.utime(path, (2_000, 2_000))
    again = problems_module.problem_ids_every_part(problems)
    assert len(calls) == 2
    assert place not in again

    # 書いた直後のファイルがある間はキャッシュしない
    monkeypatch.setattr(problems_module, "RACY_NS", 10 ** 30)
    problems_module.PLACE_CACHE.clear()
    problems_module.problem_ids_every_part(problems)
    problems_module.problem_ids_every_part(problems)
    assert len(calls) == 4


def test_problem_runs(
    client: TestClient, project_dir: Path, tmp_path: Path
) -> None:
    """
    問題の段に記録した学習のプロジェクトの実験を, 完了した実験だけ判定を
    付けて新しい順に返し, 学習のプロジェクトを開けないときは理由を, 無い
    識別子は 404 を返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ (実験は完了と状態が不明の 2 つ)
    tmp_path: Path
        pytest が用意する一時ディレクトリ (ML-Pathfinder の保存場所は
        この下の pathfinder)

    Returns
    ----------
    None
    """
    home = tmp_path / "pathfinder"
    write_problem(home, "sales", {
        "format_version": 2, "name": "売上",
        "project": {"path": str(project_dir)}
    }, 1_000)
    write_evaluation(
        project_dir / "outputs" / "demo" / "2026-11-08" / "10-00-00",
        "trivial_test",
        [{"rows": 12, "correct": 5, "trivial_correct": 9,
          "trivial_answer": "no"}], baseline="いつも一番多い答え"
    )

    # 登録していなくても, 記録した場所の実験を新しい順に読む (ジョブを
    # 通さずに動かした実験も出す)
    body = client.get("/api/problems/sales/runs").json()
    assert body["project_path"] == str(project_dir.resolve())
    assert body["project_id"] is None
    assert body["reason"] is None
    # 段が 1 つの問題は, ヘッダーで段を送っても段の名前を返さない
    assert body["part"] is None
    assert client.get(
        "/api/problems/sales/runs", headers={"x-ml-part": quote("引き止め方")}
    ).json()["part"] is None
    assert body["total"] == 2
    assert [run["id"] for run in body["runs"]] == [
        "demo/2026-11-08/11-00-00", "demo/2026-11-08/10-00-00"
    ]
    # 判定は完了した実験だけ
    unknown, completed = body["runs"]
    assert unknown["status"] == "unknown" and unknown["verdict"] is None
    assert completed["status"] == "completed"
    assert completed["verdict"]["level"] == "bad"
    assert completed["verdict"]["title"]
    project_id = register(client, project_dir)
    assert client.get("/api/problems/sales/runs").json()["project_id"] == (
        project_id
    )

    # 段に分けた問題は, 引数の段 (無ければヘッダーの段) のプロジェクト
    places = [project_dir.parent / name for name in ("first", "second")]
    for place in places:
        shutil.copytree(project_dir, place)
    shutil.rmtree(places[0] / "outputs")
    name = quest.find_example("scratch", "predict", "forecasting")
    problem = quest.add_part(quest.example_problem(name), "判定")
    for entry, place in zip(problem["ml"]["parts"], places, strict=True):
        entry["project"] = {"path": str(place)}
    quest.save_problem(problem, home / "problems" / "parted")
    parts = [entry["id"] for entry in problem["ml"]["parts"]]
    url = "/api/problems/parted/runs"
    first = client.get(url, params={"part": parts[0]}).json()
    assert first["part"] == parts[0]
    assert first["project_path"] == str(places[0].resolve())
    assert first["runs"] == []
    second = client.get(url, params={"part": parts[1]}).json()
    assert second["project_path"] == str(places[1].resolve())
    assert len(second["runs"]) == 2
    # 引数が無いか空のときはヘッダーの段
    for params in ({}, {"part": ""}):
        chosen = client.get(
            url, params=params, headers={"x-ml-part": quote(parts[1])}
        ).json()
        assert chosen["part"] == parts[1]
        assert chosen["project_path"] == str(places[1].resolve())

    # 段を選ばない段の問題, 無い段, 記録の無い問題は理由だけ
    write_problem(home, "draft", {"format_version": 2, "name": "下書き"}, 0)
    for target, params, word in (
        (url, {}, "段を選んで"), (url, {"part": "無い段"}, "という段が"),
        ("/api/problems/draft/runs", {}, "記録がありません")
    ):
        body = client.get(target, params=params).json()
        assert body["project_path"] is None and body["runs"] == []
        assert word in body["reason"], body

    # 無い識別子と保存場所の外を指す識別子は 404
    for key in ("missing", "..", "sales%2F.."):
        response = client.get(f"/api/problems/{key}/runs")
        assert response.status_code == 404, key


def test_problem_runs_detail(
    client: TestClient, project_dir: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    問題の段の実験の一覧が, 判定の緑と黄, 複数の出力先の新しい順,
    モデルの定義と起動のしかた, 返す数の上限と全ての数を返し, 出力先を
    読めないときは理由を返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ (実験は 10 時と 11 時の 2 つ)
    tmp_path: Path
        pytest が用意する一時ディレクトリ (ML-Pathfinder の保存場所は
        この下の pathfinder)
    monkeypatch: pytest.MonkeyPatch
        出力先の読み込みの差し替え

    Returns
    ----------
    None
    """
    write_problem(tmp_path / "pathfinder", "sales", {
        "format_version": 2, "name": "売上",
        "project": {"path": str(project_dir)}
    }, 1_000)
    url = "/api/problems/sales/runs"

    # 別の出力先 (experiment の config で変えたもの) の 10 時半の実験は,
    # 2 つの間に並ぶ
    (project_dir / "configs" / "experiment" / "other.yaml").write_text(
        "experiment:\n  output_dir: other_outputs\n"
    )
    other = write_run(project_dir / "other", "10-30-00")
    moved = project_dir / "other_outputs" / "demo" / "2026-11-08" / "10-30-00"
    moved.parent.mkdir(parents=True)
    other.rename(moved)
    shutil.rmtree(project_dir / "other")
    body = client.get(url).json()
    assert [run["id"] for run in body["runs"]] == [
        "demo/2026-11-08/11-00-00", "demo/2026-11-08/10-30-00",
        "demo/2026-11-08/10-00-00"
    ]
    assert body["total"] == 3

    # 判定の緑と黄. 見出しも付く
    write_evaluation(
        moved, "trivial_test",
        [{"rows": 100, "correct": 90, "trivial_correct": 50,
          "trivial_answer": "no"}], baseline="いつも一番多い答え"
    )
    older = project_dir / "outputs" / "demo" / "2026-11-08" / "10-00-00"
    write_evaluation(
        older, "trivial_test",
        [{"rows": 12, "correct": 9, "trivial_correct": 9,
          "trivial_answer": "no"}], baseline="いつも一番多い答え"
    )
    verdicts = {
        run["id"]: run["verdict"] for run in client.get(url).json()["runs"]
    }
    assert verdicts["demo/2026-11-08/10-30-00"]["level"] == "good"
    assert verdicts["demo/2026-11-08/10-30-00"]["title"] == (
        "比べる相手を上回りました"
    )
    assert verdicts["demo/2026-11-08/10-00-00"]["level"] == "unclear"
    assert verdicts["demo/2026-11-08/10-00-00"]["title"] == (
        "比べる相手と差があるとは言えません"
    )

    # 起動のしかたとモデルの定義の名前. 上限で返さない古い実験の記録も
    # 辿って, コピーから起動し直した実験の元の定義を出す
    sha = "c" * 64
    (older / "source.yaml").write_text(
        "script: train.py\nmodel_spec:\n  path: models/small/net.yaml\n"
        f"  status: copied\n  sha256: '{sha}'\n"
    )
    newest = project_dir / "outputs" / "demo" / "2026-11-08" / "11-00-00"
    (newest / "source.yaml").write_text(
        "script: train.py\nmodel_spec:\n"
        "  path: outputs/demo/2026-11-08/10-00-00/model_spec.yaml\n"
        f"  status: copied\n  sha256: '{sha}'\n"
    )
    limited = client.get(url, params={"limit": 1}).json()
    assert limited["total"] == 3
    assert [run["id"] for run in limited["runs"]] == [
        "demo/2026-11-08/11-00-00"
    ]
    run = limited["runs"][0]
    assert run["source"]["script"] == "train.py"
    assert run["source"]["model_spec"]["path"] == (
        "outputs/demo/2026-11-08/10-00-00/model_spec.yaml"
    )
    assert run["model"] == {
        "name": "small/net", "path": "models/small/net.yaml", "sha256": sha,
        "origin_known": True
    }
    assert client.get(url, params={"limit": 0}).status_code == 422

    # 返さない実験の判定は読まない
    read: list[Path] = []
    original = routes.heading_verdict

    def counted(run_dir: Path, cache: Any = None) -> Any:
        read.append(run_dir)
        return original(run_dir, cache)

    monkeypatch.setattr(routes, "heading_verdict", counted)
    client.get(url, params={"limit": 2})
    assert read == [moved]

    # 出力先を読めないときは理由を返し, 実験を空にする
    def broken(_: Path) -> list[Path]:
        raise ProjectError("出力先を読めません")

    monkeypatch.setattr(routes, "get_output_dirs", broken)
    body = client.get(url).json()
    assert body["reason"] == "出力先を読めません"
    assert body["runs"] == [] and body["total"] == 0
