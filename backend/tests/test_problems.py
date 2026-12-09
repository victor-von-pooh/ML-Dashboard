import os
import shutil
from pathlib import Path
from urllib.parse import quote

import ml_quest as quest
import yaml
from fastapi.testclient import TestClient
from samples import FORECAST_SAMPLE, NO_ML_SAMPLE, READY_SAMPLE
from test_evaluation_summary import write_evaluation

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
    # 既製のモデル, 機械学習を使わない見本, 読めないもの
    (tmp_path / "own").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "own")
    project = str((tmp_path / "own").resolve())
    sales = quest.example_problem(FORECAST_SAMPLE)
    sales["project"] = {"path": str(tmp_path / "link")}
    pretrained = quest.example_problem(READY_SAMPLE)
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
    assert "既製のモデル" in problems[1]["reason"]
    assert "後続の段階に渡せません" in problems[2]["reason"]
    assert "読めません" in problems[3]["reason"]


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


def test_problem_runs(
    client: TestClient, project_dir: Path, tmp_path: Path
) -> None:
    """
    問題の段に記録した学習のプロジェクトの実験を, 完了した実験だけ判定を
    付けて新しい順に返し, 開けない問題は理由を, 無い識別子は 404 を返す
    ことを確かめる関数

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
    chosen = client.get(
        url, headers={"x-ml-part": quote(parts[1])}
    ).json()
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
