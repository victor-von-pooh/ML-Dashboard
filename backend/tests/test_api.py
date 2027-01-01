import json
import os
import shutil
import time
from pathlib import Path

import ml_eda
import ml_found.experiment
import ml_found.experiment.name
import ml_found.training
import ml_inference
import ml_quest
import ml_quest.verdict
import pytest
from fastapi.testclient import TestClient
from ml_found import read_experiment_name, write_experiment_name

from ml_dashboard.api.notes import NAME_FILE
from ml_dashboard.core.job_state import job_state_names
from ml_dashboard.core.metric_table import metric_directions, metric_notes
from ml_dashboard.core.runs import optimizers_from_config, resume_path

from conftest import write_run


def register(client: TestClient, project_dir: Path) -> str:
    """
    プロジェクトを登録して ID を返す関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    project_id: str
        登録したプロジェクトの ID
    """
    response = client.post("/api/projects", json={"path": str(project_dir)})
    assert response.status_code == 201
    project_id: str = response.json()["id"]

    return project_id


def wait_started(marker: Path) -> None:
    """
    学習のスクリプトが起動の目印のファイルを作るまで待つ関数

    子の Python がインタプリタを初期化している途中に受けた割り込みは,
    まれに消え, ダッシュボードが数秒後に送り直す. 送り直し以外を確かめる
    テストは, 目印でスクリプトが動き始めた (仕掛けを置いた) のを確かめてから
    中断を送り, 送り直しの秒数を待たずに済ませる

    Parameters
    ----------
    marker: Path
        スクリプトが頭で作る目印のファイル

    Returns
    ----------
    None
    """
    # 最大 30 秒まで, 0.02 秒ごとに確認
    for _ in range(1500):
        if marker.exists():
            return
        time.sleep(0.02)

    raise AssertionError(f"スクリプトが動き始めませんでした: {marker}")


def test_info_home_is_the_real_server_home(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """
    /api/info が, リンクを通るホームでも実パスで返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    monkeypatch: pytest.MonkeyPatch
        環境変数の差し替え
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    monkeypatch.setenv("HOME", str(link))
    # テストはスリープを止めないので, keep_awake は偽
    assert client.get("/api/info").json() == {
        "home": str(real.resolve()), "keep_awake": False
    }


def test_names_come_from_libraries(client: TestClient) -> None:
    """
    /api/names が, 名前を持ち主のライブラリの表のまま返すことを確かめる
    関数 (指標などは ML-Quest, 前処理の手順などは ML-EDA, 分割と異常の
    度合いの決め方は ML-Inference, コピーしなかった理由と引数の名前は
    ML-Found. 作り方, 評価, 意思決定の欄の名前と判定のバッジの語は
    ML-Quest)

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント

    Returns
    ----------
    None
    """
    names = client.get("/api/names").json()

    assert names == {
        "metrics": ml_quest.METRIC_NAMES,
        "steps": ml_eda.STEP_NAMES,
        "ends": ml_eda.END_NAMES,
        "origins": ml_eda.ORIGIN_NAMES,
        "outputs": ml_quest.OUTPUT_NAMES,
        "roles": ml_quest.ROLE_NAMES,
        "splits": ml_inference.SPLIT_NAMES,
        "scores": ml_inference.SCORE_NAMES,
        "skips": ml_found.experiment.SKIP_REASONS,
        "states": job_state_names(),
        "optimizer_params": ml_found.training.OPTIMIZER_PARAM_NAMES,
        "scheduler_params": ml_found.training.SCHEDULER_PARAM_NAMES,
        "methods": ml_quest.METHOD_NAMES,
        "evaluation_titles": ml_quest.EVALUATION_TITLES,
        "evaluation_columns": ml_quest.EVALUATION_COLUMN_NAMES,
        "item_columns": ml_quest.ITEM_COLUMN_NAMES,
        "column_prefixes": ml_quest.COLUMN_PREFIX_NAMES,
        "row_units": {"item": "件"},
        "decision_fields": ml_quest.DECISION_FIELD_NAMES,
        "decision_type_fields": ml_quest.DECISION_TYPE_FIELD_NAMES,
        "level_badges": ml_quest.verdict.LEVEL_BADGES,
        "metric_better": metric_directions(),
        "metric_notes": metric_notes(),
    }
    # 画面のテストが使うコピー (frontend/src/test/names.json) も, 同じ中身で
    # あること
    copy = Path(__file__).parents[2] / "frontend/src/test/names.json"
    assert json.loads(copy.read_text(encoding="utf-8")) == names


def test_register_and_list(client: TestClient, project_dir: Path) -> None:
    """
    プロジェクトの登録, 一覧, 重複の拒否, 登録の解除を確かめる関数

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
    project_id = register(client, project_dir)
    assert project_id == "demo-task"

    projects = client.get("/api/projects").json()
    assert projects[0]["run_count"] == 2
    assert projects[0]["latest_run"] == "demo/2026-11-08/11-00-00"

    # 同じディレクトリの 2 回目の登録の拒否
    again = client.post("/api/projects", json={"path": str(project_dir)})
    assert again.status_code == 400

    # 登録を外しても実験のファイルは維持
    assert client.delete(f"/api/projects/{project_id}").status_code == 204
    assert client.get("/api/projects").json() == []
    assert (project_dir / "outputs").is_dir()


def test_register_rejects_non_project(
    client: TestClient, tmp_path: Path
) -> None:
    """
    ML-Found のプロジェクトでないディレクトリを拒否することを確かめる関数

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
    response = client.post("/api/projects", json={"path": str(tmp_path)})
    assert response.status_code == 400
    assert "configs" in response.json()["detail"]


def test_scan(client: TestClient, project_dir: Path) -> None:
    """
    ディレクトリの下のプロジェクトを探せることを確かめる関数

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
    root = project_dir.parent
    found = client.post("/api/projects/scan", json={"path": str(root)})
    assert [item["name"] for item in found.json()] == ["demo_task"]
    assert found.json()[0]["registered"] is False

    register(client, project_dir)
    found = client.post("/api/projects/scan", json={"path": str(root)})
    assert found.json()[0]["registered"] is True


def test_scan_skips_submodules(client: TestClient, tmp_path: Path) -> None:
    """
    submodule の中のプロジェクトを探さないことを確かめる関数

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
    # リポジトリの直下のタスクと, submodule の中の例を用意
    root = tmp_path / "repo"
    projects = (
        root / "tasks" / "task_a", root / "lib" / "examples" / "b",
        root / "vendor" / "deep" / "c"
    )
    for project in projects:
        (project / "configs" / "default").mkdir(parents=True)
        (project / "configs" / "default" / "train.yaml").write_text("{}\n")
    (root / ".gitmodules").write_text(
        '[submodule "lib"]\n\tpath = lib\n\turl = https://example.com/lib\n'
        '[submodule "deep"]\n\tpath = vendor/deep\n'
    )

    found = client.post("/api/projects/scan", json={"path": str(root)})
    assert [item["name"] for item in found.json()] == ["task_a"]

    # submodule を直接指定した場合は探す対象
    found = client.post(
        "/api/projects/scan", json={"path": str(root / "lib")}
    )
    assert [item["name"] for item in found.json()] == ["b"]


def test_project_detail(client: TestClient, project_dir: Path) -> None:
    """
    プロジェクトの詳細にスクリプトと config が含まれることを確かめる関数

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
    project_id = register(client, project_dir)
    detail = client.get(f"/api/projects/{project_id}").json()
    assert detail["scripts"] == ["train.py"]
    assert detail["experiment_configs"] == [
        "configs/experiment/examples/a.yaml", "configs/experiment/train.yaml"
    ]


def test_runs(client: TestClient, project_dir: Path) -> None:
    """
    実験の一覧と概要の値を確かめる関数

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
    project_id = register(client, project_dir)
    runs = client.get(f"/api/projects/{project_id}/runs").json()

    # 新しい順の並び
    assert [run["id"] for run in runs] == [
        "demo/2026-11-08/11-00-00", "demo/2026-11-08/10-00-00"
    ]

    # ログの無い実験は状態が不明
    assert runs[0]["status"] == "unknown"
    assert runs[0]["best"] is None

    # ログのある実験
    run = runs[1]
    assert run["status"] == "completed"
    assert run["epochs"] == 3
    assert run["planned_epochs"] == 10
    assert run["best"] == {
        "monitor": "valid/acc", "mode": "max", "epoch": 2, "value": 0.9
    }
    assert run["duration_sec"] == 0.26
    assert run["early_stopped_epoch"] == 3
    # 止めた理由の入力データ (config に待つ回数が無いので None)
    assert run["early_stop"]["epoch"] == 3
    assert run["early_stop"]["monitor"] == "valid/acc"
    assert run["early_stop"]["patience"] is None
    # 止めていない実験は None
    assert runs[0]["early_stop"] is None
    assert run["final_metrics"]["lr"] is None
    assert run["diff"]["trainer.epochs"]["experiment"] == 10


def test_runs_resume_from(client: TestClient, project_dir: Path) -> None:
    """
    続きから学習できる実験にだけ, 再開に使う last.pt の場所を添えることを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    project_dir: Path
        実験を置いたプロジェクトのディレクトリ

    Returns
    ----------
    None
    """
    outputs = project_dir / "outputs" / "demo" / "2026-11-08"
    project_id = register(client, project_dir)

    # last.pt が無ければ, 状態が不明でも添えない
    runs = client.get(f"/api/projects/{project_id}/runs").json()
    assert [run["resume_from"] for run in runs] == [None, None]

    # 状態が不明 (記録が残っていない) の実験は, last.pt の場所を相対パスで
    # 添え, 完了した実験は last.pt があっても添えない
    (outputs / "11-00-00" / "last.pt").write_bytes(b"0")
    (outputs / "10-00-00" / "last.pt").write_bytes(b"0")
    runs = client.get(f"/api/projects/{project_id}/runs").json()
    assert [run["resume_from"] for run in runs] == [
        "outputs/demo/2026-11-08/11-00-00/last.pt", None
    ]

    # 中断した実験と失敗した実験にも添える
    for status in ("stopped", "failed"):
        (outputs / "11-00-00" / "run.json").write_text(json.dumps({
            "format_version": 1, "status": status,
        }))
        run = client.get(f"/api/projects/{project_id}/runs").json()[0]
        assert run["resume_from"] == "outputs/demo/2026-11-08/11-00-00/last.pt"


def test_resume_path(tmp_path: Path) -> None:
    """
    last.pt の場所の決め方 (プロジェクトの外, シンボリックリンク, 実行中) を
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    project = tmp_path / "project"
    project.mkdir()
    run_dir = tmp_path / "outputs" / "run"
    run_dir.mkdir(parents=True)

    # プロジェクトの外の実験は絶対パス
    (run_dir / "last.pt").write_bytes(b"0")
    expected = str((run_dir / "last.pt").resolve())
    assert resume_path(project, run_dir, "stopped") == expected

    # 実行中と完了の実験は対象外
    assert resume_path(project, run_dir, "running") is None
    assert resume_path(project, run_dir, "completed") is None

    # シンボリックリンクの last.pt は辿らない
    link_dir = project / "outputs" / "link"
    link_dir.mkdir(parents=True)
    (link_dir / "last.pt").symlink_to(run_dir / "last.pt")
    assert resume_path(project, link_dir, "failed") is None


def test_runs_early_stop(client: TestClient, project_dir: Path) -> None:
    """
    Early Stopping で止めた理由の入力データを, run.json と config
    から読むことを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    project_dir: Path
        実験を置いたプロジェクトのディレクトリ

    Returns
    ----------
    None
    """
    # 待つ回数と検証の間隔を config に, 監視する指標を run.json に書く
    run_dir = project_dir / "outputs" / "demo" / "2026-11-08" / "10-00-00"
    (run_dir / "config.yaml").write_text(
        "experiment:\n  name: demo\ntrainer:\n  epochs: 10\n"
        "  valid_every_n_epochs: 2\n"
        "  early_stopping:\n    use: true\n    patience: 4\n"
    )
    (run_dir / "run.json").write_text(json.dumps({
        "format_version": 1, "status": "completed", "monitor": "valid/loss",
        "mode": "min", "early_stopped_epoch": 8, "planned_epochs": 10,
    }))
    project_id = register(client, project_dir)
    runs = client.get(f"/api/projects/{project_id}/runs").json()
    run = next(item for item in runs if item["id"].endswith("10-00-00"))
    assert run["early_stop"] == {
        "epoch": 8, "monitor": "valid/loss", "patience": 4, "interval": 2
    }

    # 待つ回数が正の整数でなければ None
    (run_dir / "config.yaml").write_text(
        "trainer:\n  early_stopping:\n    patience: true\n"
    )
    runs = client.get(f"/api/projects/{project_id}/runs").json()
    run = next(item for item in runs if item["id"].endswith("10-00-00"))
    assert run["early_stop"]["patience"] is None


def test_runs_verdict(client: TestClient, project_dir: Path) -> None:
    """
    実験の一覧が完了した実験にだけ判定を添えることを確かめる関数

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
    from test_evaluation_summary import write_evaluation

    project_id = register(client, project_dir)
    url = f"/api/projects/{project_id}/runs"
    outputs = project_dir / "outputs" / "demo" / "2026-11-08"

    # 評価の無い完了した実験は判定できない (灰). 状態の不明な実験は None
    verdicts = {run["id"]: run["verdict"] for run in client.get(url).json()}
    assert verdicts["demo/2026-11-08/10-00-00"]["level"] == "unknown"
    assert verdicts["demo/2026-11-08/10-00-00"]["recorded"] is False
    assert verdicts["demo/2026-11-08/11-00-00"] is None

    # 判定の数の評価を書くと緑になる (問題の実験の一覧と同じ判定)
    write_evaluation(
        outputs / "10-00-00", "trivial_test",
        [{"rows": 100, "correct": 90, "trivial_correct": 50,
          "trivial_answer": "no"}], baseline="いつも一番多い答え"
    )
    run = client.get(url).json()[1]
    assert run["verdict"]["level"] == "good"
    assert run["verdict"]["title"] == "比べる相手を上回りました"
    assert run["verdict"]["recorded"] is True


def test_run_detail_history_log(
    client: TestClient, project_dir: Path
) -> None:
    """
    実験の詳細, 指標の推移, ログを確かめる関数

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
    project_id = register(client, project_dir)
    base = f"/api/projects/{project_id}/runs/demo/2026-11-08/10-00-00"

    detail = client.get(base).json()
    assert detail["seed"] == 42
    assert detail["final_weights"] is None
    run_dir = project_dir / "outputs/demo/2026-11-08/10-00-00"
    for weights in ("begin", "partial"):
        (run_dir / "run.json").write_text(
            json.dumps({"status": "stopped", "final_weights": weights})
        )
        assert client.get(base).json()["final_weights"] == weights

    # ベストモデルを選ばない設定の実験は, 指標の推移からもベストを求めない
    assert client.get(base).json()["best"] is not None
    (run_dir / "run.json").write_text(
        '{"status": "completed", "select_best": false}'
    )
    assert client.get(base).json()["best"] is None
    (run_dir / "run.json").write_text(
        '{"status": "completed", "final_weights": "other"}'
    )
    assert client.get(base).json()["final_weights"] is None

    # Optimizer ごとの情報 (書いていない場合と形が違う場合は None)
    assert client.get(base).json()["optimizers"] is None
    assert client.get(base).json()["monitor"] == "valid/acc"
    (run_dir / "run.json").write_text(json.dumps({
        "status": "completed",
        "optimizers": [
            {"name": "actor", "optimizer": "Adam", "modules": ["actor"],
             "scheduler": "StepLR"},
            {"name": "critic", "optimizer": "SGD", "modules": ["critic"],
             "scheduler": None}
        ]
    }))
    optimizers = client.get(base).json()["optimizers"]
    assert [item["name"] for item in optimizers] == ["actor", "critic"]
    assert optimizers[0]["scheduler"] == "StepLR"
    # 書かないバージョンの ML-Found の実験は Scheduler の引数が None
    assert optimizers[0]["scheduler_params"] is None

    # Scheduler の主な引数 (ML-Found の scheduler_params の形). 入れ子の
    # Scheduler, partial の関数, 回数の並び, 無限大の文字をそのまま返す
    params = {
        "milestones": [10],
        "schedulers": [
            {"scheduler": "LambdaLR", "params": {"lr_lambdas": [{
                "function": "warm", "args": [],
                "keywords": {"num_warmup_steps": 10}
            }]}},
            {"scheduler": "MultiStepLR", "params": {
                "milestones": [30, 60, 60], "gamma": 0.1
            }}
        ]
    }
    (run_dir / "run.json").write_text(json.dumps({
        "status": "completed",
        "optimizers": [
            {"name": None, "optimizer": "AdamW", "modules": None,
             "scheduler": "SequentialLR(LambdaLR, MultiStepLR)",
             "scheduler_params": params},
            {"name": "critic", "optimizer": "SGD", "modules": ["critic"],
             "scheduler": "ReduceLROnPlateau",
             "scheduler_params": {"min_lrs": [0], "eps": "inf"}},
            {"name": "broken", "optimizer": "SGD", "modules": ["critic"],
             "scheduler": "StepLR", "scheduler_params": "StepLR"}
        ]
    }))
    optimizers = client.get(base).json()["optimizers"]
    assert optimizers[0]["scheduler_params"] == params
    assert optimizers[1]["scheduler_params"] == {
        "min_lrs": [0], "eps": "inf"
    }
    # 辞書でない引数は, 行を残して引数だけを None
    assert optimizers[2]["name"] == "broken"
    assert optimizers[2]["scheduler_params"] is None
    (run_dir / "run.json").write_text(json.dumps({
        "status": "completed",
        "optimizers": [
            {"name": 1},
            {"name": "critic", "optimizer": "SGD", "modules": ["critic"]}
        ]
    }))
    optimizers = client.get(base).json()["optimizers"]
    assert [item["name"] for item in optimizers] == ["critic"]
    (run_dir / "run.json").write_text(
        '{"status": "completed", "optimizers": "Adam"}'
    )
    assert client.get(base).json()["optimizers"] is None
    (run_dir / "run.json").unlink()
    assert detail["device"] == "cpu"
    assert detail["parameter_count"] == 131
    assert detail["env"][0]["items"]["OS"] == "Darwin 27.2.0"
    assert detail["packages"] == {"torch": "2.15.0", "numpy": "2.3.0"}
    assert {
        "path": "loss_curve.png", "size": 4, "kind": "image",
        "downloadable": True
    } in detail["files"]

    history = client.get(f"{base}/history").json()
    assert history["columns"][0] == "epoch"
    assert history["rows"][2]["lr"] is None
    assert history["lr_steps"] == []
    # 学習曲線の横軸の候補 (デモの実験は epoch だけ)
    assert history["x_columns"] == ["epoch"]

    # step ごとに学習率を変えた実験は, 更新ごとの学習率も返却
    # (エポックの読めない行は除外)
    run_dir = project_dir / "outputs/demo/2026-11-08/10-00-00"
    (run_dir / "lr_steps.csv").write_text(
        "step,epoch,lr\n1,1,0.1\n2,1,0.05\n3,x,0.1\n4,2,nan\n"
    )
    history = client.get(f"{base}/history").json()
    assert history["lr_steps"] == [
        {"x": 1.0, "lr": 0.1},
        {"x": 1.5, "lr": 0.05},
        {"x": 2.0, "lr": None},
    ]
    assert history["named_lr_steps"] == {}

    # 名前付きの複数の Optimizer の実験は, 列 (lr_<名前>) ごとに返却
    (run_dir / "lr_steps.csv").write_text(
        "step,epoch,lr_a,lr_b\n1,1,0.1,0.2\n2,1,0.05,0.2\n"
    )
    history = client.get(f"{base}/history").json()
    assert history["lr_steps"] == []
    assert history["named_lr_steps"]["lr_b"] == [
        {"x": 1.0, "lr": 0.2}, {"x": 1.5, "lr": 0.2}
    ]
    assert set(history["named_lr_steps"]) == {"lr_a", "lr_b"}

    log = client.get(f"{base}/log").json()
    assert log[2]["message"].startswith("OS の情報:")
    assert "Python Version" in log[2]["message"]
    assert [entry["level"] for entry in log].count("WARNING") == 1


def test_files_stay_inside_run(client: TestClient, project_dir: Path) -> None:
    """
    実験のディレクトリの外のファイルを返さないことを確かめる関数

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
    project_id = register(client, project_dir)
    base = f"/api/projects/{project_id}/runs"

    image = client.get(f"{base}/demo/2026-11-08/10-00-00/files/loss_curve.png")
    assert image.status_code == 200
    assert image.content == b"\x89PNG"

    outside = client.get(
        f"{base}/demo/2026-11-08/10-00-00/files/..%2F..%2F..%2F..%2Ftrain.py"
    )
    assert outside.status_code == 404

    not_run = client.get(f"{base}/demo/2026-11-08")
    assert not_run.status_code == 404
    # 見つからない物は「<物> <識別子> が見つかりません」の文で返す
    gone = client.get(f"{base}/demo/2026-11-08/23-59-59")
    assert gone.status_code == 404
    assert gone.json()["detail"] == (
        "実験 demo/2026-11-08/23-59-59 が見つかりません。"
    )

    missing_file = client.get(
        f"{base}/demo/2026-11-08/10-00-00/files/none.txt"
    )
    assert missing_file.json()["detail"] == (
        "ファイル none.txt が見つかりません。"
    )

    unknown = client.get("/api/projects/missing/runs")
    assert unknown.status_code == 404
    assert unknown.json()["detail"] == (
        "プロジェクト missing が見つかりません。"
    )


def test_params(client: TestClient, project_dir: Path) -> None:
    """
    分析用の config と結果を確かめる関数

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
    run_dir = project_dir / "outputs" / "demo" / "2026-11-08" / "10-00-00"
    (run_dir / "config.yaml").write_text(
        "experiment:\n  name: demo\n"
        "optimizer:\n  name: Adam\n  params:\n    lr: 0.01\n"
        "trainer:\n  monitor: valid/acc\n  mode: max\n"
        "  milestones: [1, 2]\n  extra: {}\n  flag: true\n  none: null\n"
    )
    project_id = register(client, project_dir)
    params = client.get(f"/api/projects/{project_id}/params").json()

    run = next(item for item in params if item["id"].endswith("10-00-00"))
    assert run["params"]["optimizer.params.lr"] == 0.01
    assert run["params"]["optimizer.name"] == "Adam"
    assert run["params"]["trainer.milestones"] == "[1, 2]"
    assert run["params"]["trainer.extra"] == "{}"
    assert run["params"]["trainer.flag"] is True
    assert run["params"]["trainer.none"] is None
    assert run["best"]["value"] == 0.9
    assert run["evaluations"] == []

    # テスト用の 1 行の評価の表があれば, 一覧と比較と同じ値と向き
    evaluations = run_dir / "evaluations"
    evaluations.mkdir()
    (evaluations / "group_stability.json").write_text(json.dumps({
        "name": "group_stability", "split": "all", "kind": "table",
        "x": None, "columns": ["k", "ari"], "rows": [{"k": 3, "ari": 0.9}],
        "description": None, "baseline": None, "guard": False,
        "better": {"ari": "higher"}, "epoch": None,
        "created_at": "2026-11-08T10:00:00+00:00",
    }), encoding="utf-8")
    params = client.get(f"/api/projects/{project_id}/params").json()
    run = next(item for item in params if item["id"].endswith("10-00-00"))
    found = {f"{item['evaluation']}:{item['column']}": item
             for item in run["evaluations"]}
    assert found["group_stability:ari"]["value"] == 0.9
    assert found["group_stability:ari"]["better"] == "higher"


def test_flatten_params_edge_cases() -> None:
    """
    分析用の平らな config の端の場合を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    from ml_dashboard.core.runs import flatten_params

    assert flatten_params({}) == {}
    assert flatten_params({"a": {}, "b": [[1], 2]}) == {
        "a": "{}", "b": "[[1], 2]"
    }
    assert flatten_params({"x": float("nan"), "y": b"raw"}) == {
        "x": None, "y": "\"b'raw'\""
    }


@pytest.mark.parametrize(("hints", "kept"), [
    ("hints:\n  trainer:\n    epochs: 初めの値は長めです。\n", {}),
    ("hints:\n  trainer:\n    epoch: 知らない項目の説明です。\n", {}),
    ("hints:\n  count: 3\n  text: 説明です。\n",
     {"hints.count": 3, "hints.text": "説明です。"}),
    ("hints: 3\n", {"hints": 3}),
])
def test_hints_are_not_settings(
    client: TestClient, project_dir: Path, hints: str, kept: dict[str, object]
) -> None:
    """
    欄の下に出す説明を, 実験の設定にも分析の列にも出さないことを確かめる関数

    文でない値を持つ節は, プロジェクトが自分で使う設定なので残す

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    hints: str
        config に足す hints の節
    kept: dict[str, object]
        設定として残る項目と値

    Returns
    ----------
    None
    """
    run_dir = project_dir / "outputs" / "demo" / "2026-11-08" / "10-00-00"
    path = run_dir / "config.yaml"
    path.write_text(path.read_text(encoding="utf-8") + hints, encoding="utf-8")
    project_id = register(client, project_dir)
    params = client.get(f"/api/projects/{project_id}/params").json()
    run = next(item for item in params if item["id"].endswith("10-00-00"))
    detail = client.get(f"/api/projects/{project_id}/runs/{run['id']}").json()

    assert {key: value for key, value in run["params"].items()
            if key.startswith("hints")} == kept
    assert ("hints" in detail["config"]) == bool(kept)
    assert detail["config"]["trainer"] and run["params"]["experiment.name"]


def test_notes(client: TestClient, project_dir: Path) -> None:
    """
    実験のメモ, タグ, 星の保存と削除を確かめる関数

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
    project_id = register(client, project_dir)
    url = f"/api/projects/{project_id}/runs/demo/2026-11-08/10-00-00/note"

    # タグの空白と重複は整えて保存し, 実験のディレクトリには書かない
    saved = client.put(url, json={
        "note": "lr を下げた", "tags": [" base ", "base", "", "a  b"],
        "starred": True
    })
    assert saved.status_code == 200
    assert saved.json()["tags"] == ["base", "a b"]
    notes = client.get(f"/api/projects/{project_id}/notes").json()
    assert notes["demo/2026-11-08/10-00-00"]["note"] == "lr を下げた"
    run_dir = project_dir / "outputs" / "demo" / "2026-11-08" / "10-00-00"
    assert not any("note" in path.name for path in run_dir.iterdir())

    # 空にすると削除, 存在しない実験と長すぎるタグは拒否
    client.put(url, json={"note": "", "tags": [], "starred": False})
    assert client.get(f"/api/projects/{project_id}/notes").json() == {}
    missing = client.put(
        f"/api/projects/{project_id}/runs/demo/2026-11-08/09-00-00/note",
        json={"note": "x"}
    )
    assert missing.status_code == 404
    long_tag = client.put(url, json={"tags": ["x" * 41]})
    assert long_tag.status_code == 422

    # 名前だけでも残し, 空白は整える. 長すぎる名前は拒否
    titled = client.put(url, json={"title": "  rain を\n入れた "})
    assert titled.json()["title"] == "rain を 入れた"
    notes = client.get(f"/api/projects/{project_id}/notes").json()
    assert notes["demo/2026-11-08/10-00-00"]["title"] == "rain を 入れた"
    assert client.put(url, json={"title": "x" * 61}).status_code == 422
    # 上限は整えた後の長さで見る
    spaced = client.put(url, json={"title": "x" * 58 + "\u3000" * 5 + "y"})
    assert spaced.status_code == 200
    assert spaced.json()["title"] == "x" * 58 + " y"
    # 名前を空にすると, 他に何も無い記録は消える
    client.put(url, json={"title": ""})
    notes = client.get(f"/api/projects/{project_id}/notes").json()
    assert "demo/2026-11-08/10-00-00" not in notes


def test_notes_title_in_run_dir(
    client: TestClient, project_dir: Path
) -> None:
    """
    名前を実験のディレクトリの name.yaml にも書き, 一覧と詳細で読む名前は
    name.yaml を先に見ることを確かめる関数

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
    project_id = register(client, project_dir)
    run = "demo/2026-11-08/10-00-00"
    other = "demo/2026-11-08/11-00-00"
    outputs = project_dir / "outputs"
    url = f"/api/projects/{project_id}/runs/{run}/note"
    notes_url = f"/api/projects/{project_id}/notes"

    # 名前を付けると, 実験のディレクトリに name.yaml ができる
    saved = client.put(url, json={"title": "rain の列を足した"})
    assert saved.status_code == 200
    assert read_experiment_name(outputs / run) == "rain の列を足した"
    assert client.get(notes_url).json()[run]["title"] == "rain の列を足した"

    # 保存場所に名前があれば, name.yaml より保存場所の名前を出す
    # (name.yaml は推論の段階に渡すコピーのため)
    write_experiment_name(outputs / run, "別の名前")
    assert client.get(notes_url).json()[run]["title"] == "rain の列を足した"

    # name.yaml の無い前の実験も, 保存場所の名前を出す
    (outputs / run / "name.yaml").unlink()
    assert client.get(notes_url).json()[run]["title"] == "rain の列を足した"

    # メモの無い実験も, name.yaml があれば名前を出す
    write_experiment_name(outputs / other, "lr を下げた")
    assert client.get(notes_url).json()[other] == {
        "title": "lr を下げた", "note": "", "tags": [], "starred": False
    }
    # ダッシュボードの上限 (60 文字) を超える name.yaml の名前は使わない
    write_experiment_name(outputs / other, "x" * 61)
    assert other not in client.get(notes_url).json()
    # 名前を変えないメモや星だけの保存では, その name.yaml を消さない
    other_url = f"/api/projects/{project_id}/runs/{other}/note"
    assert client.put(
        other_url, json={"note": "メモだけ", "starred": True}
    ).status_code == 200
    assert read_experiment_name(outputs / other) == "x" * 61
    assert client.put(other_url, json={"note": ""}).status_code == 200
    assert read_experiment_name(outputs / other) == "x" * 61

    # name.yaml の名前だけが出ている実験で名前を消すと, name.yaml も消え,
    # 一覧と詳細に名前が出ない (詳細の画面も, この一覧の名前を出す)
    imported = "demo/2026-11-08/12-00-00"
    write_run(project_dir, "12-00-00")
    write_experiment_name(outputs / imported, "持ってきた実験")
    imported_url = f"/api/projects/{project_id}/runs/{imported}/note"
    assert client.get(notes_url).json()[imported]["title"] == "持ってきた実験"
    saved = client.put(imported_url, json={"title": "", "starred": True})
    assert saved.status_code == 200
    assert not (outputs / imported / "name.yaml").exists()
    assert client.get(notes_url).json()[imported] == {
        "title": "", "note": "", "tags": [], "starred": True
    }
    # 保存場所に名前が無く name.yaml の名前を出す実験で, 名前を送らない
    # 保存では name.yaml を消さない
    other_imported = "demo/2026-11-08/12-00-01"
    write_run(project_dir, "12-00-01")
    write_experiment_name(outputs / other_imported, "名前を送らない")
    assert client.put(
        f"/api/projects/{project_id}/runs/{other_imported}/note",
        json={"note": "メモだけ"}
    ).status_code == 200
    assert read_experiment_name(outputs / other_imported) == "名前を送らない"

    # ダッシュボードが有る無しを見るファイルの名前は ML-Found と同じ
    assert NAME_FILE == ml_found.experiment.name.NAME_FILE

    # 名前を消すと, 保存場所と name.yaml の両方から消える
    client.put(url, json={"title": "付け直した"})
    client.put(url, json={"title": ""})
    assert not (outputs / run / "name.yaml").exists()
    assert run not in client.get(notes_url).json()


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0,
    reason="root は書き込みの権限を無視するため"
)
def test_notes_title_unwritable_run_dir(
    client: TestClient, project_dir: Path
) -> None:
    """
    実験のディレクトリに書けなくても, 名前を保存場所に残して成功を返すことを
    確かめる関数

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
    project_id = register(client, project_dir)
    run = "demo/2026-11-08/10-00-00"
    run_dir = project_dir / "outputs" / run
    url = f"/api/projects/{project_id}/runs/{run}/note"
    notes_url = f"/api/projects/{project_id}/notes"
    run_dir.chmod(0o555)
    try:
        saved = client.put(url, json={"title": "rain の列を足した"})
    finally:
        run_dir.chmod(0o755)
    assert saved.status_code == 200
    assert not (run_dir / "name.yaml").exists()
    notes = client.get(notes_url).json()
    assert notes[run]["title"] == "rain の列を足した"

    # name.yaml がある実験で付け直しの書き込みに失敗しても, 一覧には古い
    # name.yaml でなく新しい名前を出す
    assert client.put(url, json={"title": "前の名前"}).status_code == 200
    assert read_experiment_name(run_dir) == "前の名前"
    run_dir.chmod(0o555)
    try:
        saved = client.put(url, json={"title": "新しい名前"})
    finally:
        run_dir.chmod(0o755)
    assert saved.status_code == 200
    assert read_experiment_name(run_dir) == "前の名前"
    assert client.get(notes_url).json()[run]["title"] == "新しい名前"


def test_notes_corrupt_file_and_remove(
    client: TestClient, project_dir: Path, tmp_path: Path
) -> None:
    """
    壊れたメモのファイルを退避し, 登録を外すとメモも消えることを確かめる関数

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
    project_id = register(client, project_dir)
    notes_dir = tmp_path / "home" / "notes"
    notes_dir.mkdir(parents=True)
    (notes_dir / f"{project_id}.json").write_text("{broken")

    url = f"/api/projects/{project_id}/runs/demo/2026-11-08/10-00-00/note"
    assert client.put(url, json={"note": "x"}).status_code == 200
    assert (notes_dir / f"{project_id}.corrupt").read_text() == "{broken"

    client.delete(f"/api/projects/{project_id}")
    assert not (notes_dir / f"{project_id}.json").exists()


def test_optimizers_from_config() -> None:
    """
    run.json に optimizers の無い実験で, config の optimizers から
    Optimizer ごとの情報を作ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 名前ごとのクラス, 担当する部分, Scheduler (形の違う項目は除外)
    config = {"optimizers": {
        "generator": {
            "name": "Adam", "modules": ["generator"],
            "scheduler": {"name": "StepLR"}
        },
        "discriminator": {"name": "SGD", "modules": ["discriminator"]},
        "broken": "Adam"
    }}
    optimizers = optimizers_from_config(config)
    assert optimizers is not None
    assert [
        (item.name, item.optimizer, item.scheduler) for item in optimizers
    ] == [("generator", "Adam", "StepLR"), ("discriminator", "SGD", None)]
    assert optimizers_from_config({"optimizer": {"name": "Adam"}}) is None


def test_best_mode_from_run_json(
    client: TestClient, project_dir: Path
) -> None:
    """
    config に良い向きを書かない実験 (書いた式から組み立てる課題など) で,
    ベストの向きを run.json から読むことを確かめる関数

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
    run_dir = write_run(
        project_dir, "12-00-00", log="",
        history="epoch,train/loss,valid/score\n"
        "1,0.9,0.2\n2,0.7,0.8\n3,0.6,0.5\n"
    )
    config = "experiment:\n  name: demo\ntrainer:\n  epochs: 3\n"
    (run_dir / "config.yaml").write_text(config)
    project_id = register(client, project_dir)
    base = f"/api/projects/{project_id}/runs/demo/2026-11-08/12-00-00"
    status = {
        "status": "running", "monitor": "valid/score", "mode": "max"
    }
    best = {
        "monitor": "valid/score", "mode": "max", "epoch": 2, "value": 0.8
    }

    # 学習の途中 (ベストのエポックの記録が無い) は, 指標の推移から計算
    (run_dir / "run.json").write_text(json.dumps(status))
    assert client.get(base).json()["best"] == best

    # 学習の後は, ML-Found が記録したベストのエポックに同じ向きを付加
    (run_dir / "run.json").write_text(json.dumps({
        **status, "status": "completed", "best_epoch": 2, "best_value": 0.8
    }))
    assert client.get(base).json()["best"] == best

    # config に書いた向きと違うときも, 学習で使った run.json の向き
    (run_dir / "config.yaml").write_text(config + "  mode: min\n")
    assert client.get(base).json()["best"] == best

    # run.json に向きが無い前の実験は config の向き
    del status["mode"]
    (run_dir / "run.json").write_text(json.dumps(status))
    assert client.get(base).json()["best"] == {
        "monitor": "valid/score", "mode": "min", "epoch": 1, "value": 0.2
    }
    (run_dir / "config.yaml").write_text(config + "  mode: max\n")
    assert client.get(base).json()["best"] == best


def test_run_without_parameters(
    client: TestClient, project_dir: Path
) -> None:
    """
    パラメータの無いモデルの実験 (run.json の optimizers が空のリスト,
    history.csv に train/ と lr の列が無い) を, 他の実験と同じ完了した
    実験として読み, config の Optimizer で補わないことを確かめる関数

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
    # ML-Found の fit で残した形 (ログは無い)
    run_dir = write_run(
        project_dir, "12-00-00", log="",
        history="epoch,valid/precision_at_k,valid/average_precision\n"
        "1,0.7,0.7302\n"
    )
    (run_dir / "config.yaml").write_text(
        "experiment:\n  name: demo\ntrainer:\n  epochs: 1\n"
        "  monitor: valid/average_precision\n  mode: max\n"
        "optimizers:\n  main:\n    name: Adam\n"
    )
    (run_dir / "run.json").write_text(json.dumps({
        "status": "completed", "planned_epochs": 1, "completed_epochs": 1,
        "monitor": "valid/average_precision", "mode": "max",
        "best_epoch": 1, "best_value": 0.7302, "duration_sec": 0.21,
        "final_weights": "best", "optimizers": []
    }))
    project_id = register(client, project_dir)
    base = f"/api/projects/{project_id}/runs/demo/2026-11-08/12-00-00"

    # 状態, エポック, ベスト, 学習時間は他の実験と同じ
    run = client.get(f"/api/projects/{project_id}/runs").json()[0]
    assert run["id"] == "demo/2026-11-08/12-00-00"
    assert run["status"] == "completed"
    assert run["epochs"] == 1
    assert run["best"] == {
        "monitor": "valid/average_precision", "mode": "max", "epoch": 1,
        "value": 0.7302
    }
    assert run["duration_sec"] == 0.21

    # 指標の推移は検証の列だけ
    history = client.get(f"{base}/history").json()
    assert set(history["columns"]) == {
        "epoch", "valid/precision_at_k", "valid/average_precision"
    }

    # config で補わない空の optimizers
    assert client.get(base).json()["optimizers"] == []

    # optimizers を書かないバージョンの ML-Found の実験での, config からの補い
    (run_dir / "run.json").write_text('{"status": "completed"}')
    optimizers = client.get(base).json()["optimizers"]
    assert [(item["name"], item["optimizer"]) for item in optimizers] == [
        ("main", "Adam")
    ]

    # 全ての行の形が違う場合も, 書いていない場合と同じ config からの補い
    (run_dir / "run.json").write_text(json.dumps({
        "status": "completed", "optimizers": [{"name": 1}]
    }))
    optimizers = client.get(base).json()["optimizers"]
    assert [item["name"] for item in optimizers] == ["main"]


def test_move_project(
    client: TestClient, project_dir: Path, tmp_path: Path
) -> None:
    """
    プロジェクトのディレクトリを移した場合に, 登録とメモを残したまま場所を
    付け替えられることを確かめる関数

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
    # メモを付けてからディレクトリを移す
    project_id = register(client, project_dir)
    run = "demo/2026-11-08/10-00-00"
    client.put(
        f"/api/projects/{project_id}/runs/{run}/note",
        json={"note": "残す", "tags": [], "starred": True}
    )
    moved_dir = tmp_path / "moved"
    shutil.move(str(project_dir), moved_dir)

    # 付け替えると同じ ID のまま, 実験とメモが見える
    response = client.patch(
        f"/api/projects/{project_id}", json={"path": str(moved_dir)}
    )
    assert response.status_code == 200
    assert response.json()["id"] == project_id
    assert client.get(f"/api/projects/{project_id}/runs").status_code == 200
    notes = client.get(f"/api/projects/{project_id}/notes").json()
    assert notes[run]["note"] == "残す"

    # プロジェクトでないディレクトリと, 無い ID
    assert client.patch(
        f"/api/projects/{project_id}", json={"path": str(tmp_path)}
    ).status_code == 400
    assert client.patch(
        "/api/projects/missing", json={"path": str(moved_dir)}
    ).status_code == 404


def test_run_source(client: TestClient, project_dir: Path) -> None:
    """
    実験の起動のしかた (source.yaml) を一覧と詳細で返すことを確かめる関数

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
    project_id = register(client, project_dir)
    base = f"/api/projects/{project_id}/runs/demo/2026-11-08/10-00-00"
    run_dir = project_dir / "outputs/demo/2026-11-08/10-00-00"

    # 書いていない実験は None
    assert client.get(base).json()["source"] is None

    # 書いた値を返し, 文字でない値は分からないもの
    (run_dir / "source.yaml").write_text(
        "script: train_hf.py\ndefault: configs/default/hf.yaml\n"
        "experiment: 3\noverrides: [trainer.epochs=2]\n"
    )
    source = client.get(base).json()["source"]
    assert source == {
        "script": "train_hf.py", "default": "configs/default/hf.yaml",
        "experiment": None, "overrides": ["trainer.epochs=2"],
        "model_spec": None, "dataset": None
    }
    runs = client.get(f"/api/projects/{project_id}/runs").json()
    assert any(
        run["source"] and run["source"]["script"] == "train_hf.py"
        for run in runs
    )

    # データセットの目印. 知らない status は値のまま, 形の違う sha256 は分から
    # ないもの
    (run_dir / "source.yaml").write_text(
        "script: train.py\ndataset:\n  path: data\n  status: hashed\n"
        f"  sha256: '{'0123456789abcdef' * 4}'\n"
    )
    mark = client.get(base).json()["source"]["dataset"]
    assert mark == {
        "path": "data", "status": "hashed", "sha256": "0123456789abcdef" * 4
    }
    (run_dir / "source.yaml").write_text(
        "script: train.py\ndataset:\n  status: future\n  sha256: xyz\n"
    )
    mark = client.get(base).json()["source"]["dataset"]
    assert mark == {"path": None, "status": "future", "sha256": None}

    # モデルの定義のコピーの記録. 知らない status は値のまま, 形の違う値は
    # 分からないもの
    sha = "0123456789abcdef" * 4
    (run_dir / "source.yaml").write_text(
        "script: train.py\nmodel_spec:\n  path: models/model.yaml\n"
        f"  status: copied\n  sha256: '{sha}'\n"
    )
    spec = client.get(base).json()["source"]["model_spec"]
    assert spec == {
        "path": "models/model.yaml", "status": "copied", "sha256": sha
    }
    (run_dir / "source.yaml").write_text(
        "script: train.py\nmodel_spec:\n  path: [1]\n"
        f"  status: renamed\n  sha256: '{sha.upper()}'\n"
    )
    spec = client.get(base).json()["source"]["model_spec"]
    assert spec == {"path": None, "status": "renamed", "sha256": None}
    for value in ["null", "copied", "{path: 1}"]:
        (run_dir / "source.yaml").write_text(
            f"script: train.py\nmodel_spec: {value}\n"
        )
        assert client.get(base).json()["source"]["model_spec"] is None

    # 読めないファイルと, 中身の無いファイルは無いものとし, 実験は読める
    for text in ["script: [unclosed\n", "hello\n"]:
        (run_dir / "source.yaml").write_text(text)
        response = client.get(base)
        assert response.status_code == 200
        assert response.json()["source"] is None

