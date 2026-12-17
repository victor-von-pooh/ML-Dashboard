from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.routing import Mount

from ml_dashboard.app import cookie_name, create_app

# ML-Found が書く train.log の例
LOG_TEXT = """\
2026-11-08 22:00:01,255 - ml_found - INFO - 保存先: /tmp/run
2026-11-08 22:00:01,256 - ml_found - INFO - 乱数シード: 42
2026-11-08 22:00:01,256 - ml_found - INFO - OS の情報:

\tOS: Darwin 27.2.0
\tPython Version: 3.13.16

2026-11-08 22:00:01,256 - ml_found - INFO - パッケージ一覧:

\ttorch==2.15.0
\tnumpy==2.3.0

2026-11-08 22:00:01,256 - ml_found - INFO - デバイス: cpu
2026-11-08 22:00:01,637 - ml_found - INFO - パラメータ数: 131
2026-11-08 22:00:01,650 - ml_found - WARNING - 再開時の注意
2026-11-08 22:00:01,897 - ml_found - INFO - Early Stopping (エポック 3)
2026-11-08 22:00:02,185 - ml_found - INFO - 学習完了
2026-11-08 22:00:02,185 - ml_found - INFO - ベストモデルのエポック: 2
2026-11-08 22:00:02,185 - ml_found - INFO - 学習時間: 0.26 秒
"""

HISTORY_TEXT = """\
epoch,train/loss,valid/loss,valid/acc,lr
1,0.9,0.8,0.5,0.01
2,0.5,0.4,0.9,0.01
3,0.3,0.45,0.9,nan
"""


def write_run(
    project_dir: Path, time: str, log: str = LOG_TEXT,
    history: str = HISTORY_TEXT
) -> Path:
    """
    ML-Found の実験のディレクトリを作る関数

    Parameters
    ----------
    project_dir: Path
        プロジェクトのディレクトリ
    time: str
        時刻のディレクトリ名
    log: str = LOG_TEXT
        train.log の中身
    history: str = HISTORY_TEXT
        history.csv の中身

    Returns
    ----------
    run_dir: Path
        作った実験のディレクトリ
    """
    run_dir = project_dir / "outputs" / "demo" / "2026-11-08" / time
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(
        "experiment:\n  name: demo\ntrainer:\n  epochs: 10\n"
        "  monitor: valid/acc\n  mode: max\n"
    )
    (run_dir / "diff.yaml").write_text(
        "trainer.epochs:\n  default: 100\n  experiment: 10\n"
    )
    (run_dir / "history.csv").write_text(history)
    (run_dir / "train.log").write_text(log)
    (run_dir / "loss_curve.png").write_bytes(b"\x89PNG")

    return run_dir


def api_app(client: TestClient) -> FastAPI:
    """
    単独の起動のアプリが /api に mount した API だけのアプリを返す関数

    Parameters
    ----------
    client: TestClient
        create_app のアプリのクライアント

    Returns
    ----------
    api: FastAPI
        API だけのアプリ (登録簿とジョブの管理を app.state に持つ)
    """
    for route in client.app.routes:  # type: ignore[attr-defined]
        if isinstance(route, Mount) and route.path == "/api":
            api: FastAPI = route.app
            return api

    raise AssertionError("/api に mount したアプリがありません")


@pytest.fixture
def project_dir(tmp_path: Path) -> Path:
    """
    実験を 2 つ持つ ML-Found のプロジェクトを作る関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    project: Path
        プロジェクトのディレクトリ
    """
    project = tmp_path / "workspace" / "demo_task"
    (project / "configs" / "default").mkdir(parents=True)
    (project / "configs" / "experiment" / "examples").mkdir(parents=True)
    (project / "configs" / "default" / "train.yaml").write_text(
        "experiment:\n  name: demo\n  output_dir: outputs\n"
    )
    (project / "configs" / "experiment" / "train.yaml").write_text("{}\n")
    (project / "configs" / "experiment" / "examples" / "a.yaml").write_text(
        "{}\n"
    )
    (project / "train.py").write_text("print('train')\n")
    write_run(project, "10-00-00")
    write_run(project, "11-00-00", log="", history="epoch,train/loss\n")

    return project


@pytest.fixture(autouse=True)
def no_keep_awake(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    学習の間のスリープを止めないようにする関数 (テストで本物のスリープを
    止めないため. 止める流れを確認するテストは, 起動するコマンドを
    差し替える)

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        環境変数の差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setenv("ML_DASHBOARD_KEEP_AWAKE", "0")


@pytest.fixture(autouse=True)
def provide_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """
    ML-Provide の保存場所を一時ディレクトリにする関数 (段をつないだ判定で,
    手元の保存場所の結果を読まないため)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        環境変数の差し替え

    Returns
    ----------
    home: Path
        一時ディレクトリの下の provide (無いこともある)
    """
    home = tmp_path / "provide"
    monkeypatch.setenv("ML_PROVIDE_HOME", str(home))

    return home


@pytest.fixture(autouse=True)
def pathfinder_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """
    ML-Pathfinder の保存場所を一時ディレクトリにする関数

    アプリは作ったときに問題の設定の保存場所を決めるので, アプリを作る
    fixture より先に環境変数を置く (手元の保存場所を読まないためにも)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        環境変数の差し替え

    Returns
    ----------
    home: Path
        一時ディレクトリの下の pathfinder (無いこともある)
    """
    home = tmp_path / "pathfinder"
    monkeypatch.setenv("ML_PATHFINDER_HOME", str(home))

    return home


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    """
    一時ディレクトリをデータの保存場所にしたアプリのクライアントを作る関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    test_client: TestClient
        API を呼ぶクライアント
    """
    test_client = TestClient(
        create_app(
            tmp_path / "home", token="test-token",
            allowed_hosts=["testserver"]
        ),
        cookies={cookie_name("test-token"): "test-token"}
    )

    return test_client
