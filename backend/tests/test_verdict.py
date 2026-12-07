from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from ml_quest.verdict import NOT_RECORDED, TOO_LARGE, UNREADABLE
from test_evaluation_summary import write_evaluation

from ml_dashboard.core import results
from ml_dashboard.core.results import read_verdict

from test_api import register

# 評価を持たせる実験
RUN = "demo/2026-11-08/10-00-00"


def test_results_verdict(client: TestClient, project_dir: Path) -> None:
    """
    実験の任意のファイルの API が判定を返すことを確かめる関数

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
    # 評価の無い実験は判定できない
    project_id = register(client, project_dir)
    url = f"/api/projects/{project_id}/runs/{RUN}/results"
    verdict = client.get(url).json()["verdict"]
    assert verdict["level"] == "unknown"
    assert verdict["reason"] == NOT_RECORDED

    # 判定の数を書いた実験
    run_dir = project_dir / "outputs" / RUN
    write_evaluation(
        run_dir, "trivial_test",
        [{"rows": 12, "correct": 5, "trivial_correct": 9,
          "trivial_answer": "no"}], baseline="いつも一番多い答え"
    )
    verdict = client.get(url).json()["verdict"]
    assert verdict["level"] == "bad"
    assert verdict["split"] == "test"
    assert verdict["p_value"] == pytest.approx(0.0142527818679)
    assert read_verdict(run_dir).level == "bad"


def test_results_verdict_errors(
    client: TestClient, project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    極端に大きい行の数を判定しないことと, 判定の予期しないエラーで実験の
    任意のファイルの API が 500 にならないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    None
    """
    # lgamma が溢れる大きさの行の数は, 大きすぎるとして判定しない
    project_id = register(client, project_dir)
    url = f"/api/projects/{project_id}/runs/{RUN}/results"
    run_dir = project_dir / "outputs" / RUN
    write_evaluation(
        run_dir, "trivial_test",
        [{"rows": 10 ** 400, "correct": 1, "trivial_correct": 1}],
        baseline="いつも一番多い答え"
    )
    response = client.get(url)
    assert response.status_code == 200
    assert response.json()["verdict"]["reason"] == TOO_LARGE
    assert read_verdict(run_dir).reason == TOO_LARGE

    # 判定の予期しないエラーは, 判定できないにする
    def broken(*_: Any) -> None:
        raise OverflowError

    monkeypatch.setattr(results, "verdict_of", broken)
    monkeypatch.setattr(results, "read_quest_verdict", broken)
    response = client.get(url)
    assert response.status_code == 200
    assert response.json()["verdict"]["reason"] == UNREADABLE
    assert read_verdict(run_dir).reason == UNREADABLE
