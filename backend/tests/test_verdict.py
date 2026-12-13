from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from ml_quest.verdict import NOT_RECORDED, TOO_LARGE, UNREADABLE
from test_evaluation_summary import write_evaluation

from ml_dashboard.core import results
from ml_dashboard.core.models import ColumnVerdict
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
    # 記録が無いことを, 一覧が灰のバッジを出さないように返す
    assert verdict["recorded"] is False

    # 判定の数を書いた実験
    run_dir = project_dir / "outputs" / RUN
    write_evaluation(
        run_dir, "trivial_test",
        [{"rows": 12, "correct": 5, "trivial_correct": 9,
          "trivial_answer": "no"}], baseline="いつも一番多い答え"
    )
    verdict = client.get(url).json()["verdict"]
    assert verdict["level"] == "bad"
    assert verdict["recorded"] is True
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
    # 記録はあるが判定できないものは, 直す物があるので灰のバッジのまま
    assert response.json()["verdict"]["recorded"] is True
    assert read_verdict(run_dir).reason == TOO_LARGE

    # 判定の予期しないエラーは, 判定できないにする
    def broken(*_: Any) -> None:
        raise OverflowError

    monkeypatch.setattr(results, "verdict_of", broken)
    monkeypatch.setattr(results, "read_quest_verdict", broken)
    response = client.get(url)
    assert response.status_code == 200
    assert response.json()["verdict"]["reason"] == UNREADABLE
    assert response.json()["verdict"]["recorded"] is True
    assert read_verdict(run_dir).reason == UNREADABLE


def test_results_verdict_columns(
    client: TestClient, project_dir: Path
) -> None:
    """
    選んだ指標で列ごとに比べた行があれば, 判定の応答に列ごとの結果が
    入ることを確かめる関数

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
    # 2 つの列の MAE を, いつも平均を返す場合と比べた行
    project_id = register(client, project_dir)
    url = f"/api/projects/{project_id}/runs/{RUN}/results"
    run_dir = project_dir / "outputs" / RUN
    rows = [
        {"metric": "mae", "metric_name": "MAE", "column": column,
         "value": value, "trivial_value": rival,
         "diff_mean": value - rival, "diff_sd": 2.0, "rows": 547,
         "trivial_name": "いつも平均を返す場合"}
        for column, value, rival in (
            ("humidity", 9.474, 12.28), ("pressure", 4.865, 5.352)
        )
    ]
    write_evaluation(run_dir, "trivial_test", rows, baseline=None)
    verdict = client.get(url).json()["verdict"]
    assert verdict["level"] == "good"
    columns = verdict["columns"]
    assert [column["column"] for column in columns] == [
        "humidity", "pressure"
    ]
    assert columns[0]["metric_name"] == "MAE"
    assert columns[0]["small"] is False
    # pressure は緑だが, 差の割合 (約 9%) が小さい
    assert columns[1]["small"] is True
    assert columns[1]["skill"] == pytest.approx(1 - 4.865 / 5.352)
    # 列の語は ML-Quest の column_label の語 (推論の段階と同じ語)
    assert [column["label"] for column in columns] == [
        "上回る", "差が小さい (9%)"
    ]


def test_column_label_filled() -> None:
    """
    列の語が無い値でも, 応答の型が ML-Quest の語を足すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    base = {
        "column": "y", "metric": "mae", "metric_name": "MAE", "value": 1.0,
        "trivial_name": "いつも平均を返す場合", "trivial_value": 2.0,
        "rows": 10,
    }
    small = ColumnVerdict(**base, skill=0.35, level="good", small=True)
    assert small.label == "差が小さい"
    unclear = ColumnVerdict(**base, skill=0.1, level="unclear")
    assert unclear.label == "差がはっきりしない"
    # 受け取った語はそのまま
    given = ColumnVerdict(**base, level="bad", label="下回る")
    assert given.label == "下回る"
