"""
指標の表 (ML-Quest の METRICS) から引く向きと意味の文を確かめるテスト

学習・評価の画面が, 問題の設定の画面と同じ表で指標を読むことを確かめる
"""

from pathlib import Path

import ml_quest
from fastapi.testclient import TestClient
from test_briefs import RUN, umbrella_problem, write_problem

from ml_dashboard.core.evaluation_summary import metric_better
from ml_dashboard.core.metric_table import (
    metric_directions,
    metric_notes,
    table_better,
)

from test_api import register


def test_metric_directions_follow_ml_quest() -> None:
    """
    向きの表は ML-Quest の metric_better と同じで, 選べない指標
    (METRIC_EXTRA_BETTER) も持ち, 向きの無い other は持たないことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    directions = metric_directions()

    for item in ml_quest.METRICS:
        better = ml_quest.metric_better(item["value"])
        if better is None:
            assert item["value"] not in directions
        else:
            assert directions[item["value"]] == better
    for metric, better in ml_quest.METRIC_EXTRA_BETTER.items():
        assert directions[metric] == better
    assert directions["acc"] == directions["accuracy"] == "higher"
    assert directions["uplift_at_k"] == "higher"
    assert "other" not in directions


def test_table_better_reads_last_segment() -> None:
    """
    学習の記録の名前 (valid/<指標>) は最後の / の後で引き, 表に無い名前は
    None を返すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert table_better("valid/reward") == "higher"
    assert table_better("valid/cer") == "lower"
    assert table_better("train/acc") == "higher"
    # 選べない指標も ML-Quest の表の向き
    assert table_better("valid/ndcg_at_k") == "higher"
    assert table_better("presentation_auc") == "higher"
    # RMSE を監視する名前と表に無い指標は, 名前から推し量る側に任せる
    assert table_better("valid/mse") is None
    assert table_better("f1") is None


def test_metric_better_prefers_table() -> None:
    """
    評価の better に無い列は, 表にある名前なら表の向きを使うことを
    確かめる関数 (column_distance は名前の語では決まらなかった)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert metric_better("column_distance", None, None) == "lower"
    assert metric_better("column_distance", "valid/x", "max") == "lower"
    # 表に無い名前は今までどおり語で推し量る
    assert metric_better("f1", None, None) == "higher"
    assert metric_better("mse", None, None) == "lower"


def test_metric_notes_follow_problem() -> None:
    """
    問題の設定を渡すと loss はその役割の文になり, 渡さなければ共通の文で
    あることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    common = metric_notes()
    assert common["loss"] == ml_quest.METRIC_SHARED_NOTES["loss"]
    assert common["acc"] == common["accuracy"]
    assert common["ari"] == ml_quest.METRIC_EXTRA_NOTES["ari"]
    assert "other" not in common

    classified = metric_notes(umbrella_problem())
    assert classified["loss"] == ml_quest.metric_note(
        "loss", umbrella_problem()
    )
    assert classified["loss"] != common["loss"]
    assert classified["accuracy"] == common["accuracy"]


def test_results_metric_notes(client: TestClient, project_dir: Path) -> None:
    """
    実験の結果の API が, 問題の設定のコピーに合う意味の文を返し, コピーの
    無い実験では空を返すことを確かめる関数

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
    url = f"/api/projects/{project_id}/runs/{RUN}/results"
    run_dir = project_dir / "outputs" / RUN

    assert client.get(url).json()["metric_notes"] == {}

    write_problem(run_dir, umbrella_problem())
    notes = client.get(url).json()["metric_notes"]
    assert notes == metric_notes(umbrella_problem())
    assert notes["loss"] != ml_quest.METRIC_SHARED_NOTES["loss"]


def test_metric_better_prefers_monitor() -> None:
    """
    監視する指標と同じ名前の列は, 表より監視の向き (実験が実際に最良を
    選んだ向き) を使い, 学習曲線の向きとそろうことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 監視の向きを手で max にした実験は, 表 (lower) より監視の向き
    assert metric_better(
        "column_distance", "valid/column_distance", "max"
    ) == "higher"
    # 監視しない列は表の向きのまま
    assert metric_better("column_distance", "valid/loss", "max") == "lower"
