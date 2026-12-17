from pathlib import Path
from typing import Any, Optional

import pytest
import yaml
from fastapi.testclient import TestClient
from test_evaluation_summary import write_evaluation

from ml_dashboard.core.chain_verdicts import CHAIN_MISSING, run_label

from test_api import register

# 評価を持たせる実験
RUN = "demo/2026-11-08/10-00-00"

# 傘の課題の問題の識別子
PROBLEM_ID = "abcdef012345"

# 傘の課題の結論の判定の写し (答え合わせできた 11 日で黄)
UNCLEAR_COPY = {
    "level": "unclear", "verdict": "unknown", "label": "確認できない",
    "heading": "差がはっきりしない理由",
    "reason": (
        "確認できない。問題の設定で決めた損得で数えると、答え合わせできた "
        "11 日の損は 10 でした。いつも傘を持っていく場合の損は 8 で、"
        "差があるとは言えません。"
    ),
}


def write_umbrella(run_dir: Path, problems_dir: Path, part: str) -> None:
    """
    実験に, 2 つの段に分けた傘の課題の段のコピーを置く関数

    Parameters
    ----------
    run_dir: Path
        コピーを置く実験のディレクトリ
    problems_dir: Path
        元の問題の設定を置く問題の保存場所
    part: str
        コピーの元の段の名前 (天気か傘)

    Returns
    ----------
    None
    """
    # 2 段目は 1 段目の出力 (湿度) をつなぐ
    origin = {
        "format_version": 3, "name": "3 日後に傘を持っていくか",
        "ml": {"use": True, "parts": [
            {"id": "天気", "target": {"column": "湿度"}},
            {"id": "傘", "target": {"column": "umbrella"}, "from": [
                {"part": "天気", "output": "湿度", "column": "湿度"}
            ]},
        ]},
    }
    origin_path = problems_dir / PROBLEM_ID / "problem.yaml"
    origin_path.parent.mkdir(parents=True, exist_ok=True)
    origin_path.write_text(
        yaml.safe_dump(origin, allow_unicode=True), encoding="utf-8"
    )
    copy = {
        "format_version": 3, "name": "3 日後に傘を持っていくか",
        "origin": str(origin_path), "origin_part": part,
        "ml": {"use": True, "parts": [{"id": part}]},
    }
    (run_dir / "problem.yaml").write_text(
        yaml.safe_dump(copy, allow_unicode=True), encoding="utf-8"
    )


def write_result(
    results_dir: Path, result_id: str, created_at: str,
    copy: Optional[dict[str, Any]], experiment: str = RUN,
    problem_id: str = PROBLEM_ID
) -> None:
    """
    推論の段階の保存場所に, 段をつないだ結果の記録を置く関数

    Parameters
    ----------
    results_dir: Path
        推論の段階の保存場所の results
    result_id: str
        結果の id
    created_at: str
        推論した時刻
    copy: Optional[dict[str, Any]]
        結論の判定の写し (None なら写しの無い前の形の結果)
    experiment: str = RUN
        最後の段の元の実験の場所
    problem_id: str = PROBLEM_ID
        問題の識別子

    Returns
    ----------
    None
    """
    meta: dict[str, Any] = {
        "format_version": 3, "created_at": created_at,
        "chain": {
            "problem_id": problem_id, "problem": "3 日後に傘を持っていくか",
            "parts": [
                {"id": "天気", "experiment": "weather/2026-11-08/09-00-00"},
                {"id": "傘", "experiment": experiment},
            ],
        },
    }
    if copy is not None:
        meta["chain_verdict"] = copy
    place = results_dir / result_id
    place.mkdir(parents=True)
    (place / "result.yaml").write_text(
        yaml.safe_dump(meta, allow_unicode=True), encoding="utf-8"
    )


def test_results_chain_verdict(
    client: TestClient, project_dir: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    傘の課題の 2 段目の実験の判定に, 推論の段階が数えた段をつないだ判定
    (結論と同じ黄の「確認できない」) が並ぶことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        問題と推論の段階の保存場所を置くディレクトリ
    monkeypatch: pytest.MonkeyPatch
        推論の段階の保存場所の環境変数を替える

    Returns
    ----------
    None
    """
    results_dir = tmp_path / "provide" / "results"
    monkeypatch.setenv("ML_PROVIDE_HOME", str(tmp_path / "provide"))
    project_id = register(client, project_dir)
    url = f"/api/projects/{project_id}/runs/{RUN}/results"
    run_dir = project_dir / "outputs" / RUN
    write_evaluation(
        run_dir, "trivial_test",
        [{"rows": 90, "correct": 80, "trivial_correct": 60,
          "trivial_answer": "0"}], baseline=None
    )

    # 段に分けた問題でなければ出さない
    assert client.get(url).json()["verdict"]["chain"] is None

    # 2 段目で, 推論の段階で段をつないでいなければ, 出ることの文
    write_umbrella(run_dir, tmp_path / "problems", "傘")
    verdict = client.get(url).json()["verdict"]
    assert verdict["level"] == "good"
    assert verdict["chain"] == {
        "level": None, "label": None, "heading": None, "reason": None,
        "note": CHAIN_MISSING,
    }

    # 別の問題と別の実験の結果は使わない
    write_result(results_dir, "a-other", "2026-12-10T10:00:00+09:00",
                 {**UNCLEAR_COPY, "level": "bad"}, problem_id="fedcba987654")
    write_result(results_dir, "b-other", "2026-12-10T10:00:00+09:00",
                 {**UNCLEAR_COPY, "level": "bad"},
                 experiment="demo/2026-11-08/11-00-00")
    assert client.get(url).json()["verdict"]["chain"]["note"] == CHAIN_MISSING

    # 一番新しい結果の写しを, そのまま並べる (結論と同じ判定と文)
    write_result(results_dir, "c-old", "2026-12-09T10:00:00+09:00", {
        **UNCLEAR_COPY, "level": "good", "verdict": "reliable",
        "label": "当てになる", "heading": "当てにできる理由",
    })
    write_result(results_dir, "d-new", "2026-12-11T10:00:00+09:00",
                 UNCLEAR_COPY)
    verdict = client.get(url).json()["verdict"]
    assert verdict["level"] == "good"
    assert verdict["chain"] == {
        "level": "unclear", "label": "確認できない",
        "heading": "差がはっきりしない理由",
        "reason": UNCLEAR_COPY["reason"], "note": None,
    }

    # 一番新しい結果に写しが無ければ (前の形の結果), 出ることの文
    write_result(results_dir, "e-plain", "2026-12-12T10:00:00+09:00", None)
    assert client.get(url).json()["verdict"]["chain"]["note"] == CHAIN_MISSING

    # 1 段目の実験には出さない
    write_umbrella(run_dir, tmp_path / "problems", "天気")
    assert client.get(url).json()["verdict"]["chain"] is None


def test_broken_results_are_skipped(
    client: TestClient, project_dir: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    読めない結果の記録と形の違う写しは飛ばし, 画面を止めないことを確かめる
    関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        問題と推論の段階の保存場所を置くディレクトリ
    monkeypatch: pytest.MonkeyPatch
        推論の段階の保存場所の環境変数を替える

    Returns
    ----------
    None
    """
    results_dir = tmp_path / "provide" / "results"
    monkeypatch.setenv("ML_PROVIDE_HOME", str(tmp_path / "provide"))
    project_id = register(client, project_dir)
    url = f"/api/projects/{project_id}/runs/{RUN}/results"
    run_dir = project_dir / "outputs" / RUN
    write_evaluation(
        run_dir, "trivial_test",
        [{"rows": 90, "correct": 80, "trivial_correct": 60,
          "trivial_answer": "0"}], baseline=None
    )
    write_umbrella(run_dir, tmp_path / "problems", "傘")
    write_result(results_dir, "a-good", "2026-12-09T10:00:00+09:00",
                 UNCLEAR_COPY)
    (results_dir / "b-broken").mkdir()
    (results_dir / "b-broken" / "result.yaml").write_text(
        "chain: [", encoding="utf-8"
    )
    response = client.get(url)
    assert response.status_code == 200, response.text
    assert response.json()["verdict"]["chain"]["label"] == "確認できない"

    # 形の違う写し (文が無い) は, 写しが無いのと同じ
    write_result(results_dir, "c-wrong", "2026-12-10T10:00:00+09:00",
                 {**UNCLEAR_COPY, "reason": None})
    assert client.get(url).json()["verdict"]["chain"]["note"] == CHAIN_MISSING


def test_run_label() -> None:
    """
    実験の場所を, 推論の段階が結果に残す形にすることを確かめる関数

    Returns
    ----------
    None
    """
    assert run_label(Path("/p/outputs/demo/2026-11-08/10-00-00")) == RUN
    # 最も深い outputs の下
    assert run_label(
        Path("/outputs/x/outputs/demo/2026-11-08/10-00-00")
    ) == RUN
    assert run_label(Path("/p/runs/10-00-00")) == "10-00-00"
