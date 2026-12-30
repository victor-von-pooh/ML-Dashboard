import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pytest
import yaml
from fastapi.testclient import TestClient
from test_evaluation_summary import write_evaluation
from test_problems import write_problem

from ml_dashboard.core import chain_verdicts
from ml_dashboard.core.briefs import (
    CHAIN_PART_NOTE,
    CHAIN_PART_NOTE_UNKNOWN,
    PART_NOTE,
)
from ml_dashboard.core.chain_verdicts import (
    CHAIN_MISSING,
    CHAIN_STALE,
    evaluation_time,
    run_label,
)

from conftest import write_run
from test_api import register

# 評価を持たせる実験
RUN = "demo/2026-11-08/10-00-00"

# 傘の課題の問題の識別子
PROBLEM_ID = "abcdef012345"

# 評価のファイルを書いたことにする時刻と, コピーで判定を確かめた時刻
EVALUATED_AT = "2026-12-01T10:00:00+09:00"
WRITTEN_AT = "2026-12-09T10:00:00+09:00"

# 傘の課題の結論の判定のコピー (答え合わせできた 11 日で黄)
UNCLEAR_COPY = {
    "level": "unclear", "verdict": "unknown", "label": "差がはっきりしない",
    "heading": "差がはっきりしない理由",
    "reason": (
        "差がはっきりしない。問題の設定で決めた損得で数えると、答え合わせ"
        "できた 11 日の損は 10 でした。いつも傘を持っていく場合の損は 8 で、"
        "差があるとは言えません。"
    ),
    "written_at": WRITTEN_AT,
}


def touch_evaluations(run_dir: Path, at: str = EVALUATED_AT) -> None:
    """
    実験の評価のファイル全ての更新時刻を, 決めた時刻にする関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    at: str = EVALUATED_AT
        更新時刻 (時刻帯の付いた ISO 8601 の文字列)

    Returns
    ----------
    None
    """
    stamp = datetime.fromisoformat(at).timestamp()
    for path in (run_dir / "evaluations").iterdir():
        os.utime(path, (stamp, stamp), follow_symlinks=False)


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
        結論の判定のコピー (None ならコピーの無い前の形の結果)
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
    (結論と同じ黄の「差がはっきりしない」) が並ぶことを確かめる関数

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
    touch_evaluations(run_dir)

    # 段に分けた問題でなければ出さない
    assert client.get(url).json()["verdict"]["chain"] is None

    # 2 段目で, 推論の段階で段をつないでいなければ, 案内する文
    write_umbrella(run_dir, tmp_path / "problems", "傘")
    verdict = client.get(url).json()["verdict"]
    assert verdict["level"] == "good"
    assert verdict["chain"] == {
        "level": None, "label": None, "heading": None, "reason": None,
        "note": CHAIN_MISSING, "stale_note": None,
    }
    # 見出しはこの段だけの判定のままなので, 文も変えない
    assert verdict["part_note"] == PART_NOTE

    # 別の問題と別の実験の結果は使わない
    write_result(results_dir, "a-other", "2026-12-10T10:00:00+09:00",
                 {**UNCLEAR_COPY, "level": "bad"}, problem_id="fedcba987654")
    write_result(results_dir, "b-other", "2026-12-10T10:00:00+09:00",
                 {**UNCLEAR_COPY, "level": "bad"},
                 experiment="demo/2026-11-08/11-00-00")
    assert client.get(url).json()["verdict"]["chain"]["note"] == CHAIN_MISSING

    # 一番新しい結果のコピーを, そのまま並べる (結論と同じ判定と文)
    write_result(results_dir, "c-old", "2026-12-09T10:00:00+09:00", {
        **UNCLEAR_COPY, "level": "good", "verdict": "reliable",
        "label": "当てになる", "heading": "当てにできる理由",
    })
    write_result(results_dir, "d-new", "2026-12-11T10:00:00+09:00",
                 UNCLEAR_COPY)
    verdict = client.get(url).json()["verdict"]
    assert verdict["level"] == "good"
    # 見出しは段をつないだ判定になるので, 下に並べるこの段だけの判定に,
    # 見出しの判定との違いを伝える文を添える
    assert verdict["part_note"] == CHAIN_PART_NOTE
    assert verdict["chain"] == {
        "level": "unclear", "label": "差がはっきりしない",
        "heading": "差がはっきりしない理由",
        "reason": UNCLEAR_COPY["reason"], "note": None, "stale_note": None,
    }

    # 一番新しい結果にコピーが無ければ (前の形の結果), 案内する文
    write_result(results_dir, "e-plain", "2026-12-12T10:00:00+09:00", None)
    assert client.get(url).json()["verdict"]["chain"]["note"] == CHAIN_MISSING

    # 時刻は時刻帯をそろえて比べる (文字の順では 2026-12-12T20:00:00+09:00
    # が後だが, 協定世界時では 2026-12-12T11:00:00Z の方が後)
    write_result(results_dir, "f-tokyo", "2026-12-12T20:00:00+09:00",
                 {**UNCLEAR_COPY, "level": "bad", "label": "当てにならない"})
    write_result(results_dir, "g-utc", "2026-12-12T11:00:00+00:00",
                 UNCLEAR_COPY)
    assert client.get(url).json()["verdict"]["chain"]["level"] == "unclear"
    # 読めない時刻は一番古いものとみなす
    write_result(results_dir, "h-broken-time", "きのう",
                 {**UNCLEAR_COPY, "level": "bad", "label": "当てにならない"})
    assert client.get(url).json()["verdict"]["chain"]["level"] == "unclear"

    # この段の判定が灰でも, 段をつないだ判定を並べ, この段だけで数えた
    # ことを伝える文を添える (この段だけの判定は下に並ぶため). 灰は良く
    # 出たわけではないので, 良く出ることを言う文は除く
    (run_dir / "evaluations" / "trivial_test.json").unlink()
    verdict = client.get(url).json()["verdict"]
    assert verdict["level"] == "unknown"
    assert verdict["chain"]["level"] == "unclear"
    assert verdict["part_note"] == CHAIN_PART_NOTE_UNKNOWN

    # 1 段目の実験には出さない (文も今のまま)
    write_umbrella(run_dir, tmp_path / "problems", "天気")
    verdict = client.get(url).json()["verdict"]
    assert verdict["chain"] is None
    assert verdict["part_note"] is None


def test_unfinished_with_chain(
    client: TestClient, project_dir: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    見出しが段をつないだ判定なら, この段の比べ残しを見出しの色の理由にしない
    ことを確かめる関数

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
    monkeypatch.setenv("ML_PROVIDE_HOME", str(tmp_path / "provide"))
    project_id = register(client, project_dir)
    url = f"/api/projects/{project_id}/runs/{RUN}/results"
    run_dir = project_dir / "outputs" / RUN
    for name, row in (
        ("trivial_test", {"rows": 90, "correct": 80, "trivial_correct": 60,
                          "trivial_answer": "0"}),
        ("failed_evaluations", {"name": "今のやり方との比較"}),
    ):
        write_evaluation(run_dir, name, [row], baseline=None)
    touch_evaluations(run_dir)
    write_umbrella(run_dir, tmp_path / "problems", "傘")

    # 段をつないだ判定がまだ無ければ, 見出しはこの段の判定
    results = client.get(url).json()
    assert results["verdict"]["level"] == "unclear"
    assert results["verdict"]["chain"]["level"] is None
    assert results["unfinished"] == "evaluations"

    write_result(tmp_path / "provide" / "results", "a-new",
                 "2026-12-11T10:00:00+09:00", UNCLEAR_COPY)
    results = client.get(url).json()
    assert results["verdict"]["chain"]["level"] == "unclear"
    assert results["unfinished"] is None


def test_broken_results_are_skipped(
    client: TestClient, project_dir: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    読めない結果の記録と形の違うコピーは飛ばし, 画面を止めないことを確かめる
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
    touch_evaluations(run_dir)
    write_umbrella(run_dir, tmp_path / "problems", "傘")
    write_result(results_dir, "a-good", "2026-12-09T10:00:00+09:00",
                 UNCLEAR_COPY)
    (results_dir / "b-broken").mkdir()
    (results_dir / "b-broken" / "result.yaml").write_text(
        "chain: [", encoding="utf-8"
    )
    response = client.get(url)
    assert response.status_code == 200, response.text
    assert response.json()["verdict"]["chain"]["label"] == (
        "差がはっきりしない"
    )

    # 形の違うコピー (文が無い) は, コピーが無いのと同じ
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
    # ML-Provide の result_names.run_label のテストと同じ入力と答え
    assert run_label(Path("/p/outputs/exp/2026-01-01/09-00-00")) == (
        "exp/2026-01-01/09-00-00"
    )
    assert run_label(Path("/somewhere/run")) == "run"
    assert run_label(Path("/p/outputs/demo/2026-11-08/10-00-00")) == RUN
    # 最も深い outputs の下
    assert run_label(
        Path("/outputs/x/outputs/demo/2026-11-08/10-00-00")
    ) == RUN
    assert run_label(Path("/p/runs/10-00-00")) == "10-00-00"


def test_skipped_results(
    client: TestClient, project_dir: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    リンクの記録, 大きすぎる記録, 書いている途中で残った記録, リンクの results
    を読まず, 問題の識別子を含まない記録は YAML を解かずに飛ばすことを確かめる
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
        推論の段階の保存場所の環境変数と, YAML を解く関数を替える

    Returns
    ----------
    None
    """
    home = tmp_path / "provide"
    results_dir = home / "results"
    monkeypatch.setenv("ML_PROVIDE_HOME", str(home))
    project_id = register(client, project_dir)
    url = f"/api/projects/{project_id}/runs/{RUN}/results"
    run_dir = project_dir / "outputs" / RUN
    write_evaluation(
        run_dir, "trivial_test",
        [{"rows": 90, "correct": 80, "trivial_correct": 60,
          "trivial_answer": "0"}], baseline=None
    )
    touch_evaluations(run_dir)
    write_umbrella(run_dir, tmp_path / "problems", "傘")
    assert PART_NOTE != CHAIN_PART_NOTE

    # 外に置いた記録へのリンクは読まない
    outside = tmp_path / "outside"
    write_result(outside, "a-link", "2026-12-11T10:00:00+09:00", UNCLEAR_COPY)
    (results_dir / "a-link").mkdir(parents=True)
    (results_dir / "a-link" / "result.yaml").symlink_to(
        outside / "a-link" / "result.yaml"
    )
    assert client.get(url).json()["verdict"]["chain"]["note"] == CHAIN_MISSING

    # 4 MiB を超える記録は読まない
    write_result(results_dir, "b-large", "2026-12-11T10:00:00+09:00",
                 {**UNCLEAR_COPY, "reason": "あ" * (2 * 1024 * 1024)})
    assert client.get(url).json()["verdict"]["chain"]["note"] == CHAIN_MISSING

    # 推論の段階が書いている途中で落ちて残った記録は読まない
    write_result(results_dir, ".b-unfinished", "2026-12-11T10:00:00+09:00",
                 UNCLEAR_COPY)
    assert client.get(url).json()["verdict"]["chain"]["note"] == CHAIN_MISSING

    # 問題の識別子を含まない記録は, YAML を解かない
    write_result(results_dir, "c-other", "2026-12-11T10:00:00+09:00",
                 UNCLEAR_COPY, problem_id="fedcba987654")
    parsed: list[str] = []
    original = chain_verdicts.yaml.safe_load

    def counted(stream: object) -> object:
        # (他の所がファイルから読む YAML は数えない)
        if isinstance(stream, str):
            parsed.append(stream)
        return original(stream)

    monkeypatch.setattr(chain_verdicts.yaml, "safe_load", counted)
    assert client.get(url).json()["verdict"]["chain"]["note"] == CHAIN_MISSING
    assert not any("fedcba987654" in text for text in parsed)
    monkeypatch.setattr(chain_verdicts.yaml, "safe_load", original)

    # results がリンクなら読まない
    shutil.rmtree(results_dir)
    write_result(outside, "d-good", "2026-12-11T10:00:00+09:00", UNCLEAR_COPY)
    results_dir.symlink_to(outside, target_is_directory=True)
    assert client.get(url).json()["verdict"]["chain"]["note"] == CHAIN_MISSING


def test_stale_copy(
    client: TestClient, project_dir: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    実験の評価のファイルがコピーの確かめた時刻より新しければ, 推論の段階で
    今の判定になると伝える文を添えることを確かめる関数

    比べ方は ML-Provide と同じ
    (evaluations/ の直下の .json の, リンクをたどらない更新時刻)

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
    touch_evaluations(run_dir)
    write_umbrella(run_dir, tmp_path / "problems", "傘")
    write_result(results_dir, "a-copy", "2026-12-09T09:00:00+09:00",
                 UNCLEAR_COPY)
    evaluations = run_dir / "evaluations"

    def chain() -> dict[str, Any]:
        found: dict[str, Any] = client.get(url).json()["verdict"]["chain"]
        return found

    # 確かめた後に評価が変わっていなければ, 文を添えない
    assert chain()["stale_note"] is None

    # 確かめた後に評価が変われば, コピーはそのまま出して文を添える
    touch_evaluations(run_dir, "2026-12-10T10:00:00+09:00")
    found = chain()
    assert found["stale_note"] == CHAIN_STALE
    assert found["label"] == "差がはっきりしない"
    assert found["reason"] == UNCLEAR_COPY["reason"]

    # 時刻は時刻帯をそろえて比べる (協定世界時では確かめた時刻より前)
    touch_evaluations(run_dir, "2026-12-09T00:30:00+00:00")
    assert chain()["stale_note"] is None

    # 比べないもの: . で始まるもの, .json でないもの, ディレクトリ, リンク
    later = datetime.fromisoformat("2026-12-10T10:00:00+09:00").timestamp()
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    (evaluations / ".hidden.json").write_text("{}", encoding="utf-8")
    (evaluations / "notes.txt").write_text("", encoding="utf-8")
    (evaluations / "folder.json").mkdir()
    (evaluations / "link.json").symlink_to(outside)
    for path in evaluations.iterdir():
        if path.name != "trivial_test.json":
            os.utime(path, (later, later), follow_symlinks=False)
    os.utime(outside, (later, later))
    assert chain()["stale_note"] is None

    # 時刻帯の無い written_at は, この機械の時刻帯とみなす
    local = datetime.fromtimestamp(later).replace(microsecond=0)
    write_result(results_dir, "b-naive", "2026-12-10T09:00:00+09:00", {
        **UNCLEAR_COPY, "written_at": local.isoformat(),
    })
    touch_evaluations(run_dir, local.astimezone().isoformat())
    assert chain()["stale_note"] is None
    os.utime(
        evaluations / "trivial_test.json", (later + 60, later + 60),
        follow_symlinks=False,
    )
    assert chain()["stale_note"] == CHAIN_STALE

    # written_at が無いか読めないコピーは, 評価のファイルがあれば文を添える
    no_time = {k: v for k, v in UNCLEAR_COPY.items() if k != "written_at"}
    write_result(results_dir, "c-no-time", "2026-12-11T09:00:00+09:00",
                 no_time)
    assert chain()["stale_note"] == CHAIN_STALE
    write_result(results_dir, "d-bad-time", "2026-12-12T09:00:00+09:00",
                 {**UNCLEAR_COPY, "written_at": "きのう"})
    assert chain()["stale_note"] == CHAIN_STALE

    # 評価のファイルが無ければ比べない
    shutil.rmtree(evaluations)
    evaluations.mkdir()
    (evaluations / ".hidden.json").write_text("{}", encoding="utf-8")
    assert chain()["stale_note"] is None

    # evaluations/ がリンクなら比べない (画面は判定を出さないので, 時刻を
    # 求める関数で確かめる)
    target = tmp_path / "linked-evaluations"
    target.mkdir()
    (target / "trivial_test.json").write_text("{}", encoding="utf-8")
    shutil.rmtree(evaluations)
    evaluations.symlink_to(target, target_is_directory=True)
    assert evaluation_time(run_dir) is None
    assert evaluation_time(target.parent / "missing") is None


def test_unreadable_evaluation_time(
    client: TestClient, project_dir: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    評価のファイルの時刻を読めなくても, 文を添えないだけで段をつないだ判定は
    出すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        問題と推論の段階の保存場所を置くディレクトリ
    monkeypatch: pytest.MonkeyPatch
        推論の段階の保存場所の環境変数と, 評価のファイルの時刻を求める
        関数を替える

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
    # (確かめた後に評価が変わった実験. 読めれば文を添える)
    touch_evaluations(run_dir, "2026-12-10T10:00:00+09:00")
    write_umbrella(run_dir, tmp_path / "problems", "傘")
    write_result(results_dir, "a-copy", "2026-12-09T09:00:00+09:00",
                 UNCLEAR_COPY)
    assert client.get(url).json()["verdict"]["chain"]["stale_note"] == (
        CHAIN_STALE
    )

    # 評価のファイルの時刻を読めなければ (lstat の OSError), 文を添えずに
    # 判定を出す (判定は lstat を他でも呼ぶので, 時刻を求める関数を替える)
    def broken(run: Path) -> Optional[float]:
        raise PermissionError(f"読めません: {run}")

    monkeypatch.setattr(chain_verdicts, "evaluation_time", broken)
    found = client.get(url).json()["verdict"]["chain"]
    assert found["label"] == "差がはっきりしない"
    assert found["reason"] == UNCLEAR_COPY["reason"]
    assert found["stale_note"] is None


def test_list_verdicts(
    client: TestClient, project_dir: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    実験の一覧の判定が, 判定のカードの見出しと同じく, 段をつないだ判定の
    コピーがあればその判定になり, 推論の段階の結果を 1 回の応答で 1 回だけ
    読むことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        問題と推論の段階の保存場所を置くディレクトリ
    monkeypatch: pytest.MonkeyPatch
        推論の段階の保存場所の環境変数と, 結果を読む関数を替える

    Returns
    ----------
    None
    """
    home = tmp_path / "provide"
    results_dir = home / "results"
    monkeypatch.setenv("ML_PROVIDE_HOME", str(home))
    project_id = register(client, project_dir)
    url = f"/api/projects/{project_id}/runs"
    other = "demo/2026-11-08/12-00-00"
    write_run(project_dir, "12-00-00")
    # この段だけの判定はどちらも緑
    for run in (RUN, other):
        run_dir = project_dir / "outputs" / run
        write_evaluation(
            run_dir, "trivial_test",
            [{"rows": 90, "correct": 80, "trivial_correct": 60,
              "trivial_answer": "0"}], baseline=None
        )
        touch_evaluations(run_dir)
        write_umbrella(run_dir, tmp_path / "problems", "傘")

    def verdicts() -> dict[str, Any]:
        return {
            run["id"]: run["verdict"] for run in client.get(url).json()
        }

    # コピーが無ければ, この段だけの判定のまま
    assert verdicts()[RUN]["level"] == "good"

    # コピーがあれば, その色とラベルにし, この段だけの文と数は除く
    write_result(results_dir, "a-bad", "2026-12-11T10:00:00+09:00", {
        **UNCLEAR_COPY, "level": "bad", "verdict": "unreliable",
        "label": "当てにならない", "heading": "なぜ当てにできないか",
    })
    found = verdicts()
    assert found[RUN]["level"] == "bad"
    assert found[RUN]["title"] == "当てにならない"
    assert found[RUN]["text"] is None and found[RUN]["chance"] is None
    assert found[RUN]["reason"] is None
    assert found[RUN]["recorded"] is True
    # 別の実験を最後の段に使った結果は使わない
    assert found[other]["level"] == "good"

    # 選んだ指標の列ごとの判定は残す (画面が評価の列の先頭を決めるのに
    # 使うため)
    write_evaluation(
        project_dir / "outputs" / RUN, "trivial_test",
        [{"metric": "mae", "metric_name": "MAE", "column": column,
          "value": 9.0, "trivial_value": 12.0, "diff_mean": -3.0,
          "diff_sd": 2.0, "rows": 547, "trivial_name": "いつも平均を返す場合"}
         for column in ("humidity", "pressure")], baseline=None
    )
    found = verdicts()
    assert found[RUN]["level"] == "bad"
    assert [column["metric"] for column in found[RUN]["columns"]] == [
        "mae", "mae"
    ]

    # 灰のコピーは, 理由の文も出す (この段の判定が記録の無い灰でも)
    (project_dir / "outputs" / RUN / "evaluations" / "trivial_test.json"
     ).unlink()
    reason = "答えの日の実際の値が、渡した表にまだありません。"
    write_result(results_dir, "b-unknown", "2026-12-12T10:00:00+09:00", {
        **UNCLEAR_COPY, "level": "unknown", "verdict": "unknown",
        "label": "判定できない", "heading": "なぜ判定できないか",
        "reason": reason,
    })
    found = verdicts()
    assert found[RUN]["level"] == "unknown"
    assert found[RUN]["reason"] == reason
    assert found[RUN]["recorded"] is True

    # 推論の段階の結果と元の問題の設定は, 1 回の応答で 1 回だけ読む
    scans: list[str] = []
    origins: list[object] = []
    scan = chain_verdicts.newest_results
    last = chain_verdicts.last_part_problem

    def counted_scan(problem_id: str, place: Path) -> Any:
        scans.append(problem_id)
        return scan(problem_id, place)

    def counted_last(problem: dict[str, Any]) -> Any:
        origins.append(problem)
        return last(problem)

    monkeypatch.setattr(chain_verdicts, "newest_results", counted_scan)
    monkeypatch.setattr(chain_verdicts, "last_part_problem", counted_last)
    verdicts()
    assert scans == [PROBLEM_ID]
    assert len(origins) == 1


def test_problem_runs_verdicts(
    client: TestClient, project_dir: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    問題の実験の一覧 (ML-Studio が読む) の判定も, 段をつないだ判定の
    コピーがあれば判定のカードの見出しと同じ判定になることを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        問題と推論の段階の保存場所を置くディレクトリ (ML-Pathfinder の
        保存場所はこの下の pathfinder)
    monkeypatch: pytest.MonkeyPatch
        推論の段階の保存場所の環境変数を替える

    Returns
    ----------
    None
    """
    home = tmp_path / "provide"
    monkeypatch.setenv("ML_PROVIDE_HOME", str(home))
    write_problem(tmp_path / "pathfinder", "umbrella", {
        "format_version": 2, "name": "3 日後に傘を持っていくか",
        "project": {"path": str(project_dir)}
    }, 1_000)
    url = "/api/problems/umbrella/runs"
    run_dir = project_dir / "outputs" / RUN
    write_evaluation(
        run_dir, "trivial_test",
        [{"rows": 90, "correct": 80, "trivial_correct": 60,
          "trivial_answer": "0"}], baseline=None
    )
    touch_evaluations(run_dir)
    write_umbrella(run_dir, tmp_path / "problems", "傘")

    def verdict() -> dict[str, Any]:
        runs = client.get(url).json()["runs"]
        found: dict[str, Any] = next(
            run["verdict"] for run in runs if run["id"] == RUN
        )
        return found

    # コピーが無ければ, この段だけの判定
    assert verdict()["level"] == "good"

    # コピーがあれば, その色とラベル
    write_result(home / "results", "a-unclear", "2026-12-11T10:00:00+09:00",
                 UNCLEAR_COPY)
    found = verdict()
    assert found["level"] == "unclear"
    assert found["title"] == "差がはっきりしない"
    assert found["text"] is None
