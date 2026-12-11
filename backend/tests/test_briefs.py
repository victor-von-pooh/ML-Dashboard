from pathlib import Path
from typing import Any

import yaml
from fastapi.testclient import TestClient
from test_evaluation_summary import write_evaluation

from ml_dashboard.core.briefs import negate, read_run_problem, verb_of

from test_api import register

# 問題の設定を持たせる実験
RUN = "demo/2026-11-08/10-00-00"


def umbrella_problem() -> dict[str, Any]:
    """
    傘を持っていくかを決める, 段が 1 つの問題の設定を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    problem: dict[str, Any]
        学習のスクリプトが実験にコピーする形の問題の設定
    """
    problem = {
        "format_version": 3,
        "name": "3 日後に折り畳み傘を持っていくか",
        "action": {
            "what": "3 日後に折り畳み傘を持っていくか",
            "decision": {
                "type": "triage", "miss_cost": 5, "false_alarm_cost": 1
            },
            "terms": {"action": "に傘を持っていく", "unit": "日"},
        },
        "ml": {
            "use": True,
            "parts": [{
                "id": "傘", "role": "predict", "unit": "row",
                "output": "class",
                "target": {
                    "source": "column", "kind": "column",
                    "column": "umbrella",
                },
                "method": "scratch", "what": "その日に傘が要るか",
                "task": "classification", "positive": "1",
                "baseline": "いつも傘を持っていかない",
                "evaluation": {"metric": "accuracy"},
            }],
        },
        "origin_part": "傘",
    }

    return problem


def forecast_problem() -> dict[str, Any]:
    """
    気温, 湿度, 気圧の 3 日後を予測する, 段が 1 つの問題の設定を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    problem: dict[str, Any]
        学習のスクリプトが実験にコピーする形の問題の設定
    """
    problem = {
        "format_version": 3,
        "name": "3 日後に折り畳み傘を持っていくか",
        "ml": {
            "use": True,
            "parts": [{
                "id": "1 段目", "role": "predict", "unit": "window",
                "output": "value",
                "target": {
                    "source": "column", "kind": "column",
                    "column": "temp_mean", "extra": ["humidity", "pressure"],
                },
                "method": "scratch", "what": "3 日後の気温、湿度、気圧",
                "task": "forecasting", "time_column": "date",
                "available_lag": 1, "horizon": 3, "horizon_mode": "point",
                "evaluation": {"metric": "mae"},
            }],
        },
        "data": {"interval_seconds": 86400.0},
        "origin_part": "1 段目",
    }

    return problem


def write_problem(run_dir: Path, problem: dict[str, Any]) -> None:
    """
    実験のディレクトリに問題の設定のコピーを書く関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    problem: dict[str, Any]
        問題の設定

    Returns
    ----------
    None
    """
    text = yaml.safe_dump(problem, allow_unicode=True, sort_keys=False)
    (run_dir / "problem.yaml").write_text(text, encoding="utf-8")


def test_negate() -> None:
    """
    行動の言い方の否定を, 推論の段階と同じ決まりで作ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert verb_of("に傘を持っていく") == "傘を持っていく"
    # 「の」から書いた言い方も頭の助詞を除く (ML-Quest の助詞の組)
    assert verb_of("の要旨を読む") == "要旨を読む"
    assert negate("傘を持っていく") == "傘を持っていかない"
    assert negate("連絡する") == "連絡しない"
    # 一段か五段か決められない「る」と丁寧の形は作らない
    assert negate("送る") is None
    assert negate("連絡します") is None


def test_classification_brief(client: TestClient, project_dir: Path) -> None:
    """
    分類の実験で, 判定の比べる相手を行動の言葉で書き, 当たり, 見逃し,
    空振りの数と損を要点に出すことを確かめる関数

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

    # 問題の設定の無い実験は, 要点も無く, 判定は列の値のまま
    write_evaluation(
        run_dir, "trivial_test",
        [{"rows": 548, "correct": 500, "trivial_correct": 414,
          "trivial_answer": "0"}], baseline=None
    )
    body = client.get(url).json()
    assert body["brief"] is None
    assert "いつも「0」と答える" in body["verdict"]["text"]

    # 見逃しと空振りの表が無い実験は, 記録していないことを出す
    write_problem(run_dir, umbrella_problem())
    body = client.get(url).json()
    assert "いつも傘を持っていかない場合 (75.5%)" in body["verdict"]["text"]
    brief = body["brief"]
    assert brief["title"] == "その日に傘が要るかを予測する"
    assert brief["problem"] == "3 日後に折り畳み傘を持っていくか"
    assert brief["part"] == "傘"
    assert brief["lines"] == [
        "この実験は、見逃しと空振りの数を記録しない学習のスクリプトで"
        "学習したので、数を出せません。"
    ]

    # 表があれば, 数と, 答えを決めた境目と, 損を行動の言葉で出す
    write_evaluation(
        run_dir, "outcomes_test",
        [{"rows": 548, "hit": 88, "miss": 46, "false_alarm": 2,
          "pass": 412, "positive": "1", "threshold": 1 / 6}], baseline=None
    )
    lines = client.get(url).json()["brief"]["lines"]
    assert lines[0] == (
        "テスト用の 548 日のうち、当たり 500 日、見逃し 46 日、空振り 2 日。"
    )
    assert "「傘を持っていかない」と答えた数" in lines[1]
    assert lines[2] == (
        "傘を持っていく必要がある確率が 16.7% 以上の日を、"
        "「傘を持っていく」と答えたとして数えた。"
    )
    assert lines[3] == (
        "見逃しと空振りの損は、問題で決めた損の重さで数えると合わせて 232。"
        "同じ数え方で、いつも傘を持っていく場合は 414、"
        "いつも傘を持っていかない場合は 670。"
    )

    # 境目を書く前の雛形の表は確率 50% で数えたので, 損の文を出さずに
    # 書き出し直しを案内する
    write_evaluation(
        run_dir, "outcomes_test",
        [{"rows": 548, "hit": 88, "miss": 46, "false_alarm": 2,
          "pass": 412, "positive": "1"}], baseline=None
    )
    lines = client.get(url).json()["brief"]["lines"]
    assert len(lines) == 3
    assert "確率 50% を境目に数えた" in lines[2]
    assert "書き出し直して学習すると" in lines[2]
    assert not any("損の重さで数えると" in line for line in lines)

    # 境目が決まらない問題の表 (threshold が null) も損の文を出さない
    write_evaluation(
        run_dir, "outcomes_test",
        [{"rows": 548, "hit": 88, "miss": 46, "false_alarm": 2,
          "pass": 412, "positive": "1", "threshold": None}], baseline=None
    )
    lines = client.get(url).json()["brief"]["lines"]
    assert len(lines) == 3
    assert "予測が最も大きいクラスを答えとして数えた" in lines[2]

    # 数のつじつまが合わない表と, 陽性のクラスが問題と違う表は出さず,
    # 出せない理由を出す
    for row in (
        {"rows": 547, "hit": 88, "miss": 46, "false_alarm": 2, "pass": 412,
         "positive": "1"},
        {"rows": 548, "hit": 88, "miss": 46, "false_alarm": 2, "pass": 412,
         "positive": "0"},
    ):
        write_evaluation(run_dir, "outcomes_test", [row], baseline=None)
        lines = client.get(url).json()["brief"]["lines"]
        assert len(lines) == 1 and "数を出せません" in lines[0]

    # テスト用の表で出せなければ, 検証用の表で出す
    write_evaluation(
        run_dir, "outcomes_valid",
        [{"rows": 100, "hit": 20, "miss": 5, "false_alarm": 3,
          "pass": 72, "positive": "1"}], baseline=None, split="valid"
    )
    lines = client.get(url).json()["brief"]["lines"]
    assert lines[0] == (
        "検証用の 100 日のうち、当たり 92 日、見逃し 5 日、空振り 3 日。"
    )


def test_forecast_brief(client: TestClient, project_dir: Path) -> None:
    """
    予測の実験で, 正解の列ごとのずれを何日後かを添えて出すことを確かめる
    関数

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
    write_problem(run_dir, forecast_problem())

    # 列ごとのずれの表が無い実験
    brief = client.get(url).json()["brief"]
    assert brief["title"] == "3 日後の気温、湿度、気圧を予測する"
    assert brief["lines"] == [
        "この実験は、予測する列ごとのずれを記録しない学習のスクリプトで"
        "学習したので、列ごとのずれを出せません。"
    ]

    # 表があれば列ごとに出し, 学習曲線の値がまとめた平均であることを添える
    write_evaluation(
        run_dir, "target_errors_test",
        [
            {"column": "temp_mean", "mae": 1.4, "trivial_mae": 7.81,
             "rows": 547},
            {"column": "humidity", "mae": 0.0004, "trivial_mae": None,
             "rows": 547},
        ], baseline=None
    )
    lines = client.get(url).json()["brief"]["lines"]
    assert lines == [
        "3 日後の temp_mean の予測は、平均 1.4 ずれる "
        "(学習用の行の平均をいつも答えると 7.81 ずれる)。",
        "3 日後の humidity の予測は、平均 4.000e-4 ずれる。",
        "ずれはテスト用の行で数えた平均で、データの列の値と同じ単位です。",
        "学習曲線の MAE は、これらの列のずれを 1 つに平均した値です。"
        "学習用と検証用の行で数えるので、上の数とは違います。",
    ]


def test_read_run_problem(tmp_path: Path) -> None:
    """
    読めない問題の設定のコピーを, 無いものとして扱うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    assert read_run_problem(tmp_path) is None
    (tmp_path / "problem.yaml").write_text("[", encoding="utf-8")
    assert read_run_problem(tmp_path) is None

    # リンクは読まない (実験のディレクトリの外を読まないため)
    target = tmp_path / "other.yaml"
    write_problem(tmp_path, umbrella_problem())
    (tmp_path / "problem.yaml").rename(target)
    (tmp_path / "problem.yaml").symlink_to(target)
    assert read_run_problem(tmp_path) is None
