from pathlib import Path
from typing import Any

import yaml
from fastapi.testclient import TestClient
from test_evaluation_summary import write_evaluation

from ml_dashboard.core.briefs import read_run_problem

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
    assert "常に「0」を返すモデル" in body["verdict"]["text"]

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
    # 当たりは傘を持っていった中の正しい数だけで, 推論の答え合わせと同じ文
    assert lines[0] == (
        "テスト用の 548 日のうち、「1」が正解なのは 134 日。"
        "そのうち 88 日は傘を持っていく。残りの 46 日は見逃す。"
        "傘を持っていく 90 日の内訳は、当たりが 88 日、空振りが 2 日。"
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

    # 境目を書く前のテンプレートの表は確率 50% で数えたので, 損の文を出さずに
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
        "検証用の 100 日のうち、「1」が正解なのは 25 日。"
        "そのうち 20 日は傘を持っていく。残りの 5 日は見逃す。"
        "傘を持っていく 23 日の内訳は、当たりが 20 日、空振りが 3 日。"
    )


def churn_problem() -> dict[str, Any]:
    """
    解約しそうな会員を選ぶ, 行動の言い方の無い問題の設定を返す関数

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
        "name": "会員の解約",
        "action": {
            "what": "引き止めの連絡をする会員",
            "decision": {
                "type": "select", "value": 12000, "cost": 500,
                "effect": 0.3, "budget": 20,
            },
        },
        "ml": {
            "use": True,
            "parts": [{
                "role": "predict", "unit": "row", "output": "class",
                "target": {
                    "source": "column", "kind": "column",
                    "column": "churned",
                },
                "method": "scratch", "what": "来月に解約するかどうか",
                "task": "classification", "positive": "yes",
                "evaluation": {"metric": "accuracy"},
            }],
        },
    }

    return problem


def test_select_brief(client: TestClient, project_dir: Path) -> None:
    """
    対象を選ぶ型で行動の言い方が無い問題も, 推論と同じ言い方の数と境目を
    出し, 上限を考えずに数えたことを添えることを確かめる関数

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
    write_problem(run_dir, churn_problem())
    write_evaluation(
        run_dir, "outcomes_test",
        [{"rows": 12, "hit": 3, "miss": 0, "false_alarm": 9, "pass": 0,
          "positive": "yes", "threshold": 500 / 3600}], baseline=None
    )
    lines = client.get(url).json()["brief"]["lines"]
    assert lines == [
        "テスト用の 12 件のうち、「yes」が正解なのは 3 件。3 件とも選ぶ。"
        "選ぶ 12 件の内訳は、当たりが 3 件、空振りが 9 件。",
        "陽性クラス「yes」の確率が 13.9% より大きい件を、"
        "「選ぶ」と答えたとして数えた。",
        "この数は、上限の 20 件を考えずに数えた。推論では、"
        "渡した行から確率の高い順に 20 件まで選ぶので、"
        "選ぶ件が変わることがある。",
    ]

    # 問題の言葉は, 行動の言い方と数え方の両方があるときだけ使う
    # (推論の count_words と同じ). 片方だけなら「選ぶ」と「件」
    for terms in ({"action": "に連絡する"}, {"unit": "人"}):
        problem = churn_problem()
        problem["action"]["terms"] = terms
        write_problem(run_dir, problem)
        lines = client.get(url).json()["brief"]["lines"]
        assert lines[0] == (
            "テスト用の 12 件のうち、「yes」が正解なのは 3 件。3 件とも選ぶ。"
            "選ぶ 12 件の内訳は、当たりが 3 件、空振りが 9 件。"
        )
        assert lines[-1].startswith("この数は、上限の 20 件を考えずに")

    # 両方あれば問題の言葉で書く
    problem = churn_problem()
    problem["action"]["terms"] = {"action": "に連絡する", "unit": "人"}
    write_problem(run_dir, problem)
    lines = client.get(url).json()["brief"]["lines"]
    assert lines[0] == (
        "テスト用の 12 人のうち、「yes」が正解なのは 3 人。3 人とも連絡する。"
        "連絡する 12 人の内訳は、当たりが 3 人、空振りが 9 人。"
    )
    assert lines[-1] == (
        "この数は、上限の 20 人を考えずに数えた。推論では、"
        "渡した行から確率の高い順に 20 人まで連絡するので、"
        "連絡する人が変わることがある。"
    )

    # 振り分ける型は「回す」と言う
    problem = churn_problem()
    problem["action"]["decision"]["type"] = "triage"
    write_problem(run_dir, problem)
    lines = client.get(url).json()["brief"]["lines"]
    assert lines[0].endswith(
        "回す 12 件の内訳は、当たりが 3 件、空振りが 9 件。"
    )
    assert lines[-1] == (
        "この数は、上限の 20 件を考えずに数えた。推論では、"
        "渡した行から確率の高い順に 20 件まで回すので、"
        "回す件が変わることがある。"
    )

    # 上限が無ければ, 上限の文は出さない. 正解が 1 件と 0 件の言い方
    problem = churn_problem()
    del problem["action"]["decision"]["budget"]
    write_problem(run_dir, problem)
    for row, first in (
        ({"rows": 12, "hit": 0, "miss": 1, "false_alarm": 0, "pass": 11},
         "テスト用の 12 件のうち、「yes」が正解なのは 1 件。"
         "その 1 件は見逃す。"),
        ({"rows": 12, "hit": 0, "miss": 0, "false_alarm": 2, "pass": 10},
         "テスト用の 12 件のうち、「yes」が正解の行は無い。"
         "選ぶ 2 件の内訳は、当たりが 0 件、空振りが 2 件。"),
    ):
        write_evaluation(
            run_dir, "outcomes_test",
            [{**row, "positive": "yes", "threshold": 0.5}], baseline=None
        )
        lines = client.get(url).json()["brief"]["lines"]
        assert lines[0] == first
        assert len(lines) == 2


def test_no_decision_brief(client: TestClient, project_dir: Path) -> None:
    """
    行動を決めない問題では, 「選ぶ」と言わずに, 予測した数と見逃した数を
    書くことを確かめる関数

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
    # 「作る」と「知る」の課題は損得を聞かない. 前に答えた損得と行動の言い方が
    # ファイルに残っていても使わない. 「決める」の課題は, 意思決定しないと
    # 答えたとき
    problems = []
    for kind in ("build", "learn"):
        problem = churn_problem()
        problem["issue"] = {"kind": kind}
        problem["action"]["terms"] = {"action": "に連絡する", "unit": "人"}
        problems.append(problem)
    problem = churn_problem()
    problem["issue"] = {"kind": "decide"}
    problem["action"]["decision"] = {"type": "none"}
    problems.append(problem)
    cases = (
        ({"hit": 88, "miss": 46, "false_alarm": 2, "pass": 364},
         "「yes」が正解なのは 134 件。そのうち 88 件は「yes」と予測した。"
         "残りの 46 件は見逃した。「yes」と予測した 90 件の内訳は、"
         "当たりが 88 件、空振りが 2 件。"),
        ({"hit": 134, "miss": 0, "false_alarm": 0, "pass": 366},
         "「yes」が正解なのは 134 件。134 件とも「yes」と予測した。"
         "「yes」と予測した 134 件に空振りは無い。"),
        ({"hit": 0, "miss": 1, "false_alarm": 0, "pass": 499},
         "「yes」が正解なのは 1 件。その 1 件は見逃した。"),
    )
    for problem in problems:
        write_problem(run_dir, problem)
        for row, text in cases:
            write_evaluation(
                run_dir, "outcomes_test",
                [{"rows": 500, **row, "positive": "yes", "threshold": None}],
                baseline=None
            )
            lines = client.get(url).json()["brief"]["lines"]
            assert lines == [f"テスト用の 500 件のうち、{text}"]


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
        "ずれはテスト用の行で数えた平均で、データセットを書き出したときの"
        "単位です。",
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


def test_position_error_brief(client: TestClient,
                              project_dir: Path) -> None:
    """
    判定の表に平均位置誤差の行がある実験は, 要点の先頭に, 平均位置誤差の
    数と, 常に列ごとの平均値を返す相手の数が出ることを確かめる関数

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

    # 座標の列をまとめた行 (相手は列ごとの平均値と中央値). 表の列は全ての
    # 行で同じにし, 指標の無い行は指標の列を空にする
    rival = {"metric": "position_error", "metric_name": "平均位置誤差",
             "column": "place_x, place_y", "value": 7.25, "rows": 45,
             "diff_mean": -80.0, "diff_sd": 10.0}
    empty = {key: None for key in (*rival, "trivial_value")}
    write_evaluation(
        run_dir, "trivial_test",
        [{**empty, "rows": 45, "better_rows": 40, "worse_rows": 5,
          "trivial_answer": "168.5, 20", "trivial_name": "常に列ごとの平均値 "
          "(168.5, 20) を返すモデル"},
         {**rival, "trivial_value": 89.45,
          "trivial_name": "常に列ごとの平均値 (168.5, 20) を返すモデル"},
         {**rival, "trivial_value": 70.0,
          "trivial_name": "常に列ごとの中央値 (107.3, 20) を返すモデル"}],
        baseline=None
    )
    lines = client.get(url).json()["brief"]["lines"]
    assert lines[0] == (
        "3 日後の place_x, place_y の平均位置誤差は 7.25 (常に列ごとの平均値"
        "を返すモデルでは 89.45)。"
    )

    # MAE で比べた行だけの表では, 先頭の文を足さない
    write_evaluation(
        run_dir, "trivial_test",
        [{**rival, "metric": "mae", "metric_name": "MAE",
          "column": "place_x", "trivial_value": 89.45,
          "trivial_name": "常に平均値 (168.5) を返すモデル"}],
        baseline=None
    )
    lines = client.get(url).json()["brief"]["lines"]
    assert "平均位置誤差" not in lines[0]
