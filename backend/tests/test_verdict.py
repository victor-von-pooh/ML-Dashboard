from pathlib import Path
from typing import Any, Optional

import pytest
import yaml
from fastapi.testclient import TestClient
from ml_quest import example_problem
from ml_quest.problem import set_value
from ml_quest.verdict import (
    NOT_RECORDED,
    PLAIN_TITLE,
    TOO_LARGE,
    UNREADABLE,
)
from test_briefs import umbrella_problem, write_problem
from test_evaluation_summary import write_evaluation

from ml_dashboard.core import results
from ml_dashboard.core.briefs import (
    PART_NOTE,
    linked_part,
    part_note,
)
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


def test_results_verdict_items(
    client: TestClient, project_dir: Path
) -> None:
    """
    音声のファイルの実験は, 実験の画面と一覧の判定がどちらも件で数え,
    単位を返すことを確かめる関数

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
    # 話した数字の見本 (音声のフォルダ) の問題の設定のコピーと判定の数
    project_id = register(client, project_dir)
    url = f"/api/projects/{project_id}/runs/{RUN}/results"
    run_dir = project_dir / "outputs" / RUN
    write_problem(
        run_dir,
        example_problem("話した数字の聞き分け (学習済みの重みを元に学ぶ)"),
    )
    write_evaluation(
        run_dir, "trivial_test",
        [{"rows": 12, "correct": 5, "trivial_correct": 9,
          "trivial_answer": "no"}], baseline="いつも一番多い答え"
    )
    verdict = client.get(url).json()["verdict"]
    assert verdict["unit"] == "件"
    assert verdict["text"].startswith("テスト用の 12 件で、accuracy は")
    found = read_verdict(run_dir)
    assert found.unit == "件" and found.text == verdict["text"]



def planned_problem(payoff: bool = False) -> dict[str, Any]:
    """
    今のやり方をデータの列 (計画の値) で答えた回帰の問題の設定を作る関数

    Parameters
    ----------
    payoff: bool = False
        足りないときと余ったときの損も答えるか

    Returns
    ----------
    problem: dict[str, Any]
        問題の設定
    """
    problem = example_problem("解約の引き止め")
    for key, value in (
        ("ml.parts.0.task", "regression"), ("ml.parts.0.output", "value"),
        ("ml.parts.0.target.column", "amount"),
        ("ml.parts.0.evaluation.metric", "mae"),
        ("ml.parts.0.baseline", "計画の値"),
        ("action.current", {"type": "column", "column": "planned"}),
        ("action.decision", {
            "type": "quantity", "under_cost": 3, "over_cost": 1
        } if payoff else {"type": "none"}),
        ("data.source", "data/data.csv"),
    ):
        set_value(problem, key, value)

    return problem


@pytest.mark.parametrize("current, payoff, level, unfinished", [
    (False, False, "unclear", "current"), (True, False, "good", None),
    (True, True, "unclear", "payoff"),
])
def test_list_and_detail_verdict_without_record(
    client: TestClient, project_dir: Path, current: bool, payoff: bool,
    level: str, unfinished: Optional[str]
) -> None:
    """
    今のやり方と比べた記録か, 答えた損得で数えた記録の無い前の実験を, 一覧
    でも開いた画面でも, 上回ったと判定しないことを確かめる関数

    一覧は ML-Quest の read_verdict で, 開いた画面は自分で読んだ評価で判定
    するので, 片方だけが緑になることがある

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    current: bool
        今のやり方と比べた行も書くか
    payoff: bool
        問題の設定で損得を答えたか (数えた記録は書かない)
    level: str
        判定
    unfinished: Optional[str]
        比べ終えていないもの

    Returns
    ----------
    None
    """
    run_dir = project_dir / "outputs" / RUN
    write_problem(run_dir, planned_problem(payoff))
    rows = [{
        "rows": 120, "better_rows": 100, "worse_rows": 20,
        "trivial_answer": 7.5, "trivial_kind": "constant",
        "trivial_name": "常に平均値 (7.5) を返すモデル",
    }]
    if current:
        rows.append({
            **rows[0], "trivial_answer": None, "trivial_kind": "current",
            "trivial_name": "今のやり方 (計画の値)",
        })
    write_evaluation(run_dir, "trivial_test", rows, baseline=None)
    project = f"/api/projects/{register(client, project_dir)}"
    listed = next(
        run["verdict"] for run in client.get(f"{project}/runs").json()
        if run["id"] == RUN
    )
    results = client.get(f"{project}/runs/{RUN}/results").json()
    opened = results["verdict"]
    assert results["unfinished"] == unfinished
    for verdict in (listed, opened):
        assert verdict["level"] == level
        untested = "「計画の値」とは比べていません" in verdict["text"]
        assert untested is not current
    assert opened["title"] == listed["title"]
    assert opened["text"] == listed["text"]


@pytest.mark.parametrize("extra, level, unfinished", [
    ((), "unclear", "no_prediction"),
    (("no_prediction",), "good", None),
    (("missing",), "unclear", "evaluations"),
])
def test_column_payoff_without_plain_rival(
    client: TestClient, project_dir: Path, extra: tuple[str, ...],
    level: str, unfinished: Optional[str]
) -> None:
    """
    損得を列の名前で書いた課題で, 予測を使わずに決める場合と比べていない前の
    実験を, 一覧でも開いた画面でも上回ったと判定せず, 比べ終えていないことを
    返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    extra: tuple[str, ...]
        足す物 (予測を使わずに決める相手の行か, 評価が欠けた記録)
    level: str
        判定
    unfinished: Optional[str]
        比べ終えていないもの

    Returns
    ----------
    None
    """
    run_dir = project_dir / "outputs" / RUN
    problem = example_problem("解約の引き止め")
    for key, value in (
        ("action.current", None), ("data.source", "data/data.csv"),
        ("action.decision", {"type": "triage", "miss_cost": "loss",
                             "false_alarm_cost": 200}),
    ):
        set_value(problem, key, value)
    write_problem(run_dir, problem)
    write_evaluation(run_dir, "trivial_test", [{
        "rows": 120, "correct": 110, "trivial_correct": 60,
        "trivial_answer": "no", "trivial_kind": "constant",
    }], baseline=None)
    kinds = ["constant", *(kind for kind in extra if kind != "missing")]
    write_evaluation(run_dir, "decision_test", [{
        "rows": 120, "value": 5000.0, "trivial_value": 5600.0,
        "trivial_name": f"相手 {kind}", "trivial_kind": kind,
        "diff_mean": -5.0, "diff_sd": 5.0,
        "diff_counts": [[-10.0, 60], [0.0, 60]], "better": "lower",
        "unit": "人", "where": "損得の値が分かるテスト用の",
    } for kind in kinds], baseline=None)
    if "missing" in extra:
        write_evaluation(run_dir, "failed_evaluations", [{
            "name": "テスト用の分割の指標", "reason": "エラー",
            "next": "エラーの内容を train.log で確かめてください。",
        }], baseline=None)
    project = f"/api/projects/{register(client, project_dir)}"
    listed = next(
        run["verdict"] for run in client.get(f"{project}/runs").json()
        if run["id"] == RUN
    )
    results = client.get(f"{project}/runs/{RUN}/results").json()
    opened = results["verdict"]
    assert results["unfinished"] == unfinished
    assert (listed["level"], opened["level"]) == (level, level)
    assert (opened["title"] == PLAIN_TITLE) == (unfinished is not None)
    assert opened["title"] == listed["title"]
    assert opened["text"] == listed["text"]


def denoise_problem() -> dict[str, Any]:
    """
    音声から雑音を除く問題の設定を作る関数

    Returns
    ----------
    problem: dict[str, Any]
        音声のフォルダを読む問題の設定 (正解の種類と出力の形は音声, 正解は
        列 clean, 一から学習, 指標は SI-SDR)
    """
    problem = example_problem(
        "話した数字の聞き分け (学習済みの重みを元に学ぶ)"
    )
    part = problem["ml"]["parts"][0]
    part.pop("task", None)
    part.update({
        "output": "audio", "method": "scratch",
        "target": {"source": "column", "kind": "audio", "column": "clean"},
        "what": "雑音の入った録音から雑音を除く",
        "evaluation": {"metric": "si_sdr"},
    })

    return problem


def test_results_verdict_denoise(
    client: TestClient, project_dir: Path
) -> None:
    """
    雑音の除去の実験の判定が, 件で数え, 指標を SI-SDR, 学習しない相手を
    入力をそのまま返すモデルと日本語の名前で言うことを確かめる関数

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
    # 学習のスクリプトが書く判定の表 (件ごとに比べた行と, SI-SDR の行. 列は
    # ML-Found の save_evaluation と同じく, 全ての行の列を出た順に並べ, 無い
    # 値は None で埋める)
    project_id = register(client, project_dir)
    url = f"/api/projects/{project_id}/runs/{RUN}/results"
    run_dir = project_dir / "outputs" / RUN
    write_problem(run_dir, denoise_problem())
    name = "入力をそのまま返すモデル"
    rows: list[dict[str, Any]] = [
        {"rows": 40, "better_rows": 39, "worse_rows": 0,
         "trivial_answer": None, "trivial_name": name,
         "trivial_kind": "constant"},
        {"metric": "si_sdr", "metric_name": "SI-SDR", "column": "clean",
         "value": 8.0, "trivial_value": 5.0, "diff_mean": 3.0,
         "diff_sd": 2.0, "rows": 40, "trivial_name": name,
         "trivial_kind": "constant"},
    ]
    columns = list(dict.fromkeys(key for row in rows for key in row))
    write_evaluation(
        run_dir, "trivial_test",
        [{key: row.get(key) for key in columns} for row in rows],
        baseline=name
    )
    verdict = client.get(url).json()["verdict"]
    assert verdict["level"] == "good"
    assert verdict["unit"] == "件"
    assert verdict["text"] == (
        "テスト用の 40 件で、問題の設定で選んだ SI-SDR は 8 でした。同じ "
        "40 件で、この値は、入力をそのまま返すモデルの 5 より良い値です。"
    )
    assert "常に同じ値を返すモデル" not in verdict["title"] + verdict["text"]

    # 列ごとの判定も日本語の名前で返す. SI-SDR は負の値もとるので, 差の
    # 割合は出さない
    [column] = verdict["columns"]
    assert column["metric_name"] == "SI-SDR"
    assert column["trivial_name"] == name
    assert column["skill"] is None
    found = read_verdict(run_dir)
    assert found.unit == "件" and found.text == verdict["text"]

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


# 傘の課題の 2 段目の損の差の表 (テスト用の 548 日. 見逃しの損 5, 空振りの
# 損 1 で, いつも持っていく場合の損 414 と比べる)
DECISION_ROWS = [{
    "rows": 548, "value": 174.0, "trivial_name": "いつも傘を持っていく場合",
    "trivial_value": 414.0, "diff_mean": (174.0 - 414.0) / 548,
    "diff_sd": 1.0,
    "diff_counts": [[-1.0, 300], [0.0, 233], [4.0, 15]],
    "better": "lower", "unit": "日",
}]


def write_chained(run_dir: Path, tmp_path: Path, part: str) -> None:
    """
    2 つの段に分けた傘の問題の元と, その 1 つの段のコピーを書く関数

    Parameters
    ----------
    run_dir: Path
        コピーを置く実験のディレクトリ
    tmp_path: Path
        元の問題の設定を置くディレクトリ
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
    origin_path = tmp_path / "origin.yaml"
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


def test_results_verdict_decision(
    client: TestClient, project_dir: Path, tmp_path: Path
) -> None:
    """
    損の差の表がある実験は, 損の差の判定を全体の判定にし, 指標の判定を
    metric_verdict に入れて返すことを確かめる関数. 前の段からつないだ
    入力がある段の判定には, この段だけで数えたことの文が付く

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        元の問題の設定を置くディレクトリ

    Returns
    ----------
    None
    """
    project_id = register(client, project_dir)
    url = f"/api/projects/{project_id}/runs/{RUN}/results"
    run_dir = project_dir / "outputs" / RUN
    write_evaluation(
        run_dir, "trivial_test",
        [{"rows": 548, "correct": 420, "trivial_correct": 414,
          "trivial_answer": "0"}], baseline=None
    )
    write_evaluation(run_dir, "decision_test", DECISION_ROWS, baseline=None)

    # 段に分けた問題でなければ, 文は付かない
    verdict = client.get(url).json()["verdict"]
    assert verdict["measure"] == "decision"
    assert verdict["level"] == "good"
    assert "548 日の損は 174 でした" in verdict["text"]
    assert verdict["metric_verdict"]["measure"] == "metric"
    assert "accuracy" in verdict["metric_verdict"]["text"]
    assert verdict["part_note"] is None
    # 進捗と一覧が読む判定も損の差で決まる
    assert read_verdict(run_dir).measure == "decision"

    # 2 段目 (つなぎのある段) には文が付き, 1 段目には付かない
    write_chained(run_dir, tmp_path, "傘")
    verdict = client.get(url).json()["verdict"]
    # (段をつないだ判定がまだ無いので, この段だけの判定を見出しにする文)
    assert verdict["part_note"] == PART_NOTE
    write_chained(run_dir, tmp_path, "天気")
    assert client.get(url).json()["verdict"]["part_note"] is None


def test_linked_part_without_origin(tmp_path: Path) -> None:
    """
    元の問題の設定を読めないときは, コピーが意思決定を持つか (最後の段だけ
    が持つ) で, つなぎのある段かを決めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        読めない元の場所を作るディレクトリ

    Returns
    ----------
    None
    """
    copy: dict[str, Any] = {
        "format_version": 3, "origin": str(tmp_path / "missing.yaml"),
        "origin_part": "傘", "ml": {"parts": [{"id": "傘"}]},
    }
    assert linked_part(copy) is False
    copy["action"] = {"decision": {"type": "triage"}}
    assert linked_part(copy) is True
    copy["action"] = {"decision": {"type": "none"}}
    assert linked_part(copy) is False
    # 段に分けた問題のコピーでなければ, 文は付かない
    assert part_note({"format_version": 3}) is None
    assert part_note(None) is None


def test_results_verdict_decision_outcomes(
    client: TestClient, project_dir: Path, tmp_path: Path
) -> None:
    """
    損の差で判定した実験の判定に, 同じ分割の見逃しと空振りの数の文が付く
    ことと, 判定できないときは添える文を付けないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        元の問題の設定を置くディレクトリ

    Returns
    ----------
    None
    """
    project_id = register(client, project_dir)
    url = f"/api/projects/{project_id}/runs/{RUN}/results"
    run_dir = project_dir / "outputs" / RUN
    write_problem(run_dir, umbrella_problem())
    write_evaluation(run_dir, "decision_test", DECISION_ROWS, baseline=None)
    write_evaluation(
        run_dir, "outcomes_test",
        [{"rows": 548, "hit": 88, "miss": 46, "false_alarm": 2,
          "pass": 412, "positive": "1", "threshold": 1 / 6}], baseline=None
    )
    response = client.get(url).json()
    verdict = response["verdict"]
    assert verdict["measure"] == "decision"
    # 要点の 1 行目と同じ文 (要点にも残す)
    assert verdict["outcomes"] == response["brief"]["lines"][0]
    assert "残りの 46 日は見逃す" in verdict["outcomes"]

    # 違う分割の表しか無ければ付けない
    (run_dir / "evaluations" / "outcomes_test.json").unlink()
    write_evaluation(
        run_dir, "outcomes_valid",
        [{"rows": 100, "hit": 20, "miss": 5, "false_alarm": 1,
          "pass": 74, "positive": "1", "threshold": 1 / 6}],
        split="valid", baseline=None
    )
    assert client.get(url).json()["verdict"]["outcomes"] is None

    # 判定できない (灰) ときは, 段の添え書きも数の文も付けない
    write_chained(run_dir, tmp_path, "傘")
    write_evaluation(
        run_dir, "decision_test", [{**DECISION_ROWS[0], "better": "up"}],
        baseline=None
    )
    verdict = client.get(url).json()["verdict"]
    assert verdict["level"] == "unknown"
    assert verdict["part_note"] is None
    assert verdict["outcomes"] is None


def test_results_verdict_decision_over_metric(
    client: TestClient, project_dir: Path
) -> None:
    """
    損の差が緑で指標が赤のときは, 全体の判定を緑にし, 指標の赤は
    metric_verdict に残すことを確かめる関数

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
    # accuracy は常に「0」を返すモデルより明らかに悪い
    write_evaluation(
        run_dir, "trivial_test",
        [{"rows": 548, "correct": 380, "trivial_correct": 414,
          "trivial_answer": "0"}], baseline=None
    )
    write_evaluation(run_dir, "decision_test", DECISION_ROWS, baseline=None)
    verdict = client.get(url).json()["verdict"]
    assert verdict["level"] == "good"
    assert verdict["metric_verdict"]["level"] == "bad"
    # 進捗が読む判定も全体 (損の差) の緑
    assert read_verdict(run_dir).level == "good"
