import json
import os
import shutil
from pathlib import Path
from typing import Any, Optional

import pytest
from fastapi.testclient import TestClient
from ml_quest.verdict_files import evaluation_problem

from ml_dashboard.core import evaluation_summary as summary_module
from ml_dashboard.core.evaluation_summary import (
    EVALUATION_SUMMARY_CACHE,
    is_worse,
    metric_better,
    rival_kind,
    summarize_evaluations,
)
from ml_dashboard.core.models import Evaluation, EvaluationValue
from ml_dashboard.core.results import (
    EVALUATIONS_LINK_NOTICE,
    evaluation_files,
    load_checked_evaluations,
    load_plain_evaluations,
    read_better,
    read_evaluations,
    shown_name,
    skip_entry,
    skipped_notice,
)

from test_api import register

# 評価を持つ実験と持たない実験の場所
EVALUATED_RUN = "demo/2026-11-08/10-00-00"
PLAIN_RUN = "demo/2026-11-08/11-00-00"


def write_evaluation(
    run_dir: Path, name: str, rows: list[dict[str, Any]],
    split: str = "test", guard: bool = False, kind: str = "table",
    baseline: Optional[str] = "今のやり方",
    better: Optional[dict[str, Any]] = None
) -> None:
    """
    ML-Found の約束の形の評価のファイルを書く関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    name: str
        評価の名前
    rows: list[dict[str, Any]]
        表の行
    split: str = "test"
        分割
    guard: bool = False
        守る指標の表か
    kind: str = "table"
        table か curve
    baseline: Optional[str] = "今のやり方"
        比べる相手の名前
    better: Optional[dict[str, Any]] = None
        列ごとの指標の向き, None の場合は書かない (前の ML-Found の形)

    Returns
    ----------
    None
    """
    columns = list(rows[0]) if rows else []
    path = run_dir / "evaluations" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "name": name, "split": split, "kind": kind,
        "x": columns[0] if kind == "curve" else None, "columns": columns,
        "rows": rows, "description": None, "baseline": baseline,
        "guard": guard, "epoch": 2,
        "created_at": "2026-11-08T22:00:03+09:00"
    }
    if better is not None:
        data["better"] = better
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def list_summaries(
    client: TestClient, project_dir: Path
) -> dict[str, Any]:
    """
    実験の一覧を読み, 実験の ID から評価の値と判定を返す関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    found: dict[str, Any]
        実験の ID から evaluations の値
    """
    project_id = register(client, project_dir)
    response = client.get(f"/api/projects/{project_id}/runs")
    assert response.status_code == 200
    found = {run["id"]: run["evaluations"] for run in response.json()}

    return found


def test_list_values_and_guard(
    client: TestClient, project_dir: Path
) -> None:
    """
    一覧がテスト用の 1 行の表の値と, 守る指標の落ちを返すことを確かめる関数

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
    run_dir = project_dir / "outputs" / EVALUATED_RUN
    # 比べる相手との表 (行の数と相手の値は列にしない)
    write_evaluation(run_dir, "baseline_test", [{
        "rows": 50, "split_rows": 60, "mae": 0.4, "mae_baseline": 0.5,
        "mae_diff": -0.1
    }])
    # グループごとの守る指標. 1 つのグループで accuracy が落ちた
    write_evaluation(run_dir, "by_group", [
        {"group": "a", "accuracy": 0.9, "accuracy_diff": 0.02},
        {"group": "b", "accuracy": 0.7, "accuracy_diff": -0.05},
        {"group": "c", "accuracy": 0.8, "accuracy_diff": -0.01},
    ], guard=True)
    # 差の列の無い表は数の列全て (文字と真偽値と nan は除く)
    write_evaluation(run_dir, "plain", [{
        "note": "文", "flag": True, "score": 3, "missing": float("nan")
    }], baseline=None)
    # 検証用の評価と曲線は列にしない
    write_evaluation(run_dir, "baseline_valid", [{
        "mae": 0.3, "mae_baseline": 0.5, "mae_diff": -0.2
    }], split="valid", guard=True)
    write_evaluation(run_dir, "curve", [
        {"k": 1, "recall": 0.5}, {"k": 2, "recall": 0.7}
    ], kind="curve")

    found = list_summaries(client, project_dir)
    assert found[PLAIN_RUN] is None
    evaluations = found[EVALUATED_RUN]
    assert evaluations["notice"] is None

    # 守る指標の表は 2 行以上なので列にせず, 判定には全ての行を使う
    values = [
        (item["evaluation"], item["column"], item["value"], item["diff"],
         item["better"])
        for item in evaluations["values"]
    ]
    assert values == [
        ("baseline_test", "mae", 0.4, False, "lower"),
        ("baseline_test", "mae_diff", -0.1, True, "lower"),
        ("plain", "score", 3.0, False, None),
    ]
    assert evaluations["values"][0]["baseline"] == "今のやり方"
    guard = evaluations["guard"]
    assert guard["state"] == "dropped"
    assert guard["dropped"] == ["by_group: accuracy (差 -0.05)"]
    assert guard["unknown"] == []


def test_guard_kept_and_unknown(
    client: TestClient, project_dir: Path
) -> None:
    """
    守る指標を保った実験と, 判断できない実験を見分けることを確かめる関数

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
    # 差が 0 と良い向きだけなら保った
    kept_dir = project_dir / "outputs" / EVALUATED_RUN
    write_evaluation(kept_dir, "guard", [
        {"group": "a", "loss_diff": 0.0}, {"group": "b", "loss_diff": -0.2}
    ], guard=True)

    # 向きの分からない指標, 値の無い差, 差の列の無い表は判断できない
    unknown_dir = project_dir / "outputs" / PLAIN_RUN
    write_evaluation(unknown_dir, "guard_a", [
        {"score": 1.0, "score_diff": 0.1, "acc_diff": None}
    ], guard=True)
    write_evaluation(unknown_dir, "guard_b", [{"acc": 0.9}], guard=True)

    found = list_summaries(client, project_dir)
    assert found[EVALUATED_RUN]["guard"] == {
        "state": "kept", "dropped": [], "unknown": []
    }
    guard = found[PLAIN_RUN]["guard"]
    assert guard["state"] == "unknown"
    assert guard["unknown"] == [
        "guard_a: score の向きが分かりません",
        "guard_a: acc の差の値がありません",
        "guard_b: 比べる相手との差の列がありません",
    ]


def test_trivial_accuracy(client: TestClient, project_dir: Path) -> None:
    """
    判定の表 (trivial_test) から, 当てた数と行の数で accuracy を足すことを
    確認する関数 (比べる画面で実験の accuracy を並べるため)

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
    run_dir = project_dir / "outputs" / EVALUATED_RUN
    # 相手が 2 つの表 (2 行) でも, モデルの当てた数と行の数は同じなので
    # 1 つずつ出し, 相手が当てた数は相手ごとに出す
    write_evaluation(run_dir, "trivial_test", [
        {"rows": 225, "correct": 210, "trivial_correct": 171,
         "trivial_answer": "関係しない", "trivial_name": None},
        {"rows": 225, "correct": 210, "trivial_correct": 180,
         "trivial_name": "今のやり方"},
    ], baseline=None)
    evaluations = list_summaries(client, project_dir)[EVALUATED_RUN]
    values = [
        (item["column"], item["value"], item["rival"], item["rival_key"])
        for item in evaluations["values"]
    ]
    # trivial_kind の無い古い行は, 答えのある行を常に同じ答えを返すモデル,
    # 今のやり方の呼び方の行を今のやり方と見なす
    assert values == [
        ("rows", 225, None, None), ("correct", 210, None, None),
        ("trivial_correct", 171, "常に「…」を返すモデル",
         "constant-常に「…」を返すモデル"),
        ("trivial_correct", 180, "今のやり方", "current"),
        ("accuracy", 210 / 225, None, None),
    ]

    # 1 行の表は数の列に accuracy を足す. 検証用の判定の表は列にしない
    write_evaluation(run_dir, "trivial_test", [
        {"rows": 225, "correct": 210, "trivial_correct": 171,
         "trivial_answer": "関係しない"},
    ], baseline=None)
    write_evaluation(run_dir, "trivial_valid", [
        {"rows": 100, "correct": 99, "trivial_correct": 70,
         "trivial_answer": "関係しない"},
    ], split="valid", baseline=None)
    summary_module.EVALUATION_SUMMARY_CACHE.clear()
    found_summary = summarize_evaluations(run_dir, None, None)
    assert found_summary is not None
    columns = [(item.column, item.value) for item in found_summary.values]
    assert columns == [
        ("rows", 225.0), ("correct", 210.0), ("trivial_correct", 171.0),
        ("accuracy", 210 / 225),
    ]

    # 比べる相手がいつも返す答えが数 (クラスの番号) でも, 測った数ではないので
    # 列にしない
    write_evaluation(run_dir, "trivial_test", [
        {"rows": 225, "correct": 210, "trivial_correct": 171,
         "trivial_answer": 1},
    ], baseline=None)
    summary_module.EVALUATION_SUMMARY_CACHE.clear()
    found_summary = summarize_evaluations(run_dir, None, None)
    assert found_summary is not None
    assert "trivial_answer" not in [
        item.column for item in found_summary.values
    ]

    # 同じ分割の守る指標の表が accuracy を持てば, 判定の表から足さない
    # (同じ行で測った同じ値の列が 2 つ並ぶと, どちらを見ればよいか迷うため)
    write_evaluation(run_dir, "baseline_test", [
        {"accuracy": 210 / 225, "accuracy_baseline": 0.9,
         "accuracy_diff": 210 / 225 - 0.9},
    ], guard=True, better={"accuracy": "higher"})
    summary_module.EVALUATION_SUMMARY_CACHE.clear()
    found_summary = summarize_evaluations(run_dir, None, None)
    assert found_summary is not None
    columns = [
        (item.evaluation, item.column) for item in found_summary.values
    ]
    assert columns == [
        ("baseline_test", "accuracy"), ("baseline_test", "accuracy_diff"),
        ("trivial_test", "rows"), ("trivial_test", "correct"),
        ("trivial_test", "trivial_correct"),
    ]
    (run_dir / "evaluations" / "baseline_test.json").unlink()

    # 当てた数が行ごとに違う表と, 当てた数が行の数より多い表には足さない
    found = summary_module.trivial_accuracy(Evaluation(
        name="trivial_test", split="test", kind="table",
        columns=["rows", "correct"], total_rows=2,
        rows=[{"rows": 10, "correct": 5}, {"rows": 10, "correct": 6}],
    ))
    assert found is None
    found = summary_module.trivial_accuracy(Evaluation(
        name="trivial_test", split="test", kind="table",
        columns=["rows", "correct"], total_rows=1,
        rows=[{"rows": 10, "correct": 11}],
    ))
    assert found is None

    # 当てた数が負か整数でない表にも足さない (ML-Quest の判定も出ないため)
    for correct in (-5, 2.5):
        found = summary_module.trivial_accuracy(Evaluation(
            name="trivial_test", split="test", kind="table",
            columns=["rows", "correct"], total_rows=1,
            rows=[{"rows": 10, "correct": correct}],
        ))
        assert found is None


def padded(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    全ての行に全ての列を持たせる関数 (ML-Found の save_evaluation と同じく,
    行に無い列は null)

    Parameters
    ----------
    rows: list[dict[str, Any]]
        表の行

    Returns
    ----------
    filled: list[dict[str, Any]]
        全ての列を列の初めに出た順で持つ行
    """
    columns = list(dict.fromkeys(key for row in rows for key in row))
    filled = [{column: row.get(column) for column in columns} for row in rows]

    return filled


def metric_row(
    metric: str, value: float, trivial_value: float, rows: int,
    trivial_name: str, correct: Optional[int] = None
) -> dict[str, Any]:
    """
    ML-Quest のテンプレートが判定の表に足す, 問題の設定で選んだ指標で比べた行を
    作る関数

    Parameters
    ----------
    metric: str
        指標 (mae など)
    value: float
        モデルの値
    trivial_value: float
        相手の値
    rows: int
        比べた行の数
    trivial_name: str
        相手の名前
    correct: Optional[int] = None
        分類で, 同じ行で数えた判定の行と同じ当てた数

    Returns
    ----------
    row: dict[str, Any]
        足した行
    """
    names = {
        "mae": "MAE", "rmse": "RMSE", "loss": "cross-entropy loss",
        "accuracy": "accuracy",
    }
    row: dict[str, Any] = {
        "metric": metric, "metric_name": names[metric], "column": "target",
        "value": value, "trivial_value": trivial_value,
        "diff_mean": value - trivial_value, "diff_sd": 0.3, "rows": rows,
        "trivial_name": trivial_name,
    }
    if correct is not None:
        row["correct"] = correct

    return row


def test_metric_rows_keep_values(
    client: TestClient, project_dir: Path
) -> None:
    """
    判定の表に, 問題の設定で選んだ指標で比べた行 (metric のある行) が
    足されても, 一覧と比較の値が足す前と同じことを確認する関数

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
    run_dir = project_dir / "outputs" / EVALUATED_RUN
    register(client, project_dir)

    def listed(rows: list[dict[str, Any]]) -> list[tuple[str, Any]]:
        write_evaluation(run_dir, "trivial_test", rows, baseline=None)
        summary_module.EVALUATION_SUMMARY_CACHE.clear()
        found = summarize_evaluations(run_dir, None, None)
        assert found is not None
        return [(item.column, item.value) for item in found.values]

    # 分類で, 一番多い答えだけと比べる判定の行が 1 つ. loss の行と accuracy の
    # 行が足されても, 比べた行の数, 当てた数, 相手が当てた数, accuracy を出す
    verdict = {
        "rows": 225, "correct": 210, "trivial_correct": 171,
        "trivial_answer": "関係しない",
    }
    before = listed([verdict])
    assert before == [
        ("rows", 225.0), ("correct", 210.0), ("trivial_correct", 171.0),
        ("accuracy", 210 / 225),
    ]
    for added in (
        [metric_row(
            "loss", 0.21, 0.55, 225, "いつも学習用の割合で答える場合", 210
        )],
        [metric_row(
            "accuracy", 210 / 225, 171 / 225, 225,
            "いつも「関係しない」と答える場合", 210
        )],
    ):
        assert listed(padded([verdict, *added])) == before

    # 分類で今のやり方とも比べる (判定の行が 2 つ) 表は, 同じ値のモデルの
    # 側の列を 1 つずつ, 相手が当てた数を相手ごとに出す. 選んだ指標で
    # 比べた行が足されても同じ
    current = {
        "rows": 200, "correct": 190, "trivial_correct": 180,
        "trivial_name": "今のやり方",
    }
    same = {**current, "rows": 225, "correct": 210}
    before = listed([verdict, same])
    assert before == [
        ("rows", 225.0), ("correct", 210.0), ("trivial_correct", 171.0),
        ("trivial_correct", 180.0), ("accuracy", 210 / 225),
    ]
    assert listed(padded([
        verdict, same,
        metric_row(
            "accuracy", 210 / 225, 171 / 225, 225,
            "いつも「関係しない」と答える場合", 210
        ),
        metric_row("accuracy", 0.95, 0.9, 200, "今のやり方", 190),
    ])) == before
    # 判定の行の当てた数と行の数が違う表は, その列も相手ごとに出す (どの
    # 行も同じではないので accuracy は足さない)
    spread = [
        ("rows", 225.0), ("rows", 200.0), ("correct", 210.0),
        ("correct", 190.0), ("trivial_correct", 171.0),
        ("trivial_correct", 180.0),
    ]
    assert listed([verdict, current]) == spread
    assert listed(padded([
        verdict, current,
        metric_row("accuracy", 0.95, 0.9, 200, "今のやり方", 190),
    ])) == spread

    # 回帰で判定の行が 1 つの表. 列ごとの MAE の行が足されても同じ値
    regression = {
        "rows": 120, "better_rows": 80, "worse_rows": 40,
        "trivial_answer": 3.5, "trivial_name": "いつも平均 (3.5) を返す場合",
    }
    before = listed([regression])
    assert before == [
        ("rows", 120.0), ("better_rows", 80.0), ("worse_rows", 40.0),
    ]
    assert listed(padded([
        regression,
        metric_row("mae", 1.2, 2.3, 120, "いつも平均 (3.5) を返す場合"),
        metric_row("mae", 1.2, 2.1, 120, "いつも中央値 (3.0) を返す場合"),
    ])) == before

    # 判定の行が 2 つ以上の回帰の表は, 良かった行と悪かった行の数を
    # 相手ごとに出す
    assert listed(padded([
        regression, {**regression, "trivial_name": "中央値"},
        metric_row("mae", 1.2, 2.3, 120, "いつも平均 (3.5) を返す場合"),
    ])) == [
        ("rows", 120.0), ("better_rows", 80.0), ("better_rows", 80.0),
        ("worse_rows", 40.0), ("worse_rows", 40.0),
    ]


# 頭だけ学習したモデルの相手の名前 (ML-Quest
# のテンプレートが判定の表に書く名前)
HEAD_RIVAL = (
    "学習済みの特徴の上に頭だけ学習したモデル (backbone: openai/whisper-tiny)"
)


def rival_columns(
    run_dir: Path, tables: dict[str, list[dict[str, Any]]]
) -> dict[str, EvaluationValue]:
    """
    判定の表と損の差の表を書いて, 一覧と比較の値を列の名前で引けるように
    返す関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    tables: dict[str, list[dict[str, Any]]]
        表の名前と行

    Returns
    ----------
    found: dict[str, EvaluationValue]
        <評価>:<列> (相手ごとの列は後ろに @<相手の目印>) と値
    """
    for name, rows in tables.items():
        write_evaluation(run_dir, name, rows, baseline=None)
    summary_module.EVALUATION_SUMMARY_CACHE.clear()
    summary = summarize_evaluations(run_dir, None, None)
    assert summary is not None
    keys = [
        f"{item.evaluation}:{item.column}"
        + (f"@{item.rival_key}" if item.rival_key else "")
        for item in summary.values
    ]
    # 1 つの実験の中で列の名前は重ならない
    assert len(keys) == len(set(keys))
    found = dict(zip(keys, summary.values, strict=True))

    return found


def verdict_row(
    kind: Optional[str], name: Optional[str], correct: int,
    answer: Optional[str] = None
) -> dict[str, Any]:
    """
    判定の表の, 1 つの相手と比べた行を作る関数

    Parameters
    ----------
    kind: Optional[str]
        相手の種類 (trivial_kind. None は種類の無い古い行)
    name: Optional[str]
        相手の名前
    correct: int
        相手が当てた数
    answer: Optional[str]
        相手がいつも返す答え

    Returns
    ----------
    row: dict[str, Any]
        行. モデルの行の数と当てた数はどの行も同じ
    """
    row: dict[str, Any] = {
        "rows": 300, "correct": 270, "trivial_correct": correct,
        "trivial_answer": answer, "trivial_name": name, "trivial_kind": kind,
        "metric": None,
    }

    return row


# 種類のある新しい行 (常に同じ答えを返すモデル, 今のやり方, 頭だけ学習した
# モデル)
CONSTANT_ROW = verdict_row("constant", "常に「3」を返すモデル", 30, "3")
CURRENT_ROW = verdict_row("current", "今のやり方", 150)
HEAD_ROW = verdict_row("head", HEAD_RIVAL, 255)
CONSTANT_KEY = "trivial_test:trivial_correct@constant-常に「…」を返すモデル"


@pytest.mark.parametrize("count", [1, 2, 3])
def test_every_rival_value(
    project_dir: Path, count: int
) -> None:
    """
    判定の表と損の差の表の相手が 1 行, 2 行, 3 行のどれでも, 一覧と比較の
    値に全ての相手の値が, 相手の種類で見分けた列で出ることを確認する関数
    (一部か全体を微調整する分類では, 頭だけ学習したモデルの行が増えるため)

    Parameters
    ----------
    project_dir: Path
        プロジェクトのディレクトリ
    count: int
        相手の数

    Returns
    ----------
    None
    """
    run_dir = project_dir / "outputs" / EVALUATED_RUN
    # 判定の表. 選んだ指標で比べた行は列にしない
    verdict = [CONSTANT_ROW, CURRENT_ROW, HEAD_ROW][:count]
    added = {**HEAD_ROW, "trivial_correct": None, "metric": "accuracy"}
    # 損の差の表. モデルの損は全ての行で同じ, 相手の損と差は相手ごと
    decision = [
        {"rows": 300, "value": 40.0, "trivial_name": name,
         "trivial_kind": kind, "trivial_value": cost,
         "diff_mean": (40.0 - cost) / 300, "diff_sd": 0.5,
         "better": "lower", "trivial_answer": answer}
        for kind, name, cost, answer in [
            ("constant", "いつも行動する場合", 120.0, "行動する"),
            ("current", "今のやり方", 90.0, None),
            ("head", HEAD_RIVAL, 45.0, None),
        ][:count]
    ]
    found = rival_columns(run_dir, {
        "trivial_test": [*verdict, added], "decision_test": decision,
    })

    # モデルの側の列は 1 つ, 相手の側の列は相手の数だけ
    marks = ["constant-常に「…」を返すモデル", "current", "head"][:count]
    labels = ["常に「…」を返すモデル", "今のやり方",
              "学習済みの特徴の上に頭だけ学習したモデル"][:count]
    for column in ["rows", "correct", "accuracy"]:
        assert found[f"trivial_test:{column}"].rival is None
    rivals = [found[f"trivial_test:trivial_correct@{mark}"] for mark in marks]
    assert [item.value for item in rivals] == [30, 150, 255][:count]
    # 見出しには種類の呼び方, 値の側には実験の相手の名前
    assert [item.rival for item in rivals] == labels
    assert [item.rival_name for item in rivals] == [
        "常に「3」を返すモデル", "今のやり方", HEAD_RIVAL
    ][:count]
    assert len([key for key in found
                if key.startswith("trivial_test:trivial_correct")]) == count
    for column in ["trivial_value", "diff_mean", "diff_sd"]:
        own = [key for key in found
               if key.startswith(f"decision_test:{column}@")]
        assert len(own) == count
    assert found[
        "decision_test:trivial_value@constant-いつも行動する場合"
    ].value == 120.0
    assert found["decision_test:value"].value == 40.0
    assert found["trivial_test:accuracy"].value == 0.9


def test_rival_columns_match_between_runs(project_dir: Path) -> None:
    """
    実験どうしで相手の数や順が違っても, 同じ相手は同じ列の名前になることを
    確認する関数 (列を行の番号で見分けると, 別の相手の値が混ざるため)

    Parameters
    ----------
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    None
    """
    run_dir = project_dir / "outputs" / EVALUATED_RUN

    def keys(rows: list[dict[str, Any]]) -> dict[str, Any]:
        found = rival_columns(run_dir, {"trivial_test": rows})
        return {
            key: item.value for key, item in found.items()
            if "@" in key
        }

    head_key = "trivial_test:trivial_correct@head"
    current_key = "trivial_test:trivial_correct@current"
    # 実験 A は常に同じ答えと頭だけ, 実験 B は今のやり方も持つ. 頭だけ学習
    # したモデルの値は, どちらも頭だけの列に出る
    first = keys([CONSTANT_ROW, HEAD_ROW])
    second = keys([CONSTANT_ROW, CURRENT_ROW, HEAD_ROW])
    assert first == {CONSTANT_KEY: 30, head_key: 255}
    assert second == {CONSTANT_KEY: 30, current_key: 150, head_key: 255}

    # 常に返す答えが実験で違っても (「3」と「7」), 同じ列
    other = verdict_row("constant", "常に「7」を返すモデル", 40, "7")
    assert keys([other, HEAD_ROW]) == {CONSTANT_KEY: 40, head_key: 255}

    # 相手が 1 行の古い実験 (trivial_kind も trivial_name も無い) と, 2 行
    # 以上の新しい実験の, 同じ相手は同じ列. 古い実験の今のやり方の行も
    # 今のやり方の列
    old = {"rows": 300, "correct": 270, "trivial_correct": 20,
           "trivial_answer": "5"}
    assert keys([old]) == {CONSTANT_KEY: 20}
    old_current = {**old, "trivial_answer": None, "trivial_name": "今のやり方",
                   "trivial_correct": 140}
    assert keys([{**old, "trivial_name": None}, old_current]) == {
        CONSTANT_KEY: 20, current_key: 140,
    }

    # 種類の分からない古い行の名前は, 括弧の中も伏せずに見分ける
    # (backbone の違う頭だけ学習したモデルを同じ列に混ぜないため)
    for backbone in ["whisper-tiny", "whisper-base"]:
        name = ("学習済みの特徴の上に頭だけ学習したモデル "
                f"(backbone: {backbone})")
        found = rival_columns(run_dir, {"trivial_test": [
            {**old, "trivial_name": None},
            {**old_current, "trivial_name": name, "trivial_correct": 9},
        ]})
        key = ("trivial_test:trivial_correct@name-学習済みの特徴の上に頭だけ"
               f"学習したモデル(backbone{backbone})")
        assert found[key].rival == name
        assert found[key].rival_name == name

    # 種類の分からない古い行は名前ごとの列 (頭だけの列には混ぜない)
    old_head = {**old_current, "trivial_name": "頭だけ", "trivial_correct": 9}
    assert keys([{**old, "trivial_name": None}, old_head]) == {
        CONSTANT_KEY: 20, "trivial_test:trivial_correct@name-頭だけ": 9,
    }


def test_same_kind_rivals(project_dir: Path) -> None:
    """
    1 つの実験に同じ種類の相手が 2 行以上あっても, 値を混ぜずに別の列に
    することを確認する関数 (回帰の常に平均値と中央値を返すモデルなど)

    Parameters
    ----------
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    None
    """
    run_dir = project_dir / "outputs" / EVALUATED_RUN

    def row(kind: Optional[str], name: str, better: int,
            answer: Optional[float]) -> dict[str, Any]:
        return {"rows": 120, "better_rows": better, "worse_rows": 10,
                "trivial_answer": answer, "trivial_name": name,
                "trivial_kind": kind}

    found = rival_columns(run_dir, {"trivial_test": [
        row(None, "常に平均値 (3.5) を返すモデル", 80, 3.5),
        row(None, "常に中央値 (3) を返すモデル", 70, 3.0),
        row("current", "今のやり方", 60, None),
        row("current", "前のやり方", 50, None),
        row("current", "前のやり方", 40, None),
    ]})
    rivals = {
        key.split("@")[1]: (item.rival, item.value)
        for key, item in found.items()
        if key.startswith("trivial_test:better_rows@")
    }
    # 常に同じ答えを返すモデルは, 答えを伏せた名前で見分ける (実験で答えが
    # 違っても同じ列). 他の種類の 2 つ目からは名前, 名前も同じなら番号
    assert rivals == {
        "constant-常に平均値(…)を返すモデル": (
            "常に平均値 (…) を返すモデル", 80),
        "constant-常に中央値(…)を返すモデル": (
            "常に中央値 (…) を返すモデル", 70),
        "current": ("今のやり方", 60),
        "current-前のやり方": ("今のやり方 (前のやり方)", 50),
        "current-前のやり方~2": ("今のやり方 (前のやり方) 2", 40),
    }


def test_verdict_rows_cut_table() -> None:
    """
    判定に使う行を, 切った表 (先頭の行だけを返した表) でも数え違えないことを
    確認する関数

    Returns
    ----------
    None
    """
    verdict = {"rows": 10, "correct": 5, "metric": None}
    added = {"rows": 10, "correct": 5, "metric": "loss"}

    def table(rows: list[dict[str, Any]], total: int) -> Evaluation:
        return Evaluation(
            name="trivial_test", split="test", kind="table",
            columns=["rows", "correct", "metric"], total_rows=total,
            rows=rows,
        )

    # 切った表の最後が足した行なら, 判定の行は全て返している
    assert summary_module.verdict_rows(
        table([verdict, added], 3000)
    ) == [verdict]
    # 切った表の最後が判定の行なら, 後ろにも判定の行が残るかもしれない
    assert summary_module.verdict_rows(table([verdict], 3000)) is None
    assert summary_module.trivial_accuracy(table([verdict], 3000)) is None
    # 切っていない表はそのまま
    assert summary_module.verdict_rows(table([verdict], 1)) == [verdict]


def test_ranking_values(client: TestClient, project_dir: Path) -> None:
    """
    ML-Quest のランキングの骨組みの形の評価 (人気順との差) を, 一覧が値と差と
    大きいほど良い向きで返すことを確かめる関数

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
    # 骨組みの evaluations/ranking_test.json と同じ列と向き
    run_dir = project_dir / "outputs" / EVALUATED_RUN
    row = {
        "users": 27, "k": 10, "recall_at_k": 0.57,
        "recall_at_k_baseline": 0.44, "recall_at_k_diff": 0.13,
        "ndcg": 0.2, "ndcg_baseline": 0.25, "ndcg_diff": -0.05,
    }
    better = {
        column: "higher" for column in row if column not in ("users", "k")
    }
    write_evaluation(run_dir, "ranking_test", [row],
                     baseline="人気順 (学習用の反応の多い順)", better=better)

    # ユーザーの数と K と人気順の値は列にせず, 指標と差だけを並べる
    evaluations = list_summaries(client, project_dir)[EVALUATED_RUN]
    values = [
        (item["column"], item["value"], item["diff"], item["better"])
        for item in evaluations["values"]
    ]
    assert values == [
        ("recall_at_k", 0.57, False, "higher"),
        ("recall_at_k_diff", 0.13, True, "higher"),
        ("ndcg", 0.2, False, "higher"),
        ("ndcg_diff", -0.05, True, "higher"),
    ]
    assert {item["baseline"] for item in evaluations["values"]} == {
        "人気順 (学習用の反応の多い順)"
    }
    assert evaluations["guard"] is None

    # better を書いていなくても名前から大きいほど良い
    assert metric_better("recall_at_k", None, None) == "higher"
    assert metric_better("ndcg", "valid/loss", "min") == "higher"


def test_group_values(client: TestClient, project_dir: Path) -> None:
    """
    ML-Quest の群分けの骨組みの形の, 全ての行で数えた群の安定性 (列の特徴を
    そのまま分けた群との差) を一覧が値と差で返し, 行が 2 つ以上の群の要約と
    検証用の評価は列にしないことを確かめる関数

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
    # 骨組みの evaluations/group_stability.json と同じ列と向き
    run_dir = project_dir / "outputs" / EVALUATED_RUN
    row: dict[str, Any] = {"k": 3, "method": "seed", "repeats": 5}
    for name, (value, base) in {
        "ari": (0.98, 1.0), "ari_min": (0.95, 1.0),
        "silhouette": (0.73, 0.72),
    }.items():
        row[name] = value
        row[f"{name}_baseline"] = base
        row[f"{name}_diff"] = value - base
    write_evaluation(
        run_dir, "group_stability", [row], split="all",
        baseline="列の特徴をそのまま k-means で分けたグループ",
        better={"ari": "higher", "ari_min": "higher", "silhouette": "higher"}
    )
    # 群の要約 (群ごとの行と全体の行) と, 検証用の評価
    write_evaluation(
        run_dir, "group_summary",
        [{"group": 0, "rows": 80, "share": 0.5, "stability": 0.9},
         {"group": "全体", "rows": 160, "share": 1.0, "stability": None}],
        split="all", baseline=None, better={"stability": "higher"}
    )
    write_evaluation(run_dir, "group_valid", [{"silhouette": 0.7}],
                     split="valid", baseline=None)

    # 群の数, 数え方, 回数と, そのままの値は列にせず, 指標と差だけを並べる
    evaluations = list_summaries(client, project_dir)[EVALUATED_RUN]
    values = [
        (item["evaluation"], item["column"], item["diff"], item["better"])
        for item in evaluations["values"]
    ]
    assert values == [
        ("group_stability", "ari", False, "higher"),
        ("group_stability", "ari_diff", True, "higher"),
        ("group_stability", "ari_min", False, "higher"),
        ("group_stability", "ari_min_diff", True, "higher"),
        ("group_stability", "silhouette", False, "higher"),
        ("group_stability", "silhouette_diff", True, "higher"),
    ]
    assert evaluations["values"][1]["value"] == pytest.approx(-0.02)
    assert evaluations["guard"] is None

    # better を書いていなくても指標の表から大きいほど良い
    assert metric_better("silhouette", None, None) == "higher"
    assert metric_better("ari_min", "valid/loss", "min") == "higher"


def test_anomaly_values(client: TestClient, project_dir: Path) -> None:
    """
    ML-Quest の異常の検知の骨組みの形の, テスト用の Precision@K と
    PR-AUC を一覧が返し, better が無くても名前から大きいほど良いとし, 行の数,
    異常の行の数, K には向きを付けないことと, 度合いの分布 (曲線), 上位の行の
    要約 (行が 2 つ以上の表), 検証用の評価を列にしないことを確かめる関数.
    run.json と history.csv の無い実験 (学習しない距離に基づく度合い) も, 状態
    を不明として評価を返すことを確かめる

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
    # 骨組みの evaluations/anomaly_<分割>.json と同じ列. 向きを書かない古い形
    # (better 無し) で名前から読む確認
    run_dir = project_dir / "outputs" / EVALUATED_RUN
    row = {"rows": 200, "anomalies": 9, "k": 10, "precision_at_k": 0.7,
           "average_precision": 0.741}
    write_evaluation(run_dir, "anomaly_test", [row], baseline=None)
    write_evaluation(run_dir, "anomaly_valid", [row], split="valid",
                     baseline=None)
    write_evaluation(
        run_dir, "anomaly_scores_unlabeled",
        [{"quantile": 0.0, "score": 0.1}, {"quantile": 1.0, "score": 3.0}],
        split="unlabeled", kind="curve", baseline=None
    )
    write_evaluation(
        run_dir, "anomaly_top_unlabeled",
        [{"rank": 1, "id": "a", "score": 3.0, "column": "x",
          "column_share": 0.9},
         {"rank": 2, "id": "b", "score": 2.0, "column": "y",
          "column_share": 0.6}],
        split="unlabeled", baseline=None
    )
    expected = [
        ("anomaly_test", "rows", None),
        ("anomaly_test", "anomalies", None),
        ("anomaly_test", "k", None),
        ("anomaly_test", "precision_at_k", "higher"),
        ("anomaly_test", "average_precision", "higher"),
    ]
    evaluations = list_summaries(client, project_dir)[EVALUATED_RUN]
    values = [
        (item["evaluation"], item["column"], item["better"])
        for item in evaluations["values"]
    ]
    assert values == expected

    # 学習しない実験: run.json, history.csv, train.log の完了の行が無い
    distance = project_dir / "outputs" / "demo" / "2026-11-08" / "12-00-00"
    distance.mkdir(parents=True)
    (distance / "config.yaml").write_text(
        "experiment:\n  name: demo\n  output_dir: outputs\n"
    )
    (distance / "train.log").write_text("")
    write_evaluation(distance, "anomaly_test", [row], baseline=None)
    project_id = client.get("/api/projects").json()[0]["id"]
    response = client.get(f"/api/projects/{project_id}/runs")
    assert response.status_code == 200
    found = {run["id"]: run for run in response.json()}
    run = found["demo/2026-11-08/12-00-00"]
    assert run["status"] == "unknown"
    assert run["epochs"] == 0
    assert run["best"] is None
    assert [
        (item["evaluation"], item["column"], item["better"])
        for item in run["evaluations"]["values"]
    ] == expected
    detail = client.get(
        f"/api/projects/{project_id}/runs/demo/2026-11-08/12-00-00"
    )
    assert detail.status_code == 200
    assert detail.json()["model"] is None


def test_uplift_values(client: TestClient, project_dir: Path) -> None:
    """
    ML-Quest の効果の見積もりの骨組みの形の, テスト用の Qini 係数と上位
    K 割の効果の差を一覧が返し, 書いた向き (better) を使い, better が無くても
    Qini 係数を名前から大きいほど良いとすることと, Qini の曲線と検証用の
    評価を列にしないことを確かめる関数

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
    # 骨組みの evaluations/uplift_<分割>.json と qini_curve_<分割>.json と
    # 同じ列
    run_dir = project_dir / "outputs" / EVALUATED_RUN
    row = {"rows": 400, "treated": 201, "control": 199, "k": 0.3,
           "qini": 0.21, "uplift_at_k": 0.12, "effect": 0.05,
           "estimated": 0.05}
    write_evaluation(run_dir, "uplift_test", [row], baseline=None,
                     better={"qini": "higher", "uplift_at_k": "higher"})
    write_evaluation(run_dir, "uplift_valid", [row], split="valid",
                     baseline=None)
    write_evaluation(
        run_dir, "qini_curve_test",
        [{"fraction": 0.0, "rows": 0, "qini": 0.0, "random": 0.0},
         {"fraction": 1.0, "rows": 400, "qini": 19.3, "random": 19.3}],
        kind="curve", baseline=None
    )
    evaluations = list_summaries(client, project_dir)[EVALUATED_RUN]
    values = [
        (item["evaluation"], item["column"], item["better"])
        for item in evaluations["values"]
    ]
    assert values == [
        ("uplift_test", "rows", None),
        ("uplift_test", "treated", None),
        ("uplift_test", "control", None),
        ("uplift_test", "k", None),
        ("uplift_test", "qini", "higher"),
        ("uplift_test", "uplift_at_k", "higher"),
        ("uplift_test", "effect", None),
        ("uplift_test", "estimated", None),
    ]

    # 向きを書かない形でも, Qini 係数と上位 K 割の効果の差は指標の表から
    # 大きいほど良い
    assert metric_better("qini", "valid/loss", "min") == "higher"
    assert metric_better("uplift_at_k", "valid/loss", "min") == "higher"
    assert metric_better("uplift_at_k", "valid/uplift_at_k", "max") == (
        "higher"
    )


def test_compared_tables_keep_directed_columns(
    client: TestClient, project_dir: Path
) -> None:
    """
    テンプレートが比べる相手の値と差の列を書いた異常の検知と効果の見積もりの表で,
    差の列の他に向き (better) のある列 (PR-AUC と上位 K 割の効果の差) も
    一覧の値に入り, 比べる相手の値と向きの無い列 (行の数, K など) は
    入らないことを確かめる関数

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
    # ML-Quest の異常の検知と効果の見積もりのテンプレートが書く列と向き
    run_dir = project_dir / "outputs" / EVALUATED_RUN
    anomaly = {"rows": 200, "anomalies": 9, "k": 10, "precision_at_k": 0.7,
               "average_precision": 0.741, "precision_at_k_baseline": 0.045,
               "precision_at_k_diff": 0.655}
    write_evaluation(run_dir, "anomaly_test", [anomaly], baseline=None,
                     better={"precision_at_k": "higher",
                             "average_precision": "higher"})
    uplift = {"rows": 400, "treated": 201, "control": 199, "k": 0.3,
              "qini": 0.21, "uplift_at_k": 0.12, "effect": 0.05,
              "estimated": 0.05, "qini_baseline": 0.0, "qini_diff": 0.21}
    write_evaluation(run_dir, "uplift_test", [uplift], baseline=None,
                     better={"qini": "higher", "uplift_at_k": "higher"})
    evaluations = list_summaries(client, project_dir)[EVALUATED_RUN]
    values = [
        (item["evaluation"], item["column"], item["better"], item["diff"])
        for item in evaluations["values"]
    ]
    assert values == [
        ("anomaly_test", "precision_at_k", "higher", False),
        ("anomaly_test", "average_precision", "higher", False),
        ("anomaly_test", "precision_at_k_diff", "higher", True),
        ("uplift_test", "qini", "higher", False),
        ("uplift_test", "uplift_at_k", "higher", False),
        ("uplift_test", "qini_diff", "higher", True),
    ]


def test_price_values(client: TestClient, project_dir: Path) -> None:
    """
    ML-Quest の価格の最適化の骨組みの形の, テスト用の売れた数の誤差と
    見込みの利益の比べを一覧が返し, 書いた向き (better) を使い, better が
    無くても売れた数の誤差を名前から小さいほど良いとし, 利益の差と比と弾力性
    には名前から向きを付けないことと, 検証用の評価を列にしないことを確かめる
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
    # 骨組みの evaluations/price_<分割>.json と同じ列
    run_dir = project_dir / "outputs" / EVALUATED_RUN
    row = {"rows": 600, "products": 40, "mae": 1.28, "rmse": 1.73,
           "elasticity": -1.62, "elasticity_counted": 40, "profit": 5320.5,
           "current_profit": 5144.2, "profit_gain": 176.3,
           "profit_ratio": 1.034, "changed": 27, "max_change": 0.1}
    better = {"mae": "lower", "rmse": "lower", "profit_gain": "higher",
              "profit_ratio": "higher"}
    write_evaluation(run_dir, "price_test", [row], baseline=None,
                     better=better)
    write_evaluation(run_dir, "price_valid", [row], split="valid",
                     baseline=None, better=better)
    evaluations = list_summaries(client, project_dir)[EVALUATED_RUN]
    values = [
        (item["evaluation"], item["column"], item["better"])
        for item in evaluations["values"]
    ]
    assert values == [
        ("price_test", "rows", None),
        ("price_test", "products", None),
        ("price_test", "mae", "lower"),
        ("price_test", "rmse", "lower"),
        ("price_test", "elasticity", None),
        ("price_test", "elasticity_counted", None),
        ("price_test", "profit", None),
        ("price_test", "current_profit", None),
        ("price_test", "profit_gain", "higher"),
        ("price_test", "profit_ratio", "higher"),
        ("price_test", "changed", None),
        ("price_test", "max_change", None),
    ]

    # 向きを書かない形では, 売れた数の誤差だけが名前から小さいほど良い
    # (profit_gain は gain の語を含むので向きを決めない)
    assert metric_better("mae", "valid/mae", "min") == "lower"
    assert metric_better("rmse", "valid/mae", "min") == "lower"
    for name in ("profit_gain", "profit_ratio", "elasticity", "changed"):
        assert metric_better(name, "valid/mae", "min") is None


def test_demand_values(client: TestClient, project_dir: Path) -> None:
    """
    ML-Quest の需要の予測と発注の骨組みの形の, テスト用の需要の誤差と
    発注の損の比べ (1 行の表) を一覧が返し, 書いた向き (better) を使い,
    水準ごとの pinball loss (水準の数の行の表) と検証用の評価を列にしない
    ことと, 比べる相手の値と向きの無い列を列にしないことと, better が
    無くても比べる相手との損の差 (order_cost_diff) を名前から小さいほど
    良いとすることを確かめる関数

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
    # 骨組みの evaluations/demand_<分割>.json と
    # evaluations/demand_levels_<分割>.json と同じ列
    run_dir = project_dir / "outputs" / EVALUATED_RUN
    row = {"rows": 480, "products": 24, "mae": 3.42, "pinball_loss": 1.18,
           "order_cost": 912.5, "order_cost_baseline": 1188.0,
           "order_cost_diff": -275.5, "order_cost_ratio": 0.7681,
           "capped": 3, "level": 0.8, "max_order": 60.0}
    better = {"mae": "lower", "pinball_loss": "lower",
              "order_cost": "lower", "order_cost_baseline": "lower",
              "order_cost_diff": "lower", "order_cost_ratio": "lower"}
    write_evaluation(run_dir, "demand_test", [row], baseline=None,
                     better=better)
    write_evaluation(run_dir, "demand_valid", [row], split="valid",
                     baseline=None, better=better)
    levels = [{"level": level, "loss": loss}
              for level, loss in ((0.1, 0.71), (0.5, 1.52), (0.8, 1.31))]
    write_evaluation(run_dir, "demand_levels_test", levels, baseline=None,
                     better={"loss": "lower"})
    evaluations = list_summaries(client, project_dir)[EVALUATED_RUN]
    values = [
        (item["evaluation"], item["column"], item["better"])
        for item in evaluations["values"]
    ]
    # 差の列を持つ表なので, 指標と差の列と向きのある列を出し, 比べる相手の
    # 値 (order_cost_baseline) と向きの無い列 (行の数, 上限など) は出さない
    assert values == [
        ("demand_test", "mae", "lower"),
        ("demand_test", "pinball_loss", "lower"),
        ("demand_test", "order_cost", "lower"),
        ("demand_test", "order_cost_diff", "lower"),
        ("demand_test", "order_cost_ratio", "lower"),
    ]
    diff = [item["diff"] for item in evaluations["values"]]
    assert diff == [False, False, False, True, False]

    # 向きを書かない形でも, 比べる相手との損の差は cost の語で小さいほど
    # 良い. 損の減り (saving) は向きを変える語を含むので向きを決めない
    assert metric_better("order_cost_diff", "valid/loss", "min") == "lower"
    assert metric_better("cost_saving", "valid/loss", "min") is None
    assert metric_better("pinball_loss", "valid/loss", "min") == "lower"
    assert metric_better("order_cost", "valid/loss", "min") == "lower"
    assert metric_better("capped", "valid/loss", "min") is None


def test_all_split_guard_and_order(
    client: TestClient, project_dir: Path
) -> None:
    """
    全ての行の守る指標の表もテスト用と同じく判定に入り, テスト用と全ての行の
    評価が, 守る指標の表を先に評価の名前の順で並ぶことを確かめる関数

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
    # 他の課題のテスト用の評価, 全ての行の群の安定性, 全ての行の守る指標の
    # 表 (落ちた) と, 列にしない検証用
    run_dir = project_dir / "outputs" / EVALUATED_RUN
    write_evaluation(run_dir, "baseline_test",
                     [{"accuracy": 0.9, "accuracy_diff": 0.1}])
    write_evaluation(
        run_dir, "group_stability",
        [{"k": 3, "ari": 0.9, "ari_baseline": 1.0, "ari_diff": -0.1}],
        split="all", better={"ari": "higher"}
    )
    write_evaluation(
        run_dir, "all_guard",
        [{"recall": 0.7, "recall_diff": -0.05}], split="all", guard=True
    )
    write_evaluation(run_dir, "a_valid", [{"accuracy": 0.95}],
                     split="valid")

    # 守る指標の表が先, 次に評価の名前の順 (分割には依らない)
    evaluations = list_summaries(client, project_dir)[EVALUATED_RUN]
    assert [
        (item["evaluation"], item["column"])
        for item in evaluations["values"]
    ] == [
        ("all_guard", "recall"), ("all_guard", "recall_diff"),
        ("baseline_test", "accuracy"), ("baseline_test", "accuracy_diff"),
        ("group_stability", "ari"), ("group_stability", "ari_diff"),
    ]
    assert evaluations["values"][0]["guard"] is True
    assert evaluations["guard"] == {
        "state": "dropped", "dropped": ["all_guard: recall (差 -0.05)"],
        "unknown": []
    }


def test_metric_better() -> None:
    """
    指標の名前と監視する指標から向きを決めることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert metric_better("mae", None, None) == "lower"
    assert metric_better("test/top1_accuracy", None, None) == "higher"
    assert metric_better("F1-macro", None, None) == "higher"
    assert metric_better("recall@5", None, None) == "higher"
    # 片方の向きの語を含まない名前と, 両方を含む名前は監視する指標の向き
    assert metric_better("score", "valid/score", "max") == "higher"
    assert metric_better("score", "valid/score", "min") == "lower"
    assert metric_better("acc_loss", "valid/acc_loss", "max") == "higher"
    assert metric_better("acc_loss", None, None) is None
    assert metric_better("score", "valid/other", "max") is None
    # 語の一部だけが同じ名前 (accent は acc でない) は分からない
    assert metric_better("accent", None, None) is None
    # 向きを打ち消すか変える語を含む名前は, 名前の語では決めない
    for name in ("neg_log_loss", "neg_mse", "accuracy_gap", "acc_drop",
                 "f1_std", "loss_reduction"):
        assert metric_better(name, None, None) is None, name
    assert metric_better("neg_log_loss", "valid/neg_log_loss", "max") == (
        "higher"
    )
    # top1 と top5 は修飾語で, 向きは acc か err で決まる
    assert metric_better("top1_error", None, None) == "lower"
    assert metric_better("top5_acc", None, None) == "higher"
    assert metric_better("top1", None, None) is None
    # 普通の名前に使う語 (変化検出の change) は打ち消しの語にしない
    assert metric_better("change_detection_f1", None, None) == "higher"


def test_read_better() -> None:
    """
    評価の better を ML-Found の docs/FORMAT.md と同じに読むことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    def read(columns: list[str], better: Any) -> dict[str, str]:
        found = dict(read_better({"columns": columns, "better": better}))
        return found

    # 書いた向きを同じ指標の列に広げ, 表に無い列と知らない値の欄は除く
    columns = ["group", "iou", "iou_baseline", "iou_diff", "acc"]
    assert read(columns, {
        "iou": "higher", "nope": "lower", "acc": "better", "group": 1
    }) == {"iou": "higher", "iou_baseline": "higher", "iou_diff": "higher"}

    # 終わりは 1 段ずつ外し, 広げた列からさらに広げる
    columns = ["acc", "acc_baseline", "acc_diff", "acc_baseline_diff"]
    assert read(columns, {"acc_baseline_diff": "higher"}) == {
        column: "higher" for column in columns
    }
    # 終わりを外す向きだけに広げる (acc は acc_baseline_diff に届かない)
    assert "acc_baseline_diff" not in read(columns, {"acc": "lower"})

    # 書いていない列に違う向きが届けば埋めず, 書いた列は書いた向きのまま
    assert read(columns, {"acc": "lower", "acc_baseline_diff": "higher"}) == {
        "acc": "lower", "acc_diff": "lower", "acc_baseline_diff": "higher"
    }

    # better を持たないファイルと, 辞書でない better は空
    assert read(columns, None) == {}
    assert read(columns, ["acc"]) == {}
    assert read_better({"columns": "acc", "better": {"acc": "lower"}}) == {}


def test_better_before_name(
    client: TestClient, project_dir: Path
) -> None:
    """
    評価の better を名前からの推測より先に使い, 無い列だけを名前から
    推し量ることを確かめる関数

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
    # 名前から決まらない neg_log_loss と, 名前と逆の向きを書いた cost
    run_dir = project_dir / "outputs" / EVALUATED_RUN
    write_evaluation(run_dir, "guard", [{
        "neg_log_loss": -0.3, "neg_log_loss_diff": -0.1,
        "cost": 5.0, "cost_diff": 1.0, "acc": 0.9, "acc_diff": 0.01
    }], guard=True, better={"neg_log_loss": "higher", "cost_diff": "higher"})

    project_id = register(client, project_dir)
    response = client.get(f"/api/projects/{project_id}/runs")
    found = {
        run["id"]: run["evaluations"] for run in response.json()
    }[EVALUATED_RUN]
    directions = {
        value["column"]: value["better"] for value in found["values"]
    }
    assert directions == {
        "neg_log_loss": "higher", "neg_log_loss_diff": "higher",
        "cost": "higher", "cost_diff": "higher",
        "acc": "higher", "acc_diff": "higher",
    }
    assert found["guard"] == {
        "state": "dropped", "dropped": ["guard: neg_log_loss (差 -0.1)"],
        "unknown": []
    }

    # 評価のタブにも広げた向きを返す
    results = client.get(
        f"/api/projects/{project_id}/runs/{EVALUATED_RUN}/results"
    ).json()
    assert results["evaluations"][0]["better"] == {
        "neg_log_loss": "higher", "neg_log_loss_diff": "higher",
        "cost": "higher", "cost_diff": "higher",
    }


def test_is_worse_tolerance() -> None:
    """
    計算の誤差の幅の差は落ちたとしないことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert not is_worse(-1e-17, "higher") and not is_worse(1e-17, "lower")
    assert is_worse(-1e-6, "higher") and is_worse(1e-6, "lower")


def test_cache_and_skip(project_dir: Path, tmp_path: Path) -> None:
    """
    ファイルと監視する指標が変わらなければ前の結果を使い, リンクと形の違う
    評価を読まないことを確かめる関数

    Parameters
    ----------
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    run_dir = project_dir / "outputs" / EVALUATED_RUN
    write_evaluation(run_dir, "metrics", [{"score": 0.5}])
    first = summarize_evaluations(run_dir, None, None)
    assert first is not None and first.notice is None
    assert summarize_evaluations(run_dir, None, None) is first

    # 監視する指標が変わると, 向きを決め直す
    monitored = summarize_evaluations(run_dir, "valid/score", "max")
    assert monitored is not None and monitored is not first
    assert monitored.values[0].better == "higher"

    # 書き直すと読み直し
    write_evaluation(run_dir, "metrics", [{"score": 0.75, "extra": 1}])
    second = summarize_evaluations(run_dir, None, None)
    assert second is not None and second is not first
    assert [item.value for item in second.values] == [0.75, 1.0]

    # 外のファイルを指すリンクは, 中の名前がファイルの名前と違っても読まない
    outside = tmp_path / "outside_eval"
    write_evaluation(outside, "secret", [{"secret": 42}])
    (run_dir / "evaluations" / "linked.json").symlink_to(
        outside / "evaluations" / "secret.json"
    )
    # 名前に : を含む評価と, float にできない大きな整数の値
    write_evaluation(run_dir, "bad:name", [{"acc": 0.1}])
    write_evaluation(run_dir, "huge", [{"big": 10 ** 400, "acc": 0.5}])
    third = summarize_evaluations(run_dir, None, None)
    assert third is not None
    assert {item.evaluation for item in third.values} == {"metrics", "huge"}
    assert [
        item.column for item in third.values if item.evaluation == "huge"
    ] == ["acc"]
    assert third.notice is not None and "2 個" in third.notice

    # evaluations/ の無い実験は None
    plain = project_dir / "outputs" / PLAIN_RUN
    assert summarize_evaluations(plain, None, None) is None


def test_guard_edge_cases(project_dir: Path) -> None:
    """
    行の無い守る指標の表, 値の上限, 表として読む曲線を確かめる関数

    Parameters
    ----------
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    None
    """
    run_dir = project_dir / "outputs" / EVALUATED_RUN
    write_evaluation(run_dir, "empty", [], guard=True)
    (run_dir / "evaluations" / "empty.json").write_text(
        '{"name": "empty", "split": "test", "kind": "table", "columns": '
        '["acc", "acc_diff"], "rows": [], "guard": true}',
        encoding="utf-8"
    )
    # x の無い曲線は 1 行の表として値にする. 値は上限まで
    write_evaluation(run_dir, "wide", [
        {f"m{index}": index for index in range(150)}
    ], kind="curve")
    (run_dir / "evaluations" / "wide.json").write_text(
        (run_dir / "evaluations" / "wide.json").read_text().replace(
            '"x": "m0"', '"x": null'
        ),
        encoding="utf-8"
    )
    summary = summarize_evaluations(run_dir, None, None)
    assert summary is not None and summary.guard is not None
    assert summary.guard.state == "unknown"
    assert summary.guard.unknown == ["empty: acc の差の値がありません"]
    assert len(summary.values) == summary_module.MAX_LIST_VALUES
    assert summary.values[0].column == "m0"


def test_detail_has_evaluations(
    client: TestClient, project_dir: Path
) -> None:
    """
    実験の詳細の本体にも評価の値と判定が入ることを確かめる関数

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
    run_dir = project_dir / "outputs" / EVALUATED_RUN
    write_evaluation(run_dir, "guard", [{"acc_diff": -0.1}], guard=True)
    project_id = register(client, project_dir)
    detail = client.get(
        f"/api/projects/{project_id}/runs/{EVALUATED_RUN}"
    ).json()
    assert detail["evaluations"]["guard"]["state"] == "dropped"


NO_FIFO = pytest.mark.skipif(
    not hasattr(os, "mkfifo"), reason="FIFO を作れない環境"
)


def test_load_plain_evaluations_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    集めた後に evaluations/ がリンクに替わると読まず, dir_fd を使えない
    環境でも普通のファイルを読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替えのツール

    Returns
    ----------
    None
    """
    run_dir = tmp_path / "run"
    write_evaluation(run_dir, "metrics", [{"score": 0.5}])
    files = evaluation_files(run_dir)
    loaded, skipped = load_plain_evaluations(run_dir, files)
    assert [stem for stem, _ in loaded] == ["metrics"] and skipped == []

    # dir_fd を使えない環境 (Windows など) でも, 普通のファイルは読む
    monkeypatch.setattr(os, "supports_dir_fd", set())
    assert len(load_plain_evaluations(run_dir, files)[0]) == 1
    monkeypatch.undo()

    # 集めた後に evaluations/ を外を指すリンクに置き換えると読まない
    outside = tmp_path / "outside"
    write_evaluation(outside, "metrics", [{"score": 0.9}])
    shutil.rmtree(run_dir / "evaluations")
    (run_dir / "evaluations").symlink_to(outside / "evaluations")
    assert load_plain_evaluations(run_dir, files) == (
        [], ["metrics.json: 読めません"]
    )
    monkeypatch.setattr(os, "supports_dir_fd", set())
    assert load_plain_evaluations(run_dir, files)[0] == []
    monkeypatch.undo()

    # evaluations/ がリンクの実験は, 評価の無い実験と見分けられる注意
    summary = summarize_evaluations(run_dir, None, None)
    assert summary is not None and summary.values == []
    assert summary.notice == EVALUATIONS_LINK_NOTICE
    notices: list[str] = []
    assert read_evaluations(run_dir, notices) == []
    assert notices == [EVALUATIONS_LINK_NOTICE]


def test_evaluation_name_rules(tmp_path: Path) -> None:
    """
    名前がファイルの名前と同じで決まりに合う評価だけを, 評価のタブでも
    出すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    data = {"name": "metrics", "columns": [], "rows": []}
    assert evaluation_problem(None, "metrics", data) is None
    assert evaluation_problem(None, "other", data) is not None
    # 末尾の改行も決まりに合わない
    newline = {**data, "name": "metrics\n"}
    assert evaluation_problem(None, "metrics\n", newline) is not None
    assert evaluation_problem(
        None, "metrics", {**data, "rows": [1]}
    ) is not None

    # 評価のタブも, ファイルの名前と違う評価を出さない
    run_dir = tmp_path / "run"
    write_evaluation(run_dir, "metrics", [{"score": 0.5}])
    write_evaluation(run_dir, "other", [{"score": 0.9}])
    (run_dir / "evaluations" / "metrics.json").replace(
        run_dir / "evaluations" / "copy.json"
    )
    (run_dir / "evaluations" / "other.json").replace(
        run_dir / "evaluations" / "metrics.json"
    )
    notices: list[str] = []
    assert [item.name for item in read_evaluations(run_dir, notices)] == []
    assert len(notices) == 1 and "2 個" in notices[0]


@NO_FIFO
def test_skip_fifo_and_renamed(
    project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    FIFO, 深く入れ子の JSON, 中の名前がファイルの名前と違う評価を出さず,
    テスト用でない評価の行を作らないことを確かめる関数

    Parameters
    ----------
    project_dir: Path
        プロジェクトのディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替えのツール

    Returns
    ----------
    None
    """
    run_dir = project_dir / "outputs" / EVALUATED_RUN
    write_evaluation(run_dir, "metrics", [{"score": 0.5}])
    write_evaluation(run_dir, "by_class", [{"acc": 0.5}], split="valid")
    os.mkfifo(run_dir / "evaluations" / "pipe.json")
    # 深く入れ子の JSON (読めないファイルとして飛ばす)
    (run_dir / "evaluations" / "deep.json").write_text(
        "[" * 100000, encoding="utf-8"
    )
    write_evaluation(run_dir, "other", [{"acc": 0.9}])
    (run_dir / "evaluations" / "other.json").rename(
        run_dir / "evaluations" / "renamed.json"
    )
    # 行を作る評価を記録 (テスト用でない評価は形だけを確かめる)
    built: list[str] = []
    original = summary_module.to_evaluation

    def record(data: dict[str, Any]) -> Optional[Evaluation]:
        built.append(str(data.get("name")))
        return original(data)

    monkeypatch.setattr(summary_module, "to_evaluation", record)
    summary = summarize_evaluations(run_dir, None, None)
    assert summary is not None
    assert [item.evaluation for item in summary.values] == ["metrics"]
    assert built == ["metrics"]
    # 出さないファイルごとの理由
    assert summary.notice is not None
    assert "3 個" in summary.notice
    assert "deep.json: JSON の辞書ではありません" in summary.notice
    assert (
        "pipe.json: ファイルではありません (ディレクトリや FIFO など)"
        in summary.notice
    )
    assert (
        "renamed.json: 中の name がファイルの名前と違います"
        in summary.notice
    )
    assert "ファイルの名前と同じ" in summary.notice


def test_forget_removed_runs(
    client: TestClient, project_dir: Path
) -> None:
    """
    一覧を読むと, 消した実験の評価のキャッシュを捨てることを確かめる関数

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
    run_dir = project_dir / "outputs" / EVALUATED_RUN
    write_evaluation(run_dir, "metrics", [{"score": 0.5}])
    project_id = register(client, project_dir)
    assert client.get(f"/api/projects/{project_id}/runs").status_code == 200
    assert str(run_dir) in EVALUATION_SUMMARY_CACHE

    # 実験を消してから一覧を読み直すと, キャッシュからも消える
    shutil.rmtree(run_dir)
    assert client.get(f"/api/projects/{project_id}/runs").status_code == 200
    assert str(run_dir) not in EVALUATION_SUMMARY_CACHE

    # 実験を残して evaluations/ だけを消しても, キャッシュから消える
    other = project_dir / "outputs" / PLAIN_RUN
    write_evaluation(other, "metrics", [{"score": 0.5}])
    assert client.get(f"/api/projects/{project_id}/runs").status_code == 200
    assert str(other) in EVALUATION_SUMMARY_CACHE
    shutil.rmtree(other / "evaluations")
    assert client.get(f"/api/projects/{project_id}/runs").status_code == 200
    assert str(other) not in EVALUATION_SUMMARY_CACHE


def test_evaluation_problem_reasons(tmp_path: Path) -> None:
    """
    名前の問題の理由を分け, 大文字と小文字だけが違う同じファイルは出す
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    run_dir = tmp_path / "run"
    write_evaluation(run_dir, "metrics", [{"score": 0.5}])
    folder = run_dir / "evaluations"
    data = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    assert evaluation_problem(folder, "metrics", data) is None
    shape = evaluation_problem(folder, "metrics", {"name": "x"})
    assert shape == "形が違います"
    assert evaluation_problem(folder, "bad:name", {
        **data, "name": "bad:name"
    }) == "名前が決まりに合っていません"
    assert evaluation_problem(folder, "other", data) == (
        "中の name がファイルの名前と違います"
    )

    # 大文字と小文字を区別しない保存場所で name="Metrics" で書き直した場合
    # (区別する保存場所では, 同じファイルを指すハードリンクで作る)
    upper = {**data, "name": "Metrics"}
    if not (folder / "Metrics.json").exists():
        os.link(folder / "metrics.json", folder / "Metrics.json")
    assert evaluation_problem(folder, "metrics", upper) is None
    # 区別する保存場所で, 大文字と小文字の違うハードリンクが 2 つ並ぶ場合は
    # 同じ名前を 2 回出さない
    if (folder / "Metrics.json").exists() and len(
        list(folder.glob("*.json"))
    ) == 2:
        (folder / "metrics.json").write_text(
            json.dumps(upper), encoding="utf-8"
        )
        checked, _ = load_checked_evaluations(
            run_dir, evaluation_files(run_dir)
        )
        assert [stem for stem, _ in checked] == ["Metrics"]

    # 別のファイルなら, 大文字と小文字だけの違いでも出さない (2 つの
    # ファイルを置ける, 大文字と小文字を区別する保存場所だけ)
    other = tmp_path / "other"
    write_evaluation(other, "metrics", [{"score": 0.1}])
    other_folder = other / "evaluations"
    if not (other_folder / "Metrics.json").exists():
        (other_folder / "Metrics.json").write_text("{}", encoding="utf-8")
        assert evaluation_problem(other_folder, "metrics", upper) == (
            "中の name がファイルの名前と違います"
        )


def test_shown_names() -> None:
    """
    UTF-8 にできない名前, 制御文字, 向きの変わる文字, 長い名前を整えて
    注意に出すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    surrogate = os.fsdecode(b"\xff.json")
    notice = skipped_notice([
        skip_entry(surrogate, "形が違います"),
        skip_entry("a\u202eb.json", "形が違います"),
        skip_entry("x" * 200 + ".json", "形が違います"),
    ])
    assert notice is not None
    notice.encode("utf-8")
    assert "\\udcff.json" in notice and "a\\u202eb.json" in notice
    assert "x" * 81 not in notice and "…" in notice
    # 書き換えた文字の途中で切らず, BMP の外は \\U の 8 桁
    assert shown_name("x" * 78 + "\u202e") == "x" * 78 + "…"
    assert shown_name("\U000e0001") == "\\U000e0001"


def test_surrogate_file_in_list(
    client: TestClient, project_dir: Path
) -> None:
    """
    UTF-8 にできない名前の評価のファイルがあっても, 一覧と結果が読める
    ことを確かめる関数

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
    run_dir = project_dir / "outputs" / EVALUATED_RUN
    write_evaluation(run_dir, "metrics", [{"score": 0.5}])
    try:
        (run_dir / "evaluations" / os.fsdecode(b"\xff.json")).write_text(
            "{}", encoding="utf-8"
        )
    except (OSError, UnicodeEncodeError):
        pytest.skip("UTF-8 でない名前のファイルを作れない保存場所")
    project_id = register(client, project_dir)
    response = client.get(f"/api/projects/{project_id}/runs")
    assert response.status_code == 200
    notices = [
        run["evaluations"]["notice"] for run in response.json()
        if run["evaluations"]
    ]
    assert any("\\udcff.json" in str(item) for item in notices)
    results = client.get(
        f"/api/projects/{project_id}/runs/{EVALUATED_RUN}/results"
    )
    assert results.status_code == 200


def test_link_only_results(client: TestClient, project_dir: Path) -> None:
    """
    evaluations/ がリンクなだけの実験の結果に, 注意を出すことを確かめる関数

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
    run_dir = project_dir / "outputs" / PLAIN_RUN
    outside = project_dir / "outside"
    write_evaluation(outside, "metrics", [{"score": 0.5}])
    (run_dir / "evaluations").symlink_to(outside / "evaluations")
    project_id = register(client, project_dir)
    response = client.get(
        f"/api/projects/{project_id}/runs/{PLAIN_RUN}/results"
    )
    assert response.status_code == 200
    assert response.json()["notices"] == [EVALUATIONS_LINK_NOTICE]


def test_rival_kind_current_with_name() -> None:
    # 名前を答えた今のやり方 (「今のやり方 (担当の耳)」) も, trivial_kind の
    # 無い古い行では今のやり方と見なす. 名前の頭が同じだけの別の相手は
    # 見なさない
    assert rival_kind({}, "今のやり方") == "current"
    assert rival_kind({}, "今のやり方 (担当の耳)") == "current"
    assert rival_kind({}, "今の値段のまま売る場合") == "current"
    assert rival_kind({}, "今のやり方に近いモデル") is None
    assert rival_kind({"trivial_kind": "head"}, "今のやり方 (x)") == "head"
