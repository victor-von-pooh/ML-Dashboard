"""
学習の後の評価だけが欠けた実験を, 学習の失敗や途中で止めた学習と見分ける
ことのテスト
"""

import json
from pathlib import Path
from typing import Any, Optional

import ml_quest.skeleton
import pytest
from fastapi.testclient import TestClient
from ml_quest.verdict import MISSING_TITLE
from test_evaluation_summary import write_evaluation
from test_progress import (
    finish,
    get,
    make_dataset,
    put_problem,
    set_config,
    sha,
)

from ml_dashboard.core.jobs import Job
from ml_dashboard.core.missing_evaluations import read_missing_evaluations

from conftest import api_app
from test_api import register

# ジョブの実験
RUN = "demo/2026-11-08/10-00-00"

# できていない評価の記録の行 (ML-Quest の学習のスクリプトが書く形)
MISSING_ROW = {
    "name": "今のやり方との比較",
    "reason": "FileNotFoundError: [Errno 2] No such file or directory",
    "next": "学習し直す前に、エラーの内容を train.log で確かめてください。",
}

# 評価を始める前に書き, 全て終われば消す行
REST_ROW = {
    "name": "残りの評価", "reason": "評価の途中か、終わる前に止まりました。",
    "next": "どこで止まったかを train.log で確かめてください。",
}

# 比べる相手を上回った判定の表の行
GOOD_ROW = {
    "rows": 120, "correct": 110, "trivial_correct": 60,
    "trivial_answer": "no"
}

# 差がはっきりしない行と, 下回った行
CLOSE_ROW = {**GOOD_ROW, "correct": 62}
BAD_ROW = {**GOOD_ROW, "correct": 20}

# 損得で数えられなかった理由と, 今のやり方と比べられなかった理由の行
# (ML-Quest の学習のスクリプトが書く形)
UNCOUNTED_ROW = {
    "rows": 120, "reason": "まとめる行の中で「loss」の値が違います。",
    "next": "集計する列に「loss」を足してください。",
}
UNTESTED_ROW = {
    "name": "", "question": "", "reason": "元のデータを読めませんでした。",
    "next": "データを元の場所に戻してから、学習し直してください。",
}


def write_bundle(run_dir: Path, weights: Optional[str] = None) -> None:
    """
    推論パッケージの説明と重みを書く関数 (中身は読まない)

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    weights: Optional[str] = None
        説明に書く重みの場所, None の場合は中にコピーした重みも書く

    Returns
    ----------
    None
    """
    folder = run_dir / "inference"
    folder.mkdir()
    name = weights or "final_model.pt"
    (folder / "inference.yaml").write_text(
        f"model:\n  weights: {json.dumps(name)}\n"
    )
    if weights is None:
        (folder / name).write_bytes(b"weights")


def add_job(
    client: TestClient, project_id: str, return_code: Optional[int],
    stop_requested: bool = False
) -> str:
    """
    終わったジョブを足す関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_id: str
        プロジェクトの ID
    return_code: Optional[int]
        終了コード
    stop_requested: bool = False
        中断を要求したか

    Returns
    ----------
    job_id: str
        ジョブの ID
    """
    manager = api_app(client).state.jobs
    job = Job(
        id=manager.create(), project_id=project_id, script="train.py",
        config="c.yaml", created_at="2026-11-08T10:00:00+09:00", pid=None,
        status="finished", return_code=return_code, run_id=RUN,
        finished_at="2026-11-08T11:00:00+09:00",
        stop_requested=stop_requested
    )
    manager.save(job)

    return job.id


def test_read_missing_evaluations(tmp_path: Path) -> None:
    """
    推論パッケージと記録の両方がある実験だけで, 欠けた評価の名前を読むことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 記録も推論パッケージも無い, 記録だけある (評価の途中で止まった),
    # 推論パッケージだけある (全ての評価が終わった)
    assert read_missing_evaluations(tmp_path) is None
    write_evaluation(tmp_path, "failed_evaluations", [REST_ROW])
    assert read_missing_evaluations(tmp_path) is None
    record = tmp_path / "evaluations" / "failed_evaluations.json"
    record.unlink()
    write_bundle(tmp_path)
    assert read_missing_evaluations(tmp_path) is None

    # 両方あれば, 名前を重ねずに書いた順で返す
    write_evaluation(tmp_path, "failed_evaluations", [
        MISSING_ROW, {**MISSING_ROW, "name": "比べる相手との比較"},
        MISSING_ROW, {**MISSING_ROW, "name": " "},
    ])
    assert read_missing_evaluations(tmp_path) == [
        "今のやり方との比較", "比べる相手との比較"
    ]

    # 読めない記録 (壊れた JSON, 切れたリンク) も, そろっている印にしない
    record.write_text("{")
    assert read_missing_evaluations(tmp_path) == []
    record.unlink()
    record.symlink_to(tmp_path / "gone.json")
    assert read_missing_evaluations(tmp_path) == []


def test_missing_evaluations_need_weights(tmp_path: Path) -> None:
    """
    重みの届いていない推論パッケージを, 出来ているとみなさないことを確かめる
    関数 (Colab の接続が途中で切れると, 小さい説明だけが手元に残る)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    write_evaluation(tmp_path, "failed_evaluations", [MISSING_ROW])
    write_bundle(tmp_path)
    weights = tmp_path / "inference" / "final_model.pt"
    assert read_missing_evaluations(tmp_path) is not None
    weights.unlink()
    assert read_missing_evaluations(tmp_path) is None

    # 重みをコピーしない推論パッケージは, 説明が指す元の重みを見る
    other = tmp_path / "copyless"
    write_evaluation(other, "failed_evaluations", [MISSING_ROW])
    write_bundle(other, str(tmp_path / "best.pt"))
    assert read_missing_evaluations(other) is None
    (tmp_path / "best.pt").write_bytes(b"weights")
    assert read_missing_evaluations(other) == ["今のやり方との比較"]


@pytest.mark.parametrize(
    "status, bundle, code, stop, state, missing",
    [
        # 推論パッケージまで出来ていて, 評価だけが欠けた学習は完了. 終了
        # コードが分からなくても, 終わり際に止める要求が届いても同じ
        ("completed", True, 1, False, "completed", True),
        ("completed", True, None, False, "completed", True),
        ("completed", True, 1, True, "completed", True),
        # 推論パッケージを作れなかった学習は失敗, 評価の途中で止めた学習は
        # 中断のまま
        ("completed", False, 1, False, "failed", False),
        ("completed", False, -2, True, "stopped", False),
        # 学習そのものの失敗と中断は, 実験の状態のまま
        ("failed", False, 1, False, "failed", False),
        ("stopped", False, 1, True, "stopped", False),
        # 途中で止めた学習でも, その後の評価が欠けたことは伝える
        ("stopped", True, 1, True, "stopped", True),
    ],
)
def test_job_state_with_missing_evaluations(
    client: TestClient, project_dir: Path, status: str, bundle: bool,
    code: Optional[int], stop: bool, state: str, missing: bool
) -> None:
    """
    ジョブの状態を, 終了コードだけでなく推論パッケージと記録で決めることを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    status: str
        実験の状態
    bundle: bool
        推論パッケージが出来たか
    code: Optional[int]
        終了コード
    stop: bool
        中断を要求したか
    state: str
        期待するジョブの状態
    missing: bool
        欠けた評価の名前を返すか

    Returns
    ----------
    None
    """
    run_dir = project_dir / "outputs" / RUN
    finish(run_dir, status)
    write_evaluation(run_dir, "failed_evaluations", [MISSING_ROW])
    if bundle:
        write_bundle(run_dir)
    job_id = add_job(client, register(client, project_dir), code, stop)
    job = client.get(f"/api/jobs/{job_id}").json()
    assert job["state"] == state
    assert job["missing_evaluations"] == (
        ["今のやり方との比較"] if missing else None
    )


def test_nonzero_exit_without_record(
    client: TestClient, project_dir: Path
) -> None:
    """
    できていない評価の記録が無ければ, 推論パッケージがあっても終了コードで
    失敗とすることを確かめる関数 (何が欠けたかが分からないため)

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
    run_dir = project_dir / "outputs" / RUN
    finish(run_dir)
    write_bundle(run_dir)
    job_id = add_job(client, register(client, project_dir), 1)
    job = client.get(f"/api/jobs/{job_id}").json()
    assert (job["state"], job["missing_evaluations"]) == ("failed", None)


def test_progress_with_missing_evaluations(
    client: TestClient, project_dir: Path, pathfinder_home: Path
) -> None:
    """
    評価だけが欠けた学習の後は, 学習・評価の段階を済んだものとし, 失敗を
    確かめる案内を出さないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    pathfinder_home: Path
        問題の設定の保存場所

    Returns
    ----------
    None
    """
    put_problem(pathfinder_home, project_dir)
    set_config(
        project_dir, "data:\n  dataset: dataset\nmodel:\n  spec: m.yaml\n"
    )
    make_dataset(project_dir, "a")
    (project_dir / "m.yaml").write_text("m1")
    run_dir = project_dir / "outputs" / RUN
    finish(run_dir, model=sha("m1"), dataset=sha("a"))
    write_evaluation(run_dir, "failed_evaluations", [MISSING_ROW])
    write_bundle(run_dir)
    add_job(client, register(client, project_dir), 1)
    progress = get(client)
    assert (progress["state"], progress["next"]) == ("done", None)


@pytest.mark.parametrize("record", [
    {"rows": [MISSING_ROW]}, "broken", "link", "large", {"rows": []},
])
def test_verdict_with_missing_record(
    client: TestClient, project_dir: Path, record: Any
) -> None:
    """
    できていない評価の記録があれば, 読めないときも, 一覧と開いた画面の両方で
    上回ったと判定しないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    record: Any
        記録の中身 (辞書なら行) か, 読めなくする方法

    Returns
    ----------
    None
    """
    run_dir = project_dir / "outputs" / RUN
    finish(run_dir)
    write_evaluation(run_dir, "trivial_test", [GOOD_ROW], baseline=None)
    project = f"/api/projects/{register(client, project_dir)}"

    def verdicts() -> tuple[dict[str, Any], dict[str, Any], Optional[str]]:
        listed = next(
            run["verdict"] for run in client.get(f"{project}/runs").json()
            if run["id"] == RUN
        )
        opened = client.get(f"{project}/runs/{RUN}/results").json()

        return listed, opened["verdict"], opened["unfinished"]

    listed, opened, unfinished = verdicts()
    assert (listed["level"], opened["level"], unfinished) == (
        "good", "good", None
    )

    path = run_dir / "evaluations" / "failed_evaluations.json"
    if isinstance(record, dict):
        write_evaluation(run_dir, "failed_evaluations", record["rows"])
    elif record == "link":
        path.symlink_to(run_dir / "gone.json")
    elif record == "large":
        path.write_text(" " * (20 * 1024 * 1024 + 1) + "{}")
    else:
        path.write_text("{")
    listed, opened, unfinished = verdicts()
    assert unfinished == "evaluations"
    for verdict in (listed, opened):
        assert verdict["level"] == "unclear"
        assert verdict["title"] == MISSING_TITLE
    assert opened["text"] == listed["text"]


@pytest.mark.parametrize("trivial, extra, level, expected", [
    # 差がはっきりしない黄は, 比べ終えている
    (CLOSE_ROW, {}, "unclear", None),
    # 上回っていても, 数えられなかった損得か, 比べられなかった今のやり方が
    # あれば黄で, 何が残っているかを返す
    (GOOD_ROW, {"decision_test": UNCOUNTED_ROW}, "unclear", "payoff"),
    (GOOD_ROW, {"current_untested": UNTESTED_ROW}, "unclear", "current"),
    (GOOD_ROW, {"decision_test": UNCOUNTED_ROW,
                "current_untested": UNTESTED_ROW}, "unclear", "payoff"),
    # できていない評価があれば, 先にエラーを確かめる
    (GOOD_ROW, {"decision_test": UNCOUNTED_ROW,
                "failed_evaluations": MISSING_ROW},
     "unclear", "evaluations"),
    # 差がはっきりしないか負けた実験は, 比べ終えても緑にならないので, 残りを
    # 理由にしない
    (CLOSE_ROW, {"decision_test": UNCOUNTED_ROW}, "unclear", None),
    (CLOSE_ROW, {"current_untested": UNTESTED_ROW}, "unclear", None),
    (BAD_ROW, {"decision_test": UNCOUNTED_ROW}, "bad", None),
])
def test_unfinished_reason(
    client: TestClient, project_dir: Path, trivial: dict[str, Any],
    extra: dict[str, dict[str, Any]], level: str, expected: Optional[str]
) -> None:
    """
    黄の判定のうち, 差がはっきりしないものと, 比べ終えていないものを見分ける
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    trivial: dict[str, Any]
        判定の表の行
    extra: dict[str, dict[str, Any]]
        ほかの評価の名前から行
    level: str
        期待する判定
    expected: Optional[str]
        期待する, 比べ終えていないもの

    Returns
    ----------
    None
    """
    run_dir = project_dir / "outputs" / RUN
    finish(run_dir)
    write_evaluation(run_dir, "trivial_test", [trivial], baseline=None)
    for name, row in extra.items():
        write_evaluation(run_dir, name, [row], baseline=None)
    project_id = register(client, project_dir)
    results = client.get(
        f"/api/projects/{project_id}/runs/{RUN}/results"
    ).json()
    assert results["verdict"]["level"] == level
    assert results["unfinished"] == expected


# ML-Found が計算だけの実験に書く, 計算した式の表の行
CALCULATED = {
    "name": "値段", "formula": "mean(もうけ)", "kind": "確認に使う値",
    "value": 7.93
}

# ML-Found が書く, 式ごとの値の表の行
TERM = {
    "name": "方程式", "formula": "d(u, t) == d(u, x, x)", "kind": "満たす",
    "value": 0.1, "value_baseline": 0.9, "worst": 0.4
}


@pytest.mark.parametrize("row, config, composed, on_data", [
    # 覚えすぎが起こるのは, データでモデルを学習した実験だけ
    (TERM, "data: {batch_size: 64}\ncompose: {models: {G: {}}}\n", True, True),
    (TERM, "compose: {models: {u: {}}}\n", True, False),
    (TERM, "data: {batch_size: 64}\ncompose: {unknowns: {p: {}}}\n", True,
     False),
    (TERM, "data: [\n", True, False),
    # 使う人が同じ名前で書いた別の表
    ({"name": "用語", "value": 0.1},
     "data: {batch_size: 64}\ncompose: {models: {G: {}}}\n", False, False),
])
def test_composed_run(
    client: TestClient, project_dir: Path, row: dict[str, Any], config: str,
    composed: bool, on_data: bool
) -> None:
    """
    式を組み立てて学習した実験と, そのうちデータでモデルを学習した実験を見分け
    ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    row: dict[str, Any]
        terms の表の行
    config: str
        実験の config.yaml
    composed: bool
        式を組み立てて学習した実験か
    on_data: bool
        データでモデルを学習した実験か

    Returns
    ----------
    None
    """
    run_dir = project_dir / "outputs" / RUN
    finish(run_dir)
    (run_dir / "config.yaml").write_text(config, encoding="utf-8")
    write_evaluation(run_dir, "terms", [row], baseline=None)
    project_id = register(client, project_dir)
    results = client.get(
        f"/api/projects/{project_id}/runs/{RUN}/results"
    ).json()
    assert results["composed"] is composed
    assert results["composed_on_data"] is on_data


@pytest.mark.parametrize("row, composed", [
    # 計算した式ごとの値の表があれば, 小さくする式の表 (terms) が無くても,
    # 式の課題として図と表を出す
    (CALCULATED, True),
    # 乱数を使った計算は, 5 回の値の幅の列が増える
    ({**CALCULATED, "lowest": 7.9, "highest": 8.0, "mean": 7.95,
      "count": 5}, True),
    # 同じ名前の別の表は数えない
    ({"name": "値段", "value": 7.93}, False)
])
def test_calculated_run(
    client: TestClient, project_dir: Path, row: dict[str, Any],
    composed: bool
) -> None:
    """
    学ぶものが無い, 計算だけの実験も, 式の課題として扱うことを確かめる関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    row: dict[str, Any]
        calculated の表の行
    composed: bool
        式の課題として扱うか

    Returns
    ----------
    None
    """
    run_dir = project_dir / "outputs" / RUN
    finish(run_dir)
    write_evaluation(run_dir, "calculated", [row], baseline=None)
    project_id = register(client, project_dir)
    results = client.get(
        f"/api/projects/{project_id}/runs/{RUN}/results"
    ).json()
    assert results["composed"] is composed
    # 学習用のデータで学習したモデルではないので, 過学習の案は出さない
    assert results["composed_on_data"] is False


def test_script_words_match_screen() -> None:
    """
    実験の記録が無いときに画面が見分ける文 (lib/failure.ts) が, ML-Quest の
    学習のスクリプトの文と同じ始まりであることを確かめる関数

    Returns
    ----------
    None
    """
    sources = Path(ml_quest.skeleton.__file__).parent
    screen = (
        Path(__file__).parents[2] / "frontend/src/lib/failure.ts"
    ).read_text(encoding="utf-8")

    # 評価の一部だけができていないときの, 最後の文
    head = "学習は終わり, 推論パッケージは "
    script = (sources / "skeleton.py").read_text(encoding="utf-8")
    assert f'print(f"{head}' in script
    assert f"/^{head}" in screen

    # 見本の環境のまま学習を始めようとしたときの文
    head = "学習を始めませんでした。env.py の step に"
    script = (sources / "policy_skeleton.py").read_text(encoding="utf-8")
    assert f'"{head}' in script
    assert f"/{head}/".replace("env.py", "env\\.py") in screen
