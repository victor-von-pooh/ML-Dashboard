from pathlib import Path
from urllib.parse import quote

import ml_quest
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ml_dashboard.core.parts import CURRENT_PART, PartMiddleware
from ml_dashboard.core.progress import (
    ProblemBrokenError,
    read_progress_problem,
)

# 問題の識別子 (12 桁の 16 進)
IDENT = "0123456789ab"


def test_read_chosen_part(tmp_path: Path) -> None:
    """
    段に分けた問題を選んだ段の記録で読み, 段を選ばないときは止めることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 1 段目だけに学習のプロジェクトを記録した 2 段の問題
    name = ml_quest.find_example("scratch", "predict", "forecasting")
    problem = ml_quest.add_part(ml_quest.example_problem(name), "判定")
    problem["ml"]["parts"][0]["project"] = {"path": str(tmp_path / "w")}
    ml_quest.save_problem(problem, tmp_path / IDENT)

    # 段を選ばない, 無い段, 選んだ段
    with pytest.raises(ProblemBrokenError):
        read_progress_problem(tmp_path, IDENT)
    token = CURRENT_PART.set("無い段")
    with pytest.raises(ProblemBrokenError):
        read_progress_problem(tmp_path, IDENT)
    CURRENT_PART.reset(token)
    for part, recorded in (("1 段目", {"path": str(tmp_path / "w")}),
                           ("判定", None)):
        token = CURRENT_PART.set(part)
        try:
            found = read_progress_problem(tmp_path, IDENT)
        finally:
            CURRENT_PART.reset(token)
        assert len(found["ml"]["parts"]) == 1
        assert found.get("project") == recorded


def test_middleware() -> None:
    """
    ヘッダーの段の名前を, リクエストの間の値にすることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 読んだ値を返すだけのエンドポイント
    app = FastAPI()

    @app.get("/part")
    def get_part() -> dict[str, object]:
        return {"part": CURRENT_PART.get()}

    app.add_middleware(PartMiddleware)
    client = TestClient(app)
    assert client.get("/part").json() == {"part": None}
    assert client.get(
        "/part", headers={"x-ml-part": quote("天気")}
    ).json() == {"part": "天気"}
