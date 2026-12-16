import json
import logging
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from ml_dashboard.app import create_api
from ml_dashboard.core import results
from ml_dashboard.unexpected import (
    UNEXPECTED_MESSAGE,
    UNEXPECTED_REASON,
    is_unexpected,
    log_caught,
    mark_user_code,
    message_of,
)

# ML-Studio の parts/unexpected-messages.json のコピー
MESSAGES = Path(__file__).parent / "unexpected_messages.json"


def test_messages_match_copy() -> None:
    """
    固定の文が, ML-Studio の正のコピーと同じことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    messages = json.loads(MESSAGES.read_text(encoding="utf-8"))
    assert messages == {
        "reason": UNEXPECTED_REASON, "message": UNEXPECTED_MESSAGE
    }


def test_is_unexpected() -> None:
    """
    想定外の分け方を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 組み込みの例外で, 日本語の理由でも環境のエラーでもないものは想定外
    # (pandas などの英語の ValueError も)
    for error in (
        KeyError("x"), IndexError(), TypeError(), AttributeError(),
        ValueError("could not convert string to float: 'a'"),
        RuntimeError("x"), KeyError("降水量の合計"),
    ):
        assert is_unexpected(error), repr(error)

    # 日本語の理由 (仮名を含む), 環境のエラー, ライブラリのクラスは
    # 想定どおり
    class ConfigKeyError(KeyError):
        pass

    for error in (
        ValueError("列がありません。"), ValueError("horizon は 1 以上です: 0"),
        IndexError("3 番目の件はありません。"),
        OSError("x"), FileNotFoundError("x"), ImportError("x"),
        UnicodeDecodeError("utf-8", b"\x82", 0, 1, "invalid start byte"),
        ConfigKeyError("x"),
    ):
        assert not is_unexpected(error), repr(error)


def test_message_of(caplog: pytest.LogCaptureFixture) -> None:
    """
    想定外の例外は固定の文になって種類と場所だけがログに残り, 想定どおりの
    例外は文のままになることを確かめる関数

    Parameters
    ----------
    caplog: pytest.LogCaptureFixture
        ログを集める pytest の fixture

    Returns
    ----------
    None
    """
    with caplog.at_level(logging.WARNING):
        message = message_of(KeyError("price"), "前処理の試しに失敗しました")
    assert message == f"前処理の試しに失敗しました。{UNEXPECTED_REASON}"
    assert caplog.records[0].levelno == logging.ERROR
    assert "KeyError" in caplog.text and "price" not in caplog.text

    assert message_of(ValueError("列が無い。"), "x") == "列が無い。"
    assert message_of(OSError("壊れた"), "x", "読めません: 壊れた") == (
        "読めません: 壊れた"
    )


def test_uncaught_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """
    どこでも受けずに上がってきた例外が, 500 と文の JSON になることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ (アプリの保存場所)
    caplog: pytest.LogCaptureFixture
        ログを集める pytest の fixture

    Returns
    ----------
    None
    """
    api = create_api(data_dir=tmp_path)
    secret, refusal = "price", "列がありません。"

    def broken() -> None:
        raise KeyError(secret)

    def refused() -> None:
        raise ValueError(refusal)

    api.add_api_route("/broken", broken)
    api.add_api_route("/refused", refused)
    client = TestClient(api)

    # 想定外は固定の文で, ログに種類が残り, 例外の文 (データの値) は残らない
    with caplog.at_level(logging.WARNING):
        response = client.get("/broken")
    assert response.status_code == 500
    assert response.json() == {"detail": UNEXPECTED_MESSAGE}
    assert "KeyError" in caplog.text and "'price'" not in caplog.text

    # 想定どおりは例外の文のままで, ログには warning で種類が残る
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        response = client.get("/refused")
    assert response.status_code == 500
    assert response.json() == {"detail": "列がありません。"}
    assert [record.levelno for record in caplog.records] == [logging.WARNING]
    assert "ValueError" in caplog.text and "列がありません" not in caplog.text


def test_http_detail(tmp_path: Path) -> None:
    """
    想定外の例外の文を入れた HTTPException の文が固定の文に替わり, 他の
    HTTPException は文のままになることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ (アプリの保存場所)

    Returns
    ----------
    None
    """
    api = create_api(data_dir=tmp_path)

    def leaked() -> None:
        try:
            {}["price"]
        except KeyError as error:
            raise HTTPException(422, f"読めません: {error}") from error

    def named() -> None:
        try:
            {}["price"]
        except KeyError as error:
            raise HTTPException(404, "問題 x が見つかりません。") from error

    def refused() -> None:
        try:
            raise ValueError("列がありません。")
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    def user_code() -> None:
        try:
            {}["price"]
        except KeyError as error:
            raise mark_user_code(
                HTTPException(400, f"推論できません: {error}")
            ) from error

    api.add_api_route("/user_code", user_code)
    api.add_api_route("/leaked", leaked)
    api.add_api_route("/named", named)
    api.add_api_route("/refused", refused)
    client = TestClient(api)
    response = client.get("/leaked")
    assert response.status_code == 422
    assert response.json() == {"detail": UNEXPECTED_MESSAGE}
    assert client.get("/named").json() == {
        "detail": "問題 x が見つかりません。"
    }
    assert client.get("/refused").json() == {"detail": "列がありません。"}
    assert client.get("/user_code").json() == {
        "detail": "推論できません: 'price'"
    }


def test_evaluation_summary_unexpected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    評価の要約で起きた想定外の例外 (KeyError) が, 結果の画面の注意に英語の
    種類とキーでなく固定の文で出ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ (実験のディレクトリ)
    monkeypatch: pytest.MonkeyPatch
        要約を作る関数を差し替える pytest の fixture

    Returns
    ----------
    None
    """
    from ml_dashboard.core import evaluation_summary

    def broken(*args: object) -> None:
        raise KeyError("loss")

    (tmp_path / "evaluations").mkdir()
    monkeypatch.setattr(evaluation_summary, "build_summary", broken)
    evaluation_summary.EVALUATION_SUMMARY_CACHE.clear()
    summary = evaluation_summary.summarize_evaluations(tmp_path, None, None)
    evaluation_summary.EVALUATION_SUMMARY_CACHE.clear()
    assert summary is not None
    assert summary.notice == (
        f"evaluations/ の読み込みに失敗しました。{UNEXPECTED_REASON}"
    )


def test_log_caught(caplog: pytest.LogCaptureFixture) -> None:
    """
    広く受けて処理を続ける所のログが, 例外の種類だけを残し, 例外の文
    (データの値) を残さないことを確かめる関数

    Parameters
    ----------
    caplog: pytest.LogCaptureFixture
        ログを集める pytest の fixture

    Returns
    ----------
    None
    """
    secret = "目印の値-7319"

    def raised(error: Exception) -> Exception:
        try:
            raise error
        except Exception as caught:
            return caught

    # 想定外は error, 想定どおりは指定のレベル (既定は warning)
    cases = [
        (raised(KeyError(secret)), {}, logging.ERROR),
        (raised(ValueError(f"列がありません: {secret}")), {}, logging.WARNING),
        (raised(OSError(secret)), {"level": logging.INFO}, logging.INFO),
        (raised(RuntimeError(secret)), {"expected": True}, logging.WARNING),
    ]
    for error, options, level in cases:
        caplog.clear()
        with caplog.at_level(logging.DEBUG):
            log_caught(error, "要点を作れません", **options)
        assert [record.levelno for record in caplog.records] == [level]
        assert "要点を作れません" in caplog.text
        assert type(error).__name__ in caplog.text
        assert "test_unexpected.py" in caplog.text
        assert secret not in caplog.text, repr(error)


def test_caught_site_keeps_value_out(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """
    補助の情報を作れずに飛ばす所 (実験の要点) で, 例外の文がログに残ら
    ないことを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        要点を作る関数を差し替える pytest の fixture
    caplog: pytest.LogCaptureFixture
        ログを集める pytest の fixture

    Returns
    ----------
    None
    """
    secret = "降水量の合計-7319"

    def broken(*args: object) -> None:
        raise KeyError(secret)

    monkeypatch.setattr(results, "run_brief", broken)
    with caplog.at_level(logging.DEBUG):
        assert results.safe_brief(None, []) is None
    assert [record.levelno for record in caplog.records] == [logging.ERROR]
    assert "KeyError" in caplog.text and secret not in caplog.text
