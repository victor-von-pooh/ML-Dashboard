"""
想定外の例外を, 画面に出す固定の日本語の文に替える関数とミドルウェア

決まりは ML-Studio の docs/DESIGN.md の 9 の節の「想定外のエラー」. 固定の
文の正は ML-Studio の parts/unexpected-messages.json で, そのコピーを
tests/unexpected_messages.json に置く. 5 つのアプリが同じ文と形を持つ
"""
import logging
import re
import traceback
from typing import Optional, TypeVar

from fastapi import FastAPI, Request
from fastapi.exception_handlers import http_exception_handler
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

LOGGER = logging.getLogger(__name__)

# 想定外の理由と直し方 (reason), どこでも受けずに上がってきた例外の文
# (message)
UNEXPECTED_REASON = (
    "想定していないエラーが起きたためで、不具合の可能性があります。入力を"
    "見直して再実行してください。直らないときは、サーバーを起動した端末に"
    "出ているログを確認してください。"
)
UNEXPECTED_MESSAGE = "処理に失敗しました。" + UNEXPECTED_REASON

# 組み込みの例外のうち, ユーザーの環境 (ファイル, 権限, 文字コード, 足りない
# ライブラリ) を指すので想定どおりとするもの
ENVIRONMENT_ERRORS = (OSError, ImportError, UnicodeError)

# ユーザーのコードを動かす所の HTTPException に付ける目印の名前と, 目印を
# 付ける例外の型
USER_CODE = "user_code"
HTTPExceptionT = TypeVar("HTTPExceptionT", bound=HTTPException)

# 日本語の理由の目印 (ひらがなとカタカナ)
KANA = re.compile("[\u3041-\u309f\u30a1-\u30ff]")


def is_unexpected(error: BaseException) -> bool:
    """
    例外が想定外かを返す関数

    Parameters
    ----------
    error: BaseException
        起きた例外

    Returns
    ----------
    unexpected: bool
        組み込みのクラスそのものの例外で, OSError, ImportError,
        UnicodeError (子のクラスを含む) でなく, 文が日本語の理由 (仮名を
        含む) でなければ True. KeyError の文はキーそのものなので, 仮名を
        含んでも True.
        ライブラリが作ったクラスの例外は False
    """
    japanese = (
        not isinstance(error, KeyError)
        and KANA.search(str(error)) is not None
    )
    unexpected = (
        type(error).__module__ == "builtins"
        and not isinstance(error, ENVIRONMENT_ERRORS)
        and not japanese
    )

    return unexpected


def log_unexpected(
    error: BaseException, where: str, expected: bool = False
) -> None:
    """
    例外を, 種類と traceback の場所だけでログに残す関数

    例外の文はユーザーのデータの値 (列の名前など) を含みうるので残さない.
    想定外の例外は error, 受けずに上がってきた想定どおりの例外は warning

    Parameters
    ----------
    error: BaseException
        起きた例外
    where: str
        起きた所の説明
    expected: bool = False
        想定どおりの例外が受けずに上がってきたときは True

    Returns
    ----------
    None
    """
    frames = "".join(traceback.format_tb(error.__traceback__))
    if expected:
        LOGGER.warning(
            "%s で受けていないエラー (%s)\n%s", where, type(error).__name__,
            frames.rstrip()
        )
    else:
        LOGGER.error(
            "%s で想定外のエラー (%s)\n%s", where, type(error).__name__,
            frames.rstrip()
        )


def log_caught(
    error: BaseException, where: str, level: int = logging.WARNING,
    expected: bool = False
) -> None:
    """
    広く受けて処理を続ける所で, 例外を種類と traceback の場所だけでログに
    残す関数

    補助の情報を読めずに飛ばす所 (要点, 判定, 実験の名前など) で使う.
    例外の文はユーザーのデータの値 (列の名前, パスなど) を含みうるので
    残さない

    Parameters
    ----------
    error: BaseException
        起きた例外
    where: str
        できなかったことの説明 (「実験の判定を読めません」など)
    level: int = logging.WARNING
        想定どおりの例外のときのログのレベル
    expected: bool = False
        受けた所で想定した例外 (読めない場所の OSError など) なら True.
        False なら is_unexpected で分け, 想定外は error で残す

    Returns
    ----------
    None
    """
    frames = "".join(traceback.format_tb(error.__traceback__))
    if not expected and is_unexpected(error):
        level = logging.ERROR
    LOGGER.log(
        level, "%s (%s)\n%s", where, type(error).__name__, frames.rstrip()
    )


def message_of(
    error: BaseException, failed: str, text: Optional[str] = None
) -> str:
    """
    広く受けた例外を画面に出す文にする関数 (想定外ならログに残して固定の文)

    Parameters
    ----------
    error: BaseException
        起きた例外
    failed: str
        起きたことの文 (「前処理の試しに失敗しました」. 「。」は付けない)
    text: Optional[str] = None
        想定どおりの例外のときの文, None の場合は例外の文

    Returns
    ----------
    message: str
        想定外なら「<failed>。<理由と直し方>」, それ以外は text か例外の文
    """
    if is_unexpected(error):
        log_unexpected(error, failed)
        message = f"{failed}。{UNEXPECTED_REASON}"
    elif text is not None:
        message = text
    else:
        message = str(error)

    return message


def mark_user_code(exception: HTTPExceptionT) -> HTTPExceptionT:
    """
    ユーザーのコードを動かす所の HTTPException に目印を付ける関数

    目印の付いた HTTPException は, 原因が想定外の例外でも文を替えない
    (ユーザーが自分のコードを直すのに, 種類と文が要るため)

    Parameters
    ----------
    exception: HTTPExceptionT
        応答にする例外 (FastAPI の HTTPException も)

    Returns
    ----------
    exception: HTTPExceptionT
        目印を付けた同じ例外
    """
    setattr(exception, USER_CODE, True)

    return exception


def leaks(detail: str, error: BaseException) -> bool:
    """
    応答の文に, 原因の例外の文か種類の名前が入っているかを返す関数

    Parameters
    ----------
    detail: str
        応答の文
    error: BaseException
        原因の例外

    Returns
    ----------
    leaked: bool
        固定の文でなく, 例外の文 (空でない) か種類の名前が入っていれば True
    """
    if UNEXPECTED_REASON in detail:
        return False
    text = str(error).strip()
    leaked = bool(text) and text in detail or type(error).__name__ in detail

    return leaked


async def unexpected_http(request: Request, exc: Exception) -> Response:
    """
    原因が想定外の例外で, その文を入れた HTTPException の文を固定の文に
    替える関数 (他は FastAPI の既定の扱い)

    Parameters
    ----------
    request: Request
        リクエスト
    exc: Exception
        HTTPException

    Returns
    ----------
    response: Response
        JSON の応答
    """
    assert isinstance(exc, HTTPException)
    cause = exc.__cause__
    if (
        not getattr(exc, USER_CODE, False)
        and isinstance(exc.detail, str) and cause is not None
        and is_unexpected(cause) and leaks(exc.detail, cause)
    ):
        log_unexpected(cause, f"{request.method} {request.url.path}")
        exc = HTTPException(
            exc.status_code, UNEXPECTED_MESSAGE, headers=exc.headers
        )
    response = await http_exception_handler(request, exc)

    return response


def install(app: FastAPI) -> None:
    """
    アプリに想定外の例外の扱いを入れる関数 (create_api の最後に呼ぶ)

    Parameters
    ----------
    app: FastAPI
        create_api が作るアプリ

    Returns
    ----------
    None
    """
    # HTTPException の文の確かめと, 一番外のミドルウェア (最後に足す)
    app.add_exception_handler(HTTPException, unexpected_http)
    app.add_middleware(UnexpectedErrors)


class UnexpectedErrors:
    """
    どこでも受けずに上がってきた例外を, 500 と文の JSON にするミドルウェア

    create_api の一番外に置く (CORS のミドルウェアを置くなら, その内側).
    想定外の例外は固定の文にして error でログに残し, 想定どおりの例外は
    warning でログに残して例外の文を返す. 応答を送り始めた後の例外は,
    ログに残してから外へ投げる
    """

    def __init__(self, app: ASGIApp) -> None:
        """
        包むアプリを持つ関数

        Parameters
        ----------
        app: ASGIApp
            包むアプリ

        Returns
        ----------
        None
        """
        self.app = app

    async def __call__(
        self, scope: Scope, receive: Receive, send: Send
    ) -> None:
        """
        リクエストを流し, 上がってきた例外を文の応答にする関数

        Parameters
        ----------
        scope: Scope
            リクエストの scope
        receive: Receive
            受け取る関数
        send: Send
            送る関数

        Returns
        ----------
        None
        """
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def sending(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, sending)
        except Exception as error:
            where = f"{scope.get('method')} {scope.get('path')}"
            # 想定どおりでも文が空なら, 理由を言えないので固定の文
            unexpected = is_unexpected(error) or not str(error).strip()
            log_unexpected(error, where, expected=not unexpected)
            if started:
                raise
            detail = UNEXPECTED_MESSAGE if unexpected else str(error)
            response = JSONResponse({"detail": detail}, status_code=500)
            await response(scope, receive, send)
