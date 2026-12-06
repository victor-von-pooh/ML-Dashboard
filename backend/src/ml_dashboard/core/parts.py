"""
段に分けた問題 (ML-Quest) の段の選び

ML-Studio が選んだ段の名前を, 画面は全ての呼び出しのヘッダー (x-ml-part.
URL エンコードした名前) で送る. このモジュールの middleware がそれを
リクエストの間の値にし, 問題の設定を読む所は選んだ段だけを持つ問題の設定
(ML-Quest の part_problem) にして, 段が 1 つの問題と同じに扱う. この段階は
問題の設定を書き換えない. ML-Quest は任意の依存なので, 入っていなければ
段の中の記録を上へ出すだけにする
"""
import importlib
from contextvars import ContextVar
from typing import Any, Optional
from urllib.parse import unquote

from starlette.types import ASGIApp, Receive, Scope, Send

# 段の名前を送るヘッダー
PART_HEADER = b"x-ml-part"

# リクエストの間の, 選んだ段の名前 (選んでいなければ None)
CURRENT_PART: ContextVar[Optional[str]] = ContextVar(
    "current_part", default=None
)

# 段に分けた問題を, 段を選ばずに開いたときの文
CHOOSE_PART = (
    "段に分けた問題です. ML-Studio の上部のバーの「段」の欄で段を選んで"
    "から開いてください"
)


class PartMiddleware:
    """
    ヘッダーの段の名前を, リクエストの間の値にする middleware
    """

    def __init__(self, app: ASGIApp) -> None:
        """
        包むアプリを覚える関数

        Parameters
        ----------
        app: ASGIApp
            包むアプリ

        Returns
        ----------
        None
        """
        # 包むアプリ
        self.app = app

    async def __call__(
        self, scope: Scope, receive: Receive, send: Send
    ) -> None:
        """
        ヘッダーの段の名前を CURRENT_PART に入れてアプリを呼ぶ関数

        Parameters
        ----------
        scope: Scope
            ASGI の scope
        receive: Receive
            受け取る関数
        send: Send
            送る関数

        Returns
        ----------
        None
        """
        # HTTP だけ. 空の名前は選んでいないものとする
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        raw = dict(scope.get("headers") or []).get(PART_HEADER)
        name = unquote(raw.decode("latin-1")).strip() if raw else ""
        token = CURRENT_PART.set(name or None)
        try:
            await self.app(scope, receive, send)
        finally:
            CURRENT_PART.reset(token)


def part_names(problem: Any) -> list[Optional[str]]:
    """
    段に分けた問題の段の名前を返す関数

    Parameters
    ----------
    problem: Any
        問題の設定

    Returns
    ----------
    names: list[Optional[str]]
        段の順の名前 (文字でない名前は None. 段が 1 つなら空)
    """
    # 段が 2 つ以上のときだけ (ML-Quest は追加の依存なので形を直に見る)
    ml = problem.get("ml") if isinstance(problem, dict) else None
    parts = ml.get("parts") if isinstance(ml, dict) else None
    if not isinstance(parts, list) or len(parts) < 2:
        return []
    names = [
        entry.get("id") if isinstance(entry, dict)
        and isinstance(entry.get("id"), str) else None
        for entry in parts
    ]

    return names


# 段の中に置く項目 (ML-Quest の PART_SECTIONS)
PART_SECTIONS = ("data", "information", "project")


class PartError(ValueError):
    """
    段に分けた問題の段を選べないときの例外 (文は画面に出す)
    """


def scoped(problem: Any, part: Optional[str]) -> Any:
    """
    段に分けた問題から, 選んだ段だけを持つ問題の設定を返す関数

    段が 1 つの問題はそのまま返す (段の名前は見ない)

    Parameters
    ----------
    problem: Any
        問題の設定 (バージョンを移さずに読んだ辞書でよい)
    part: Optional[str]
        段の名前

    Returns
    ----------
    projected: Any
        段が 1 つの問題の設定 (ML-Quest の part_problem. 入っていなければ
        選んだ段だけを並びに残し, 段の中の記録を上へ出したもの)

    Raises
    ----------
    PartError
        段に分けた問題で段を選んでいないか, 無い段の場合
    """
    # 段が 1 つなら今までと同じ
    names = part_names(problem)
    if not names:
        return problem
    if part is None:
        raise PartError(CHOOSE_PART)
    if part not in names:
        raise PartError(
            f"問題に「{part}」という段がありません. ML-Studio の"
            "「段」の欄で段を選び直してください"
        )
    try:
        quest = importlib.import_module("ml_quest")
        projected = quest.part_problem(problem, part)
        return projected
    except (ImportError, AttributeError):
        pass
    chosen = dict(problem["ml"]["parts"][names.index(part)])
    chosen.pop("from", None)
    projected = {key: value for key, value in problem.items()
                 if key not in PART_SECTIONS}
    for key in PART_SECTIONS:
        if key in chosen:
            projected[key] = chosen.pop(key)
    projected["ml"] = {**problem["ml"], "parts": [chosen]}

    return projected
