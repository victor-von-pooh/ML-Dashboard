"""
指標の表 (ML-Quest の METRICS) から, 指標の向きと意味の文を引く

問題の設定の画面と同じ表を読み, 同じ指標を段階をまたいで同じ向きと意味で
読めるようにする. 表に無い指標 (f1 など) の向きは, 読む側が名前から
推し量る
"""

import logging
from functools import cache
from typing import Any, Optional

import ml_quest

from ml_dashboard.core.models import Better
from ml_dashboard.unexpected import log_caught


@cache
def table_directions() -> dict[str, Better]:
    """
    指標の表の値と別名から, 向きへの辞書を返す関数

    同じ値の行で向きが食い違う値と, 向きの無い other は除く (表から
    1 つに決まらない向きを使わないため). 表は動いている間に変わらない
    ので 1 回だけ作る (呼ぶ側は返した辞書を書き換えない)

    Parameters
    ----------
    None

    Returns
    ----------
    directions: dict[str, Better]
        METRICS の値と METRIC_ALIASES の別名から, higher か lower への辞書
    """
    # 値ごとの向きの組
    found: dict[str, set[Any]] = {}
    for item in ml_quest.METRICS:
        found.setdefault(item["value"], set()).add(item.get("better"))
    directions: dict[str, Better] = {}
    for value, betters in found.items():
        if betters == {"higher"} or betters == {"lower"}:
            directions[value] = "higher" if betters == {"higher"} else "lower"

    # 別名は読み替えた先の向き
    for alias, value in ml_quest.METRIC_ALIASES.items():
        if value in directions:
            directions[alias] = directions[value]

    return directions


def table_better(name: str) -> Optional[Better]:
    """
    指標の名前の向きを, 指標の表から引く関数

    Parameters
    ----------
    name: str
        指標の名前 (valid/reward のように段階が付けば最後の / の後で引く)

    Returns
    ----------
    better: Optional[Better]
        表の向き. 表に無いか向きが決まらなければ None
    """
    better = table_directions().get(name.rsplit("/", 1)[-1])

    return better


def metric_notes(problem: Optional[dict[str, Any]] = None) -> dict[str, str]:
    """
    指標の意味の文を, ML-Quest の metric_note で引いて返す関数

    問題の設定を渡すと, 同じ値でも役割で意味の違う指標 (loss) は, その
    問題の設定に合う行の文になる. 問題の設定を読めない形で引けなければ,
    問題の設定を渡さない共通の文にする (意味の文は補助の情報なので,
    画面を止めない)

    Parameters
    ----------
    problem: Optional[dict[str, Any]] = None
        問題の設定 (実験にコピーした, 段が 1 つのもの)

    Returns
    ----------
    notes: dict[str, str]
        METRICS の値, METRIC_ALIASES の別名, METRIC_EXTRA_NOTES の指標から,
        意味の文への辞書 (文の無い other は除く)
    """
    # 引く指標の名前 (表の並びの順)
    keys = list(dict.fromkeys(
        [item["value"] for item in ml_quest.METRICS]
        + list(ml_quest.METRIC_ALIASES)
        + list(ml_quest.METRIC_EXTRA_NOTES)
    ))
    try:
        found = {key: ml_quest.metric_note(key, problem) for key in keys}
    except Exception as error:
        log_caught(error, "指標の意味の文を問題の設定から引けません",
                   logging.INFO)
        found = {key: ml_quest.metric_note(key) for key in keys}
    notes = {key: note for key, note in found.items()
             if isinstance(note, str)}

    return notes
