"""
実験の結果を, 問題の言葉 (問題の名前, 予測すること, 行動の言い方) で書く

学習のスクリプトが実験のディレクトリにコピーした問題の設定 (problem.yaml.
段に分けた問題は 1 つの段だけのもの) を読み, 判定の比べる相手の名前と,
見出しと要点の文を作る. 行動の言い方の動詞の部分と否定は ML-Quest の
`verb_of` と `negate` を呼び, 推論の段階 (ML-Provide) と同じ言い方にする.
答え合わせの文は推論の段階 (ML-Provide の briefs.py) とそろえる
"""

import logging
import math
from pathlib import Path
from typing import Any, Optional

from ml_quest import (
    EXPORTED_UNIT,
    ORIGINAL_UNIT,
    TERMS_PARTICLES,
    negate,
    verb_of,
)
from ml_quest.data import label_text, number_or_text
from ml_quest.handoff import origin_part, problem_origin
from ml_quest.parts import linked_columns, part_index
from ml_quest.problem import active_value, load_problem
from ml_quest.verdict import SPLIT_LABELS

from ml_dashboard.core.models import Evaluation, RunBrief
from ml_dashboard.unexpected import log_caught

# 実験のディレクトリの問題の設定のコピー (ML-Quest の make_project が
# プロジェクトに置き, 学習のスクリプトが実験にコピーする)
PROBLEM_FILE = "problem.yaml"

# 読む問題の設定のファイルの大きさの上限. 答えを並べただけで小さいので,
# 学習中に何度も読み直しても軽いように低くする
MAX_PROBLEM_BYTES = 256 * 1024

# 段に分けた問題で, 前の段からつないだ入力がある段の判定に添える文.
# 後ろの段は学習では本当の観測で学ぶので, この段だけの判定は, 前の段の予測を
# 入れた段をつないだ判定より良く出るため
PART_NOTE = (
    "この段だけで数えた判定です。前の段の予測を入れた判定は、"
    "推論の段階の結論に出ます。"
)

# 最後の段で, 段をつないだ判定を見出しにし, この段だけの判定をカードの下に
# 並べるときに添える文 (見出しの判定とどう違うかを伝えるため). この段の
# 判定が灰のときは, 良く出ることを言う 2 文目を除いた文
CHAIN_PART_NOTE_UNKNOWN = (
    "前の段の予測を入れずに、この段だけで数えた判定です。"
)
CHAIN_PART_NOTE = (
    CHAIN_PART_NOTE_UNKNOWN
    + "この段は学習のときに前の段の予測ではなく実際の値を使うので、"
    "見出しの判定より良く出ることがあります。"
)

# 何期先かの言い方 (データの行の間隔の秒数から)
LATER_WORDS = {86400: "日後", 3600: "時間後", 604800: "週間後"}

# 見逃しと空振りの表と列ごとのずれの表の, ファイルの名前の前半 (ML-Quest の
# テンプレートが evaluations/<前半><分割>.json に書く)
OUTCOMES_PREFIX = "outcomes_"
TARGET_ERRORS_PREFIX = "target_errors_"
TRIVIAL_PREFIX = "trivial_"

# 要点の先頭に数を出す, 座標の列をまとめて数える指標 (判定の表の metric.
# 列ごとのずれの文だけでは, 選んだ指標の数が分からないため)
WHOLE_METRICS = ("position_error",)

# 学習用の平均を常に返す相手の名前の頭 (ML-Quest の判定の表の trivial_name.
# 座標の列が 1 つなら「常に平均値」, 複数なら「常に列ごとの平均値」)
MEAN_RIVALS = ("常に平均値", "常に列ごとの平均値")


def clean_text(value: Any) -> Optional[str]:
    """
    空でない文字だけを, 前後の空白を除いて返す関数

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    text: Optional[str]
        文字 (文字でないか空なら None)
    """
    text = value.strip() if isinstance(value, str) else None

    return text or None


def finite(value: Any) -> Optional[float]:
    """
    有限の数だけを float で返す関数 (真偽値は除く)

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    number: Optional[float]
        有限の数 (他は None)
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)

    return number if math.isfinite(number) else None


def read_run_problem(run_dir: Path) -> Optional[dict[str, Any]]:
    """
    実験のディレクトリの問題の設定のコピーを読む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    problem: Optional[dict[str, Any]]
        問題の設定 (ファイルが無い, リンクである, 大きすぎる, 読めない,
        新しいバージョンのときは None. 問題の言葉は補助の情報なので,
        画面を止めない)
    """
    problem = read_problem_file(run_dir / PROBLEM_FILE)

    return problem


def read_problem_file(path: Path) -> Optional[dict[str, Any]]:
    """
    問題の設定のファイルを, 補助の情報として読む関数

    Parameters
    ----------
    path: Path
        問題の設定のファイル

    Returns
    ----------
    problem: Optional[dict[str, Any]]
        問題の設定 (ファイルが無い, リンクである, 大きすぎる, 読めない,
        新しいバージョンのときは None)
    """
    try:
        if path.is_symlink() or not path.is_file():
            return None
        if path.stat().st_size > MAX_PROBLEM_BYTES:
            return None
        problem = load_problem(path)
    except Exception as error:
        log_caught(error, f"問題の設定を読めません: {path}", logging.INFO)
        return None

    return problem if isinstance(problem, dict) else None


def linked_part(problem: dict[str, Any]) -> bool:
    """
    実験の段が, 段に分けた問題で前の段からつないだ入力を持つかを返す関数

    コピーはつなぎ (from) を除いてあるので, 元の問題の設定 (origin) の
    同じ名前の段のつなぎを見る. 元を読めなければ, コピーが意思決定を
    持つかで決める (意思決定を持つのは最後の段だけで, 最後の段は普通
    つなぎを持つ). 分からない段 (3 段以上の問題の真ん中の段と, 意思決定を
    しない問題の最後の段) は False にし, 文を出さない側に倒す

    Parameters
    ----------
    problem: dict[str, Any]
        実験にコピーした問題の設定

    Returns
    ----------
    linked: bool
        前の段からつないだ入力を持つ段なら True (段に分けた問題でなければ
        False)
    """
    name = origin_part(problem)
    if name is None:
        return False
    place = problem_origin(problem)
    origin = read_problem_file(Path(place)) if place else None
    if origin is not None:
        try:
            linked = bool(linked_columns(origin, part_index(origin, name)))
        except (ValueError, TypeError, KeyError, IndexError):
            linked = False
        return linked
    action = problem.get("action")
    decision = action.get("decision") if isinstance(action, dict) else None
    kind = decision.get("type") if isinstance(decision, dict) else None
    linked = isinstance(kind, str) and kind not in ("", "none")

    return linked


def part_note(problem: Optional[dict[str, Any]]) -> Optional[str]:
    """
    判定のカードに添える, この段だけで数えた判定であることの文を返す関数

    Parameters
    ----------
    problem: Optional[dict[str, Any]]
        実験にコピーした問題の設定 (無ければ None)

    Returns
    ----------
    note: Optional[str]
        前の段からつないだ入力を持つ段なら PART_NOTE (他は None).
        予期しないエラーでも None (補助の情報なので画面を止めない)
    """
    try:
        note = (
            PART_NOTE if problem is not None and linked_part(problem)
            else None
        )
    except Exception as error:
        log_caught(error, "段のつなぎを読めません")
        note = None

    return note


def decision_outcomes(
    problem: Optional[dict[str, Any]], evaluations: list[Evaluation],
    split: Optional[str]
) -> Optional[str]:
    """
    損の差で判定した実験の判定のカードに添える, 見逃しと空振りの数の文を
    返す関数

    Parameters
    ----------
    problem: Optional[dict[str, Any]]
        実験にコピーした問題の設定 (無ければ None)
    evaluations: list[Evaluation]
        実験の評価
    split: Optional[str]
        判定に使った分割 (test か valid)

    Returns
    ----------
    line: Optional[str]
        判定と同じ分割の outcomes_<分割> の表から, 要点と同じ数の文
        (count_line). 分類の問題でない, 陽性のクラスが分からない,
        表が無い, 表を読めないときは None. 予期しないエラーでも None
    """
    try:
        if problem is None or split is None:
            return None
        words = problem_words(problem)
        if words["task"] != "classification" or words["positive"] is None:
            return None
        table = pick(evaluations, OUTCOMES_PREFIX, (split,))
        lines = outcome_lines(table, words) if table is not None else []
        line = lines[0] if lines else None
    except Exception as error:
        log_caught(error, "見逃しと空振りの数を読めません")
        line = None

    return line


def part_of(problem: dict[str, Any]) -> dict[str, Any]:
    """
    コピーした問題の設定の, 機械学習の段 (1 つだけ) を返す関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (段が 1 つのコピー)

    Returns
    ----------
    part: dict[str, Any]
        段の答え (無いか形が違えば空)
    """
    ml = problem.get("ml")
    parts = ml.get("parts") if isinstance(ml, dict) else None
    part = parts[0] if isinstance(parts, list) and len(parts) == 1 else None

    return part if isinstance(part, dict) else {}


def later_text(problem: dict[str, Any]) -> Optional[str]:
    """
    答えが何期先かを, データの行の間隔の言葉で書く関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定

    Returns
    ----------
    text: Optional[str]
        「3 日後」のような文 (日, 時間, 週の間隔でなければ「3 期先」.
        何期先かが無ければ None)
    """
    horizon = active_value(problem, "ml.horizon")
    if isinstance(horizon, bool) or not isinstance(horizon, int):
        return None
    interval = finite(active_value(problem, "data.interval_seconds"))
    word = LATER_WORDS.get(int(interval)) if interval else None
    text = f"{horizon} {word}" if word else f"{horizon} 期先"

    return text


def class_text(value: Any) -> str:
    """
    クラスの値を, 学習のスクリプトが比べるのと同じ文字にする関数

    学習のスクリプトは問題の答えの 1.0 を 1 にそろえて数えるので, 答えと表を
    比べる所は全てこの文字にそろえる

    Parameters
    ----------
    value: Any
        問題の答えか, 評価の表のクラス

    Returns
    ----------
    text: str
        クラスの文字 (1.0 は 1. 数として読めない値はそのまま)
    """
    text: str = label_text(number_or_text(str(value).strip()))

    return text


def problem_words(problem: dict[str, Any]) -> dict[str, Any]:
    """
    問題の設定から, 結果の文に使う言葉を集める関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (実験にコピーしたもの)

    Returns
    ----------
    words: dict[str, Any]
        name (問題の名前), part (元の段の名前), what (予測すること), role,
        task, positive (陽性のクラス. class_text の文字), verb (行動の言い方.
        助詞を除く), negative (verb の否定. 作れなければ None), unit (数え方),
        later (「3 日後」), miss_cost と false_alarm_cost (振り分けの損),
        decision_type (意思決定の型), budget (対象を選ぶ数の上限. 1 以上の
        整数). 無いものは None
    """
    part = part_of(problem)
    terms = {
        key: clean_text(active_value(problem, f"action.terms.{key}"))
        for key in ("action", "unit")
    }
    action = terms["action"]
    if action and len(action) == 1 and action in TERMS_PARTICLES:
        action = None
    verb = verb_of(action) if action else None
    decision = active_value(problem, "action.decision")
    decision = decision if isinstance(decision, dict) else {}
    positive = active_value(problem, "ml.positive")
    budget = count_of(decision, "budget")
    words = {
        "name": clean_text(problem.get("name")),
        "part": clean_text(problem.get("origin_part")),
        "what": clean_text(part.get("what")),
        "role": clean_text(part.get("role")),
        "task": clean_text(active_value(problem, "ml.task")),
        "positive": None if positive is None or isinstance(positive, bool)
        else clean_text(class_text(positive)),
        "verb": verb,
        "negative": negate(verb) if verb else None,
        "unit": terms["unit"],
        "later": later_text(problem),
        "miss_cost": finite(decision.get("miss_cost")),
        "false_alarm_cost": finite(decision.get("false_alarm_cost")),
        "decision_type": clean_text(decision.get("type")),
        "budget": budget if budget else None,
    }

    return words


def answer_name(answer: Any, words: dict[str, Any]) -> Optional[str]:
    """
    いつも同じ答えを返す相手を, 行動の言葉の名前にする関数

    Parameters
    ----------
    answer: Any
        評価の trivial_answer (いつも返す答え)
    words: dict[str, Any]
        problem_words の言葉

    Returns
    ----------
    name: Optional[str]
        「いつも傘を持っていかない場合」のような名前 (陽性のクラスか行動の
        言い方が無い, 答えが文字か整数でない場合は None)
    """
    positive, verb = words["positive"], words["verb"]
    if positive is None or verb is None:
        return None
    if isinstance(answer, bool) or not isinstance(answer, (str, int)):
        return None
    if class_text(answer) == positive:
        return f"いつも{verb}場合"
    negative = words["negative"]

    return f"いつも{negative}場合" if negative else None


def named_evaluations(
    evaluations: list[Evaluation], words: Optional[dict[str, Any]]
) -> list[Evaluation]:
    """
    判定の表の, いつも同じ答えを返す相手に, 行動の言葉の名前を付ける関数

    判定の文 (ML-Quest の verdict) が「いつも「0」と答える」のように列の値
    で書かないため. 名前を書いた相手と, 2 クラスの陽性が分からない問題は
    そのまま

    Parameters
    ----------
    evaluations: list[Evaluation]
        実験の評価
    words: Optional[dict[str, Any]]
        problem_words の言葉 (問題が無ければ None)

    Returns
    ----------
    evaluations: list[Evaluation]
        trivial_<分割> の行に trivial_name を足した評価の並び
    """
    if not words or words["task"] != "classification":
        return evaluations
    named = []
    for evaluation in evaluations:
        if not evaluation.name.startswith("trivial_"):
            named.append(evaluation)
            continue
        rows = []
        for row in evaluation.rows:
            name = None if row.get("trivial_name") else answer_name(
                row.get("trivial_answer"), words
            )
            rows.append({**row, "trivial_name": name} if name else row)
        named.append(evaluation.model_copy(update={"rows": rows}))

    return named


def pick(
    evaluations: list[Evaluation], prefix: str,
    splits: tuple[str, ...] = ("test", "valid")
) -> Optional[Evaluation]:
    """
    名前の頭の合う表を, テスト用を先に選ぶ関数

    Parameters
    ----------
    evaluations: list[Evaluation]
        実験の評価
    prefix: str
        名前の頭 (outcomes_ など)
    splits: tuple[str, ...]
        探す分割 (先にあるものから選ぶ)

    Returns
    ----------
    evaluation: Optional[Evaluation]
        <頭><分割> の, 分割の合う表 (無ければ None)
    """
    by_name = {evaluation.name: evaluation for evaluation in evaluations}
    for split in splits:
        found = by_name.get(prefix + split)
        if (
            found is not None and found.split == split
            and found.kind == "table" and found.rows
        ):
            return found

    return None


def count_of(row: dict[str, Any], key: str) -> Optional[int]:
    """
    行の値を 0 以上の整数で返す関数

    Parameters
    ----------
    row: dict[str, Any]
        評価の 1 行
    key: str
        列の名前

    Returns
    ----------
    count: Optional[int]
        0 以上の整数 (他は None)
    """
    value = finite(row.get(key))
    if value is None or value < 0 or value != int(value):
        return None

    return int(value)


def number_text(value: float) -> str:
    """
    損やずれの値を短く書く関数 (ML-Provide の short_text と同じ桁)

    Parameters
    ----------
    value: float
        値

    Returns
    ----------
    text: str
        1,000 以上は 3 桁ごとに区切った整数, 整数はそのまま, 0.001 未満は
        指数の形, 他は有効数字 4 桁
    """
    size = abs(value)
    if size >= 1000:
        text = f"{round(value):,}"
    elif value.is_integer():
        text = str(int(value))
    elif size < 1e-3:
        mantissa, exponent = f"{value:.3e}".split("e")
        text = f"{mantissa}e{int(exponent):+d}"
    else:
        text = f"{value:.4g}"

    return text


def outcome_lines(
    evaluation: Optional[Evaluation], words: dict[str, Any]
) -> list[str]:
    """
    分類の当たり, 見逃し, 空振りの数と, 振り分けの損の文を返す関数

    言い方は推論の段階の答え合わせ (ML-Provide の briefs.py) とそろえる

    Parameters
    ----------
    evaluation: Optional[Evaluation]
        outcomes_<分割> の表 (無ければ None)
    words: dict[str, Any]
        problem_words の言葉

    Returns
    ----------
    lines: list[str]
        要点の文 (表が無ければ, 記録していないことの 1 文)
    """
    if evaluation is None:
        return [
            "この実験は、見逃しと空振りの数を記録しない学習のスクリプトで"
            "学習したので、数を出せません。"
        ]
    row = evaluation.rows[0]
    found = [
        count_of(row, key)
        for key in ("rows", "hit", "miss", "false_alarm", "pass")
    ]
    counts = [value for value in found if value is not None]
    # 数がそろわない表と, 陽性のクラスが問題と違う表は読み違えるので出さない
    if len(counts) != len(found):
        return []
    rows, hit, miss, false_alarm, passed = counts
    shown = row.get("positive")
    if hit + miss + false_alarm + passed != rows or (
        shown is not None and class_text(shown) != words["positive"]
    ):
        return []
    unit = words["unit"] or "件"
    split = SPLIT_LABELS.get(evaluation.split or "", "")
    acting, counted_unit = count_words(words)
    lines = [count_line(
        f"{split}の {rows:,} {counted_unit}", (hit, miss, false_alarm), words
    )]
    verb, negative = words["verb"], words["negative"]
    if verb and negative:
        lines.append(
            f"見逃しは、{verb}必要がある{unit}に「{negative}」と答えた数。"
            f"空振りは、必要が無い{unit}に「{verb}」と答えた数。"
        )
    # 境目は表の値をそのまま使う (学習した時点の境目で, 表の数と合うため)
    counted, rule = threshold_line(row, words)
    if rule is not None:
        lines.append(rule)
    # 選ぶ数が上限以下でも, 推論に渡す行が違えば選ぶ行は変わるので,
    # 言い切らない
    budget = words["budget"]
    if words["decision_type"] in ("select", "triage") and budget:
        lines.append(
            f"この数は、上限の {budget:,} {counted_unit}を考えずに数えた。"
            f"推論では、渡した行から確率の高い順に {budget:,} {counted_unit}"
            f"まで{acting}ので、{acting}{counted_unit}が変わることがある。"
        )
    miss_cost, alarm_cost = words["miss_cost"], words["false_alarm_cost"]
    if (
        counted and verb and negative and miss_cost is not None
        and alarm_cost is not None
    ):
        actual = miss * miss_cost + false_alarm * alarm_cost
        always = (false_alarm + passed) * alarm_cost
        never = (hit + miss) * miss_cost
        lines.append(
            f"見逃しと空振りの損は、問題で決めた損の重さで数えると合わせて "
            f"{number_text(actual)}。同じ数え方で、いつも{verb}場合は "
            f"{number_text(always)}、"
            f"いつも{negative}場合は {number_text(never)}。"
        )

    return lines


def count_words(words: dict[str, Any]) -> tuple[str, str]:
    """
    数の文に使う行動の言い方と数え方を返す関数

    推論の段階 (ML-Provide の count_words) と同じく, 行動の言い方と数え方の
    両方があるときだけ問題の言葉を使う. 片方でも無ければ, 意思決定の型から
    「回す」か「選ぶ」と, 「件」にする. 行動を決めない問題では何も選ばない
    ので, 陽性のクラスと予測したことを書く

    Parameters
    ----------
    words: dict[str, Any]
        problem_words の言葉

    Returns
    ----------
    words: tuple[str, str]
        行動の言い方 (助詞を除く) と数え方
    """
    verb, unit = words["verb"], words["unit"]
    if verb and unit:
        return str(verb), str(unit)
    if words["decision_type"] == "none":
        return f"「{words['positive']}」と予測した", "件"
    default = "回す" if words["decision_type"] == "triage" else "選ぶ"

    return default, "件"


def count_line(
    head: str, counts: tuple[int, int, int], words: dict[str, Any]
) -> str:
    """
    正解のクラスの数と, 行動の当たり, 見逃し, 空振りの数の文を返す関数

    推論の段階の答え合わせ (ML-Provide の action_count_text) と同じ文にする.
    当たりは行動した中の正しい数だけで, 行動しないで正しかった数は入れない

    Parameters
    ----------
    head: str
        数えた全体 (「テスト用の 548 日」)
    counts: tuple[int, int, int]
        当たり, 見逃し, 空振りの数
    words: dict[str, Any]
        problem_words の言葉

    Returns
    ----------
    line: str
        「テスト用の 548 日のうち、「1」が正解なのは 134 日。そのうち 88 日は
        傘を持っていく。残りの 46 日は見逃す。傘を持っていく 90 日の内訳は、
        当たりが 88 日、空振りが 2 日。」
    """
    hit, miss, false_alarm = counts
    verb, unit = count_words(words)
    # 問題の言葉が無ければ「「yes」が正解の行は無い」(推論と同じ言い方)
    things = unit if words["verb"] and words["unit"] else "行"
    # 予測した結果を書く文は, 見逃しも過去の形にそろえる
    missed = "見逃した" if words["decision_type"] == "none" else "見逃す"
    positives, acting = hit + miss, hit + false_alarm
    # どちらかが 0 なら「3 件とも選ぶ。」と言い, 「残りの 0 件」を作らない
    every = (
        f"その 1 {unit}は" if positives == 1 else f"{positives:,} {unit}とも"
    )
    split = (
        f"{every}{verb}。" if miss == 0
        else f"{every}{missed}。" if hit == 0
        else f"そのうち {hit:,} {unit}は{verb}。"
        f"残りの {miss:,} {unit}は{missed}。"
    )
    label = words["positive"]
    first = (
        f"{head}のうち、「{label}」が正解なのは {positives:,} {unit}。{split}"
        if positives > 0
        else f"{head}のうち、「{label}」が正解の{things}は無い。"
    )
    second = "" if acting == 0 else (
        f"{verb} {acting:,} {unit}に空振りは無い。" if false_alarm == 0
        else f"{verb} {acting:,} {unit}の内訳は、当たりが {hit:,} {unit}、"
        f"空振りが {false_alarm:,} {unit}。"
    )

    return first + second


def threshold_line(
    row: dict[str, Any], words: dict[str, Any]
) -> tuple[bool, Optional[str]]:
    """
    見逃しと空振りの表の境目 (列 threshold) から, 答えを決めた境目の文を
    返す関数

    境目は ML-Quest の decision_threshold で学習のスクリプトが書いた値で,
    実験の問題の設定から求め直さない

    Parameters
    ----------
    row: dict[str, Any]
        outcomes_<分割> の 1 行
    words: dict[str, Any]
        problem_words の言葉

    Returns
    ----------
    counted: bool
        問題の損得から決めた境目で数えた表か (振り分けの損の文を出せるか)
    line: Optional[str]
        境目の文 (出す文が無ければ None)
    """
    verb, unit = words["verb"], words["unit"] or "件"
    kind = words["decision_type"]
    # 境目を書く前のテンプレートの表は, 確率 50% で数えた表
    if "threshold" not in row:
        line = (
            "この数は、確率 50% を境目に数えたものです。学習のプロジェクトを"
            "書き出し直して学習すると、推論と同じ境目で数えます。"
        )
        return False, line
    threshold = finite(row.get("threshold"))
    if threshold is None:
        if kind not in ("triage", "select"):
            return False, None
        line = (
            "この数は、予測が最も大きいクラスを答えとして数えたものです。"
            "問題で決めた損得からは、行ごとに変わらない境目が決まらない"
            "ためです。"
        )
        return False, line
    # 対象を選ぶ型は, 境目と同じ確率では選ばない
    side = "より大きい" if kind == "select" else "以上の"
    # 行動の言い方が無い問題も, どの確率で数えたかは出す
    acting, counted_unit = count_words(words)
    line = (
        f"{verb}必要がある確率が {threshold:.1%} {side}{unit}を、"
        f"「{verb}」と答えたとして数えた。"
    ) if verb else (
        f"陽性クラス「{words['positive']}」の確率が {threshold:.1%} "
        f"{side}{counted_unit}を、「{acting}」と答えたとして数えた。"
    )

    return True, line


def outcomes_brief(
    evaluations: list[Evaluation], words: dict[str, Any]
) -> list[str]:
    """
    分類の要点の文を, テスト用の表を先に使い, 出せなければ検証用の表で返す関数

    Parameters
    ----------
    evaluations: list[Evaluation]
        実験の評価
    words: dict[str, Any]
        problem_words の言葉

    Returns
    ----------
    lines: list[str]
        要点の文 (どの表でも出せなければ, その理由の 1 文)
    """
    tables = [
        table for table in (
            pick(evaluations, OUTCOMES_PREFIX, (split,))
            for split in ("test", "valid")
        )
        if table is not None
    ]
    if not tables:
        return outcome_lines(None, words)
    for table in tables:
        lines = outcome_lines(table, words)
        if lines:
            return lines

    # 要点が黙って消えると, ユーザーが原因を探せないため理由を出す
    return [
        "見逃しと空振りの数を出せません。記録した数の合計が全体の数と"
        "合わない、または陽性のクラスが問題の設定と違うためです。"
    ]


def error_lines(
    evaluation: Optional[Evaluation], words: dict[str, Any],
    unit: Optional[str] = None
) -> list[str]:
    """
    回帰と予測の, 正解の列ごとのずれの文を返す関数

    Parameters
    ----------
    evaluation: Optional[Evaluation]
        target_errors_<分割> の表 (無ければ None)
    words: dict[str, Any]
        problem_words の言葉
    unit: Optional[str] = None
        ずれを数えた値の単位の名前 (value_units.read_value_unit. 分から
        なければ None)

    Returns
    ----------
    lines: list[str]
        要点の文 (表が無ければ, 記録していないことの 1 文)
    """
    if evaluation is None:
        return [
            "この実験は、予測する列ごとのずれを記録しない学習のスクリプトで"
            "学習したので、列ごとのずれを出せません。"
        ]
    later = f"{words['later']}の " if words["later"] else ""
    split = SPLIT_LABELS.get(evaluation.split or "", "")
    lines = []
    for row in evaluation.rows:
        column = clean_text(row.get("column"))
        mae = finite(row.get("mae"))
        if column is None or mae is None:
            continue
        trivial = finite(row.get("trivial_mae"))
        rival = (
            f" (学習用の行の平均をいつも答えると {number_text(trivial)} "
            "ずれる)" if trivial is not None else ""
        )
        lines.append(
            f"{later}{column} の予測は、平均 {number_text(mae)} ずれる"
            f"{rival}。"
        )
    if not lines:
        return []
    # 単位が分からない実験で, データの列の値と比べてよいとは言わない
    if unit == ORIGINAL_UNIT:
        text = "データの列の値と同じ単位です。"
    elif unit is None:
        text = f"データセットを{EXPORTED_UNIT}です。"
    else:
        text = f"{unit}です。データの列の値とはそのまま比べられません。"
    lines.append(f"ずれは{split}の行で数えた平均で、{text}")
    if len(lines) > 2:
        lines.append(
            "学習曲線の MAE は、これらの列のずれを 1 つに平均した値です。"
            "学習用と検証用の行で数えるので、上の数とは違います。"
        )

    return lines


def whole_metric_lines(
    evaluation: Optional[Evaluation], words: dict[str, Any]
) -> list[str]:
    """
    座標の列をまとめて数える指標 (平均位置誤差) を選んだ実験で, 選んだ
    指標の数を書いた文を返す関数

    Parameters
    ----------
    evaluation: Optional[Evaluation]
        trivial_<分割> の表 (無ければ None)
    words: dict[str, Any]
        problem_words の言葉

    Returns
    ----------
    lines: list[str]
        「<列> の<指標の名前>は <値> (常に列ごとの平均値を返すモデルでは
        <値>)。」の 1 文 (座標の列が 1 つなら「常に平均値を返すモデル」.
        表に WHOLE_METRICS の行が無ければ空)
    """
    rows = [
        row for row in (evaluation.rows if evaluation is not None else [])
        if row.get("metric") in WHOLE_METRICS
    ]
    if not rows:
        return []
    first = rows[0]
    column = clean_text(first.get("column"))
    name = clean_text(first.get("metric_name"))
    value = finite(first.get("value"))
    if column is None or name is None or value is None:
        return []
    later = f"{words['later']}の " if words["later"] else ""
    # 相手は判定の枠と同じ「常に〜を返すモデル」の言い方 (平均値の相手)
    mean = next((
        (finite(row.get("trivial_value")), str(row["trivial_name"]))
        for row in rows
        if str(row.get("trivial_name") or "").startswith(MEAN_RIVALS)
    ), None)
    rival = ""
    if mean is not None and mean[0] is not None:
        head = next(prefix for prefix in reversed(MEAN_RIVALS)
                    if mean[1].startswith(prefix))
        rival = f" ({head}を返すモデルでは {number_text(mean[0])})"
    lines = [f"{later}{column} の{name}は {number_text(value)}{rival}。"]

    return lines


def run_brief(
    problem: Optional[dict[str, Any]], evaluations: list[Evaluation],
    unit: Optional[str] = None
) -> Optional[RunBrief]:
    """
    実験の見出しと要点の文を, 問題の言葉で作る関数

    Parameters
    ----------
    problem: Optional[dict[str, Any]]
        実験にコピーした問題の設定 (無ければ None)
    evaluations: list[Evaluation]
        実験の評価
    unit: Optional[str] = None
        ずれを数えた値の単位の名前 (分からなければ None)

    Returns
    ----------
    brief: Optional[RunBrief]
        見出し, 問題の名前, 段の名前, 要点の文 (問題が無ければ None)
    """
    if problem is None:
        return None
    words = problem_words(problem)
    what = words["what"]
    title = (
        f"{what}を予測する" if what and words["role"] == "predict" else what
    )
    lines: list[str] = []
    task = words["task"]
    if task == "classification" and words["positive"] is not None:
        lines = outcomes_brief(evaluations, words)
    elif task in ("regression", "forecasting"):
        # 平均位置誤差を選んだ実験は, 選んだ指標の数を先に出す
        lines = whole_metric_lines(
            pick(evaluations, TRIVIAL_PREFIX), words
        ) + error_lines(
            pick(evaluations, TARGET_ERRORS_PREFIX), words, unit
        )
    brief = RunBrief(
        title=title, problem=words["name"], part=words["part"], lines=lines
    )

    return brief
