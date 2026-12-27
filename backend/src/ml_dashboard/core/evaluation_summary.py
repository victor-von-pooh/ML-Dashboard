import math
import re
from pathlib import Path
from typing import Any, Optional

from ml_quest.verdict import KIND_NAMES, UNTESTED_RIVAL
from ml_quest.verdict_files import to_cell

from ml_dashboard.core.class_values import (
    BUNDLE_FILE,
    listed_class,
    read_class_values,
    written_evaluation,
)
from ml_dashboard.core.metric_table import table_better
from ml_dashboard.core.models import (
    Better,
    Evaluation,
    EvaluationValue,
    GuardCheck,
    GuardState,
    Mode,
    RunEvaluations,
)
from ml_dashboard.core.results import (
    EVALUATIONS_DIR,
    EVALUATIONS_LINK_NOTICE,
    evaluation_files,
    evaluation_order,
    is_plain_dir,
    load_checked_evaluations,
    skipped_notice,
    to_evaluation,
)
from ml_dashboard.core.run_inputs import RECIPE_FILE
from ml_dashboard.core.value_units import read_value_unit
from ml_dashboard.unexpected import message_of

# 一覧と比較に出す評価の分割 (検証用はモデルの選びに使ったので, テスト用.
# 群分けのようにテスト用に分けない課題は, 全ての行で数えた評価 all)
LIST_SPLITS = frozenset({"test", "all"})

# 1 つの実験で一覧に返す評価の値の上限
MAX_LIST_VALUES = 100

# 比べる相手との表の形の列の名前の終わり (ML-Found の docs/FORMAT.md)
DIFF_SUFFIX = "_diff"
BASELINE_SUFFIX = "_baseline"

# 判定の表の名前 (trivial_<分割>. 分割の名前に _ は入らない)
TRIVIAL_NAME = re.compile(r"trivial_[^_]+")

# 1 行が 1 つの比べる相手の表の名前 (判定の表と損の差の表 decision_<分割>)
RIVAL_NAME = re.compile(r"(?:trivial|decision)_[^_]+")

# 相手の側の列 (相手ごとに値が違う列). 名前の始まりと, 始まりで決まらない列
RIVAL_PREFIXES = ("trivial_", "diff_")
RIVAL_COLUMNS = frozenset({"better_rows", "worse_rows"})

# 比べる相手の種類 (ML-Quest が相手の行の trivial_kind に書く値) と, 見出し
# に出す呼び方. 呼び方は ML-Quest の判定の文と同じ物を読む (constant は判定の
# 表のまとめた呼び方. 見出しには答えを伏せた名前を出すので, 種類を見分ける
# ためにだけ使う)
RIVAL_KINDS = {"constant": UNTESTED_RIVAL, **KIND_NAMES}

# trivial_kind の無い古い行で, 今のやり方と見なす相手の名前 (ML-Quest の
# 今のやり方の呼び方と, 値段の最適化の今のやり方の呼び方)
CURRENT_NAMES = frozenset({KIND_NAMES["current"], "今の値段のまま売る場合"})

# 名前を答えた今のやり方の行の名前の始まり (「今のやり方 (担当の耳)」など)
CURRENT_HEAD = f"{KIND_NAMES['current']} ("

# 相手の名前のうち, 実験ごとの答えが入る括弧の中 (「」と () と （）)
ANSWER_PARTS = re.compile(r"「[^」]*」|\([^)]*\)|（[^）]*）")

# 列の名前の目印に使わない文字 (空白と, 絞り込みの語と列の名前の区切り)
KEY_UNSAFE = re.compile(r"[\s<>=:@]")

# 判定の表の列のうち, 一覧と比較の値にしない列. 比べる相手がいつも返す答え
# (trivial_answer) はクラスの値, 相手の種類 (trivial_kind) は種類の名前で,
# 測った数ではないため
TRIVIAL_LABEL_COLUMNS = {"trivial_answer", "trivial_kind"}

# 判定の表の列. 問題の設定で選んだ指標で比べた行にだけ値が入る. この列が
# null か無い行だけが判定に使う行
TRIVIAL_METRIC_COLUMN = "metric"

# 指標の名前を語に分ける区切り
METRIC_SEPARATORS = re.compile(r"[_\-.@/\s]+")

# 小さいほど良い指標の語と, 大きいほど良い指標の語
LOWER_BETTER = frozenset({
    "loss", "error", "err", "mae", "mse", "rmse", "rmsle", "msle", "mape",
    "smape", "nll", "logloss", "brier", "ece", "eer", "fid", "kid", "lpips",
    "perplexity", "ppl", "wer", "cer", "chamfer", "hausdorff", "violations",
    "cost", "regret", "miss",
})
HIGHER_BETTER = frozenset({
    "accuracy", "acc", "f1", "fbeta", "auc", "auroc", "ap", "map",
    "precision", "recall", "sensitivity", "specificity", "iou", "miou",
    "jaccard", "dice", "r2", "bleu", "rouge", "meteor", "chrf", "psnr",
    "ssim", "ndcg", "mrr", "hit", "hits", "kappa", "mcc",
    "reward", "return", "success", "coverage", "silhouette", "ari", "qini",
})
# 向きを打ち消すか変える語 (neg_log_loss と cost_saving は大きいほど良く,
# accuracy_gap は小さいほど良い). 含む名前は名前の語では向きを決めない
MODIFIER_WORDS = frozenset({
    "neg", "negative", "inv", "inverse", "gap", "drop", "delta",
    "std", "var", "variance", "reduction", "improvement", "increase",
    "decrease", "gain", "saving", "savings",
})
# 差を 0 とみなす幅 (計算の誤差で落ちたとしないため)
DIFF_TOLERANCE = 1e-12

# 実験のディレクトリごとにキャッシュした結果 (ファイルの名前, i-node, 大きさ,
# 更新の時刻と, 監視する指標と向きが同じ間は使い直す)
EVALUATION_SUMMARY_CACHE: dict[
    str, tuple[tuple[Any, ...], RunEvaluations]
] = {}


def metric_better(
    name: str, monitor: Optional[str], mode: Optional[Mode]
) -> Optional[Better]:
    """
    指標の名前から, 小さいほど良いか大きいほど良いかを決める関数

    評価の better に向きの無い列だけに使う. 監視する指標と同じ名前なら
    監視の向き (実験が実際に最良を選んだ向き), 次に ML-Quest の
    metric_better の向き (指標の表と, 選べない指標の向き), どちらでも
    なければ名前の語から推し量る. 学習曲線の向きと同じ順

    Parameters
    ----------
    name: str
        指標の名前 (<指標>_diff の <指標>)
    monitor: Optional[str]
        実験の監視する指標 (valid/acc など)
    mode: Optional[Mode]
        監視する指標の向き

    Returns
    ----------
    better: Optional[Better]
        lower か higher. 決まらなければ None
    """
    # 監視する指標と同じ名前なら, その向き (実験が最良を選んだ向き)
    if monitor and mode and monitor.rsplit("/", 1)[-1] == name:
        better: Optional[Better] = "lower" if mode == "min" else "higher"
        return better

    # 指標の表にある名前は表の向き (問題の設定で選ぶときと同じ向き)
    better = table_better(name)
    if better is not None:
        return better

    # 名前の語が, 片方の向きの語だけを含む場合はその向き
    words = {
        word for word in METRIC_SEPARATORS.split(name.lower()) if word
    }
    lower = bool(words & LOWER_BETTER)
    higher = bool(words & HIGHER_BETTER)
    if lower != higher and not words & MODIFIER_WORDS:
        better = "lower" if lower else "higher"

    return better


def column_better(
    column: str, metric: str, better: dict[str, Better],
    monitor: Optional[str], mode: Optional[Mode]
) -> Optional[Better]:
    """
    評価の列の向きを, 評価の better を先に, 無ければ名前から決める関数

    Parameters
    ----------
    column: str
        列の名前 (<指標> か <指標>_diff)
    metric: str
        名前から向きを推し量る指標の名前 (<指標>_diff の <指標>)
    better: dict[str, Better]
        評価の列ごとの向き (同じ指標の列に広げたもの)
    monitor: Optional[str]
        実験の監視する指標
    mode: Optional[Mode]
        監視する指標の向き

    Returns
    ----------
    direction: Optional[Better]
        lower か higher. 決まらなければ None
    """
    # 書いた側が決めた向きを, 名前からの推測より優先
    direction = better.get(column)
    if direction is None:
        direction = metric_better(metric, monitor, mode)

    return direction


def number_or_none(value: Any) -> Optional[float]:
    """
    表の値から有限の数だけを取り出す関数

    Parameters
    ----------
    value: Any
        表の値

    Returns
    ----------
    number: Optional[float]
        数 (真偽値は除く), それ以外と nan, 無限大は None
    """
    cell = to_cell(value)
    if not isinstance(cell, (int, float)) or isinstance(cell, bool):
        return None

    # float にできない大きな整数も無いものとして扱う
    try:
        converted = float(cell)
    except OverflowError:
        return None
    number = converted if math.isfinite(converted) else None

    return number


def diff_metrics(columns: list[str]) -> list[str]:
    """
    比べる相手との差の列 (<指標>_diff) を持つ指標を集める関数

    Parameters
    ----------
    columns: list[str]
        表の列

    Returns
    ----------
    metrics: list[str]
        差の列を持つ指標の名前 (列の順)
    """
    metrics = [
        column[:-len(DIFF_SUFFIX)] for column in columns
        if column.endswith(DIFF_SUFFIX) and len(column) > len(DIFF_SUFFIX)
    ]

    return metrics


def verdict_rows(evaluation: Evaluation) -> Optional[list[dict[str, Any]]]:
    """
    判定の表から, 判定に使う行 (metric が null か無い行) だけを取り出す関数

    判定の表は, 判定に使う行の後ろに, 問題の設定で選んだ指標で正解の列ごとに
    比べた行 (metric のある行) を持つことがある. その行は列ごと × 相手の数
    だけあり, 判定に使わないので, 一覧と比較の値からは除く

    Parameters
    ----------
    evaluation: Evaluation
        判定の表 (trivial_<分割>)

    Returns
    ----------
    rows: Optional[list[dict[str, Any]]]
        判定に使う行. 返した行で切った表の最後の行も判定に使う行で, 後ろに
        判定に使う行が残るかもしれない場合は None
    """
    rows = [
        row for row in evaluation.rows
        if row.get(TRIVIAL_METRIC_COLUMN) is None
    ]
    # 判定に使う行は先に置くので, 切った表の最後の行が判定に使う行なら,
    # 返していない行にも判定に使う行が残るかもしれない
    cut = evaluation.total_rows > len(evaluation.rows)
    if cut and (
        not evaluation.rows
        or evaluation.rows[-1].get(TRIVIAL_METRIC_COLUMN) is None
    ):
        return None

    return rows


def evaluation_values(
    evaluation: Evaluation, monitor: Optional[str], mode: Optional[Mode]
) -> list[EvaluationValue]:
    """
    1 行の表から一覧の列にする値を集める関数

    Parameters
    ----------
    evaluation: Evaluation
        テスト用か全ての行の評価
    monitor: Optional[str]
        実験の監視する指標
    mode: Optional[Mode]
        監視する指標の向き

    Returns
    ----------
    values: list[EvaluationValue]
        値. 1 行の表でなければ空. 差の列を持つ表では, <指標>, <指標>_diff,
        向き (better) のある他の数の列 (比べる相手の値 <指標>_baseline は
        除く). 他の表では数の列全て. 判定の表と損の差の表は, 相手が何行
        あっても全ての値を出す (rival_values)
    """
    values: list[EvaluationValue] = []
    if evaluation.kind != "table":
        return values
    if RIVAL_NAME.fullmatch(evaluation.name):
        values = rival_values(evaluation, monitor, mode)
        return values
    if evaluation.total_rows != 1:
        return values
    row = evaluation.rows[0]

    # 差の列を持つ表は指標と差の列と, 向きのある他の数の列 (需要の MAE など.
    # 比べる相手の値は差の列で読めるので除く), それ以外は数の値を持つ列
    metrics = diff_metrics(evaluation.columns)
    if metrics:
        bases = {metric + BASELINE_SUFFIX for metric in metrics}
        columns = [
            column for column in evaluation.columns
            if column in metrics or (
                column.endswith(DIFF_SUFFIX)
                and column.removesuffix(DIFF_SUFFIX) in metrics
            ) or (
                column not in bases
                and column in evaluation.better
                and number_or_none(row.get(column)) is not None
            )
        ]
    else:
        columns = [
            column for column in evaluation.columns
            if number_or_none(row.get(column)) is not None
        ]
    for column in columns:
        diff = bool(metrics) and column.endswith(DIFF_SUFFIX)
        metric = column.removesuffix(DIFF_SUFFIX) if diff else column
        values.append(EvaluationValue(
            evaluation=evaluation.name, column=column,
            value=number_or_none(row.get(column)), guard=evaluation.guard,
            diff=diff,
            better=column_better(
                column, metric, evaluation.better, monitor, mode
            ),
            baseline=evaluation.baseline
        ))

    return values


def rival_values(
    evaluation: Evaluation, monitor: Optional[str], mode: Optional[Mode]
) -> list[EvaluationValue]:
    """
    1 行が 1 つの比べる相手の表 (判定の表と損の差の表) から, 一覧の列に
    する値を, 相手が何行あっても全て集める関数

    Parameters
    ----------
    evaluation: Evaluation
        テスト用か全ての行の判定の表か損の差の表
    monitor: Optional[str]
        実験の監視する指標
    mode: Optional[Mode]
        監視する指標の向き

    Returns
    ----------
    values: list[EvaluationValue]
        値 (列の順). 相手の側の列と, 行で値の違うモデルの側の列は相手
        ごとに出し (rival_marks の呼び方と目印を持つ), 全ての行で同じ値の
        モデルの側の列は 1 つにする. 比べる相手がいつも返す答え
        (trivial_answer) と相手の種類 (trivial_kind) は除く. 判定に使う
        行を決められない表は空
    """
    values: list[EvaluationValue] = []
    rows = verdict_rows(evaluation)
    if not rows:
        return values

    # 数の値を持つ列 (相手がいつも返す答えは除く)
    columns = [
        column for column in evaluation.columns
        if column not in TRIVIAL_LABEL_COLUMNS and any(
            number_or_none(row.get(column)) is not None for row in rows
        )
    ]
    many = len(rows) > 1
    rivals = rival_marks(rows)
    for column in columns:
        numbers = [number_or_none(row.get(column)) for row in rows]
        better = column_better(
            column, column, evaluation.better, monitor, mode
        )
        # モデルの側の列で, 全ての行で同じ値なら 1 つ
        if not is_rival_column(column) and (
            not many or len(set(numbers)) == 1
        ):
            values.append(EvaluationValue(
                evaluation=evaluation.name, column=column, value=numbers[0],
                guard=evaluation.guard, better=better,
                baseline=evaluation.baseline
            ))
            continue
        for (label, key, name), number in zip(rivals, numbers, strict=True):
            values.append(EvaluationValue(
                evaluation=evaluation.name, column=column, value=number,
                guard=evaluation.guard, better=better,
                baseline=evaluation.baseline, rival=label, rival_key=key,
                rival_name=name
            ))

    return values


def is_rival_column(column: str) -> bool:
    """
    判定の表か損の差の表の列が, 相手ごとに値の違う相手の側の列かを返す関数

    Parameters
    ----------
    column: str
        列の名前

    Returns
    ----------
    rival: bool
        trivial_ か diff_ で始まる列か, 良かった行と悪かった行の数の列
    """
    rival = column.startswith(RIVAL_PREFIXES) or column in RIVAL_COLUMNS

    return rival


def rival_marks(
    rows: list[dict[str, Any]]
) -> list[tuple[str, str, str]]:
    """
    判定の表か損の差の表の相手の行ごとに, 見出しの呼び方と列の目印と名前を
    決める関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        判定に使う行 (1 行が 1 つの相手)

    Returns
    ----------
    marks: list[tuple[str, str, str]]
        行ごとの, 見出しの呼び方 (rival), 列の名前に @ で付ける目印
        (rival_key), 相手の名前 (rival_name). 目印は相手の種類で決め,
        実験どうしで相手の数や順が違っても同じ相手は同じ列になる. 常に
        同じ答えを返すモデルは, 答えを伏せた名前も目印に入れる (回帰の
        平均値と中央値のように 1 つの実験に何行もあるため). 種類の分から
        ない行と, 他の種類で同じ種類の行が 2 つ目からある場合は伏せる前の
        名前を, 同じ目印の行が重なる場合は番号を足して別の列にする (値を
        混ぜないため)
    """
    marks: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    kinds: set[str] = set()
    for row in rows:
        name = rival_name(row)
        kind = rival_kind(row, name)
        # 括弧の中を伏せるのは常に同じ答えを返すモデルだけ (他の相手の括弧
        # の中は, 頭だけ学習したモデルの backbone のように相手を見分ける名前)
        compact = KEY_UNSAFE.sub("", name)
        if kind == "constant":
            masked = ANSWER_PARTS.sub(lambda found: found[0][0] + "…"
                                      + found[0][-1], name)
            label = masked
            key = f"constant-{KEY_UNSAFE.sub('', masked)}"
        elif kind is None:
            label, key = name, f"name-{compact}"
        elif kind in kinds:
            label = f"{RIVAL_KINDS[kind]} ({name})"
            key = f"{kind}-{compact}"
        else:
            label, key = RIVAL_KINDS[kind], kind
        if kind is not None:
            kinds.add(kind)
        # 同じ目印の行が重なれば, 2 つ目から番号を足す
        number = 1
        unique = key
        while unique in seen:
            number += 1
            unique = f"{key}~{number}"
        seen.add(unique)
        if number > 1:
            label = f"{label} {number}"
        marks.append((label, unique, name))

    return marks


def rival_kind(row: dict[str, Any], name: str) -> Optional[str]:
    """
    判定の表か損の差の表の 1 行の, 相手の種類を返す関数

    Parameters
    ----------
    row: dict[str, Any]
        表の行
    name: str
        相手の名前 (rival_name)

    Returns
    ----------
    kind: Optional[str]
        trivial_kind が知っている種類ならその値. 無い古い行は, いつも返す
        答え (trivial_answer) があれば constant, 名前が今のやり方の呼び方
        (名前を答えた「今のやり方 (<名前>)」を含む) なら current. 他は
        None (名前ごとに別の列にする)
    """
    value = row.get("trivial_kind")
    kind: Optional[str] = None
    if isinstance(value, str) and value in RIVAL_KINDS:
        kind = value
    elif row.get("trivial_answer") is not None:
        kind = "constant"
    elif name in CURRENT_NAMES or name.startswith(CURRENT_HEAD):
        kind = "current"

    return kind


def rival_name(row: dict[str, Any]) -> str:
    """
    判定の表か損の差の表の 1 行の, 相手の名前を返す関数

    Parameters
    ----------
    row: dict[str, Any]
        表の行

    Returns
    ----------
    name: str
        相手の名前 (trivial_name). 無ければ, いつも返す答え (trivial_answer)
        のある行は「常に「<答え>」を返すモデル」(ML-Quest の判定の表の相手の
        言い方), 他は「名前の無い相手」
    """
    value = row.get("trivial_name")
    answer = row.get("trivial_answer")
    if isinstance(value, str) and value:
        name = value
    elif answer is not None and not isinstance(answer, (dict, list)):
        name = f"常に「{answer}」を返すモデル"
    else:
        name = "名前の無い相手"

    return name


def trivial_accuracy(evaluation: Evaluation) -> Optional[EvaluationValue]:
    """
    判定の表 (trivial_<分割>) から, モデルの accuracy を求める関数

    判定の表はモデルが当てた数 (correct) と比べた行の数 (rows) を持つが,
    accuracy の列を持たない. 比べる画面で実験の accuracy を並べられるように,
    当てた数を行の数で割った値を足す. 行の数は, 学習に使っていない分割
    (テスト用か全ての行) の行の数. 指標の推移 (history.csv) の accuracy
    (バッチごとの平均) は使わない. 行の数が無く, 学習用の行の値も混ざるため

    Parameters
    ----------
    evaluation: Evaluation
        テスト用か全ての行の評価

    Returns
    ----------
    value: Optional[EvaluationValue]
        accuracy. 判定の表でないか, 判定に使うどの行 (metric の無い行) も
        同じ当てた数と行の数を持たなければ None. 当てた数が負か整数でないとき,
        行の数より多いときも None (行ごとに相手が違っても, モデルが当てた
        数は同じ)
    """
    if not TRIVIAL_NAME.fullmatch(evaluation.name) or not evaluation.rows:
        return None
    if evaluation.kind != "table" or "correct" not in evaluation.columns:
        return None
    # 選んだ指標で比べた行は, 行の数が判定の行と違うことがあるので, 判定に
    # 使う行だけで比べる
    verdict = verdict_rows(evaluation)
    if not verdict:
        return None
    pairs = {
        (number_or_none(row.get("correct")), number_or_none(row.get("rows")))
        for row in verdict
    }
    if len(pairs) != 1:
        return None
    correct, rows = next(iter(pairs))
    if correct is None or rows is None or rows <= 0 or correct < 0:
        return None
    if correct > rows or not float(correct).is_integer():
        return None
    if not float(rows).is_integer():
        return None
    value = EvaluationValue(
        evaluation=evaluation.name, column="accuracy", value=correct / rows,
        guard=evaluation.guard, better="higher",
        baseline=evaluation.baseline,
    )

    return value


def is_worse(diff: float, better: Better) -> bool:
    """
    比べる相手との差が悪い向きかを判定する関数

    Parameters
    ----------
    diff: float
        この実験 - 比べる相手
    better: Better
        指標の向き

    Returns
    ----------
    worse: bool
        悪い向きの差かどうか (0 と, 幅 DIFF_TOLERANCE の中は悪くない)
    """
    worse = (
        diff > DIFF_TOLERANCE if better == "lower" else diff < -DIFF_TOLERANCE
    )

    return worse


def judge_guard(
    data: dict[str, Any], better: dict[str, Better],
    monitor: Optional[str], mode: Optional[Mode]
) -> tuple[list[str], list[str]]:
    """
    1 つの守る指標の表の全ての行の差を見る関数

    Parameters
    ----------
    data: dict[str, Any]
        evaluations/<名前>.json の中身 (形を確かめたもの)
    better: dict[str, Better]
        評価の列ごとの向き (同じ指標の列に広げたもの)
    monitor: Optional[str]
        実験の監視する指標
    mode: Optional[Mode]
        監視する指標の向き

    Returns
    ----------
    dropped: list[str]
        落ちた指標と一番悪い差
    unknown: list[str]
        判断できなかった理由
    """
    name = str(data["name"])
    columns: list[str] = data["columns"]
    rows: list[dict[str, Any]] = data["rows"]
    dropped: list[str] = []
    unknown: list[str] = []
    metrics = diff_metrics(columns)
    if not metrics:
        unknown.append(f"{name}: 比べる相手との差の列がありません")
        return dropped, unknown

    # 指標ごとに, 全ての行 (グループ) の差を見る
    for metric in metrics:
        direction = column_better(
            metric + DIFF_SUFFIX, metric, better, monitor, mode
        )
        if direction is None:
            unknown.append(f"{name}: {metric} の向きが分かりません")
            continue
        diffs = [
            number_or_none(row.get(metric + DIFF_SUFFIX)) for row in rows
        ]
        worse = [
            diff for diff in diffs if diff is not None
            and is_worse(diff, direction)
        ]
        if worse:
            worst = max(worse) if direction == "lower" else min(worse)
            dropped.append(f"{name}: {metric} (差 {worst:+.4g})")
        elif not diffs or None in diffs:
            unknown.append(f"{name}: {metric} の差の値がありません")

    return dropped, unknown


def guard_state(dropped: list[str], unknown: list[str]) -> GuardState:
    """
    守る指標の判定をまとめる関数

    Parameters
    ----------
    dropped: list[str]
        落ちた指標
    unknown: list[str]
        判断できなかった理由

    Returns
    ----------
    state: GuardState
        1 つでも落ちれば dropped, 判断できないものが残れば unknown,
        それ以外は kept
    """
    state: GuardState = (
        "dropped" if dropped else "unknown" if unknown else "kept"
    )

    return state


def build_summary(
    run_dir: Path, files: list[Path], monitor: Optional[str],
    mode: Optional[Mode]
) -> RunEvaluations:
    """
    テスト用と全ての行の評価の値と守る指標の判定を求める関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    files: list[Path]
        evaluations/ の評価のファイル
    monitor: Optional[str]
        実験の監視する指標
    mode: Optional[Mode]
        監視する指標の向き

    Returns
    ----------
    summary: RunEvaluations
        値 (守る指標の表を先に), 守る指標の判定, 出せなかったファイルの
        理由, 当たりとして数えたクラス, ずれを数えた値の単位
    """
    # 形と名前の合う評価のうち, テスト用と全ての行の評価だけの行 (守る指標
    # の表を先に名前の順)
    tests: list[tuple[Evaluation, dict[str, Any]]] = []
    checked, skipped = load_checked_evaluations(run_dir, files)
    for _, data in checked:
        if data.get("split") not in LIST_SPLITS:
            continue
        evaluation = to_evaluation(data)
        if evaluation is not None:
            tests.append((evaluation, data))
    tests.sort(key=lambda item: evaluation_order(item[0]))
    # 番号に変えて学習した実験の相手の答えは, 詳細と同じ元の値で出す
    written = read_class_values(
        run_dir, [evaluation for evaluation, _ in tests]
    )
    tests = [
        (written_evaluation(evaluation, written), data)
        for evaluation, data in tests
    ]
    positive = listed_class(
        run_dir, [evaluation for evaluation, _ in tests], written
    )
    unit = read_value_unit(run_dir, [evaluation for evaluation, _ in tests])
    notice = skipped_notice(skipped)

    # 列にする値と, 守る指標の表の判定
    values: list[EvaluationValue] = []
    dropped: list[str] = []
    unknown: list[str] = []
    has_guard = False
    listed_values = [
        (evaluation, data, evaluation_values(evaluation, monitor, mode))
        for evaluation, data in tests
    ]
    # accuracy の列を既に持つ分割 (ガードレール指標の表に限らない).
    # 判定の表から同じ行で測った accuracy を足すと, 同じ値の列が 2 つ並んで,
    # どちらを見ればよいか迷うため. 分割の無い評価は数えない
    measured = {
        data.get("split")
        for _, data, listed in listed_values
        if data.get("split") is not None
        and any(value.column == "accuracy" for value in listed)
    }
    for evaluation, data, listed in listed_values:
        values += listed
        # 判定の表は, 当てた数と行の数から accuracy を足す
        # (同じ分割の accuracy が無いときだけ)
        accuracy = (
            trivial_accuracy(evaluation)
            if data.get("split") not in measured else None
        )
        if accuracy is not None:
            values.append(accuracy)
        if evaluation.guard:
            has_guard = True
            found, unclear = judge_guard(
                data, evaluation.better, monitor, mode
            )
            dropped += found
            unknown += unclear
    guard = (
        GuardCheck(
            state=guard_state(dropped, unknown), dropped=dropped,
            unknown=unknown
        )
        if has_guard else None
    )
    summary = RunEvaluations(
        values=values[:MAX_LIST_VALUES], guard=guard, notice=notice,
        positive=positive, value_unit=unit
    )

    return summary


def summarize_evaluations(
    run_dir: Path, monitor: Optional[str], mode: Optional[Mode]
) -> Optional[RunEvaluations]:
    """
    一覧と比較に出すテスト用と全ての行の評価を, キャッシュした結果を使い直して
    求める関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    monitor: Optional[str]
        実験の監視する指標 (向きを決めるため)
    mode: Optional[Mode]
        監視する指標の向き

    Returns
    ----------
    summary: Optional[RunEvaluations]
        値と守る指標の判定. evaluations/ の無い実験は None, リンクの
        実験は注意だけ
    """
    # evaluations/ がリンクの実験は注意だけ, 無い実験は None
    if (run_dir / EVALUATIONS_DIR).is_symlink():
        EVALUATION_SUMMARY_CACHE.pop(str(run_dir), None)
        return RunEvaluations(notice=EVALUATIONS_LINK_NOTICE)
    if not is_plain_dir(run_dir / EVALUATIONS_DIR):
        EVALUATION_SUMMARY_CACHE.pop(str(run_dir), None)
        return None

    # ファイル (リンクはリンクそのもの) の名前, i-node, 大きさ, 更新の時刻,
    # 種類と権限, 状態の変更の時刻 (chmod など) が同じなら, 前に求めた結果.
    # 推論パッケージの説明と前処理のレシピは評価より後に書かれ, 相手の名前,
    # 当たりとして数えたクラス, 値の単位を変えるので一緒に見る
    files = evaluation_files(run_dir)
    stats: list[tuple[str, int, int, int, int, int]] = []
    for path in [*files, run_dir / BUNDLE_FILE, run_dir / RECIPE_FILE]:
        try:
            stat = path.lstat()
        except OSError:
            continue
        stats.append(
            (
                path.name, stat.st_ino, stat.st_size, stat.st_mtime_ns,
                stat.st_mode, stat.st_ctime_ns
            )
        )
    key = (tuple(stats), monitor, mode)
    cached = EVALUATION_SUMMARY_CACHE.get(str(run_dir))
    if cached is not None and cached[0] == key:
        return cached[1]

    # 壊れた評価 1 つで実験の行が読めなくならないように, 理由を残して返却
    try:
        summary = build_summary(run_dir, files, monitor, mode)
    except Exception as error:
        summary = RunEvaluations(notice=message_of(
            error, "evaluations/ の読み込みに失敗しました",
            f"evaluations/ を読めませんでした: {type(error).__name__}: {error}"
        ))
    EVALUATION_SUMMARY_CACHE[str(run_dir)] = (key, summary)

    return summary


def forget_missing_summaries() -> None:
    """
    キャッシュした結果から, 実験のディレクトリか evaluations/ が無くなった
    実験の分を捨てる関数

    消した実験の分が残り続けないように, 一覧を読むたびに呼ぶ

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 他の要求が書き足しても止まらないように, 名前のコピーで処理
    for key in list(EVALUATION_SUMMARY_CACHE):
        if not is_plain_dir(Path(key) / EVALUATIONS_DIR):
            EVALUATION_SUMMARY_CACHE.pop(key, None)
