import json
import math
import os
import stat
import unicodedata
from pathlib import Path
from typing import Any, Literal, Optional

from ml_quest import count_unit
from ml_quest.verdict import (
    NOT_RECORDED,
    PLAIN_TITLE,
    UNCOUNTED_TITLE,
    UNREADABLE,
    UNTESTED_UNCLEAR,
    unknown,
    verdict_of,
)
from ml_quest.verdict import Verdict as QuestVerdict
from ml_quest.verdict_files import (
    EVALUATION_NAME,
    MAX_EVALUATION_BYTES,
    MAX_EVALUATION_ROWS,
    can_use_dir_fd,
    dir_identity,
    evaluation_problem,
    has_evaluation_shape,
    note_missing,
    note_silent_current,
    open_plain_dir,
    read_plain_file,
    to_cell,
    verdict_file_paths,
)
from ml_quest.verdict_files import read_verdict as read_quest_verdict

from ml_dashboard.core.briefs import (
    CHAIN_PART_NOTE,
    CHAIN_PART_NOTE_UNKNOWN,
    decision_outcomes,
    named_evaluations,
    part_note,
    problem_words,
    read_run_problem,
    run_brief,
)
from ml_dashboard.core.chain_verdicts import ChainCache, chain_verdict
from ml_dashboard.core.class_values import written_run
from ml_dashboard.core.digest_cache import DigestCache
from ml_dashboard.core.loader import import_ml_found
from ml_dashboard.core.metric_table import metric_notes
from ml_dashboard.core.missing_evaluations import has_missing_record
from ml_dashboard.core.models import (
    Better,
    Evaluation,
    PolicyEnd,
    PolicyEndShare,
    PolicyGuards,
    PolicyOutcome,
    PolicySpace,
    RunBrief,
    RunLink,
    RunPolicy,
    RunResults,
    RunTask,
    Sample,
    SampleClass,
    SampleCloud,
    TaskOrigin,
    TrajectoryInfo,
    Unfinished,
    Verdict,
)
from ml_dashboard.core.projects import (
    Project,
    ProjectError,
    ProjectStore,
    get_output_dirs,
)
from ml_dashboard.core.runs import (
    RunNotFoundError,
    is_run_dir,
    load_yaml,
    make_run_id,
    resolve_run_file,
)
from ml_dashboard.core.value_units import read_value_unit
from ml_dashboard.unexpected import log_caught, message_of

# 守り付きの評価 (ML-Found の evaluate_policy の行) の終わり方の並びと,
# 守りの結果ごとの数の列
POLICY_ENDS: tuple[PolicyEnd, ...] = (
    "terminated", "truncated", "max_steps", "stop", "handover"
)
POLICY_STATUSES = ("ok", "clipped", "fallback", "stop", "handover")

# 守りが行動を返さずにエピソードを終えたときの終わり方
POLICY_GUARDED_ENDS: tuple[PolicyEnd, ...] = ("stop", "handover")

# ML-Found の実験のディレクトリの任意のファイル (ML-Found の docs/FORMAT.md)
TASK_FILE = "task.yaml"
EVALUATIONS_DIR = "evaluations"
SAMPLES_DIR = "samples"
SAMPLES_INDEX = "index.json"

# 方策パッケージ (ML-Found の docs/FORMAT.md の「方策パッケージ」)
POLICY_DIR = "policy"
POLICY_SPEC = "policy.json"

# 評価の軌跡の表と説明 (ML-Found の docs/FORMAT.md の「trajectories」)
TRAJECTORIES_DIR = "trajectories"

# 説明の無いか読めない軌跡を見積もらない理由
NO_TRAJECTORY_INFO = (
    "説明 (<名前>.json) が無いか読めない表は行動の空間が分からないので"
    "見積もりません。"
)

# evaluations/ がリンクの実験の注意 (評価の無い実験と見分けるため)
EVALUATIONS_LINK_NOTICE = (
    "evaluations/ がシンボリックリンクなので、評価を読んでいません。"
)

# 出さなかった評価のファイルを注意に並べる数の上限と, 名前の長さの上限
MAX_SKIPPED_SHOWN = 10
MAX_SHOWN_NAME = 80

# 式を組み立てて学習した実験に ML-Found が書く, 式ごとの値の表の名前と列
TERMS_NAME = "terms"
TERMS_COLUMNS = {
    "name", "formula", "kind", "value", "value_baseline", "worst"
}

# 学ぶものが無い, 計算だけの実験に ML-Found が書く, 計算した式の表の名前と列
CALCULATED_NAME = "calculated"
CALCULATED_COLUMNS = {"name", "formula", "kind", "value"}

# 評価の種類 (曲線は横軸の列がある場合だけ)
EVALUATION_KINDS = ("table", "curve")

# 指標の向き (ML-Found の docs/FORMAT.md の「指標の向き」)
BETTER_VALUES = ("lower", "higher")

# 比べる相手との表の形で, 同じ指標の向きを持つ列の名前の終わり
# (<指標>, <指標>_baseline, <指標>_diff)
METRIC_SUFFIXES = ("_baseline", "_diff")

# 見本の種類 (知らない種類はその他のファイルとして扱う)
SAMPLE_KINDS = ("image", "text", "audio", "point_cloud", "mask", "file")

# 点群の見本で読む PLY の大きさの上限と, 返す点の数の上限
MAX_CLOUD_BYTES = 20 * 1024 * 1024
MAX_CLOUD_POINTS = 20000

# 正解の出どころの種類 (ML-Found の task.yaml の値のコピー. ML-Found は公開の
# 名前で値の一覧を出さないので写して持ち, ML-Found と同じことはテストで
# 確かめる. 知らない種類は分からないものとして扱う)
ORIGIN_TYPES = (
    "process", "annotation", "measurement", "synthetic", "environment",
    "self", "none", "unknown"
)


def has_results(run_dir: Path) -> bool:
    """
    実験が task.yaml, evaluations/, samples/index.json, policy/policy.json,
    trajectories/ のどれかを持つかを判定する関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    found: bool
        どれかを持つかどうか. 持たない実験では ML-Found を読み込まない
    """
    found = (
        is_plain_file(run_dir / TASK_FILE)
        or is_plain_dir(run_dir / EVALUATIONS_DIR)
        or has_samples_index(run_dir)
        or has_policy(run_dir)
        or is_plain_dir(run_dir / TRAJECTORIES_DIR)
    )

    return found


def has_policy(run_dir: Path) -> bool:
    """
    方策パッケージ (policy/policy.json) を持つかを判定する関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    found: bool
        policy/ と policy.json がどちらもシンボリックリンクでなく, あるかどうか
    """
    folder = run_dir / POLICY_DIR
    found = is_plain_dir(folder) and is_plain_file(folder / POLICY_SPEC)

    return found


def has_samples_index(run_dir: Path) -> bool:
    """
    見本の一覧 (samples/index.json) を持つかを判定する関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    found: bool
        samples/ と index.json がどちらもシンボリックリンクでなく, 一覧が
        あるかどうか
    """
    folder = run_dir / SAMPLES_DIR
    found = is_plain_dir(folder) and is_plain_file(folder / SAMPLES_INDEX)

    return found


def is_plain_file(path: Path) -> bool:
    """
    シンボリックリンクでないファイルかを判定する関数

    実験のディレクトリの外を読まないため (ファイルを返す API と同じ方針)

    Parameters
    ----------
    path: Path
        判定するパス

    Returns
    ----------
    plain: bool
        リンクでない, 普通のファイルかどうか
    """
    plain = not path.is_symlink() and path.is_file()

    return plain


def is_plain_dir(path: Path) -> bool:
    """
    シンボリックリンクでないディレクトリかを判定する関数

    Parameters
    ----------
    path: Path
        判定するパス

    Returns
    ----------
    plain: bool
        リンクでない, 普通のディレクトリかどうか
    """
    plain = not path.is_symlink() and path.is_dir()

    return plain


def text_or_none(value: Any) -> Optional[str]:
    """
    文字の値だけを取り出す関数

    Parameters
    ----------
    value: Any
        ファイルの値

    Returns
    ----------
    text: Optional[str]
        空でない文字, それ以外は None
    """
    text = value if isinstance(value, str) and value != "" else None

    return text


def int_or_none(value: Any) -> Optional[int]:
    """
    整数の値だけを取り出す関数

    Parameters
    ----------
    value: Any
        ファイルの値

    Returns
    ----------
    number: Optional[int]
        整数 (真偽値は除く), それ以外は None
    """
    number = (
        value if isinstance(value, int) and not isinstance(value, bool)
        else None
    )

    return number


def dict_or_empty(value: Any) -> dict[str, Any]:
    """
    辞書の値だけを取り出す関数

    Parameters
    ----------
    value: Any
        ファイルの値

    Returns
    ----------
    data: dict[str, Any]
        辞書, それ以外は空の辞書
    """
    data = value if isinstance(value, dict) else {}

    return data


def find_base_run(
    base: str, project: Project, store: ProjectStore
) -> Optional[RunLink]:
    """
    元にした実験のパスから, 登録したプロジェクトの実験を探す関数

    Parameters
    ----------
    base: str
        task.yaml の base.experiment (プロジェクトからの相対パスか絶対パス)
    project: Project
        task.yaml を持つ実験のプロジェクト
    store: ProjectStore
        登録したプロジェクト (同じプロジェクトに無い場合だけ読む)

    Returns
    ----------
    link: Optional[RunLink]
        見つかった実験のつなぎ, 無ければ None
    """
    # 相対パスは task.yaml を書いたプロジェクトから辿る
    path = Path(base).expanduser()
    if not path.is_absolute():
        path = Path(project.path) / path
    try:
        target = path.resolve()
    except (OSError, RuntimeError, ValueError):
        return None

    # 同じプロジェクトを先に探し, 無ければ他の登録したプロジェクト
    link = find_in_project(target, project)
    if link is not None:
        return link
    try:
        projects = store.load()
    except ProjectError:
        return None
    for candidate in projects:
        if candidate.id == project.id:
            continue
        link = find_in_project(target, candidate)
        if link is not None:
            return link

    return None


def find_in_project(target: Path, candidate: Project) -> Optional[RunLink]:
    """
    1 つのプロジェクトの出力先から実験のディレクトリを探す関数

    Parameters
    ----------
    target: Path
        探す実験のディレクトリ (解決した絶対パス)
    candidate: Project
        探すプロジェクト

    Returns
    ----------
    link: Optional[RunLink]
        出力先の名前, 日付, 時刻の 3 階層の実験なら, そのつなぎ
    """
    try:
        output_dirs = get_output_dirs(Path(candidate.path))
    except ProjectError:
        return None
    for output_dir in output_dirs:
        try:
            root = output_dir.resolve()
        except (OSError, RuntimeError, ValueError):
            continue
        if not target.is_relative_to(root):
            continue
        if len(target.relative_to(root).parts) != 3:
            continue
        if is_run_dir(target, root):
            link = RunLink(
                project_id=candidate.id, run_id=make_run_id(root, target)
            )
            return link

    return None


def read_task(
    run_dir: Path, project: Project, store: ProjectStore,
    notices: list[str]
) -> Optional[RunTask]:
    """
    task.yaml を ML-Found の load_task で読み, 画面に出す形にする関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    project: Project
        実験のプロジェクト
    store: ProjectStore
        登録したプロジェクト (元にした実験を探すため)
    notices: list[str]
        読めなかった場合の注意を足すリスト

    Returns
    ----------
    task: Optional[RunTask]
        何の実験か, 無いか読めない場合は None
    """
    from ml_found import describe_origin, load_task

    # 新しいバージョンは返す値 (newer_version) で画面に知らせる. ML-Found の
    # 警告はサーバーのログに残るだけ (警告の抑止はプロセス全体に効くので
    # 使わない)
    if not is_plain_file(run_dir / TASK_FILE):
        return None
    try:
        data = load_task(run_dir)
    except Exception as error:
        notices.append(message_of(
            error, "task.yaml の読み込みに失敗しました",
            "task.yaml を読めませんでした: "
            f"{str(error).replace(str(run_dir), '<実験>')}"
        ))
        return None
    if data is None:
        notices.append(
            "task.yaml を読めませんでした (YAML として読めないか、"
            "辞書ではありません)。"
        )
        return None

    # 正解の出どころ. 知らない種類は分からないもの
    target = dict_or_empty(data.get("target"))
    origin = dict_or_empty(target.get("origin"))
    origin_type = origin.get("type")
    version = int_or_none(data.get("format_version")) or 1
    base = dict_or_empty(data.get("base"))
    dataset = dict_or_empty(data.get("dataset"))
    base_experiment = text_or_none(base.get("experiment"))

    task = RunTask(
        format_version=version,
        newer_version=data.get("newer_version") is True,
        role=text_or_none(data.get("role")),
        output=text_or_none(data.get("output")),
        what=text_or_none(data.get("what")),
        target_kind=text_or_none(target.get("kind")),
        origin=TaskOrigin(
            type=origin_type if origin_type in ORIGIN_TYPES else "unknown",
            name=text_or_none(origin.get("name")),
            settings=origin.get("settings")
        ),
        origin_note=describe_origin(origin, version),
        method=text_or_none(data.get("method")),
        base_experiment=base_experiment,
        base_weights=text_or_none(base.get("weights")),
        base_run=(
            find_base_run(base_experiment, project, store)
            if base_experiment else None
        ),
        dataset_name=text_or_none(dataset.get("name")),
        dataset_path=text_or_none(dataset.get("path"))
    )

    return task


def shown_name(name: str) -> str:
    """
    注意の文に出すファイルの名前を整える関数

    UTF-8 にできない名前 (サロゲート) で応答の JSON を作れなくならず,
    制御文字や向きの変わる文字 (U+202E など) で文が読み違えられないため

    Parameters
    ----------
    name: str
        ファイルの名前

    Returns
    ----------
    shown: str
        制御文字などの種類 (unicodedata の category が C) の文字を \\uXXXX
        (BMP の外は \\UXXXXXXXX) にし, MAX_SHOWN_NAME 文字までに切った
        名前 (書き換えた文字の途中では切らない)
    """
    pieces: list[str] = []
    length = 0
    for char in name:
        code = ord(char)
        piece = (
            char if not unicodedata.category(char).startswith("C")
            else f"\\u{code:04x}" if code <= 0xFFFF else f"\\U{code:08x}"
        )
        if length + len(piece) > MAX_SHOWN_NAME:
            pieces.append("…")
            break
        pieces.append(piece)
        length += len(piece)
    shown = "".join(pieces)

    return shown


def skip_entry(name: str, reason: str) -> str:
    """
    出さなかったファイルの名前と理由を, 注意に並べる形にする関数

    Parameters
    ----------
    name: str
        ファイルの名前
    reason: str
        理由

    Returns
    ----------
    entry: str
        <ファイルの名前>: <理由>
    """
    entry = f"{shown_name(name)}: {reason}"

    return entry


def skipped_notice(skipped: list[str]) -> Optional[str]:
    """
    出さなかった評価のファイルの注意の文を作る関数

    Parameters
    ----------
    skipped: list[str]
        出さなかったファイルの名前と理由 (<ファイルの名前> (<理由>))

    Returns
    ----------
    notice: Optional[str]
        注意の文. 名前の順に先頭の MAX_SKIPPED_SHOWN 個を並べる. 無ければ
        None
    """
    if not skipped:
        return None
    shown = sorted(skipped)[:MAX_SKIPPED_SHOWN]
    rest = len(skipped) - len(shown)
    notice = (
        f"evaluations/ の {len(skipped)} 個のファイルを出していません: "
        + "、".join(shown) + (f" ほか {rest} 個" if rest > 0 else "")
        + "。名前の決まりは中の name がファイルの名前と同じで、英数字と "
        "_ . @ - だけを使うことです。"
    )

    return notice


def skip_reason(path: Path) -> str:
    """
    読めなかった評価のファイルの理由を返す関数

    読んだ後に lstat で調べ直すので, 注意の文に出すためだけに使う

    Parameters
    ----------
    path: Path
        評価のファイル

    Returns
    ----------
    reason: str
        リンク, 普通のファイルでない, 大きすぎる, 読めない のどれか
    """
    try:
        link_stat = path.lstat()
    except OSError:
        return "読めません"
    if stat.S_ISLNK(link_stat.st_mode):
        reason = "シンボリックリンクです"
    elif not stat.S_ISREG(link_stat.st_mode):
        reason = "ファイルではありません (ディレクトリや FIFO など)"
    elif link_stat.st_size > MAX_EVALUATION_BYTES:
        reason = "大きすぎます"
    else:
        reason = "読めません"

    return reason


def metric_family(column: str, columns: list[str]) -> list[str]:
    """
    比べる相手との表の形で, 列と同じ指標の列を集める関数

    Parameters
    ----------
    column: str
        列の名前
    columns: list[str]
        表の列

    Returns
    ----------
    family: list[str]
        <指標>, <指標>_baseline, <指標>_diff のうち表にある列 (列の順).
        列自体も含む. 終わりは 1 段だけ外す (acc_baseline_diff の指標は
        acc_baseline)
    """
    # 終わりを除いた名前を指標とし, 同じ指標の 3 つの列の候補を作成
    metric = column
    for suffix in METRIC_SUFFIXES:
        if column.endswith(suffix) and len(column) > len(suffix):
            metric = column[:-len(suffix)]
            break
    candidates = {metric} | {metric + suffix for suffix in METRIC_SUFFIXES}
    family = [
        item for item in columns if item in candidates or item == column
    ]

    return family


def read_better(data: dict[str, Any]) -> dict[str, Better]:
    """
    評価のファイルの中身から列ごとの指標の向きを読む関数

    ML-Found の docs/FORMAT.md の「指標の向き」と同じに読む

    Parameters
    ----------
    data: dict[str, Any]
        evaluations/<名前>.json の中身

    Returns
    ----------
    better: dict[str, Better]
        表の列のうち向きのあるもの (同じ指標の列に広げたもの, 列の順).
        better を持たないファイルは空. 表に無い列と知らない値の欄は除き,
        書いていない列に違う向きが届く場合は埋めない
    """
    # 列が文字のリストでない場合と better が辞書でない場合は向きが無い扱い
    columns = data.get("columns")
    raw = data.get("better")
    better: dict[str, Better] = {}
    if (
        not isinstance(columns, list)
        or not all(isinstance(column, str) for column in columns)
        or not isinstance(raw, dict)
    ):
        return better
    filled: dict[str, Better] = {
        column: value for column, value in raw.items()
        if column in columns and value in BETTER_VALUES
    }

    # 向きのある列から同じ指標の列へ届く向きを, 変化が無くなるまで広げる
    # (各回で全ての列から集めてから決めるので, 書いた順に頼らない)
    while True:
        arrivals: dict[str, set[Better]] = {}
        for column, value in filled.items():
            for item in metric_family(column, columns):
                arrivals.setdefault(item, set()).add(value)
        added = {
            item: next(iter(values)) for item, values in arrivals.items()
            if len(values) == 1 and item not in filled
        }
        if not added:
            break
        filled.update(added)
    better = {column: filled[column] for column in columns if column in filled}

    return better


def evaluation_kind(data: dict[str, Any]) -> str:
    """
    評価を曲線と表のどちらで出すかを返す関数

    評価のタブの出し方と守り付きの評価の判定で同じものを使う

    Parameters
    ----------
    data: dict[str, Any]
        形を確かめた evaluations/<名前>.json の中身

    Returns
    ----------
    kind: str
        横軸の列のある曲線は curve, それ以外は table
    """
    x = text_or_none(data.get("x"))
    kind = (
        "curve" if data.get("kind") == "curve" and x in data["columns"]
        else "table"
    )

    return kind


def to_evaluation(data: dict[str, Any]) -> Optional[Evaluation]:
    """
    評価のファイルの中身を, 画面に返す形にする関数

    Parameters
    ----------
    data: dict[str, Any]
        evaluations/<名前>.json の中身

    Returns
    ----------
    evaluation: Optional[Evaluation]
        評価, 名前, 列, 行の形が違う場合は None
    """
    # 名前, 列 (文字のリスト), 行 (辞書のリスト) を持つものだけ
    if not has_evaluation_shape(data):
        return None
    name: str = data["name"]
    columns: list[str] = data["columns"]
    rows: list[dict[str, Any]] = data["rows"]

    # 曲線は横軸の列がある場合だけ, それ以外は表として出す
    x = text_or_none(data.get("x"))
    kind = evaluation_kind(data)
    kept = [
        {column: to_cell(row.get(column)) for column in columns}
        for row in rows[:MAX_EVALUATION_ROWS]
    ]

    evaluation = Evaluation(
        name=name,
        split=text_or_none(data.get("split")),
        kind=kind,
        x=x if kind == "curve" else None,
        columns=columns,
        rows=kept,
        description=text_or_none(data.get("description")),
        baseline=text_or_none(data.get("baseline")),
        guard=data.get("guard") is True,
        better=read_better(data),
        epoch=int_or_none(data.get("epoch")),
        created_at=text_or_none(data.get("created_at")),
        title=text_or_none(data.get("title")),
        # 知らない描き方は, 今までの曲線と同じく線で結ぶ
        draw=(
            "points" if kind == "curve" and data.get("draw") == "points"
            else None
        ),
        total_rows=len(rows)
    )

    return evaluation


def is_policy_evaluation(data: dict[str, Any]) -> bool:
    """
    評価が守り付きの評価 (evaluate_policy の行の表) かを判定する関数

    Parameters
    ----------
    data: dict[str, Any]
        形を確かめた evaluations/<名前>.json の中身

    Returns
    ----------
    found: bool
        評価のタブで表として出す評価で, 列に end と守りの結果ごとの数の
        列を全て持つか
    """
    columns = data["columns"]
    found = (
        evaluation_kind(data) == "table" and "end" in columns
        and all(status in columns for status in POLICY_STATUSES)
    )

    return found


def share(count: int, total: int) -> Optional[float]:
    """
    数の割合を返す関数

    Parameters
    ----------
    count: int
        数
    total: int
        全体の数

    Returns
    ----------
    ratio: Optional[float]
        割合, 全体が 0 の場合は None
    """
    ratio = count / total if total > 0 else None

    return ratio


def to_policy_outcome(data: dict[str, Any]) -> Optional[PolicyOutcome]:
    """
    守り付きの評価の全ての行から, 終わり方ごとの割合を数える関数

    画面に返す行は先頭だけなので, 割合はファイルの全ての行から求める

    Parameters
    ----------
    data: dict[str, Any]
        形を確かめた evaluations/<名前>.json の中身

    Returns
    ----------
    outcome: Optional[PolicyOutcome]
        終わり方ごとの割合, 守り付きの評価でない場合は None
    """
    if not is_policy_evaluation(data):
        return None
    rows: list[dict[str, Any]] = data["rows"]

    # 終わり方ごとの数. 知らない値と値の無い行は other
    counts: dict[PolicyEnd, int] = {end: 0 for end in POLICY_ENDS}
    other = 0
    for row in rows:
        end = row.get("end")
        if isinstance(end, str) and end in counts:
            counts[end] += 1
        else:
            other += 1
    total = len(rows)
    ends = [
        PolicyEndShare(end=end, count=count, ratio=share(count, total))
        for end, count in counts.items()
    ]
    if other > 0:
        ends.append(
            PolicyEndShare(end="other", count=other, ratio=share(other, total))
        )

    # 守りが止めたか元の制御に戻したエピソード
    guarded = sum(counts[end] for end in POLICY_GUARDED_ENDS)
    outcome = PolicyOutcome(
        name=data["name"],
        split=text_or_none(data.get("split")),
        description=text_or_none(data.get("description")),
        epoch=int_or_none(data.get("epoch")),
        episodes=total,
        ends=ends,
        guarded=guarded,
        guarded_ratio=share(guarded, total)
    )

    return outcome


def evaluation_order(evaluation: Evaluation) -> tuple[bool, str]:
    """
    評価を並べる順を返す関数

    Parameters
    ----------
    evaluation: Evaluation
        評価

    Returns
    ----------
    order: tuple[bool, str]
        守る指標を先にし, 次に名前の順
    """
    order = (not evaluation.guard, evaluation.name)

    return order


def evaluation_files(run_dir: Path) -> list[Path]:
    """
    evaluations/ の評価のファイルを集める関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    files: list[Path]
        一時ファイル (. で始まる) とディレクトリを除いた *.json.
        シンボリックリンクと普通でないファイル (FIFO など) も含む (読まずに
        数えるため). evaluations/ が無いか, リンクなら空
    """
    folder = run_dir / EVALUATIONS_DIR
    files: list[Path] = []
    if not is_plain_dir(folder):
        return files
    files = sorted(
        path for path in folder.glob("*.json")
        if not path.name.startswith(".")
        and (path.is_symlink() or not path.is_dir())
    )

    return files


def load_plain_evaluations(
    run_dir: Path, files: list[Path]
) -> tuple[list[tuple[str, dict[str, Any]]], list[str]]:
    """
    評価のファイルのうち, シンボリックリンクでない普通のファイルだけを読む関数

    ML-Found の load_evaluations は読まなかったファイルとその理由を返さない
    ので, ファイルごとの理由を出すためにここで読む. 読むファイル (JSON の
    辞書だけ. リンク, 普通でないファイル, 上限を超えるファイル, 読めない
    ファイルは飛ばす) と上限は load_evaluations と同じ (テストで確かめる).
    実験のディレクトリより上の入れ替わりは確かめない (他のファイルの読み方
    と同じ)

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    files: list[Path]
        evaluation_files が集めたファイル

    Returns
    ----------
    loaded: list[tuple[str, dict[str, Any]]]
        ファイルの名前の順の, ファイルの名前 (.json を除く) と中身
    skipped: list[str]
        読まなかったファイルの名前と理由
    """
    # evaluations/ もリンクを辿らずに開き, 中のファイルはその dir_fd から.
    # dir_fd を使えない環境では, evaluations/ の入れ替わりをデバイスと
    # i-node で確かめる
    loaded: list[tuple[str, dict[str, Any]]] = []
    skipped: list[str] = []
    folder = run_dir / EVALUATIONS_DIR
    dir_fd = open_plain_dir(folder)
    identity = dir_identity(folder) if dir_fd is None else None
    if dir_fd is None and (can_use_dir_fd() or identity is None):
        skipped = [skip_entry(path.name, "読めません") for path in files]
        return loaded, skipped
    try:
        for path in files:
            content = (
                read_plain_file(path, dir_fd, MAX_EVALUATION_BYTES)
                if dir_fd is not None or dir_identity(folder) == identity
                else None
            )
            if content is None:
                skipped.append(skip_entry(path.name, skip_reason(path)))
                continue
            try:
                data = json.loads(content.decode("utf-8"))
            except (ValueError, RecursionError):
                data = None
            if isinstance(data, dict):
                loaded.append((path.stem, data))
            else:
                skipped.append(
                    skip_entry(path.name, "JSON の辞書ではありません")
                )
    finally:
        if dir_fd is not None:
            os.close(dir_fd)

    return loaded, skipped


def load_checked_evaluations(
    run_dir: Path, files: list[Path]
) -> tuple[list[tuple[str, dict[str, Any]]], list[str]]:
    """
    評価のファイルを読み, 形と名前の合うものだけを返す関数

    評価のタブと一覧で同じ評価を出すため, どちらもこの関数で読む

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    files: list[Path]
        evaluation_files が集めたファイル

    Returns
    ----------
    checked: list[tuple[str, dict[str, Any]]]
        ファイルの名前の順の, 評価の名前と中身
    skipped: list[str]
        出さないファイルの名前と理由
    """
    # 読めたファイルのうち, 形と名前の合うものだけ
    loaded, skipped = load_plain_evaluations(run_dir, files)
    folder = run_dir / EVALUATIONS_DIR
    checked: list[tuple[str, dict[str, Any]]] = []
    # 大文字と小文字だけが違う name は, 一覧に <name>.json が別にあれば
    # (区別する保存場所のハードリンクなど) 同じとみなさない (2 回出さないため)
    names = {path.name for path in files}
    for stem, data in loaded:
        problem = evaluation_problem(folder, stem, data)
        if problem is None and data["name"] != stem and (
            f"{data['name']}.json" in names
        ):
            problem = "中の name がファイルの名前と違います"
        if problem is None:
            checked.append((stem, data))
        else:
            skipped.append(skip_entry(f"{stem}.json", problem))

    return checked, skipped


def read_evaluations(
    run_dir: Path, notices: list[str],
    outcomes: Optional[list[PolicyOutcome]] = None
) -> list[Evaluation]:
    """
    evaluations/ の評価を読む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    notices: list[str]
        読めなかったファイルの注意を足すリスト
    outcomes: Optional[list[PolicyOutcome]] = None
        守り付きの評価の割合を評価と同じ順で足すリスト, None の場合は
        数えない

    Returns
    ----------
    evaluations: list[Evaluation]
        守る指標を先にした評価
    """
    # evaluations/ がリンクなら注意, 形と名前の合う評価だけを守る指標を先に
    evaluations: list[Evaluation] = []
    found: list[tuple[tuple[bool, str], PolicyOutcome]] = []
    if (run_dir / EVALUATIONS_DIR).is_symlink():
        notices.append(EVALUATIONS_LINK_NOTICE)
    checked, skipped = load_checked_evaluations(
        run_dir, evaluation_files(run_dir)
    )
    for _, data in checked:
        evaluation = to_evaluation(data)
        if evaluation is None:
            continue
        evaluations.append(evaluation)
        outcome = to_policy_outcome(data) if outcomes is not None else None
        if outcome is not None:
            found.append((evaluation_order(evaluation), outcome))
    notice = skipped_notice(skipped)
    if notice is not None:
        notices.append(notice)
    evaluations.sort(key=evaluation_order)

    # 守り付きの評価の割合も評価と同じ順
    if outcomes is not None:
        found.sort(key=lambda item: item[0])
        outcomes.extend(outcome for _, outcome in found)

    return evaluations


def to_sample(run_dir: Path, item: Any) -> Optional[Sample]:
    """
    見本の一覧の項目を, 画面に返す形にする関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    item: Any
        samples/index.json の 1 項目

    Returns
    ----------
    sample: Optional[Sample]
        見本, 形が違うか samples/ の中のファイルが無い場合は None
    """
    # ファイルは他のファイルと同じ確認 (.., シンボリックリンクを拒否) で
    # samples/ の中に限る
    data = dict_or_empty(item)
    name = text_or_none(data.get("name"))
    file = text_or_none(data.get("file"))
    if name is None or file is None:
        return None
    try:
        path = resolve_run_file(run_dir, f"{SAMPLES_DIR}/{file}")
    except RunNotFoundError:
        return None
    kind = data.get("kind")
    kind = kind if kind in SAMPLE_KINDS else "file"

    sample = Sample(
        name=name,
        epoch=int_or_none(data.get("epoch")),
        kind=kind,
        path=path.relative_to(run_dir).as_posix(),
        size=path.stat().st_size,
        split=text_or_none(data.get("split")),
        caption=text_or_none(data.get("caption")),
        created_at=text_or_none(data.get("created_at")),
        classes=(
            sample_classes(data.get("classes")) if kind == "mask" else None
        ),
        newer_version=data.get("newer_version") is True,
        title=text_or_none(data.get("title")),
        partial=True if data.get("partial") is True else None
    )

    return sample


def sample_classes(value: Any) -> Optional[list[SampleClass]]:
    """
    領域の見本の番号の表から, 凡例の行を取り出す関数

    Parameters
    ----------
    value: Any
        一覧の項目の classes

    Returns
    ----------
    classes: Optional[list[SampleClass]]
        番号の順の凡例の行 (形の違う行は除く). リストでなければ None
    """
    if not isinstance(value, list):
        return None
    classes = []
    for row in value:
        data = dict_or_empty(row)
        class_id = int_or_none(data.get("id"))
        color = text_or_none(data.get("color"))
        if class_id is None or color is None or not is_hex_color(color):
            continue
        classes.append(SampleClass(
            id=class_id, name=text_or_none(data.get("name")), color=color
        ))
    classes.sort(key=class_order)

    return classes


def is_hex_color(text: str) -> bool:
    """
    #rrggbb の形の色かを判定する関数

    Parameters
    ----------
    text: str
        色の文字

    Returns
    ----------
    valid: bool
        # の後に 16 進の 6 文字が続くか (画面の style にそのまま使うため)
    """
    valid = (
        len(text) == 7 and text[0] == "#"
        and all(char in "0123456789abcdefABCDEF" for char in text[1:])
    )

    return valid


def class_order(row: SampleClass) -> int:
    """
    凡例の行を並べる順を返す関数

    Parameters
    ----------
    row: SampleClass
        凡例の行

    Returns
    ----------
    order: int
        番号
    """
    order = row.id

    return order


def read_samples(run_dir: Path, notices: list[str]) -> list[Sample]:
    """
    samples/ の一覧を ML-Found の load_samples で読む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    notices: list[str]
        出せない見本の注意を足すリスト

    Returns
    ----------
    samples: list[Sample]
        一覧の見本 (書いた順). samples/ の直下の番号付きの画像は, 画像の推移で
        見るので含めない
    """
    from ml_found import load_samples
    from ml_found.experiment import read_samples_index

    samples: list[Sample] = []
    index = run_dir / SAMPLES_DIR / SAMPLES_INDEX
    if not has_samples_index(run_dir):
        return samples

    # load_samples は壊れた一覧を空として読むので, 先に一覧だけを確認
    try:
        read_samples_index(index)
        loaded = load_samples(run_dir)
    except Exception as error:
        notices.append(message_of(
            error, "samples/index.json の読み込みに失敗しました",
            f"samples/index.json を読めませんでした: {error}"
        ))
        return samples
    items = [
        item for item in loaded
        if not (isinstance(item, dict) and item.get("legacy") is True)
    ]
    for item in items:
        sample = to_sample(run_dir, item)
        if sample is not None:
            samples.append(sample)
    skipped = len(items) - len(samples)
    if skipped > 0:
        notices.append(
            f"samples/index.json の {skipped} 個の見本はファイルが無いか "
            "samples/ の外を指すので出していません。"
        )

    return samples


def weights_digest(path: Path) -> str:
    """
    重みのファイルの sha256 を求める関数

    Parameters
    ----------
    path: Path
        重みのファイル

    Returns
    ----------
    digest: str
        16 進の小文字 64 文字
    """
    from ml_found.rl import file_sha256

    return str(file_sha256(path))


# プロセスの中で共有する, 重みの sha256
DIGEST_CACHE = DigestCache()


def read_policy(run_dir: Path) -> Optional[RunPolicy]:
    """
    方策パッケージ (policy/policy.json) を ML-Found の read_policy_spec で
    読む関数

    守りを読み違えないように, バージョンと形を確かめられない方策パッケージは
    中身を出さず, 読めない理由だけを返す. 重みは sha256 を確かめるだけで
    読み込まない

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    policy: Optional[RunPolicy]
        方策パッケージ, 無い実験は None
    """
    from ml_found.rl import read_policy_spec

    policy = None
    if not has_policy(run_dir):
        return policy
    folder = run_dir / POLICY_DIR
    try:
        spec = read_policy_spec(folder)
        guards = PolicyGuards.model_validate(spec["guards"])
        observation_space = PolicySpace.model_validate(
            spec["observation_space"]
        )
        action_space = PolicySpace.model_validate(spec["action_space"])
    except Exception as error:
        policy = RunPolicy(
            path=POLICY_DIR,
            error=message_of(
                error, f"{POLICY_SPEC} の読み込みに失敗しました",
                f"{POLICY_SPEC} を読めません: {type(error).__name__}: "
                f"{error}"
            )
        )
        return policy

    # 重みは方策パッケージの中の決まったファイル (read_policy_spec が確認済み)
    weights = folder / spec["weights"]
    status: Literal["match", "mismatch", "missing"] = "missing"
    size = None
    # 確認の間に消えたか読めない重みは, 無いものとして扱い
    if is_plain_file(weights):
        try:
            size = weights.stat().st_size
            digest = DIGEST_CACHE.digest(weights, weights_digest)
        except OSError:
            size, digest = None, None
        if digest is not None:
            status = (
                "match" if digest == spec["weights_sha256"] else "mismatch"
            )
    policy = RunPolicy(
        path=POLICY_DIR,
        format_version=spec["format_version"],
        head=text_or_none(spec.get("head")),
        observation_space=observation_space,
        action_space=action_space,
        guards=guards,
        weights=spec["weights"],
        weights_sha256=spec["weights_sha256"],
        weights_status=status,
        weights_size=size,
        model_class=text_or_none(spec.get("model_class")),
        created_at=text_or_none(spec.get("created_at")),
        metadata=dict_or_empty(spec.get("metadata"))
    )

    return policy


def trajectory_refusal(info: dict[str, Any]) -> Optional[str]:
    """
    軌跡の説明から, 方策の見積もりに使えない理由を返す関数

    Parameters
    ----------
    info: dict[str, Any]
        trajectories/<名前>.json の中身

    Returns
    ----------
    reason: Optional[str]
        確率の列が無い, 行動が Discrete でない, 行動の列が action の 1 つ
        でない, のどれか. 使えれば None
    """
    # 確率の列は with_action_prob か, 無ければ列から決める (FORMAT の決まり)
    columns = info.get("columns")
    probed = info.get("with_action_prob")
    if not isinstance(probed, bool):
        probed = isinstance(columns, list) and "action_prob" in columns
    space = info.get("action_space")
    reason = None
    if not probed:
        reason = (
            "記録した方策が行動を選んだ確率の列が無いので見積もれません。"
            "確率で行動を選ぶ方策で記録した軌跡が必要です。"
        )
    elif not (
        isinstance(space, dict) and space.get("type") == "discrete"
        and is_count(space.get("n"), 1) and is_count(space.get("start"))
    ):
        # 空間の種類は, 画面に出すので型の名前でなく言葉にする
        kind = space.get("type") if isinstance(space, dict) else None
        shown = "連続の値" if kind == "box" else "不明な形"
        reason = (
            "行動を番号で選ぶ軌跡でないので見積もりません "
            f"(この軌跡の行動は{shown})。"
        )
    elif info.get("action_columns") != ["action"]:
        reason = "行動が 1 つの列でない軌跡は見積もりません。"

    return reason


def is_count(value: Any, low: Optional[int] = None) -> bool:
    """
    真偽値でない整数で, 下限以上かを判定する関数

    Parameters
    ----------
    value: Any
        判定する値
    low: Optional[int] = None
        下限, 無ければ確かめない

    Returns
    ----------
    found: bool
        整数で下限以上かどうか
    """
    found = (
        isinstance(value, int) and not isinstance(value, bool)
        and (low is None or value >= low)
    )

    return found


def read_trajectory_info(folder: Path, name: str) -> TrajectoryInfo:
    """
    軌跡の表 1 つの説明 (trajectories/<名前>.json) を読む関数

    Parameters
    ----------
    folder: Path
        trajectories/ のディレクトリ
    name: str
        軌跡の名前

    Returns
    ----------
    trajectory: TrajectoryInfo
        説明の主な項目と, 見積もりに使えない理由
    """
    from ml_found.rl import (
        MAX_TRAJECTORY_INFO_BYTES,
        TRAJECTORY_FORMAT_VERSION,
    )

    # 表がリンクか普通でないファイルなら読まない
    file = f"{TRAJECTORIES_DIR}/{name}.csv"
    if not is_plain_file(folder / f"{name}.csv"):
        trajectory = TrajectoryInfo(
            name=name, file=file, has_info=False,
            reason="シンボリックリンクか普通でないファイルの表は読みません"
        )
        return trajectory

    # バージョンが 1 以上の整数でない説明は, 説明の無い表として扱う (FORMAT)
    raw = read_plain_file(
        folder / f"{name}.json", None, MAX_TRAJECTORY_INFO_BYTES
    )
    info: Any = None
    if raw is not None:
        try:
            info = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            info = None
    if not isinstance(info, dict) or not is_count(
        info.get("format_version"), 1
    ):
        trajectory = TrajectoryInfo(
            name=name, file=file, has_info=False, reason=NO_TRAJECTORY_INFO
        )
        return trajectory

    # 知っているバージョンより新しい説明は, 読める項目だけを使って知らせる
    version = info["format_version"]
    probed = info.get("with_action_prob")
    space = info.get("action_space")
    trajectory = TrajectoryInfo(
        name=name, file=file, has_info=True, format_version=version,
        source=text_or_none(info.get("source")),
        env=text_or_none(info.get("env")),
        epoch=int_or_none(info.get("epoch")),
        description=text_or_none(info.get("description")),
        episodes=int_or_none(info.get("episodes")),
        rows=int_or_none(info.get("rows")),
        complete=(
            info.get("complete")
            if isinstance(info.get("complete"), bool) else None
        ),
        with_action_prob=probed if isinstance(probed, bool) else None,
        action_space=space if isinstance(space, dict) else None,
        reason=trajectory_refusal(info),
        notice=(
            f"説明のバージョン {version} は知っているバージョン "
            f"{TRAJECTORY_FORMAT_VERSION} より新しい形の出力なので、"
            "一部が正しく表示されない場合があります。"
            if version > TRAJECTORY_FORMAT_VERSION else None
        )
    )

    return trajectory


def read_trajectories(run_dir: Path) -> list[TrajectoryInfo]:
    """
    trajectories/ の軌跡の表を名前の順に並べる関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    trajectories: list[TrajectoryInfo]
        名前の決まりに合う表 (一時ファイルを除く *.csv). trajectories/ が
        無いか, リンクなら空
    """
    folder = run_dir / TRAJECTORIES_DIR
    trajectories: list[TrajectoryInfo] = []
    if not is_plain_dir(folder):
        return trajectories
    for path in sorted(folder.glob("*.csv")):
        name = path.name[:-len(".csv")]
        if not EVALUATION_NAME.fullmatch(name):
            continue
        if path.is_dir() and not path.is_symlink():
            continue
        trajectories.append(read_trajectory_info(folder, name))

    return trajectories


def read_results(
    run_dir: Path, project: Project, store: ProjectStore
) -> RunResults:
    """
    実験の任意のファイル (task.yaml, evaluations/, samples/) を読む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    project: Project
        実験のプロジェクト
    store: ProjectStore
        登録したプロジェクト (元にした実験を探すため)

    Returns
    ----------
    results: RunResults
        何の実験か, 評価, 見本, 方策パッケージ, 守り付きの評価の割合.
        無い実験は空 (ML-Found を読み込まない)
    """
    # 問題の言葉 (見出しと要点. 評価の無い実験も見出しは出す)
    problem = read_run_problem(run_dir)
    # 問題の設定に合う指標の意味の文 (学習曲線は評価の無い実験にもある)
    notes = metric_notes(problem) if problem is not None else {}

    # evaluations/ がリンクなだけの実験も, 評価の無い実験と見分けられる注意
    notices: list[str] = []
    if not has_results(run_dir):
        results = RunResults(
            notices=(
                [EVALUATIONS_LINK_NOTICE]
                if (run_dir / EVALUATIONS_DIR).is_symlink() else []
            ),
            verdict=model_verdict(unknown(NOT_RECORDED)),
            brief=safe_brief(problem, []),
            metric_notes=notes
        )
        return results

    # 持つ実験だけ ML-Found (と PyTorch) を読み込み. 読み込めない環境は注意
    try:
        import_ml_found()
    except Exception as error:
        results = RunResults(notices=[message_of(
            error, "ML-Found の読み込みに失敗しました",
            "ML-Found を読み込めないので、task.yaml、evaluations/、samples/、"
            "policy/、trajectories/ を出せません: "
            f"{type(error).__name__}: {error}"
        )], verdict=model_verdict(unknown(UNREADABLE)), metric_notes=notes)
        return results

    outcomes: list[PolicyOutcome] = []
    evaluations = read_evaluations(run_dir, notices, outcomes)
    # 番号に変えて学習した実験のクラスは, データに書いてある値で出す
    written, evaluations, note = written_run(run_dir, problem, evaluations)
    unit = read_value_unit(run_dir, evaluations)
    verdict = with_chain(
        with_card_notes(
            safe_verdict(run_dir, evaluations, written), written, evaluations
        ), run_dir, problem
    )
    composed = is_composed(evaluations)
    results = RunResults(
        task=read_task(run_dir, project, store, notices),
        evaluations=evaluations,
        samples=read_samples(run_dir, notices),
        policy=read_policy(run_dir),
        policy_outcomes=outcomes,
        trajectories=read_trajectories(run_dir),
        notices=notices,
        verdict=verdict,
        unfinished=unfinished_of(run_dir, verdict),
        composed=composed,
        composed_on_data=composed and learns_from_data(run_dir),
        brief=safe_brief(
            written, evaluations, None if unit is None else unit.name
        ),
        class_note=note,
        metric_notes=notes
    )

    return results


def safe_brief(
    problem: Optional[dict[str, Any]], evaluations: list[Evaluation],
    unit: Optional[str] = None
) -> Optional[RunBrief]:
    """
    問題の言葉の見出しと要点を作り, 予期しないエラーでは出さない関数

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
        見出しと要点 (作れなければ None. 補助の情報なので画面を止めない)
    """
    try:
        brief = run_brief(problem, evaluations, unit)
    except Exception as error:
        log_caught(error, "実験の要点を作れません")
        brief = None

    return brief


def model_verdict(verdict: QuestVerdict) -> Verdict:
    """
    ML-Quest の判定を, 応答の型 (Verdict) に写す関数

    Parameters
    ----------
    verdict: QuestVerdict
        ml_quest.verdict の判定

    Returns
    ----------
    model: Verdict
        同じ項目を持つ応答の判定. 判定に使う評価を記録していないために
        判定できないときは recorded を False にする (一覧が灰のバッジを
        出さないため. 理由 (reason) は ML-Quest の定数と比べる)
    """
    recorded = not (
        verdict.level == "unknown" and verdict.reason == NOT_RECORDED
    )
    model = Verdict(**verdict.to_dict(), recorded=recorded)

    return model


def unfinished_of(run_dir: Path, verdict: Verdict) -> Optional[Unfinished]:
    """
    判定が緑でない理由が, 比べ終えていないことなら, 何が残っているかを返す
    関数

    ML-Quest は, 比べた分では上回っていても, 比べ終えていないものがあれば黄に
    する. 差がはっきりしない黄と同じ色なので, 画面が次に勧めることを分けられる
    ようにする

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    verdict: Verdict
        判定 (段をつないだ判定を並べた後のもの)

    Returns
    ----------
    unfinished: Optional[Unfinished]
        できていない評価の記録があれば evaluations (読めない記録も),
        問題の設定で答えた損得で数えていなければ payoff, 損得を列の名前で書いた
        課題で, 予測を使わずに決める場合と比べていなければ no_prediction, 今の
        やり方と比べていなければ current. どれでもないか, 見出しが段をつないだ
        判定なら None (見出しの色はこの段の比べ残しでは決まらないため)
    """
    if verdict.chain is not None and verdict.chain.level is not None:
        return None
    unfinished: Optional[Unfinished] = None
    if has_missing_record(run_dir):
        unfinished = "evaluations"
    elif verdict.title == UNCOUNTED_TITLE:
        unfinished = "payoff"
    elif verdict.title == PLAIN_TITLE:
        unfinished = "no_prediction"
    elif UNTESTED_UNCLEAR in (verdict.text or ""):
        unfinished = "current"

    return unfinished


def is_composed(evaluations: list[Evaluation]) -> bool:
    """
    式を組み立てて学習したか計算した実験かを, 評価の表から判定する関数

    Parameters
    ----------
    evaluations: list[Evaluation]
        実験の評価

    Returns
    ----------
    composed: bool
        ML-Found が式ごとの値を書いた表 (evaluations/terms.json) か, 計算だけ
        の実験の式を書いた表 (evaluations/calculated.json) があれば True. 同じ
        名前の別の表と見分けるために, 列の名前も見る
    """
    columns = {TERMS_NAME: TERMS_COLUMNS, CALCULATED_NAME: CALCULATED_COLUMNS}
    composed = any(
        columns[item.name] <= set(item.columns)
        for item in evaluations if item.name in columns
    )

    return composed


def learns_from_data(run_dir: Path) -> bool:
    """
    式を組み立てた実験が, 学習用のデータでモデルを学習したかを返す関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    learned: bool
        config.yaml にデータの項目があり, 式で使うモデルがあれば True.
        config.yaml を読めなければ False
    """
    try:
        config = load_yaml(run_dir / "config.yaml")
    except Exception:
        return False
    compose = config.get("compose")
    learned = bool(config.get("data")) and isinstance(
        compose, dict
    ) and bool(compose.get("models"))

    return learned


def with_card_notes(
    verdict: Verdict, problem: Optional[dict[str, Any]],
    evaluations: list[Evaluation]
) -> Verdict:
    """
    判定のカードに添える文 (段の添え書きと, 見逃しと空振りの数) を足す関数

    Parameters
    ----------
    verdict: Verdict
        判定
    problem: Optional[dict[str, Any]]
        実験にコピーした問題の設定 (無ければ None)
    evaluations: list[Evaluation]
        実験の評価

    Returns
    ----------
    noted: Verdict
        判定できた判定なら, 前の段からつないだ入力を持つ段に part_note を,
        損の差で判定した実験に outcomes (同じ分割の見逃しと空振りの数) を
        足したもの. 判定できないときはそのまま (添える判定が無いため)
    """
    if verdict.level == "unknown":
        return verdict
    update: dict[str, Any] = {}
    note = part_note(problem)
    if note:
        update["part_note"] = note
    if verdict.measure == "decision":
        line = decision_outcomes(problem, evaluations, verdict.split)
        if line:
            update["outcomes"] = line
    noted = verdict.model_copy(update=update) if update else verdict

    return noted


def with_chain(
    verdict: Verdict, run_dir: Path, problem: Optional[dict[str, Any]]
) -> Verdict:
    """
    判定に, 推論の段階が数えた段をつないだ判定を並べる関数

    Parameters
    ----------
    verdict: Verdict
        判定
    run_dir: Path
        実験のディレクトリ
    problem: Optional[dict[str, Any]]
        実験にコピーした問題の設定 (無ければ None)

    Returns
    ----------
    found: Verdict
        段に分けた問題の最後の段の実験なら, chain を足した判定. 他は
        そのまま (この段の判定が灰でも足す. 段をつないだ判定は別に数えた
        もののため). コピーがあれば, 画面は段をつないだ判定を見出しにし,
        この段だけの判定を下に並べるので, part_note を見出しの判定との
        違いを伝える文にする (この段の判定が灰なら, 良く出ることを言わない
        文)
    """
    chain = chain_verdict(run_dir, problem)
    if chain is None:
        return verdict
    update: dict[str, Any] = {"chain": chain}
    if chain.level is not None:
        update["part_note"] = (
            CHAIN_PART_NOTE_UNKNOWN if verdict.level == "unknown"
            else CHAIN_PART_NOTE
        )
    found = verdict.model_copy(update=update)

    return found


def safe_verdict(
    run_dir: Path, evaluations: list[Evaluation],
    problem: Optional[dict[str, Any]] = None
) -> Verdict:
    """
    評価から判定し, 予期しないエラーでは判定できないにする関数

    判定は補助の情報なので, どんなエラーでも実験の画面と進捗の応答を止めず,
    警告のログだけに残す

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ (読めなかった評価のファイルも見るため)
    evaluations: list[Evaluation]
        実験の評価
    problem: Optional[dict[str, Any]] = None
        実験にコピーした問題の設定 (比べる相手を行動の言葉で書くためと,
        判定の文で数える単位を決めるため. 無ければ None で, 行で数える)

    Returns
    ----------
    verdict: Verdict
        判定. エラーなら「評価を読めませんでした」の判定できない
    """
    try:
        # 一覧の判定 (read_verdict) と同じく, できていない評価の記録があれば
        # 読めなくても緑にせず, 今のやり方を答えたのに比べた記録の無い実験は,
        # 比べていないものとして判定
        words = problem_words(problem) if problem is not None else None
        folder = run_dir / EVALUATIONS_DIR
        files = verdict_file_paths(folder, every=True)
        noted = note_missing(
            named_evaluations(evaluations, words), folder, files
        )
        noted = note_silent_current(
            noted, problem, {path.stem for path in files}
        )
        verdict = model_verdict(verdict_of(noted, count_unit(problem)))
    except Exception as error:
        log_caught(error, "実験の判定を求められません")
        verdict = model_verdict(unknown(UNREADABLE))

    return verdict


class SampleCloudError(Exception):
    pass


def parse_ascii_ply(text: str) -> tuple[int, list[list[float]]]:
    """
    ascii の PLY の頂点の座標を, 間引いて読む関数

    Parameters
    ----------
    text: str
        PLY のファイルの中身

    Returns
    ----------
    cloud: tuple[int, list[list[float]]]
        頂点の数と, 間引いた (MAX_CLOUD_POINTS まで) x, y, z の並び
        (数でない値を持つ点は除く)

    Raises
    ----------
    SampleCloudError
        ascii の PLY でない場合, 頂点の要素が先頭に無い場合, x, y, z の
        どれかが無い場合, 読める点が無い場合
    """
    # 頭の部分 (形式, 頂点の数, 頂点の性質の名前)
    lines = text.splitlines()
    if not lines or lines[0].strip() != "ply":
        raise SampleCloudError("PLY のファイルではありません。")
    form = ""
    vertices = -1
    in_vertex = False
    properties: list[str] = []
    header_end = -1
    for index, line in enumerate(lines[1:], start=1):
        words = line.split()
        if not words:
            continue
        if words[0] == "format":
            form = words[1] if len(words) > 1 else ""
        elif words[0] == "element":
            in_vertex = len(words) > 2 and words[1] == "vertex"
            if in_vertex:
                vertices = int(words[2]) if words[2].isdigit() else -1
            elif vertices < 0:
                raise SampleCloudError("頂点の要素が先頭にありません。")
        elif words[0] == "property" and in_vertex:
            properties.append(words[-1])
        elif words[0] == "end_header":
            header_end = index
            break
    if form != "ascii" or header_end < 0:
        raise SampleCloudError("ascii の PLY ではありません。")
    if vertices <= 0 or not {"x", "y", "z"} <= set(properties):
        raise SampleCloudError("頂点の x、y、z がありません。")

    # 決まった間隔で間引いた頂点 (頂点の要素は先頭にある前提)
    columns = [properties.index(axis) for axis in ("x", "y", "z")]
    step = max(1, -(-vertices // MAX_CLOUD_POINTS))
    points = []
    for index in range(0, vertices, step):
        position = header_end + 1 + index
        if position >= len(lines):
            break
        words = lines[position].split()
        try:
            point = [float(words[column]) for column in columns]
        except (IndexError, ValueError):
            continue
        if all(math.isfinite(value) for value in point):
            points.append(point)
    if not points:
        raise SampleCloudError("読める頂点がありません。")
    cloud = (vertices, points)

    return cloud


def find_cloud_item(run_dir: Path, relative: str) -> dict[str, Any]:
    """
    見本の一覧から, パスの合う点群の見本の項目を探す関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    relative: str
        実験のディレクトリからの相対パス (samples/<名前>/epoch_0005.ply)

    Returns
    ----------
    item: dict[str, Any]
        load_samples が返した項目 (convention と newer_version を持つ)

    Raises
    ----------
    RunNotFoundError
        一覧が無いか読めない場合と, パスの合う点群の見本が無い場合
    """
    from ml_found import load_samples

    if not has_samples_index(run_dir):
        raise RunNotFoundError(
            "見本の一覧 samples/index.json が見つかりません。"
        )
    for loaded in load_samples(run_dir):
        data = dict_or_empty(loaded)
        file = text_or_none(data.get("file"))
        if (
            data.get("legacy") is not True
            and data.get("kind") == "point_cloud"
            and f"{SAMPLES_DIR}/{file}" == relative
        ):
            return data
    raise RunNotFoundError(f"点群の見本 {relative} が見つかりません。")


def read_sample_cloud(run_dir: Path, relative: str) -> SampleCloud:
    """
    点群の見本の点を, ファイルのままの座標と元の座標で返す関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    relative: str
        見本の一覧の点群の見本の, 実験のディレクトリからの相対パス

    Returns
    ----------
    cloud: SampleCloud
        間引いた点と, ML-Found の original_coordinates で値の決まりから
        戻した元の座標と単位

    Raises
    ----------
    RunNotFoundError
        一覧に無い見本と, samples/ の外かファイルの無い見本の場合
    SampleCloudError
        大きすぎるか, 読めない形の PLY の場合
    """
    # ML-Found は 1 つのスレッドから読み込み (初めて使う場合)
    import_ml_found()
    from ml_found import original_coordinates

    # 一覧の点群の見本だけを, 他のファイルと同じ確認で読む
    item = find_cloud_item(run_dir, relative)
    path = resolve_run_file(run_dir, relative)
    size = path.stat().st_size
    if size > MAX_CLOUD_BYTES:
        raise SampleCloudError(
            f"点群のファイルが大きすぎます ({size} バイト、上限は "
            f"{MAX_CLOUD_BYTES} バイト)。"
        )
    text = path.read_bytes().decode("utf-8", errors="replace")
    vertices, points = parse_ascii_ply(text)

    # 値の決まりの単位と, 正規化 (scale か shift) を戻した元の座標.
    # 新しいバージョンの一覧の項目は値の決まりを読まない
    convention = item.get("convention")
    given = dict_or_empty(convention)
    units = text_or_none(given.get("units"))
    original = None
    reason = None
    if item.get("newer_version") is True:
        reason = (
            "見本の一覧 (samples/index.json) のバージョンがこの画面の"
            "知っているバージョンより新しいので、値の決まりを読まず、"
            "元の座標に戻せません。ファイルのままの座標で出します。"
        )
    elif "scale" in given or "shift" in given:
        try:
            original = original_coordinates(points, convention).tolist()
        except ValueError as error:
            reason = f"元の座標に戻せません: {error}"

    # 戻せない場合はファイルのまま (正規化した) 座標なので, 単位を付けない
    if reason is not None:
        units = None
    cloud = SampleCloud(
        vertices=vertices, points=points, original=original, units=units,
        reason=reason
    )

    return cloud


def read_verdict(run_dir: Path) -> Verdict:
    """
    実験の判定の数の評価 (evaluations/trivial_<分割>.json) だけを読んで
    結果の良し悪しを判定する関数

    読み方と判定は ml_quest.verdict_files の read_verdict が行う. 判定は補助の
    情報なので, 予期しないエラーでも実験の画面と進捗の応答を止めず, 警告の
    ログだけに残す

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    verdict: Verdict
        判定. 評価を読めなければ判定できない
    """
    try:
        verdict = model_verdict(read_quest_verdict(run_dir))
    except Exception as error:
        log_caught(error, "実験の判定を求められません")
        verdict = model_verdict(unknown(UNREADABLE))

    return verdict


def heading_verdict(
    run_dir: Path, cache: Optional[ChainCache] = None
) -> Verdict:
    """
    実験の判定のカードの見出しと同じ判定を返す関数 (実験の一覧と進捗の
    次にすることの赤が使う)

    画面のカードと同じく, 段に分けた問題の最後の段の実験で, 推論の段階が
    数えた段をつないだ判定のコピー (色とラベル) があれば, その判定にする.
    一覧で見た色と, 開いたカードの見出しの色を食い違わせないため

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    cache: Optional[ChainCache] = None
        1 回の応答の間, 推論の段階の結果と元の問題の設定を使い回す入れ物
        (None なら毎回読む)

    Returns
    ----------
    verdict: Verdict
        コピーがあれば, level をコピーの色, title をコピーのラベルにし,
        この段だけの判定の文と数を除いた判定 (reason は灰のときだけ
        コピーの理由の文). columns は残す (画面は判定として出さず,
        問題の設定で選んだ指標を評価の列の先頭に並べるのに使うため).
        無ければこの段だけの判定 (read_verdict).
        推論の段階の結果を読むのは最後の段の実験だけ (chain_verdict が
        他の実験では結果を読まずに None を返す)
    """
    verdict = read_verdict(run_dir)
    chain = chain_verdict(run_dir, read_run_problem(run_dir), cache=cache)
    if chain is None or chain.level is None or not chain.label:
        return verdict
    verdict = verdict.model_copy(update={
        "level": chain.level, "title": chain.label, "text": None,
        "chance": None, "split": None, "rows": None, "p_value": None,
        "recorded": True,
        "reason": chain.reason if chain.level == "unknown" else None,
    })

    return verdict

