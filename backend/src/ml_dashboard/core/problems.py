"""
ML-Pathfinder の保存場所の問題の設定から, 書き出した学習のプロジェクトの
場所と, 学習で監視する指標と向きを読む

書き出したプロジェクトの一覧は ML-Quest に依らずに出すので, 記録の
`project.path` と名前だけを読む. 知らない新しいバージョンは読まずに理由を返す.
監視する指標と向きは, ML-Quest の受け渡し (`handoff`) から
受け取る (値の求め方は ML-Quest の約束のため)
"""

import threading
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import ml_quest
import yaml

from ml_dashboard.core.models import (
    ProblemProject,
    ProblemTraining,
    ProblemTrainings,
    RecordedProject,
    RecordedProjects,
)
from ml_dashboard.core.parts import (
    CURRENT_PART,
    PartError,
    part_names,
    scoped,
)
from ml_dashboard.core.projects import is_project_dir
from ml_dashboard.unexpected import message_of

# 問題の設定のファイルの名前 (problems/<識別子>/problem.yaml)
PROBLEM_FILE = "problem.yaml"

# 読める問題の設定の最も新しいバージョン (ML-Quest の FORMAT_VERSION)
PROBLEM_VERSION = 3

# 全ての段の記録の場所の対応をキャッシュする保存場所の数の上限
MAX_PLACE_CACHES = 16

# 更新か変更の時刻が今にこれより近いファイルがあればキャッシュしない時間
# (ナノ秒). タイムスタンプの精度の範囲で続けて書き換えると, 識別情報が
# 変わらないため
RACY_NS = 2_000_000_000

# 保存場所ごとの, 問題の設定のファイルの識別情報と, 全ての段の記録の場所の
# 対応 (古い順)
PLACE_CACHE: OrderedDict[
    str,
    tuple[
        tuple[tuple[str, int, int, int, int], ...],
        dict[str, tuple[str, Optional[str]]]
    ]
] = OrderedDict()

# PLACE_CACHE を読み書きするときのロック
PLACE_LOCK = threading.Lock()


def modified_at(path: Path) -> Optional[str]:
    """
    ファイルの更新時刻を ISO 8601 の文字にする関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    stamp: Optional[str]
        手元のタイムゾーンの更新時刻 (読めなければ None)
    """
    # 一覧の並べ替えと表示の時刻 (ML-Fathom の一覧と同じ)
    try:
        moment = datetime.fromtimestamp(path.stat().st_mtime)
    except OSError:
        stamp = None
        return stamp
    stamp = moment.astimezone().isoformat(timespec="seconds")

    return stamp


def load_problem(path: Path) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """
    問題の設定を, 段を選ぶ前の形で読む関数

    Parameters
    ----------
    path: Path
        problem.yaml

    Returns
    ----------
    problem: Optional[dict[str, Any]]
        問題の設定 (読めないもの, 問題の設定でないものは None)
    skipped: Optional[str]
        知らない新しいバージョンで読まなかった理由 (無ければ None)
    """
    # 読めないファイルと問題の設定でないものは黙って除く (プロジェクトの
    # 記録ではないため)
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return None, None
    if not isinstance(loaded, dict):
        return None, None
    version = loaded.get("format_version")
    if not isinstance(version, int) or isinstance(version, bool):
        return None, None

    # 知らない新しいバージョンは読み違えないように読まず, 理由を返す
    if version > PROBLEM_VERSION:
        # 問題は名前 (無ければフォルダの名前) で示す. パスは読みにくいため
        name = loaded.get("name")
        label = name if isinstance(name, str) and name else path.parent.name
        skipped = (
            f"「{label}」は新しいバージョンのアプリで作った問題"
            "なので読めません。学習・評価の段階のアプリを更新してください。"
        )
        return None, skipped
    problem: dict[str, Any] = loaded

    return problem, None


def record_of(
    problem: dict[str, Any], path: Path, part: Optional[str]
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """
    問題の設定の, 段の名前で選んだ段の名前とプロジェクトの記録を取り出す
    関数

    Parameters
    ----------
    problem: dict[str, Any]
        段を選ぶ前の問題の設定
    path: Path
        problem.yaml (名前が無いときの識別子に使う)
    part: Optional[str]
        段の名前 (段が 1 つの問題では見ない)

    Returns
    ----------
    record: Optional[dict[str, Any]]
        name と project_path (記録の無いものは None)
    skipped: Optional[str]
        段を選べない理由 (無ければ None)
    """
    # 段に分けた問題は, 選んだ段の記録 (選べなければ理由)
    record = None
    try:
        problem = scoped(problem, part)
    except PartError as error:
        return record, str(error)

    # 記録は絶対パスの文字だけ (ML-Quest の handoff と同じ)
    project = problem.get("project")
    value = project.get("path") if isinstance(project, dict) else None
    if not isinstance(value, str) or not Path(value).is_absolute():
        return record, None
    name = problem.get("name")
    record = {
        "name": name if isinstance(name, str) else path.parent.name,
        "project_path": value
    }

    return record, None


def read_record(path: Path) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """
    問題の設定を読み, 名前とプロジェクトの記録を取り出す関数

    Parameters
    ----------
    path: Path
        problem.yaml

    Returns
    ----------
    record: Optional[dict[str, Any]]
        name と project_path (記録の無いもの, 読めないものは None)
    skipped: Optional[str]
        知らない新しいバージョンか, 段を選べないので読まなかった理由
        (無ければ None)
    """
    # 段に分けた問題は, リクエストで選んだ段の記録
    problem, skipped = load_problem(path)
    if problem is None:
        return None, skipped
    record, skipped = record_of(problem, path, CURRENT_PART.get())

    return record, skipped


def part_records(
    path: Path, every_part: bool = False
) -> list[tuple[dict[str, Any], Optional[str]]]:
    """
    問題の設定の, 引き当てに使う記録を段ごとに取り出す関数

    リクエストで段を選んでいればその段の記録だけ. 選んでいなければ, 段に
    分けた問題は全ての段の記録

    Parameters
    ----------
    path: Path
        problem.yaml
    every_part: bool
        真のときは, リクエストで選んだ段によらず全ての段の記録を返す

    Returns
    ----------
    records: list[tuple[dict[str, Any], Optional[str]]]
        記録 (name と project_path) と段の名前 (段に分けた問題でなければ
        None) の組. 段の順
    """
    # 段を選んだ要求と段が 1 つの問題は read_record と同じ 1 件
    problem, _ = load_problem(path)
    if problem is None:
        return []
    selected = None if every_part else CURRENT_PART.get()
    names = part_names(problem)
    chosen = [selected] if selected is not None or not names else [
        name for name in names if name is not None
    ]
    records = []
    for part in chosen:
        record, _ = record_of(problem, path, part)
        if record is not None:
            records.append((record, part if names else None))

    return records


def updated_of(project: RecordedProject | ProblemTraining) -> str:
    """
    一覧の 1 件の更新時刻を, 並べ替えの鍵にする関数

    Parameters
    ----------
    project: RecordedProject | ProblemTraining
        一覧の 1 件

    Returns
    ----------
    key: str
        更新時刻の文字 (無ければ空)
    """
    # 時刻の無いものは後ろ
    key = project.updated_at or ""

    return key


def recorded_projects(root: Path, registered: set[str]) -> RecordedProjects:
    """
    問題の設定に記録された, 登録していない学習のプロジェクトを集める関数

    Parameters
    ----------
    root: Path
        ML-Pathfinder の保存場所の problems
    registered: set[str]
        登録したプロジェクトのディレクトリ

    Returns
    ----------
    result: RecordedProjects
        今もあり, default の config を持ち, 登録していないプロジェクト
        (同じ場所は更新の新しい問題の設定の 1 件), 読まなかった理由,
        保存場所を読めない理由
    """
    # problems/<識別子>/problem.yaml (保存場所が無ければ空)
    files, error = problem_files(root)

    # 記録の場所をたどった先が, 今ある登録していないプロジェクトのもの
    found: list[RecordedProject] = []
    skipped: list[str] = []
    for file in files:
        record, reason = read_record(file)
        if reason is not None:
            skipped.append(reason)
        if record is None:
            continue
        try:
            place = Path(record["project_path"]).resolve()
            usable = place.is_dir() and is_project_dir(place)
        except (OSError, RuntimeError):
            continue
        if not usable or str(place) in registered:
            continue
        found.append(RecordedProject(
            path=str(place), name=place.name, problem=record["name"],
            problem_path=str(file), updated_at=modified_at(file)
        ))

    # 新しい順にし, 同じ場所は最初の 1 件だけ
    found.sort(key=updated_of, reverse=True)
    seen: set[str] = set()
    projects: list[RecordedProject] = []
    for project in found:
        if project.path not in seen:
            seen.add(project.path)
            projects.append(project)
    result = RecordedProjects(
        root=str(root), projects=projects, skipped=skipped, error=error
    )

    return result


def unrecorded_problem(path: Path) -> tuple[str, str]:
    """
    プロジェクトの記録を読めなかった問題の設定の名前と理由を決める関数

    Parameters
    ----------
    path: Path
        problem.yaml

    Returns
    ----------
    name: str
        問題の設定の名前 (読めないか書いていなければディレクトリの名前)
    reason: str
        読めない (壊れた, 問題の設定でない) か, 記録が無いかの理由
    """
    # 読めないものと記録の無いものとで, 次の一手が違うため分ける
    name = path.parent.name
    try:
        problem = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        reason = (
            f"「{name}」の問題の設定を読めません (ファイルが壊れています)。"
            "問題の設定の段階で作り直してください。"
        )
        return name, reason
    if not isinstance(problem, dict):
        reason = (
            f"「{name}」は問題の設定の形ではありません。"
            "問題の設定の段階で作り直してください。"
        )
        return name, reason
    title = problem.get("name")
    if isinstance(title, str) and title:
        name = title
    version = problem.get("format_version")
    if not isinstance(version, int) or isinstance(version, bool):
        reason = (
            f"「{name}」は問題の設定の形ではありません。"
            "問題の設定の段階で作り直してください。"
        )
        return name, reason
    reason = (
        "学習のプロジェクトの記録がありません。問題の設定の段階で"
        "学習のプロジェクトを書き出してください。"
    )

    return name, reason


def is_folder_name(problem_id: str) -> bool:
    """
    識別子が, ディレクトリの名前 1 つだけかを判定する関数

    Parameters
    ----------
    problem_id: str
        外から受け取った問題の識別子

    Returns
    ----------
    single: bool
        保存場所の外を指さない名前なら True
    """
    single = problem_id not in ("", ".", "..") and not any(
        mark in problem_id for mark in ("/", "\\", "\0")
    )

    return single


def stored_problem(root: Path, problem_id: str) -> Optional[Path]:
    """
    識別子から, 保存場所の問題の設定のファイルを求める関数

    Parameters
    ----------
    root: Path
        ML-Pathfinder の保存場所の problems
    problem_id: str
        外から受け取った問題の識別子

    Returns
    ----------
    path: Optional[Path]
        problem.yaml (無いか, 保存場所の外を指す場合は None)
    """
    # 保存場所の外を指すリンクも読まない (一覧と違い, 外から識別子を
    # 受け取るため)
    if not is_folder_name(problem_id):
        return None
    folder = root / problem_id
    path = folder / PROBLEM_FILE
    try:
        inside = folder.resolve().parent == root.resolve()
        if not inside or not path.is_file():
            return None
    except (OSError, RuntimeError):
        return None

    return path


def problem_project(
    root: Path, problem_id: str, registered: dict[str, str]
) -> Optional[ProblemProject]:
    """
    識別子の問題の設定 1 件を読み, 記録した学習のプロジェクトと対応させる
    関数

    Parameters
    ----------
    root: Path
        ML-Pathfinder の保存場所の problems
    problem_id: str
        問題の設定の識別子 (problems の直下のディレクトリの名前)
    registered: dict[str, str]
        登録したプロジェクトのディレクトリから登録の ID への対応

    Returns
    ----------
    result: Optional[ProblemProject]
        問題の設定と記録したプロジェクトの対応, 開けない理由 (保存場所に
        無い識別子は None)
    """
    # 保存場所に無い識別子
    result = None
    path = stored_problem(root, problem_id)
    if path is None:
        return result

    # 記録の無いもの, 読めないもの, 新しいバージョンは理由だけを返す
    record, skipped = read_record(path)
    if record is None:
        name, reason = unrecorded_problem(path)
        result = ProblemProject(
            id=problem_id, problem=name, problem_path=str(path),
            reason=skipped or reason
        )
        return result

    # 記録の場所が今あり, ML-Found のプロジェクトのときだけ開ける
    name = record["name"]
    try:
        place = Path(record["project_path"]).resolve()
        usable = place.is_dir() and is_project_dir(place)
    except (OSError, RuntimeError):
        place, usable = Path(record["project_path"]), False
    if not usable:
        result = ProblemProject(
            id=problem_id, problem=name, problem_path=str(path),
            reason=(
                "記録した学習のプロジェクトが無いか、学習の設定ファイルが"
                "ありません (問題の設定の段階で書き出し直してください)。"
            )
        )
        return result
    result = ProblemProject(
        id=problem_id, problem=name, problem_path=str(path),
        project_path=str(place), project_id=registered.get(str(place))
    )

    return result


def problem_files(root: Path) -> tuple[list[Path], Optional[str]]:
    """
    保存場所の problems の下の問題の設定のファイルを集める関数

    Parameters
    ----------
    root: Path
        ML-Pathfinder の保存場所の problems

    Returns
    ----------
    files: list[Path]
        problems/<識別子>/problem.yaml (保存場所が無ければ空)
    error: Optional[str]
        保存場所を読めない理由 (読めれば None)
    """
    # 識別子の順. 保存場所が無いのは問題の設定がまだ無いだけ
    files: list[Path] = []
    error = None
    try:
        if root.is_dir():
            files = [
                child / PROBLEM_FILE for child in sorted(root.iterdir())
                if (child / PROBLEM_FILE).is_file()
            ]
    except OSError as failure:
        error = f"{root} を読めません: {failure}"

    return files, error


def resolved_path(value: str) -> str:
    """
    記録の場所を, ホームを展開してリンクを辿った場所にする関数

    Parameters
    ----------
    value: str
        記録の場所

    Returns
    ----------
    path: str
        辿った場所 (辿れなければ書いたまま)
    """
    # 登録したプロジェクトの場所 (expanduser と resolve) と同じ形
    try:
        path = str(Path(value).expanduser().resolve())
    except (OSError, RuntimeError):
        path = value

    return path


def training_of(path: Path) -> ProblemTraining:
    """
    問題の設定 1 件の, 学習で監視する指標と向きを ML-Quest で求める関数

    Parameters
    ----------
    path: Path
        problem.yaml

    Returns
    ----------
    training: ProblemTraining
        監視する指標と向き. 渡せない場合は理由 (読めない, 渡せる答えが
        そろっていない, 学習しない距離に基づく異常スコア, 監視する指標を
        学習のコードが決める問題など)
    """
    # 読み方, バージョンの移し方, 渡せるかの確認は ML-Quest に任せる. 読めない
    # 場合の名前はディレクトリの名前
    updated_at = modified_at(path)
    try:
        problem = ml_quest.load_problem(path)
    except Exception:
        training = ProblemTraining(
            problem=path.parent.name, problem_path=str(path),
            reason=(
                "問題の設定を読めません (ファイルが壊れているか、新しい"
                "バージョンのアプリで作った問題です)。問題の設定の段階で"
                "確認してください。"
            ),
            updated_at=updated_at
        )
        return training
    name = problem.get("name") if isinstance(problem, dict) else None
    title = name if isinstance(name, str) and name else path.parent.name
    try:
        # 段に分けた問題は, リクエストで選んだ段だけを持つ問題の設定に
        problem = scoped(problem, CURRENT_PART.get())
        stages = ml_quest.handoff(problem)
    except Exception as error:
        training = ProblemTraining(
            problem=title, problem_path=str(path),
            reason=message_of(
                error, "後続の段階に渡す処理に失敗しました",
                f"後続の段階に渡せません: {error}"
            ),
            updated_at=updated_at
        )
        return training

    # 記録したプロジェクトの場所 (記録が無ければ None). 登録したプロジェクト
    # と同じく, リンクを辿った場所にして比べられるようにする
    project = stages.get("project") if isinstance(stages, dict) else None
    recorded = project.get("path") if isinstance(project, dict) else None
    project_path = resolved_path(recorded) if isinstance(
        recorded, str
    ) else None

    # 値が None なのは, 学習しない問題の設定 (異常の検知の距離に基づく異常
    # スコア), 学習のコードを自分で用意する問題の設定 (合うテンプレートが無い),
    # 監視
    # する指標を書き出した学習のコードが決める問題の設定 (書いた式から組み立
    # てる課題など).
    # 選べなくなった作り方の答えが残った古い問題は, 上の handoff が止める
    values = stages.get("training") if isinstance(stages, dict) else None
    monitor = values.get("monitor") if isinstance(values, dict) else None
    mode = values.get("mode") if isinstance(values, dict) else None
    form = stages.get("form") if isinstance(stages, dict) else None
    own = isinstance(form, dict) and form.get("own") is True
    kind = values.get("target_kind") if isinstance(values, dict) else None
    if monitor is None:
        reason = (
            "学習のコードを自分で用意する問題なので、監視する指標は自分の"
            "コードで決めます。" if own else
            "学習しない (距離に基づく異常スコア) 問題なので、"
            "監視する指標がありません。" if kind == "anomaly" else
            "監視する指標は、書き出した学習のコードが決めます。指標の欄は、空の"
            "ままで学習できます。"
        )
        training = ProblemTraining(
            problem=title, problem_path=str(path), project_path=project_path,
            reason=reason, updated_at=updated_at
        )
        return training
    if not isinstance(monitor, str) or mode not in ("min", "max"):
        training = ProblemTraining(
            problem=title, problem_path=str(path), project_path=project_path,
            reason=(
                "監視する指標か、良くなる向き (小さいほど良いか、大きいほど"
                "良いか) を読めません。問題の設定の段階で選び直してください。"
                "直らなければ、学習・評価の段階のアプリを更新してください。"
            ),
            updated_at=updated_at
        )
        return training
    training = ProblemTraining(
        problem=title, problem_path=str(path), project_path=project_path,
        monitor=monitor, mode=mode, updated_at=updated_at
    )

    return training


def problem_trainings(root: Path) -> ProblemTrainings:
    """
    保存場所の問題の設定ごとに, 学習で監視する指標と向きを集める関数

    Parameters
    ----------
    root: Path
        ML-Pathfinder の保存場所の problems

    Returns
    ----------
    result: ProblemTrainings
        問題の設定ごとの値か渡せない理由 (更新の新しい順), 保存場所を読めない
        理由
    """
    # 渡せないものも理由と一緒に並べる (選べない理由が分かるように)
    files, error = problem_files(root)
    problems = [training_of(file) for file in files]
    problems.sort(key=updated_of, reverse=True)
    result = ProblemTrainings(
        root=str(root), problems=problems, error=error
    )

    return result


def problem_ids_by_place(
    root: Path, every_part: bool = False
) -> dict[str, tuple[str, Optional[str]]]:
    """
    記録したプロジェクトの場所から, それを記録した問題の識別子と段の名前を
    引く対応を作る関数

    段を選ばない要求では, 段に分けた問題の全ての段の記録を入れる (全ての
    問題のジョブを集める呼び出しのため)

    Parameters
    ----------
    root: Path
        ML-Pathfinder の保存場所の problems
    every_part: bool
        真のときは, リクエストで選んだ段によらず全ての段の記録を入れる

    Returns
    ----------
    ids: dict[str, tuple[str, Optional[str]]]
        記録の場所 (リンクを辿った場所) から, 問題の識別子と段の名前 (段に
        分けた問題でなければ None) の組への対応. 同じ場所を記録した問題が
        複数あれば更新が最も新しい 1 件 (場所の今の有無は問わない)
    """
    # 場所が今あるかは見ない (ジョブは登録したプロジェクトの物で, 一覧とは
    # 違い登録済みの場所を引くため)
    files, _ = problem_files(root)
    found: list[tuple[str, str, str, Optional[str]]] = []
    for file in files:
        stamp = modified_at(file) or ""
        for record, part in part_records(file, every_part):
            try:
                place = str(Path(record["project_path"]).resolve())
            except (OSError, RuntimeError):
                continue
            found.append((stamp, file.parent.name, place, part))

    # 古い順に入れ, 新しい問題が同じ場所を上書きする. 同じ問題の段が同じ
    # 場所を記録していれば後の段
    found.sort(key=lambda item: item[0])
    ids = {place: (problem, part) for _, problem, place, part in found}

    return ids


def problem_ids_every_part(
    root: Path
) -> dict[str, tuple[str, Optional[str]]]:
    """
    全ての段の記録の場所から問題の識別子と段の名前を引く対応を, 問題の
    設定のファイルが変わらない間はキャッシュした値で返す関数

    画面はプロジェクトの一覧と詳細を何度も読み直すので, そのたびに全ての
    problem.yaml を読まないようにする. ファイルの識別情報 (場所, inode,
    大きさ, 更新と変更の時刻) が全て同じ間だけキャッシュを使う

    Parameters
    ----------
    root: Path
        ML-Pathfinder の保存場所の problems

    Returns
    ----------
    ids: dict[str, tuple[str, Optional[str]]]
        problem_ids_by_place(root, every_part=True) と同じ対応
    """
    # 識別情報の並び. 読めないファイルは -1 にし, 次に読めたら外れる
    files, _ = problem_files(root)
    now = time.time_ns()
    racy = False
    stamps = []
    for file in files:
        try:
            info = file.stat()
        except OSError:
            stamps.append((str(file), -1, -1, -1, -1))
            continue
        stamps.append((
            str(file), info.st_ino, info.st_size, info.st_mtime_ns,
            info.st_ctime_ns
        ))
        if now - max(info.st_mtime_ns, info.st_ctime_ns) < RACY_NS:
            racy = True
    key = tuple(stamps)
    with PLACE_LOCK:
        hit = PLACE_CACHE.get(str(root))
        if hit is not None and hit[0] == key:
            PLACE_CACHE.move_to_end(str(root))
            return dict(hit[1])

    # 書き換えた直後のファイルがあるときはキャッシュしない
    ids = problem_ids_by_place(root, every_part=True)
    if not racy:
        with PLACE_LOCK:
            PLACE_CACHE[str(root)] = (key, dict(ids))
            PLACE_CACHE.move_to_end(str(root))
            while len(PLACE_CACHE) > MAX_PLACE_CACHES:
                PLACE_CACHE.popitem(last=False)

    return ids
