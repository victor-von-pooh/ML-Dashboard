"""
ML-Studio の段階の並びに出す, 学習・評価の段階の進みを問題の単位で決める

登録したプロジェクトを介さず, 問題の設定の記録の場所から読む (登録はユーザーが
押したときだけ行うため). 要否は ML-Quest の `stage_needs` を読むだけで,
役割から組み立てない
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote

import ml_quest
import yaml
from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException

from ml_dashboard.core.briefs import read_run_problem
from ml_dashboard.core.chain_verdicts import chain_verdict
from ml_dashboard.core.dataset_digest import dataset_sha256, hash_file
from ml_dashboard.core.digest_cache import DigestCache
from ml_dashboard.core.environment import (
    DATASET_KEY,
    model_target_ready,
    read_config_path,
    read_model_target,
    target_python,
)
from ml_dashboard.core.jobs import Job
from ml_dashboard.core.memory import run_memory_detail
from ml_dashboard.core.model_spec import matches_current
from ml_dashboard.core.models import NextStep, RunSource, StageProgress
from ml_dashboard.core.parts import CURRENT_PART, PartError, scoped
from ml_dashboard.core.problems import (
    PROBLEM_FILE,
    PROBLEM_VERSION,
    resolved_path,
)
from ml_dashboard.core.projects import (
    DEFAULT_CONFIG,
    Project,
    get_output_dirs,
    is_project_dir,
)
from ml_dashboard.core.results import read_verdict
from ml_dashboard.core.runs import (
    find_run_dirs,
    make_run_id,
    read_json,
    read_source,
)
from ml_dashboard.unexpected import log_caught

# ML-Pathfinder の問題の識別子 (12 桁の 16 進)
ID_PATTERN = re.compile(r"[0-9a-f]{12}")


class ProblemMissingError(Exception):
    # 識別子の問題が保存場所に無いこと (応答は 404)
    pass


class ProblemBrokenError(Exception):
    # 問題の設定を読めないこと (応答は 422. 文はユーザーに見せる理由)
    pass


def read_progress_problem(
    root: Path, problem_id: str, whole: bool = False
) -> dict[str, Any]:
    """
    保存場所の直下の識別子から, 問題の設定を読む関数

    Parameters
    ----------
    root: Path
        ML-Pathfinder の保存場所の problems
    problem_id: str
        識別子 (12 桁の 16 進)
    whole: bool = False
        段に分けた問題を, 選んだ段に絞らずに読むか (段の名前を並べるため)

    Returns
    ----------
    problem: dict[str, Any]
        問題の設定 (バージョンを移さずに読んだ辞書)

    Raises
    ----------
    ProblemMissingError
        形の違う識別子, 保存場所の外を指すものと problem.yaml がリンクの
        もの, 無いもの
    OSError
        読めない場所 (権限など)
    RuntimeError
        循環したリンク
    ProblemBrokenError
        壊れた, 問題の設定でない, 新しいバージョンの problem.yaml
    """
    # 404 にするのは形の違う識別子, 保存場所の外, 無いもの, リンクの
    # problem.yaml だけ (読めない場所 (OSError, RuntimeError) は上へ)
    missing = ProblemMissingError("問題が見つかりません。")
    if not ID_PATTERN.fullmatch(problem_id):
        raise missing
    place = root / problem_id
    path = place / PROBLEM_FILE
    if place.resolve().parent != root.resolve() or path.is_symlink() or (
        not path.is_file()
    ):
        raise missing

    # 中身のエラーだけの理由化
    try:
        text = path.read_text(encoding="utf-8")
        problem = yaml.safe_load(text)
    except (UnicodeDecodeError, yaml.YAMLError) as error:
        raise ProblemBrokenError(
            "問題のファイルを読めません (YAML の書き方を確認してください)。"
        ) from error
    version = problem.get("format_version") if isinstance(
        problem, dict
    ) else None
    if not isinstance(version, int) or isinstance(version, bool):
        raise ProblemBrokenError("問題のファイルの形ではありません。")
    if version > PROBLEM_VERSION:
        raise ProblemBrokenError(
            "新しいバージョンのアプリで作った問題なので読めません。"
            "学習・評価の段階のアプリを更新してください。"
        )
    # 段に分けた問題は, リクエストで選んだ段だけを持つ問題の設定に
    if whole:
        return dict(problem)
    try:
        problem = scoped(problem, CURRENT_PART.get())
    except PartError as error:
        raise ProblemBrokenError(str(error)) from error

    return dict(problem)


def stage_needs_of(problem: dict[str, Any]) -> dict[str, bool]:
    """
    ML-Quest の stage_needs から, データ, モデル, 学習の要否を読む関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定

    Returns
    ----------
    needs: dict[str, bool]
        data, model, train ごとの要否

    Raises
    ----------
    ProblemBrokenError
        バージョンを読めない問題 (stage_needs の ValueError)
    """
    needs = {"data": True, "model": True, "train": True}
    try:
        found = ml_quest.stage_needs(problem)
    except ValueError as error:
        raise ProblemBrokenError(
            "問題のバージョンを読めません (学習・評価の段階のアプリを"
            "更新してください)。"
        ) from error
    for name in needs:
        needs[name] = found[name]["needed"] is not False

    return needs


def recorded_place(problem: dict[str, Any]) -> Optional[Path]:
    """
    問題の設定に記録した学習のプロジェクトの場所を返す関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定

    Returns
    ----------
    place: Optional[Path]
        リンクを辿った場所 (記録が無いか絶対パスの文字でなければ None)
    """
    project = problem.get("project")
    value = project.get("path") if isinstance(project, dict) else None
    if not isinstance(value, str) or "\0" in value:
        return None
    if not Path(value).is_absolute():
        return None
    place = Path(resolved_path(value))

    return place


def latest_completed_run(project_dir: Path) -> Optional[tuple[str, Path]]:
    """
    完了した最も新しい実験の ID とディレクトリを返す関数

    Parameters
    ----------
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    run: Optional[tuple[str, Path]]
        run.json の状態が completed の最も新しい実験の ID とディレクトリ
        (無ければ None)
    """
    for output_dir, run_dir in find_run_dirs(get_output_dirs(project_dir)):
        if read_json(run_dir / "run.json").get("status") == "completed":
            return make_run_id(output_dir, run_dir), run_dir

    return None


# プロセスの中で共有する, データセットのファイルの sha256
DATASET_DIGESTS = DigestCache()


def cached_hash_file(path: Path) -> tuple[Optional[str], Optional[str]]:
    """
    hash_file と同じ値を, ファイルが変わらない間はキャッシュから返す関数

    求められなかった場合 (読めない, 無い, 普通のファイルでない) は
    キャッシュしない

    Parameters
    ----------
    path: Path
        ファイルの場所 (リンクは辿る)

    Returns
    ----------
    sha256: Optional[str]
        中身の SHA-256, 求められなかった場合は None
    reason: Optional[str]
        求められなかった理由 (hash_file と同じ), 求めた場合は None
    """
    # 普通のファイルでなければ, キャッシュせずに hash_file の判定に任せる
    try:
        if not path.is_file():
            return hash_file(path)
        digest = DATASET_DIGESTS.digest(path, hash_or_raise)
    except OSError:
        return hash_file(path)

    return digest, None


def hash_or_raise(path: Path) -> str:
    """
    ファイルの sha256 を求め, 求められなければ例外にする関数 (キャッシュに
    入れない)

    Parameters
    ----------
    path: Path
        ファイルの場所

    Returns
    ----------
    sha256: str
        中身の SHA-256

    Raises
    ----------
    OSError
        求められなかった場合
    """
    sha256, reason = hash_file(path)
    if sha256 is None:
        raise OSError(reason)

    return sha256


def current_dataset_sha(cfg: Any, project_dir: Path) -> Optional[str]:
    """
    今の data.dataset のデータセットのハッシュ値 (sha256) を, ML-Found と同じ
    規則で求める関数

    ML-Found は読み込まない (PyTorch まで読み込み, 起動の直後の最初の進捗が
    遅くなるため). 規則は ML-Found と同じものを core/dataset_digest.py に
    持つ

    Parameters
    ----------
    cfg: Any
        default の config (DictConfig)
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    sha256: Optional[str]
        今の目印. 求められなければ None
    """
    sha256 = dataset_sha256(cfg, project_dir, cached_hash_file)

    return sha256


def blocked_progress(
    problem: dict[str, Any], place: Optional[Path], cfg: Any,
    needs: dict[str, bool]
) -> Optional[StageProgress]:
    """
    前提が足りないかを, 最も前の段階のものから確かめる関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定
    place: Optional[Path]
        記録した学習のプロジェクトの場所
    cfg: Any
        default の config (読めなければ None)
    needs: dict[str, bool]
        data, model, train ごとの要否

    Returns
    ----------
    progress: Optional[StageProgress]
        足りなければ blocked (back は最も前の段階), 足りなければ None
    """
    # 12 の節の学習の準備と同じ条件 (config に場所を書いたときだけ確認)
    if place is None:
        return StageProgress(
            state="blocked", back="problem",
            summary="学習のプロジェクトの記録がありません (問題の設定の段階で"
            "学習のプロジェクトを書き出してください)。"
        )
    if cfg is None:
        return StageProgress(
            state="blocked", back="problem",
            summary="学習のプロジェクトの設定ファイルを読めません "
            "(問題の設定の段階で書き出し直してください)。"
        )
    if needs["data"]:
        dataset = read_config_path(cfg, DATASET_KEY, place)
        if dataset.error is not None or dataset.exists is False:
            return StageProgress(
                state="blocked", back="data",
                summary="データセットがありません (データの分析の段階で"
                "書き出してください)。"
            )
    if needs["model"]:
        target, placeholder = read_model_target(cfg, place)
        if not model_target_ready(target, placeholder):
            return StageProgress(
                state="blocked", back="model",
                summary="モデルの定義がありません (モデルの作成・選定の段階で"
                "保存してください)。"
            )

    return None


def compare_marks(
    source: Optional[RunSource], place: Path, cfg: Any,
    needs: dict[str, bool]
) -> dict[str, Optional[bool]]:
    """
    実験の目印 (source.yaml のデータセットとモデルの定義) を今と比べる関数

    Parameters
    ----------
    source: Optional[RunSource]
        実験の起動のしかた (読めなければ None)
    place: Path
        学習のプロジェクトの場所
    cfg: Any
        default の config
    needs: dict[str, bool]
        data, model, train ごとの要否

    Returns
    ----------
    same: dict[str, Optional[bool]]
        要るもの (data, model) ごとの, 同じか違うか比べられないか (目印が
        無いものは None)
    """
    same: dict[str, Optional[bool]] = {}
    if needs["data"]:
        mark = source.dataset if source else None
        stamp = mark.sha256 if mark and mark.status == "hashed" else None
        if stamp is not None:
            current = current_dataset_sha(cfg, place)
            same["data"] = None if current is None else current == stamp
        else:
            same["data"] = None
    if needs["model"]:
        spec = source.model_spec if source else None
        target, _ = read_model_target(cfg, place)
        value = None if target is None else target.value
        same["model"] = (
            None if spec is None or spec.sha256 is None or value is None
            else matches_current(place, value, spec.sha256)
        )

    return same


def stale_progress(
    place: Path, cfg: Any, needs: dict[str, bool]
) -> StageProgress:
    """
    完了した実験の目印を今の定義とデータセットと比べ, done か stale を
    決める関数

    完了した実験のどれかが今と合えば done (最も新しい実験に限らない). どれも
    合わなければ, 最も新しい実験で戻る段階を決めて stale

    Parameters
    ----------
    place: Path
        学習のプロジェクトの場所
    cfg: Any
        default の config
    needs: dict[str, bool]
        data, model, train ごとの要否

    Returns
    ----------
    progress: StageProgress
        none (完了した実験が無い), stale, done
    """
    # 完了した実験を新しい順に比べ, 全てが今と同じ実験を先に採る. 無ければ
    # 違うものが無い (目印が無く比べられないものだけの) 最も新しい実験
    newest: Optional[dict[str, Optional[bool]]] = None
    unknown_run: Optional[dict[str, Optional[bool]]] = None
    for _, run_dir in find_run_dirs(get_output_dirs(place)):
        if read_json(run_dir / "run.json").get("status") != "completed":
            continue
        # 比べるものごとの, 同じか違うか比べられないか (目印が無いものは
        # 比べない)
        marks = compare_marks(read_source(run_dir), place, cfg, needs)
        if newest is None:
            newest = marks
        if all(value is True for value in marks.values()):
            return StageProgress(
                state="done", summary="完了した実験があります"
            )
        if unknown_run is None and False not in marks.values():
            unknown_run = marks
    if newest is None:
        return StageProgress(
            state="none", summary="完了した実験がまだありません。"
        )
    same = unknown_run if unknown_run is not None else newest

    # 変わった物のうち最も前の段階 (データセットが変われば data)
    if same.get("data") is False:
        return StageProgress(
            state="stale", back="data",
            summary="最新の完了した実験より後に、データセットが変わりました "
            "(学習し直してください)。"
        )
    if same.get("model") is False:
        return StageProgress(
            state="stale", back="model",
            summary="最新の完了した実験より後に、モデルの定義が変わりました "
            "(学習し直してください)。"
        )

    # 目印が無くて新しさが分からないもの (config に書いたものだけ)
    names = {"data": "データセット", "model": "モデルの定義"}
    unknown = [names[key] for key, value in same.items() if value is None]
    summary = "完了した実験があります"
    if unknown:
        summary += f" ({'と'.join(unknown)}が最新かどうかは分かりません)"

    return StageProgress(state="done", summary=summary)


@dataclass
class PlaceJobs:
    # 学習のプロジェクトの場所を登録したプロジェクトのジョブの様子 (1 度の
    # 走査で求める). 実行中か終了処理中のジョブがあるか, 最も新しく起動
    # したジョブ, その実験のディレクトリ (無いか辿れなければ None).
    # environment は環境のジョブが動いているか, then はそのジョブが終わった
    # 後に学習を起動するか (起動の画面の「学習を開始」から始めたもの).
    # output は最も新しいジョブが失敗したときの標準出力の末尾 (メモリ不足の
    # 見分けに使う. 失敗していなければ空)
    running: bool = False
    environment: bool = False
    then: bool = False
    latest: Optional[Job] = None
    run_dir: Optional[Path] = None
    output: str = ""


def iso_seconds(text: Optional[str]) -> Optional[float]:
    """
    ISO 8601 の日時の文字を, 比べられる秒に直す関数

    Parameters
    ----------
    text: Optional[str]
        日時 (タイムゾーンの無いものはこの計算機の時刻とみなす)

    Returns
    ----------
    seconds: Optional[float]
        UNIX 時刻の秒. 無いか読めなければ None
    """
    if not isinstance(text, str):
        return None
    try:
        seconds = datetime.fromisoformat(text).timestamp()
    except (ValueError, OverflowError, OSError):
        return None

    return seconds


def job_order(job: Job) -> tuple[float, float, str]:
    """
    ジョブの新しさの順の鍵を返す関数

    Parameters
    ----------
    job: Job
        ジョブ

    Returns
    ----------
    key: tuple[float, float, str]
        起動の時刻, 終わった時刻, ID の順 (同じ時刻でも順を決めるため).
        読めない時刻は最も古いものとする (新しいと言い切れないため)
    """
    oldest = float("-inf")
    created = iso_seconds(job.created_at)
    finished = iso_seconds(job.finished_at)
    key = (
        oldest if created is None else created,
        oldest if finished is None else finished,
        job.id,
    )

    return key


def job_failed(job: Optional[Job]) -> bool:
    """
    ジョブが失敗して終わったか (終了コードが 0 でない) を返す関数

    Parameters
    ----------
    job: Optional[Job]
        ジョブ (無ければ None)

    Returns
    ----------
    failed: bool
        終わったジョブの終了コードが 0 でなく, 中断を要求していなければ
        True (中断はユーザーが止めたものなので失敗に数えない)
    """
    failed = (
        job is not None and job.status == "finished"
        and job.return_code is not None and job.return_code != 0
        and not job.stop_requested
    )

    return failed


def touched_after(
    job: Job, place: Path, cfg: Any, needs: dict[str, bool]
) -> bool:
    """
    実験の無い失敗の後に, default の config, データセット, モデルの定義の
    ファイルを書き換えたかを返す関数

    目印 (source.yaml) が無いので, ファイルの更新の時刻だけで軽く比べる

    Parameters
    ----------
    job: Job
        失敗したジョブ
    place: Path
        学習のプロジェクトの場所
    cfg: Any
        default の config
    needs: dict[str, bool]
        data, model, train ごとの要否

    Returns
    ----------
    touched: bool
        どれかの更新の時刻が, ジョブの終わった (無ければ起動の) 時刻より
        新しければ True. 時刻を読めなければ False (直したと言い切れない
        ため)
    """
    ended = iso_seconds(job.finished_at)
    if ended is None:
        ended = iso_seconds(job.created_at)
    if ended is None:
        return False

    # 実験の前に止まるエラーは config の書き方が多いので config も見る
    files = [place / DEFAULT_CONFIG]
    if needs["data"]:
        dataset = read_config_path(cfg, DATASET_KEY, place)
        if dataset.path is not None:
            files += [Path(dataset.path), Path(dataset.path) / "dataset.yaml"]
    if needs["model"]:
        target, _ = read_model_target(cfg, place)
        if target is not None and target.path is not None:
            files.append(Path(target.path))
    for file in files:
        try:
            if file.stat().st_mtime > ended:
                return True
        except OSError:
            continue

    return False


def failure_step(
    jobs: PlaceJobs, place: Path, cfg: Any, needs: dict[str, bool]
) -> Optional[NextStep]:
    """
    最も新しいジョブが失敗し, その後に直していなければ, エラーを確かめる
    次の 1 手を返す関数

    Parameters
    ----------
    jobs: PlaceJobs
        場所のジョブの様子
    place: Path
        学習のプロジェクトの場所
    cfg: Any
        default の config
    needs: dict[str, bool]
        data, model, train ごとの要否

    Returns
    ----------
    step: Optional[NextStep]
        実験があれば実験の画面, 実験の前に止まっていればジョブの画面への
        次の 1 手. 実験がメモリ不足か強制終了で止まっていれば, 理由と
        下げるバッチサイズを detail に書く. 失敗していないか, 失敗の後に
        データセットかモデルの定義が変わった (直した) なら None
    """
    latest = jobs.latest
    if latest is None or not job_failed(latest):
        return None
    lead = "前の学習が失敗しました。"

    # 実験があれば stale と同じ目印で比べ, 変わっていれば直したものとする
    if jobs.run_dir is not None and latest.run_id:
        same = compare_marks(read_source(jobs.run_dir), place, cfg, needs)
        if False in same.values():
            return None
        # メモリ不足なら, 理由と下げる値 (実験の画面も同じ値を出す)
        memory = run_memory_detail(
            jobs.run_dir, jobs.output, latest.return_code
        )
        return NextStep(
            label="失敗した学習を確認する",
            detail=memory or (
                lead + "実験の記録でエラーを確認してから、学習し直します。"
            ),
            path=f"/projects/{latest.project_id}/runs/"
            f"{quote(latest.run_id, safe='/')}"
        )
    if touched_after(latest, place, cfg, needs):
        return None
    step = NextStep(
        label="失敗した学習を確認する",
        detail=lead + "ジョブの出力でエラーを確認してから、学習し直します。",
        path=f"/jobs/{latest.id}"
    )

    return step


def next_step(
    progress: StageProgress, project: Optional[Project],
    failure: Optional[NextStep] = None
) -> Optional[NextStep]:
    """
    none と stale の進みに, 段階の中でユーザーが次に押すものを決める関数

    Parameters
    ----------
    progress: StageProgress
        決めた進み (state と back)
    project: Optional[Project]
        記録した場所を登録したプロジェクト (登録していなければ None)
    failure: Optional[NextStep] = None
        最も新しいジョブの失敗を確かめる次の 1 手 (failure_step. 無ければ
        None)

    Returns
    ----------
    step: Optional[NextStep]
        次の 1 手. none と stale 以外は None
    """
    if progress.state not in ("none", "stale"):
        return None

    # 登録していなければ, 段階を開いたときに選んだ問題の欄が自動で登録し,
    # 登録した後の次にすることの画面 (起動の画面) へ移る
    if project is None:
        return NextStep(
            label="学習を開始",
            detail="開くと学習のプロジェクトを登録し、"
            "学習を始める画面へ移ります。"
        )

    # 作れる環境 (プロジェクトの .venv) が無ければ, 起動の画面の「学習を
    # 開始」が環境を作ってから始める. Python のファイルの有無だけを見る
    # (ML-Studio が何度も読み直す GET を軽く保つため)
    path = f"/projects/{project.id}/launch"
    python, managed = target_python(project)
    if managed and not Path(python).is_file():
        return NextStep(
            label="学習を開始",
            detail="学習に使う環境がまだありません。"
            "「学習を開始」で環境を作ってから始めます。",
            path=path
        )

    # 最も新しいジョブが失敗していれば, エラーを確かめられる画面へ. 起動
    # し直すだけでは同じエラーで止まるため
    if failure is not None:
        return failure

    # 起動の画面 (今の config. 実験の設定のコピーで起動し直さない). label
    # は起動の画面のボタンの文と同じ (学習し直すときも同じボタンを押す)
    if progress.state == "none":
        return NextStep(
            label="学習を開始",
            detail="学習の前提はそろっていますが、"
            "完了した実験がまだありません。",
            path=path,
        )
    changed = "データセット" if progress.back == "data" else "モデルの定義"

    return NextStep(
        label="学習を開始",
        detail=f"最新の実験の後に{changed}が変わりました。", path=path
    )


def heading_level(run_dir: Path) -> str:
    """
    実験の判定のカードの見出しの判定の色を返す関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    level: str
        段に分けた問題の最後の段の実験で, 推論の段階が数えた段をつないだ
        判定のコピーがあればその色, 無ければこの段だけの判定の色. カードの
        見出しと同じ決め方にする (次にすることのバーとカードの赤が
        食い違わないため). 推論の段階の結果を読むのは, 最後の段の実験だけ
        (chain_verdict が他の実験では結果を読まずに None を返す)
    """
    level: str = read_verdict(run_dir).level
    chain = chain_verdict(run_dir, read_run_problem(run_dir))
    if chain is not None and chain.level is not None and chain.label:
        level = chain.level

    return level


def red_step(
    place: Path, project: Optional[Project]
) -> Optional[NextStep]:
    """
    完了した最も新しい実験の判定が赤なら, 直し方を見る次の 1 手を返す
    関数

    Parameters
    ----------
    place: Path
        学習のプロジェクトの場所
    project: Optional[Project]
        記録した場所を登録したプロジェクト (登録していなければ None)

    Returns
    ----------
    step: Optional[NextStep]
        実験の画面 (判定のカードに「直し方を見る」がある) への次の 1 手.
        登録していなければ path は None (選んだ問題の欄が登録して移る).
        赤でなければ None
    """
    # 判定の数の評価だけの読み込み (ML-Studio が何度も読み直す GET を
    # 軽く保つため). 判定は補助の情報なので, 読めなければ進捗の応答を止めずに
    # 無いものとする
    found = latest_completed_run(place)
    if found is None:
        return None
    try:
        level = heading_level(found[1])
    except Exception as error:
        log_caught(error, f"実験の判定を読めません: {found[1]}")
        return None
    if level != "bad":
        return None
    detail = (
        "最新の学習が比べる相手を明らかに下回りました。"
        "直し方を確認してから進みます。"
    )
    if project is None:
        return NextStep(
            label="直し方を見る",
            detail=detail + "開くと学習のプロジェクトを登録します。"
        )
    step = NextStep(
        label="直し方を見る", detail=detail,
        path=f"/projects/{project.id}/runs/{quote(found[0], safe='/')}"
    )

    return step


def progress_of(
    problem: dict[str, Any], jobs: Callable[[Path], PlaceJobs],
    registered: Callable[[Path], Optional[Project]]
) -> StageProgress:
    """
    問題の設定と記録した学習のプロジェクトの様子から, 学習・評価の段階の
    進みを決める関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定
    jobs: Callable[[Path], PlaceJobs]
        学習のプロジェクトの場所から, その場所を登録したプロジェクトの
        ジョブの様子 (実行中か, 環境のジョブが動いているか, 最も新しい
        ジョブとその実験) を返す関数
    registered: Callable[[Path], Optional[Project]]
        学習のプロジェクトの場所から, その場所を登録したプロジェクトを
        返す関数 (登録していなければ None)

    Returns
    ----------
    progress: StageProgress
        state, summary, back, next
    """
    # 要らない問題を先に判定 (前提が足りなくても進める物が無いため)
    needs = stage_needs_of(problem)
    if not needs["train"]:
        return StageProgress(
            state="skip",
            summary="この問題では学習・評価の段階は不要です。"
        )

    # 記録の場所の ML-Found のプロジェクトの有無 (登録は問わない)
    place = recorded_place(problem)
    cfg = None
    if place is not None:
        if not is_project_dir(place):
            return StageProgress(
                state="blocked", back="problem",
                summary="記録した学習のプロジェクトが無いか、学習の設定"
                "ファイルがありません (問題の設定の段階で書き出して"
                "ください)。"
            )
        try:
            cfg = OmegaConf.load(place / DEFAULT_CONFIG)
        except (OmegaConfBaseException, yaml.YAMLError, UnicodeDecodeError):
            cfg = None
    blocked = blocked_progress(problem, place, cfg, needs)
    if blocked is not None:
        return blocked
    assert place is not None

    # ジョブが動いていれば, 実験の新しさより先に running
    found = jobs(place)
    if found.running:
        return StageProgress(
            state="running", summary="学習中か、終了処理中です。"
        )

    # 環境のジョブが動いている間も, 待てばよいので running. 失敗か中断で
    # 終わった環境のジョブは, 今までどおり次の 1 手で案内する
    if found.environment:
        summary = (
            "学習に使う環境を作っています。終わると学習が始まります。"
            if found.then else
            "学習に使う環境を整えています。終わると学習を始められます。"
        )
        return StageProgress(state="running", summary=summary)

    progress = stale_progress(place, cfg, needs)
    failure = (
        failure_step(found, place, cfg, needs)
        if progress.state in ("none", "stale") else None
    )
    project = registered(place)
    progress.next = next_step(progress, project, failure)

    # 完了した最新の実験が比べる相手を明らかに下回った場合の, 次の段階へ
    # 進ませない次の 1 手 (state は done のまま)
    if progress.state == "done":
        progress.next = red_step(place, project)

    return progress
