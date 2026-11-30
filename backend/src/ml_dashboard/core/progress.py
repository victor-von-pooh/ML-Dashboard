"""
殻の段階の並びに出す, 学習・評価の段階の進みを問題の単位で決める

登録したプロジェクトを介さず, 問題の設定の記録の場所から読む (登録は利用者が
押したときだけ行うため). 要否は ML-Quest の `stage_needs` を読むだけで,
受け持ちから組み立てない
"""

import importlib
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote

import yaml
from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException

from ml_dashboard.core.environment import (
    DATASET_KEY,
    model_target_ready,
    read_config_path,
    read_model_target,
    target_python,
)
from ml_dashboard.core.jobs import Job
from ml_dashboard.core.loader import import_ml_found
from ml_dashboard.core.model_spec import matches_current
from ml_dashboard.core.models import NextStep, StageProgress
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
from ml_dashboard.core.runs import find_run_dirs, read_json, read_source

# ML-Pathfinder の問題の識別子 (12 桁の 16 進)
ID_PATTERN = re.compile(r"[0-9a-f]{12}")


class ProblemMissingError(Exception):
    # 識別子の問題が置き場に無いこと (応答は 404)
    pass


class ProblemBrokenError(Exception):
    # 問題の設定を読めないこと (応答は 422. 文は利用者に見せる理由)
    pass


def read_progress_problem(root: Path, problem_id: str) -> dict[str, Any]:
    """
    置き場の直下の識別子から, 問題の設定を読む関数

    Parameters
    ----------
    root: Path
        ML-Pathfinder の置き場の problems
    problem_id: str
        識別子 (12 桁の 16 進)

    Returns
    ----------
    problem: dict[str, Any]
        問題の設定 (版を移さずに読んだ辞書)

    Raises
    ----------
    ProblemMissingError
        形の違う識別子, 置き場の外を指すものと problem.yaml がリンクの
        もの, 無いもの
    OSError
        読めない場所 (権限など)
    RuntimeError
        循環したリンク
    ProblemBrokenError
        壊れた, 問題の設定でない, 新しい版の problem.yaml
    """
    # 404 にするのは形の違う識別子, 置き場の外, 無いもの, リンクの
    # problem.yaml だけ (読めない場所 (OSError, RuntimeError) は上へ)
    missing = ProblemMissingError("問題が見つかりません")
    if not ID_PATTERN.fullmatch(problem_id):
        raise missing
    place = root / problem_id
    path = place / PROBLEM_FILE
    if place.resolve().parent != root.resolve() or path.is_symlink() or (
        not path.is_file()
    ):
        raise missing

    # 中身の誤りだけの理由化
    try:
        text = path.read_text(encoding="utf-8")
        problem = yaml.safe_load(text)
    except (UnicodeDecodeError, yaml.YAMLError) as error:
        raise ProblemBrokenError(
            "問題のファイルを読めません (YAML の書き方を確かめてください)"
        ) from error
    version = problem.get("format_version") if isinstance(
        problem, dict
    ) else None
    if not isinstance(version, int) or isinstance(version, bool):
        raise ProblemBrokenError("問題のファイルの形ではありません")
    if version > PROBLEM_VERSION:
        raise ProblemBrokenError(
            f"新しい版 (format_version {version}) の問題なので読みません. "
            "学習・評価の段階のアプリを新しくしてください"
        )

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
        data, model, train ごとの要否. ML-Quest が入っていない (任意の
        依存) か古い場合は全て要る

    Raises
    ----------
    ProblemBrokenError
        版を読めない問題 (stage_needs の ValueError)
    """
    # 決められない場合は要る物 (進める物を隠さないため)
    needs = {"data": True, "model": True, "train": True}
    try:
        module = importlib.import_module("ml_quest")
    except ImportError:
        return needs
    function = getattr(module, "stage_needs", None)
    if function is None:
        return needs
    try:
        found = function(problem)
    except ValueError as error:
        raise ProblemBrokenError(
            "問題の版を読めません (ML-Quest の版を確かめてください)"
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


def latest_completed(project_dir: Path) -> Optional[Path]:
    """
    完了した最も新しい実験のディレクトリを返す関数

    Parameters
    ----------
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    run_dir: Optional[Path]
        run.json の状態が completed の最も新しい実験 (無ければ None)
    """
    for _, run_dir in find_run_dirs(get_output_dirs(project_dir)):
        if read_json(run_dir / "run.json").get("status") == "completed":
            return run_dir

    return None


def current_dataset_sha(cfg: Any, project_dir: Path) -> Optional[str]:
    """
    今の data.dataset のデータセットの印 (sha256) を, ML-Found と同じ
    規則で求める関数

    Parameters
    ----------
    cfg: Any
        default の config (DictConfig)
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    sha256: Optional[str]
        今の印. 求められないか, ML-Found を読み込めなければ None
    """
    # 取り方は実験の source.yaml に残す ML-Found と同じ関数
    try:
        import_ml_found()
        from ml_found.experiment.dataset_mark import read_dataset_mark
    except ImportError:
        return None

    record = read_dataset_mark(cfg, project_dir)
    if record is None or record.get("status") != "hashed":
        return None
    sha256: Optional[str] = record.get("sha256")

    return sha256


def blocked_progress(
    problem: dict[str, Any], place: Optional[Path], cfg: Any,
    needs: dict[str, bool]
) -> Optional[StageProgress]:
    """
    前提が足りないかを, 最も前の段階の物から確かめる関数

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
            "学習のプロジェクトを書き出してください)"
        )
    if cfg is None:
        return StageProgress(
            state="blocked", back="problem",
            summary="学習のプロジェクトの default の config を読めません "
            "(問題の設定の段階で書き出し直してください)"
        )
    if needs["data"]:
        dataset = read_config_path(cfg, DATASET_KEY, place)
        if dataset.error is not None or dataset.exists is False:
            return StageProgress(
                state="blocked", back="data",
                summary="データセットがありません (データの分析の段階で"
                "書き出してください)"
            )
    if needs["model"]:
        target, placeholder = read_model_target(cfg, place)
        if not model_target_ready(target, placeholder):
            return StageProgress(
                state="blocked", back="model",
                summary="モデルの定義がありません (モデルの作成・選定の段階で"
                "保存してください)"
            )

    return None


def stale_progress(
    place: Path, cfg: Any, needs: dict[str, bool]
) -> StageProgress:
    """
    完了した最も新しい実験の印を今の定義とデータセットと比べ, done か
    stale を決める関数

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
    run_dir = latest_completed(place)
    if run_dir is None:
        return StageProgress(
            state="none", summary="完了した実験がまだありません"
        )
    source = read_source(run_dir)

    # 比べる物ごとの, 同じか違うか比べられないか (印が無い物は比べない)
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

    # 変わった物のうち最も前の段階 (データセットが変われば data)
    if same.get("data") is False:
        return StageProgress(
            state="stale", back="data",
            summary="完了した最も新しい実験の後にデータセットが変わりました "
            "(学習し直してください)"
        )
    if same.get("model") is False:
        return StageProgress(
            state="stale", back="model",
            summary="完了した最も新しい実験の後にモデルの定義が変わりました "
            "(学習し直してください)"
        )

    # 印が無くて新しさが分からない物 (config に書いた物だけ)
    names = {"data": "データセット", "model": "モデルの定義"}
    unknown = [names[key] for key, value in same.items() if value is None]
    summary = "完了した実験があります"
    if unknown:
        summary += f" ({'と'.join(unknown)}の新しさは分かりません)"

    return StageProgress(state="done", summary=summary)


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
        True (中断は利用者が止めた物なので失敗に数えない)
    """
    failed = (
        job is not None and job.status == "finished"
        and job.return_code is not None and job.return_code != 0
        and not job.stop_requested
    )

    return failed


def next_step(
    progress: StageProgress, project: Optional[Project],
    latest: Optional[Job] = None
) -> Optional[NextStep]:
    """
    none と stale の進みに, 段階の中で利用者が次に押す物を決める関数

    Parameters
    ----------
    progress: StageProgress
        決めた進み (state と back)
    project: Optional[Project]
        記録した場所を登録したプロジェクト (登録していなければ None)
    latest: Optional[Job] = None
        そのプロジェクトの最も新しいジョブ (無ければ None)

    Returns
    ----------
    step: Optional[NextStep]
        次の 1 手. none と stale 以外は None
    """
    if progress.state not in ("none", "stale"):
        return None

    # 登録していなければ, 段階の頭の選んだ問題の欄で登録する
    if project is None:
        return NextStep(
            label="登録して開く",
            detail="学習のプロジェクトをまだ登録していません"
        )

    # 作れる環境 (プロジェクトの .venv) が無ければ, 学習の準備の欄で作る.
    # Python のファイルの有無だけを見る (殻が何度も読み直す GET を軽く
    # 保つため)
    python, managed = target_python(project)
    if managed and not Path(python).is_file():
        return NextStep(
            label="環境を作る", detail="学習に使う環境がまだありません",
            path=f"/projects/{project.id}"
        )

    # 最も新しいジョブが失敗していれば, 誤りを確かめられる実験の画面
    # (実験の前に止まったならジョブの画面) へ. 起動し直すだけでは同じ
    # 誤りで止まるため
    if job_failed(latest):
        assert latest is not None
        where = (
            f"/projects/{latest.project_id}/runs/"
            f"{quote(latest.run_id, safe='/')}"
            if latest.run_id else f"/jobs/{latest.id}"
        )
        return NextStep(
            label="失敗した学習を確かめる",
            detail="前の学習が失敗しました. 実験の記録の誤りを確かめてから"
            "学習し直します",
            path=where
        )

    # 起動の画面 (今の config. 実験の設定の写しで起動し直さない)
    path = f"/projects/{project.id}/launch"
    if progress.state == "none":
        return NextStep(
            label="学習を開始する",
            detail="前提がそろい, 完了した実験がまだありません", path=path
        )
    changed = "データセット" if progress.back == "data" else "モデルの定義"

    return NextStep(
        label="学習し直す",
        detail=f"最新の実験の後に{changed}が変わりました", path=path
    )


def progress_of(
    problem: dict[str, Any], running: Callable[[Path], bool],
    registered: Callable[[Path], Optional[Project]],
    latest: Callable[[Path], Optional[Job]]
) -> StageProgress:
    """
    問題の設定と記録した学習のプロジェクトの様子から, 学習・評価の段階の
    進みを決める関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定
    running: Callable[[Path], bool]
        学習のプロジェクトの場所から, 学習のジョブが実行中か後の処理中か
        を返す関数
    registered: Callable[[Path], Optional[Project]]
        学習のプロジェクトの場所から, その場所を登録したプロジェクトを
        返す関数 (登録していなければ None)
    latest: Callable[[Path], Optional[Job]]
        学習のプロジェクトの場所から, その場所を登録したプロジェクトの
        最も新しいジョブを返す関数 (無ければ None)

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
            summary="この問題では学習・評価の段階は不要です"
        )

    # 記録の場所の ML-Found のプロジェクトの有無 (登録は問わない)
    place = recorded_place(problem)
    cfg = None
    if place is not None:
        if not is_project_dir(place):
            return StageProgress(
                state="blocked", back="problem",
                summary="記録した学習のプロジェクトが無いか, ML-Found の"
                "プロジェクトではありません (問題の設定の段階で書き出して"
                "ください)"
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
    if running(place):
        return StageProgress(
            state="running", summary="学習が実行中か, 学習の後の処理中です"
        )

    progress = stale_progress(place, cfg, needs)
    progress.next = next_step(progress, registered(place), latest(place))

    return progress
