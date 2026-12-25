"""
学習を Colab で始める前に, 学習の設定を確認して, 送る物を決めるモジュール
"""

import os
from pathlib import Path
from typing import Any, Optional

from omegaconf import OmegaConf

from ml_dashboard.core.colab_files import (
    SendPlan,
    check_confirmed,
    make_plan,
)
from ml_dashboard.core.colab_spec import ColabSpec
from ml_dashboard.core.env_refs import has_mark, mask_env
from ml_dashboard.core.environment import (
    FOUND_SUBMODULE,
    known_requirements,
)
from ml_dashboard.core.libraries import library_revisions
from ml_dashboard.core.loader import import_ml_found
from ml_dashboard.core.projects import (
    Project,
    get_output_dirs,
    list_output_values,
)
from ml_dashboard.core.requirements import read_requires
from ml_dashboard.core.runs import find_run_dirs

# Colab に初めから入っている追加の依存 (入れなくても使えるもの)
PROVIDED = frozenset({"cuda"})

# 設定で CPU を選んでいるときの注意 (画面の文)
CPU_WARNING = (
    "学習の設定のデバイスが cpu なので、Colab の GPU を使わずに学習します。"
    "GPU を使う場合は、「調整する」の「デバイス」を auto に替えてください。"
)


def colab_device(name: Any) -> tuple[Optional[str], Optional[str]]:
    """
    config の experiment.device を Colab で使えるかを確認する関数

    Parameters
    ----------
    name: Any
        config の experiment.device

    Returns
    ----------
    device: Optional[str]
        Colab で選ばれるデバイスの種類 (cuda, cpu), 使えない場合は None
    error: Optional[str]
        使えないデバイスのエラー, 無ければ None
    """
    # Colab の計算機の GPU は 1 つ
    devices = {"auto": "cuda", "cuda": "cuda", "cuda:0": "cuda", "cpu": "cpu"}
    device = devices.get(name) if isinstance(name, str) else None
    if device is not None:
        return device, None
    error = (
        f"experiment.device のエラー: デバイス {name} は Colab では"
        "使えません。auto か cuda に替えてください。"
    )

    return None, error


def check_colab_config(cfg: Any) -> Optional[str]:
    """
    学習の設定に, Colab では使えないものが無いかを確認する関数

    Parameters
    ----------
    cfg: Any
        学習に使う config

    Returns
    ----------
    error: Optional[str]
        使えないものがある場合のエラー, 無ければ None
    """
    # この PC の環境変数は, トークンなどの秘密を含むので Colab に送らない
    if has_mark(mask_env(OmegaConf.to_container(cfg, resolve=False))):
        error = (
            "学習の設定が、この PC の環境変数を使っています。環境変数は "
            "Colab に送らないので、値を直接書くか、「この PC」で"
            "学習してください。"
        )
        return error
    names, requires_error = read_requires(cfg)
    if requires_error is not None:
        return requires_error
    kinds = known_requirements()
    refused = [
        name for name in names
        if kinds.get(name) != "pip" and name not in PROVIDED
    ]
    if refused:
        error = (
            "学習に使う追加の依存を Colab に入れられません: "
            f"{', '.join(refused)}。「この PC」で学習してください。"
        )
        return error

    return None


def colab_packages(cfg: Any, project_dir: Path) -> list[str]:
    """
    Colab の計算機に入れるライブラリの, pip の引数を返す関数

    Parameters
    ----------
    cfg: Any
        学習に使う config
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    packages: list[str]
        ML-Found と, requires に書いた追加の依存. 学習の環境に入れるものと
        同じコミット
    """
    import_ml_found()
    from ml_found import environment_packages

    # プロジェクトが submodule で持つ ML-Found は, 送ったものを使用
    submodule = project_dir / FOUND_SUBMODULE
    bundled = (submodule / "pyproject.toml").is_file()
    kinds = known_requirements()
    names, _ = read_requires(cfg)
    packages = ["-e", str(submodule)] if bundled else []
    packages += [
        str(item) for item in environment_packages(
            [name for name in names if kinds.get(name) == "pip"],
            include_found=not bundled, revisions=library_revisions()
        )
    ]

    return packages


def load_launch_config(default_path: Path, config_path: Path) -> Any:
    """
    学習に使う config を, 学習と同じ方法で読み込む関数

    Parameters
    ----------
    default_path: Path
        元にする default の config
    config_path: Path
        experiment の config

    Returns
    ----------
    cfg: Any
        学習に使う config
    """
    import_ml_found()
    from ml_found.config import load_config

    cfg, _ = load_config(str(default_path), str(config_path))

    return cfg


def written_output_dirs(project_dir: Path) -> list[str]:
    """
    学習が実験を書く場所の候補を, リンクを解決する前のパスでも返す関数

    出力先が外付けのディスクなどへのリンクでも, Colab の計算機ではリンクでは
    ないディレクトリになる. 学習は config に書いたとおりの場所に書くので,
    解決したパスだけを探すと記録を見つけられない

    Parameters
    ----------
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    output_dirs: list[str]
        絶対パス (重複なし)
    """
    written = [
        os.path.normpath(project_dir / value)
        for value in list_output_values(project_dir)
    ]
    resolved = [str(path) for path in get_output_dirs(project_dir)]
    output_dirs = list(dict.fromkeys(written + resolved))

    return output_dirs


def plan_send(
    project: Project, cfg: Any, config_path: Optional[Path] = None
) -> SendPlan:
    """
    Colab に送るファイルを決める関数

    Parameters
    ----------
    project: Project
        プロジェクト
    cfg: Any
        学習に使う config
    config_path: Optional[Path] = None
        一緒に送る experiment の config

    Returns
    ----------
    plan: SendPlan
        送るファイル, 大きさ, プロジェクトの外の場所
    """
    project_dir = Path(project.path)
    run_dirs = [
        run_dir
        for _, run_dir in find_run_dirs(get_output_dirs(project_dir))
    ]
    plan = make_plan(
        project_dir, cfg, run_dirs,
        [config_path] if config_path is not None else None
    )

    return plan


def build_spec(
    job_id: str, project: Project, script: str, default_path: Path,
    config_path: Path, gpu: str, confirmed: list[str]
) -> ColabSpec:
    """
    Colab での学習の指定を作る関数

    Parameters
    ----------
    job_id: str
        ジョブの ID
    project: Project
        プロジェクト
    script: str
        学習のスクリプトの名前
    default_path: Path
        元にする default の config
    config_path: Path
        experiment の config
    gpu: str
        GPU の種類
    confirmed: list[str]
        送ってよいとユーザーが確認した, プロジェクトの外の場所と前の実験

    Returns
    ----------
    spec: ColabSpec
        送るファイルと, 入れるライブラリを決めた指定
    """
    cfg = load_launch_config(default_path, config_path)
    project_dir = Path(project.path)
    plan = plan_send(project, cfg, config_path)
    check_confirmed(plan, confirmed)
    spec = ColabSpec(
        job_id=job_id, project=str(project_dir), script=script,
        config=str(config_path), gpu=gpu,
        files=[str(path) for path in plan.files],
        output_dirs=written_output_dirs(project_dir),
        packages=colab_packages(cfg, project_dir), confirmed=confirmed
    )

    return spec
