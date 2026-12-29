import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, Optional

from omegaconf import OmegaConf

from ml_dashboard.core.device_check import DEVICE_CACHE
from ml_dashboard.core.jobs import child_env, now_iso, output_tail
from ml_dashboard.core.libraries import LIBRARY_NAMES, library_revisions
from ml_dashboard.core.loader import import_ml_found
from ml_dashboard.core.model_shape import SHAPE_CACHE, check_model_shape
from ml_dashboard.core.models import (
    ConfigPath,
    EnvironmentJob,
    InstalledLibrary,
    LibraryDifference,
    ProjectReadiness,
    Requirement,
)
from ml_dashboard.core.projects import DEFAULT_CONFIG, Project, ProjectStore
from ml_dashboard.core.requirements import (
    REPORT_CACHE,
    check_requirements,
    describe_old_version,
    is_old_version,
    read_requires,
)
from ml_dashboard.core.runs import read_json
from ml_dashboard.unexpected import message_of

# プロジェクトの中に作る仮想環境
VENV_DIR = ".venv"

# config で, データセットとモデルの定義のパスを書く項目
DATASET_KEY = "data.dataset"
MODEL_SPEC_KEY = "model.spec"

# 定義のファイルが無くても仮のモデルで学習できることの目印 (ML-Quest の
# ファイルの組の骨組みが書く)
MODEL_PLACEHOLDER_KEY = "model.placeholder"

# プロジェクトに ML-Found を submodule で置く場合のディレクトリ
FOUND_SUBMODULE = "ML-Found"

# pip の指定の始めにあるパッケージの名前
PACKAGE_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")

# 環境のジョブで git に足す設定. uv は git の依存を cache の db に fetch
# した直後に, そこから clone して checkout する. git は fetch の後に自動の
# 片付け (`git maintenance run --auto --detach`. 古い pack を消す repack を
# 含む) を裏で始めるので, uv の clone と重なると object が見つからずに
# 入れるのに失敗する. maintenance.autoDetach=false (古い git では
# gc.autoDetach=false) にすると片付けが fetch の中で動き, 終わってから
# clone が始まる
GIT_SETTINGS = (
    ("maintenance.autoDetach", "false"),
    ("gc.autoDetach", "false"),
)

# 入れるコマンドが失敗したときに, 同じコマンドをやり直す回数 (上の重なり
# のように, もう一度動かせば通る失敗をユーザーに見せないため)
INSTALL_RETRIES = 1

# やり直す前に出力に残す行
RETRY_NOTE = (
    "パッケージを入れるのに失敗したので、同じコマンドをもう一度動かします。"
)


def venv_python(project_dir: Path) -> Path:
    """
    プロジェクトの .venv の Python のパスを返す関数

    Parameters
    ----------
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    python: Path
        .venv/bin/python (無くてもパスを返す)
    """
    python = project_dir / VENV_DIR / "bin" / "python"

    return python


def target_python(project: Project) -> tuple[str, bool]:
    """
    確かめて入れる先の Python を決める関数

    登録した Python がプロジェクトの .venv の中か, ダッシュボード自身の
    Python (仮想環境が見つからなかった場合) ならプロジェクトの .venv を
    使う. ユーザーが選んだ他の環境 (上の階層の仮想環境など) はそのまま使う

    Parameters
    ----------
    project: Project
        登録したプロジェクト

    Returns
    ----------
    python: str
        入れる先の Python
    managed: bool
        プロジェクトの .venv の場合は True
    """
    venv_dir = Path(project.path) / VENV_DIR
    registered = project.python
    inside = registered.startswith(str(venv_dir) + os.sep)
    if inside or registered == sys.executable:
        # .venv/bin/python3 などを登録した場合はそのまま使う
        python = registered if inside else str(
            venv_python(Path(project.path))
        )
        managed = True
        return python, managed
    python = registered
    managed = False

    return python, managed


def read_config_path(cfg: Any, key: str, project_dir: Path) -> ConfigPath:
    """
    config に書いたパスを読み, プロジェクトから辿った先があるかを確かめる
    関数

    Parameters
    ----------
    cfg: Any
        default の config (DictConfig)
    key: str
        項目の名前 (data.dataset など)
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    status: ConfigPath
        書いた値, 辿った先, あるか. 書いていない場合は値が None
    """
    # 値の参照も学習と同じく解決. 必須の目印 (???) は書いていない扱い
    try:
        value = OmegaConf.select(
            cfg, key, throw_on_resolution_failure=True
        )
    except Exception as error:
        status = ConfigPath(key=key, error=message_of(
            error, f"{key} の読み込みに失敗しました",
            f"{key} を読めません: {error}"
        ))
        return status
    if value is None:
        status = ConfigPath(key=key)
        return status
    if not isinstance(value, str) or not value.strip():
        status = ConfigPath(
            key=key, value=str(value),
            error=f"{key} はパスの文字で書いてください: {value!r}"
        )
        return status

    # 相対パスはプロジェクトのディレクトリから辿り, ~ はホームに展開
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = project_dir / path
    status = ConfigPath(
        key=key, value=value, path=str(path), exists=path.exists()
    )

    return status


def uses_no_data(cfg: Any) -> bool:
    """
    データを使わずに学習するプロジェクトかを返す関数

    書いた式から組み立てる課題 (ML-Found の compose) のうち, 装置の配置や
    方程式のように式だけで決まるものは, 既定の学習の設定に data を書かない.
    式がデータを使う課題では data を書くので, データセットの場所だけを消した
    場合は書き忘れとして扱う

    Parameters
    ----------
    cfg: Any
        default の config (DictConfig)

    Returns
    ----------
    unused: bool
        compose があり, data が無ければ True
    """
    unused = "compose" in cfg and "data" not in cfg

    return unused


def known_requirements() -> dict[str, str]:
    """
    ダッシュボードの ML-Found の登録簿の機能と入れ方の種類を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    kinds: dict[str, str]
        機能の名前ごとの入れ方の種類 (pip か guide)
    """
    import_ml_found()
    from ml_found import describe_requirements

    kinds = {
        entry["name"]: entry["install"]["kind"]
        for entry in describe_requirements(check=False)
    }

    return kinds


def owns_found(project_dir: Path) -> bool:
    """
    プロジェクトが ML-Found を submodule で持つかを返す関数

    Parameters
    ----------
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    owned: bool
        submodule の ML-Found があれば True
    """
    owned = (project_dir / FOUND_SUBMODULE / "pyproject.toml").is_file()

    return owned


def compare_libraries(
    libraries: list[InstalledLibrary], replaceable: bool
) -> list[LibraryDifference]:
    """
    環境に入っている自前のライブラリを, このアプリのコミットと比べる関数

    入れ直すのは, git の URL から入れた記録があってコミットが違うものと,
    入れている途中で止まったものだけ. フォルダから入れたものと, 記録の
    無いものは, ユーザーが自分で入れたものとみなして, 入れ直す対象にしない.
    コミットの新しい古いは記録だけでは決められないので, 違うことだけを返す

    Parameters
    ----------
    libraries: list[InstalledLibrary]
        入っている自前のライブラリ
    replaceable: bool
        アプリが入れ直してよい環境か (アプリが作った .venv で, プロジェクトが
        自分の ML-Found を持たない場合だけ True)

    Returns
    ----------
    differences: list[LibraryDifference]
        このアプリと違うもの (同じものと, このアプリのコミットが分から
        ないものは含めない)
    """
    revisions = library_revisions()
    differences = []
    for library in libraries:
        wanted = revisions.get(library.name)
        halfway = replaceable and not library.complete
        if wanted is None or (library.commit == wanted and not halfway):
            continue
        action: Literal["replace", "keep", "unknown"] = "keep"
        if halfway or (replaceable and library.from_git):
            action = "replace"
        elif library.commit is None:
            action = "unknown"
        differences.append(LibraryDifference(
            name=LIBRARY_NAMES[library.name],
            installed=None if halfway else library.commit,
            wanted=wanted, action=action
        ))

    return differences


def lacks_library(name: str, installed: set[str]) -> bool:
    """
    機能が使う自前のライブラリのうち, 環境に無いものがあるかを返す関数

    入れ直しの途中で止まると, 消した後で入れていないライブラリが残る.
    登録簿の確認は機能の入口のモジュールだけを見るので, その機能が使う
    ほかのライブラリが無くても使えると返る

    Parameters
    ----------
    name: str
        登録簿の機能の名前 (pip で入れるもの)
    installed: set[str]
        環境に入っている自前のライブラリ (pip で入れるときの名前)

    Returns
    ----------
    lacks: bool
        無いものがあれば True
    """
    import_ml_found()
    from ml_found import environment_packages

    own = {
        package_name(item)
        for item in environment_packages([name], include_found=False)
    } & set(LIBRARY_NAMES)
    lacks = not own <= installed

    return lacks


def replace_arguments(
    names: list[str], packages: list[str], uv: Optional[str]
) -> list[list[str]]:
    """
    自前のライブラリを, このアプリと同じコミットのものに入れ直す pip の
    引数を返す関数

    足りない機能も一緒に入れる. uv は 1 回で入れ直す (取得と組み立てが
    全て済むまで, 入っているものを消さないので, 途中で失敗しても前の環境が
    残る). pip は, コミットが違ってもバージョンの番号が同じなら入れ直さない
    ので, 新しいバージョンに要るパッケージを先に入れてから, ライブラリだけを
    入れ直す

    Parameters
    ----------
    names: list[str]
        入れ直すライブラリ (pip で入れるときの名前)
    packages: list[str]
        一緒に入れるものの pip の指定
    uv: Optional[str]
        uv のパス, 無ければ None

    Returns
    ----------
    arguments: list[list[str]]
        動かす順の, pip install に渡す引数
    """
    import_ml_found()
    from ml_found import environment_packages

    # 要る機能に無くても入っているもの (ほかのライブラリが使うものなど) も
    # 入れ直すので, 登録簿の全ての指定から名前の合うものを選ぶ
    known = environment_packages(
        [name for name, kind in known_requirements().items() if kind == "pip"],
        revisions=library_revisions()
    )
    own: list[str] = []
    for name in names:
        asked = [item for item in packages if package_name(item) == name]
        own += asked or [
            item for item in known if package_name(item) == name
        ][:1]
    others = [item for item in packages if item not in own]
    if uv is not None:
        options = [
            word for name in names for word in ("--reinstall-package", name)
        ]
        arguments = [[*options, *own, *others]]
        return arguments
    arguments = [
        [*own, *others], ["--force-reinstall", "--no-deps", *own]
    ]

    return arguments


def package_name(package: str) -> str:
    """
    pip の指定からパッケージの名前を取り出す関数

    Parameters
    ----------
    package: str
        pip の指定 (ml-eda[parquet] @ git+https://... など)

    Returns
    ----------
    name: str
        小文字にした名前 (名前で始まらない指定は空文字)
    """
    match = PACKAGE_NAME_PATTERN.match(package)
    name = "" if match is None else match.group().lower()

    return name


def found_package(project_dir: Path) -> list[str]:
    """
    ML-Found 自身を入れる pip の引数を返す関数

    プロジェクトが ML-Found を submodule で持つ場合は, 固定したバージョンを
    そのまま使うようにそのディレクトリを -e で入れる (ML-Found の README
    の導入と同じ). 無ければ, ダッシュボードが動いているのと同じコミット
    (library_revisions) を git から入れる

    Parameters
    ----------
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    arguments: list[str]
        pip install に渡す引数
    """
    if owns_found(project_dir):
        arguments = ["-e", str(project_dir / FOUND_SUBMODULE)]
        return arguments
    import_ml_found()
    from ml_found import environment_packages

    arguments = [
        str(item)
        for item in environment_packages([], revisions=library_revisions())
    ]

    return arguments


def venv_command(project_dir: Path, uv: Optional[str]) -> list[str]:
    """
    プロジェクトの .venv を作るコマンドを返す関数

    Parameters
    ----------
    project_dir: Path
        プロジェクトのディレクトリ
    uv: Optional[str]
        uv のパス, 無ければ None

    Returns
    ----------
    command: list[str]
        引数のリスト
    """
    # 端末から pip も使えるように, uv でも pip を入れる (--seed)
    venv_dir = str(project_dir / VENV_DIR)
    if uv is not None:
        command = [
            uv, "venv", "--seed", "--python", sys.executable, venv_dir
        ]
        return command
    command = [sys.executable, "-m", "venv", venv_dir]

    return command


def install_command(
    python: str, arguments: list[str], uv: Optional[str]
) -> list[str]:
    """
    入れる先の Python に pip で入れるコマンドを返す関数

    uv では --no-sources を付ける. 段階のライブラリが tool.uv.sources に
    書いた git の main の URL と, コミットを固定した URL がぶつかって止まる
    ため (求めるライブラリは ML-Found の environment_packages が固定した
    URL で並べる)

    Parameters
    ----------
    python: str
        入れる先の Python
    arguments: list[str]
        pip install に渡す引数
    uv: Optional[str]
        uv のパス, 無ければ None

    Returns
    ----------
    command: list[str]
        引数のリスト
    """
    if uv is not None:
        command = [
            uv, "pip", "install", "--no-sources", "--python", python,
            *arguments
        ]
        return command
    command = [python, "-m", "pip", "install", *arguments]

    return command


def add_git_settings(
    env: dict[str, str], settings: tuple[tuple[str, str], ...]
) -> dict[str, str]:
    """
    環境変数の GIT_CONFIG_COUNT, GIT_CONFIG_KEY_n, GIT_CONFIG_VALUE_n で
    git の設定を足す関数

    ユーザーや親のプロセスが既に同じ環境変数で渡している設定は残し, その
    後ろに足す. GIT_CONFIG_COUNT が 0 以上の整数でなければ git が自分で
    エラーにするので, 何も足さない. 空なら 0 とみなす

    Parameters
    ----------
    env: dict[str, str]
        元の環境変数 (書き換えない)
    settings: tuple[tuple[str, str], ...]
        足す設定の名前と値の組

    Returns
    ----------
    added: dict[str, str]
        設定を足した環境変数
    """
    added = dict(env)
    count = env.get("GIT_CONFIG_COUNT", "0").strip() or "0"
    if not count.isdecimal():
        return added
    index = int(count)
    for key, value in settings:
        added[f"GIT_CONFIG_KEY_{index}"] = key
        added[f"GIT_CONFIG_VALUE_{index}"] = value
        index += 1
    added["GIT_CONFIG_COUNT"] = str(index)

    return added


def is_install(command: list[str]) -> bool:
    """
    パッケージを入れるコマンド (uv pip install か python -m pip install)
    かを返す関数

    Parameters
    ----------
    command: list[str]
        引数のリスト

    Returns
    ----------
    install: bool
        入れるコマンドなら True
    """
    install = command[1:3] == ["pip", "install"] or (
        command[1:4] == ["-m", "pip", "install"]
    )

    return install


def reinstall_arguments(project_dir: Path, uv: Optional[str]) -> list[str]:
    """
    古いバージョンの ML-Found を入れ直す pip の引数を返す関数

    git から入れたものはバージョンの番号が変わらないので, 入っていても入れ
    直す. 他のパッケージは入れ直さない

    Parameters
    ----------
    project_dir: Path
        プロジェクトのディレクトリ
    uv: Optional[str]
        uv のパス, 無ければ None

    Returns
    ----------
    arguments: list[str]
        pip install に渡す引数
    """
    if uv is not None:
        arguments = ["--reinstall-package", "ml-found"]
    else:
        arguments = ["--force-reinstall", "--no-deps"]
    arguments += found_package(project_dir)

    return arguments


def find_uv() -> Optional[str]:
    """
    uv のコマンドを探す関数

    Parameters
    ----------
    None

    Returns
    ----------
    uv: Optional[str]
        uv のパス, 無ければ None
    """
    uv = shutil.which("uv")

    return uv


def read_placeholder(cfg: Any) -> bool:
    """
    config の model.placeholder が true かを読む関数

    Parameters
    ----------
    cfg: Any
        default の config (DictConfig)

    Returns
    ----------
    placeholder: bool
        true と書いてある場合だけ True (読めない値と真偽でない値は False)
    """
    # 目印は準備の判定を緩めるので, 真偽の true だけを目印とする
    try:
        value = OmegaConf.select(
            cfg, MODEL_PLACEHOLDER_KEY, throw_on_resolution_failure=True
        )
    except Exception:
        value = None
    placeholder = value is True

    return placeholder


def read_model_target(
    cfg: Any, project_dir: Path
) -> tuple[Optional[ConfigPath], bool]:
    """
    config のモデルの定義の場所と, 仮のモデルの目印を読む関数

    学習の準備と学習・評価の段階の進みが同じ条件で見るため, 1 か所に置く

    Parameters
    ----------
    cfg: Any
        default の config (DictConfig)
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    target: Optional[ConfigPath]
        model.spec の場所の確認 (書いていなければ None)
    placeholder: bool
        model.placeholder が true か (model.spec を書いた場合だけ読む)
    """
    spec = read_config_path(cfg, MODEL_SPEC_KEY, project_dir)
    target = spec if spec.value is not None or spec.error else None
    placeholder = target is not None and read_placeholder(cfg)

    # 目印があれば, 空の場所も仮のモデルで学習する (無いのと同じ扱い)
    if placeholder and spec.value is not None and not spec.value.strip():
        target = ConfigPath(
            key=MODEL_SPEC_KEY, value=spec.value, exists=False
        )

    return target, placeholder


def model_target_ready(
    target: Optional[ConfigPath], placeholder: bool
) -> bool:
    """
    モデルの定義が学習を止めない状態かを返す関数

    Parameters
    ----------
    target: Optional[ConfigPath]
        read_model_target が返した model.spec の場所の確認
    placeholder: bool
        仮のモデルの目印があるか

    Returns
    ----------
    ready: bool
        書いていないか, 定義がある, か仮のモデルの目印がある場合は True
    """
    # 目印があれば, 定義のファイルが無くても止めない
    ready = target is None or target.exists is True or (
        placeholder and target.exists is False and target.error is None
    )

    return ready


def check_readiness(
    project: Project, refresh: bool = False, shapes: bool = True
) -> ProjectReadiness:
    """
    プロジェクトの学習の準備 (データセット, モデルの定義, 環境) を
    確かめる関数

    Parameters
    ----------
    project: Project
        登録したプロジェクト
    refresh: bool = False
        キャッシュした確認の結果を使わずに確かめ直す場合は True
    shapes: bool = True
        列の予測で定義の形をデータセットと比べるか (入れるコマンドだけが
        必要な環境のジョブの開始では False)

    Returns
    ----------
    readiness: ProjectReadiness
        確かめた結果と, 環境を作るか足りないものを入れるコマンド
    """
    project_dir = Path(project.path)

    # default の config のデータセット, モデルの定義, requires
    requires: list[str] = []
    requires_error = None
    model_spec = None
    placeholder = False
    unused = False
    try:
        cfg = OmegaConf.load(project_dir / DEFAULT_CONFIG)
    except Exception as error:
        dataset = ConfigPath(
            key=DATASET_KEY, error=message_of(
                error, "既定の学習の設定の読み込みに失敗しました",
                f"既定の学習の設定を読めません: {error}"
            )
        )
    else:
        dataset = read_config_path(cfg, DATASET_KEY, project_dir)
        unused = uses_no_data(cfg)
        model_spec, placeholder = read_model_target(cfg, project_dir)
        requires, requires_error = read_requires(cfg)

    # 入れる先の Python があれば, その Python で登録簿を確かめる
    python, managed = target_python(project)
    exists = Path(python).is_file()
    ml_found: Optional[bool] = None
    check_error = None
    available: dict[str, Optional[bool]] = {}
    manual: list[Requirement] = []
    old_versions: dict[str, str] = {}
    libraries: list[LibraryDifference] = []
    replaced: list[str] = []
    installed: set[str] = set()
    replaceable = managed and not owns_found(project_dir)
    if exists:
        report = check_requirements(python, project_dir, refresh=refresh)
        ml_found = report.ml_found
        check_error = None if ml_found is False else report.error
        available = {item.name: item.available for item in report.requirements}
        libraries = compare_libraries(report.libraries, replaceable)
        installed = {item.name for item in report.libraries}
        replaced = [
            name for name, label in LIBRARY_NAMES.items()
            if any(
                item.name == label and item.action == "replace"
                for item in libraries
            )
        ]

        # 入れた記録があるのに読み込めない ML-Found (入れている途中で止まった
        # ものなど) は, 同じコミットでも入れ直す (記録があるだけで入っている
        # とされ, 直らないため)
        if replaceable and ml_found is False and "ml-found" not in replaced:
            replaced += [
                item.name for item in report.libraries
                if item.name == "ml-found"
            ]
        old_versions = {
            item.name: describe_old_version(item)
            for item in report.requirements
            if item.name in requires and is_old_version(item)
        }
        manual = [
            item for item in report.requirements
            if item.name in requires and item.available is False
            and item.install.kind != "pip"
        ]

    # 入れるもの. ML-Found が無い (か確かめられない) 環境には全てを入れる
    kinds = known_requirements()
    unknown = [name for name in requires if name not in kinds]
    pip_names = [name for name in requires if kinds.get(name) == "pip"]
    outdated: list[str] = []
    if exists and ml_found is True:
        missing = [
            name for name in requires
            if name in kinds and (
                available.get(name) is False
                or (
                    replaceable and name in pip_names and name in available
                    and lacks_library(name, installed)
                )
            )
        ]
        to_install = [name for name in missing if name in pip_names]

        # 入れた ML-Found の登録簿に無い名前は, 古いバージョンなので
        # 確かめられない
        outdated = [
            name for name in requires
            if name in kinds and name not in available
        ]
    else:
        missing = [name for name in requires if name in kinds]
        to_install = pip_names
    arguments: list[str] = []
    if not exists or ml_found is not True:
        arguments += found_package(project_dir)
    if to_install:
        import_ml_found()
        from ml_found import environment_packages

        arguments += [
            str(item)
            for item in environment_packages(
                to_install, include_found=False, revisions=library_revisions()
            )
        ]

    # 作れるのはプロジェクトの .venv だけ. 他の環境が無い場合は入れない.
    # 違うバージョンのライブラリがあれば, 足りないものと一緒に入れ直す
    uv = find_uv()
    commands = []
    if not exists and managed:
        commands.append(venv_command(project_dir, uv))
    if replaced:
        commands += [
            install_command(python, item, uv)
            for item in replace_arguments(replaced, arguments, uv)
        ]
    elif arguments and (exists or managed):
        commands.append(install_command(python, arguments, uv))
    if outdated and "ml-found" not in replaced:
        commands.append(install_command(
            python, reinstall_arguments(project_dir, uv), uv
        ))

    # 「学習を開始」から環境を作るか入れるのは, アプリが作る .venv だけ.
    # 環境があるときは, プロジェクトが自分の ML-Found を持つ場合と, pip で
    # 入らないものがまだ無い場合を除く (前者は書き換えず, 後者は入れても
    # 学習を始められないため)
    switch_python = managed and project.python != python
    creates = not exists or ml_found is False or switch_python
    fills = ml_found is True and replaceable and not manual
    prepares = (
        managed and (bool(commands) or switch_python) and (creates or fills)
    )

    # 列の予測は, 定義とデータセットがあれば形を比べる (データセットの
    # 入力をそのままモデルに渡すので, 形が違えば学習が必ず失敗するため)
    model_shape = None
    if shapes and model_spec is not None and model_spec.exists and (
        model_spec.path is not None and dataset.exists
        and dataset.path is not None
    ):
        model_shape = check_model_shape(
            python, project_dir, Path(model_spec.path), Path(dataset.path),
            refresh=refresh
        )

    # config にデータセットを書いていないプロジェクトは, 場所を確かめない.
    # 仮のモデルの目印があれば, 定義のファイルが無くても止めない
    spec_ready = model_target_ready(model_spec, placeholder) and (
        model_shape is None or not model_shape.findings
    )
    ready = (
        dataset.exists is not False and dataset.error is None
        and spec_ready
        and exists and ml_found is True and not missing and not outdated
        and not replaced and requires_error is None
        and project.python == python
    )
    readiness = ProjectReadiness(
        dataset=dataset, dataset_unused=unused, model_spec=model_spec,
        model_placeholder=placeholder, model_shape=model_shape,
        python=project.python,
        target_python=python, managed=managed, environment_exists=exists,
        ml_found=ml_found, requires=requires, missing=missing,
        old_versions={
            name: text for name, text in old_versions.items()
            if name in missing
        },
        manual=manual, unknown=unknown, outdated=outdated,
        libraries=libraries, requires_error=requires_error,
        check_error=check_error, installer="uv" if uv else "venv",
        commands=commands, ready=ready, switch_python=switch_python,
        prepares=prepares
    )

    return readiness


class EnvironmentJobs:
    def __init__(self, data_dir: Path, store: ProjectStore):
        # ジョブの記録と出力を置くディレクトリと, 登録したプロジェクト
        self.root = data_dir / "environments"
        self.store = store

        # このプロセスで動かしているジョブのスレッドと, 排他のロック
        self.threads: dict[str, threading.Thread] = {}
        self.starting: set[str] = set()
        self.lock = threading.Lock()

        # 学習の起動と環境のジョブの開始で共有するロック. 相手が動いて
        # いないことの確認と, 開始の目印か起動を 1 つにまとめ, 入れ違いで
        # 両方が始まらないようにするため
        self.launch_lock = threading.Lock()

    def job_dir(self, project_id: str) -> Path:
        """
        プロジェクトの環境のジョブのディレクトリを返す関数

        Parameters
        ----------
        project_id: str
            プロジェクトの ID (登録簿が作る URL に使える文字)

        Returns
        ----------
        path: Path
            job.json と output.log を置くディレクトリ
        """
        path = self.root / project_id

        return path

    def save(self, job: EnvironmentJob) -> None:
        """
        ジョブの記録を書き込む関数 (出力の末尾は書かない)

        Parameters
        ----------
        job: EnvironmentJob
            ジョブ

        Returns
        ----------
        None
        """
        directory = self.job_dir(job.project_id)
        directory.mkdir(parents=True, exist_ok=True)
        data = job.model_dump(exclude={"output"})
        with tempfile.NamedTemporaryFile(
            "w", dir=directory, suffix=".tmp", delete=False,
            encoding="utf-8"
        ) as file:
            json.dump(data, file, ensure_ascii=False, indent=2)
        os.replace(file.name, directory / "job.json")

    def get(self, project_id: str) -> Optional[EnvironmentJob]:
        """
        プロジェクトの最後の環境のジョブを読む関数

        Parameters
        ----------
        project_id: str
            プロジェクトの ID

        Returns
        ----------
        job: Optional[EnvironmentJob]
            出力の末尾を付けたジョブ, 無い場合は None
        """
        # 終わりの書き込みと入れ違わないように, ロックの中で読む
        directory = self.job_dir(project_id)
        job = None
        with self.lock:
            # 始める前の確認の間は, 前のジョブの記録がまだ残っている. ほかの
            # 画面に終わったものと見せないように, 動いている形で返す
            if project_id in self.starting:
                job = EnvironmentJob(
                    project_id=project_id, status="running",
                    started_at=now_iso()
                )
                return job
            data = read_json(directory / "job.json")
            if not data:
                return job
            try:
                job = EnvironmentJob.model_validate(data)
            except ValueError:
                return job

            # 動かしたスレッドが居ない実行中のジョブは, 見届けられないもの
            if job.status == "running" and not self.running(project_id):
                job.status = "interrupted"
                self.save(job)
        job.output = output_tail(directory / "output.log")

        return job

    def running(self, project_id: str) -> bool:
        """
        プロジェクトの環境のジョブがこのプロセスで動いているかを返す関数

        環境のジョブのスレッドは, 成功した後に学習を起動して記録を書き
        終えるまで生きている. この間も動いている扱いにし, ユーザーが
        起動する 2 つ目の学習を断る. そのスレッドの中から呼んだ場合
        (終わった後に預かった学習を起動する所) だけは, 自分を断らない
        ように False を返す

        Parameters
        ----------
        project_id: str
            プロジェクトの ID

        Returns
        ----------
        alive: bool
            動いている (か始めている) 場合は True
        """
        thread = self.threads.get(project_id)
        alive = project_id in self.starting or (
            thread is not None and thread.is_alive()
            and thread is not threading.current_thread()
        )

        return alive

    def launches(self, project_id: str) -> bool:
        """
        動いている環境のジョブが, 終わった後に学習か候補のまとまりを起動
        するかを返す関数 (記録を読むだけで書き換えない)

        Parameters
        ----------
        project_id: str
            プロジェクトの ID

        Returns
        ----------
        launches: bool
            終わった後に起動するものがあり, 記録が実行中か, 成功して起動を
            まだ済ませていない場合は True. 記録を書く前 (始める前の確認の
            間) か読めなければ False
        """
        with self.lock:
            data = read_json(self.job_dir(project_id) / "job.json")
        pending = data.get("status") == "running" or (
            data.get("status") == "succeeded"
            and data.get("then_id") is None
            and data.get("then_error") is None
        )
        launches = (
            bool(data) and pending and data.get("then_kind") is not None
        )

        return launches

    def start(
        self, project: Project, commands: list[list[str]],
        training: Optional[Callable[[str], bool]] = None,
        then: Optional[
            tuple[Literal["job", "batch"], Callable[[], str]]
        ] = None
    ) -> EnvironmentJob:
        """
        確かめた結果のコマンドを, 別のスレッドで順に動かす関数

        Parameters
        ----------
        project: Project
            登録したプロジェクト
        commands: list[list[str]]
            ユーザーが確かめたコマンド (今の確認の結果と同じものだけ)
        training: Optional[Callable[[str], bool]] = None
            プロジェクトの ID から, 学習のジョブが動いているかを返す関数
        then: Optional[tuple[str, Callable[[], str]]] = None
            終わった後に起動するものの種類 (job か batch) と, 起動して ID を
            返す関数 (成功したときだけ呼ぶ. 起動できなければ例外)

        Returns
        ----------
        job: EnvironmentJob
            始めたジョブ

        Raises
        ----------
        RuntimeError
            環境のジョブか学習のジョブが動いている場合
        """
        # 確認は時間がかかるので, 学習が動いていないことの確認と開始の
        # 目印だけを, 学習の起動と共有するロックの中で行う
        with self.launch_lock:
            # 確認の間に登録を外した (問題と一緒に消した) プロジェクトは
            # 始めない. 登録を外す所も同じロックの中で行う
            if self.store.get(project.id) is None:
                raise RuntimeError("プロジェクトの登録が外されています。")
            if training is not None and training(project.id):
                raise RuntimeError(
                    "学習が動いている間は環境に入れられません。学習が"
                    "終わるか止めてから入れてください。"
                )
            with self.lock:
                if self.running(project.id):
                    raise RuntimeError("環境のジョブが動いています。")
                self.starting.add(project.id)
        try:
            # ユーザーが確かめた後に結果が変わった場合は動かさない
            readiness = check_readiness(project, refresh=True, shapes=False)
            if not readiness.commands and not readiness.switch_python:
                raise ValueError("入れるものがありません。")
            if readiness.commands != commands:
                raise LookupError(
                    "確認した後に入れるものが変わりました。再確認して"
                    "ください。"
                )
            job = EnvironmentJob(
                project_id=project.id, status="running",
                started_at=now_iso(), commands=commands,
                then_kind=None if then is None else then[0]
            )
            with self.lock:
                self.save(job)
                (self.job_dir(project.id) / "output.log").write_bytes(b"")
                thread = threading.Thread(
                    target=self.run,
                    args=(job, project, readiness.managed,
                          readiness.target_python,
                          None if then is None else then[1]),
                    daemon=True
                )
                self.threads[project.id] = thread
                thread.start()
        finally:
            with self.lock:
                self.starting.discard(project.id)

        return job

    def run(
        self, job: EnvironmentJob, project: Project, managed: bool,
        python: str, then: Optional[Callable[[], str]] = None
    ) -> None:
        """
        コマンドを順に動かし, 出力をファイルに残す関数 (スレッドで動く)

        Parameters
        ----------
        job: EnvironmentJob
            ジョブ
        project: Project
            登録したプロジェクト
        managed: bool
            入れる先がプロジェクトの .venv か
        python: str
            入れる先の Python
        then: Optional[Callable[[], str]] = None
            成功した後に学習を起動して ID を返す関数 (無ければ起動しない)

        Returns
        ----------
        None
        """
        path = self.job_dir(project.id) / "output.log"
        return_code: Optional[int] = None
        succeeded = False
        try:
            return_code = self.run_commands(job, project, path)
            succeeded = return_code == 0

            # 作った .venv を学習に使う Python にする
            if succeeded and managed and project.python != python:
                moved = self.store.set_python(project.id, python)
                if moved is None:
                    raise ValueError("プロジェクトの登録が外されました。")
        except Exception as error:
            succeeded = False
            with path.open("ab") as output:
                output.write((message_of(
                    error, "環境の準備に失敗しました",
                    f"{type(error).__name__}: {error}"
                ) + "\n").encode())
        finally:
            # 途中の確認の結果を捨て, 終わりを記録
            REPORT_CACHE.forget(python)
            SHAPE_CACHE.forget(python)
            DEVICE_CACHE.forget(python)
            job.status = "succeeded" if succeeded else "failed"
            job.return_code = return_code
            job.finished_at = now_iso()
            with self.lock:
                self.save(job)
        # 起動を済ませて記録を書くまでスレッドを残し, その間も動いている
        # 扱いにする (起動はこのスレッドからなので, 自分は断られない)
        if succeeded and then is not None:
            self.start_then(job, then)

    def start_then(
        self, job: EnvironmentJob, then: Callable[[], str]
    ) -> None:
        """
        成功した環境のジョブの後に学習を起動し, 結果を記録に書く関数

        Parameters
        ----------
        job: EnvironmentJob
            成功したジョブ
        then: Callable[[], str]
            学習を起動して ID を返す関数 (起動できなければ例外. 文は
            例外の文)

        Returns
        ----------
        None
        """
        # 起動できなかった理由は, 戻ったユーザーに画面で出す
        try:
            job.then_id = then()
        except Exception as error:
            job.then_error = message_of(
                error, "学習の起動に失敗しました",
                str(error) or type(error).__name__
            )
        with self.lock:
            self.save(job)

    def run_commands(
        self, job: EnvironmentJob, project: Project, path: Path
    ) -> int:
        """
        コマンドを順に動かし, 失敗したところで止める関数

        入れるコマンドだけは, 失敗したら出力に 1 行残して 1 回だけやり直す.
        コマンドの環境変数に GIT_SETTINGS の git の設定を足す

        Parameters
        ----------
        job: EnvironmentJob
            ジョブ
        project: Project
            登録したプロジェクト
        path: Path
            出力を書くファイル

        Returns
        ----------
        return_code: int
            最後に動かしたコマンドの終了コード (無ければ 0)
        """
        return_code = 0
        env = add_git_settings(child_env(), GIT_SETTINGS)
        with path.open("ab") as output:
            for command in job.commands:
                output.write(f"$ {' '.join(command)}\n".encode())
                output.flush()
                retries = INSTALL_RETRIES if is_install(command) else 0
                while True:
                    return_code = subprocess.call(
                        command, cwd=project.path, stdout=output,
                        stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                        env=env
                    )
                    if return_code == 0 or retries == 0:
                        break
                    retries -= 1
                    output.write(f"{RETRY_NOTE}\n".encode())
                    output.flush()
                if return_code != 0:
                    break

        return return_code
