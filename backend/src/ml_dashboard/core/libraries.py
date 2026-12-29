"""
学習の環境に入れる自前のライブラリのコミットを決めるモジュール

学習の環境には, ダッシュボードが今動いているのと同じコミットの ML-Found と
段階のライブラリを入れる. コミットは, ダッシュボードの Python に入っている
それぞれのパッケージの情報 (direct_url.json) から読む. git の URL で入って
いれば記録されたコミット, ディレクトリから入っていれば (submodule の
editable など) そのディレクトリの git の HEAD を使う. ML-Studio の中では
ML-Studio が submodule で持つライブラリ, 単独の起動では ML-Dashboard の
submodule と uv.lock が決めるコミットになる. 既にある環境に入っている
ライブラリが同じコミットかも, 同じ記録から比べる
"""

import importlib.metadata
import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional
from urllib.parse import unquote, urlparse

# 学習の環境に git の URL で入れる自前のライブラリ (pip で入れるときの名前と,
# 画面に出す名前)
LIBRARY_NAMES = {
    "ml-found": "ML-Found", "ml-eda": "ML-EDA",
    "ml-modelcontrol": "ML-ModelControl", "ml-inference": "ML-Inference"
}
LIBRARIES = tuple(LIBRARY_NAMES)

# git を待つ時間の上限 (秒)
GIT_TIMEOUT = 10

# コミットの形 (git の 40 桁の 16 進)
COMMIT_PATTERN = re.compile(r"[0-9a-f]{40}")


def read_direct_url(distribution: str) -> Optional[dict[str, Any]]:
    """
    入っているパッケージの direct_url.json (PEP 610) を読む関数

    Parameters
    ----------
    distribution: str
        パッケージの名前

    Returns
    ----------
    direct_url: Optional[dict[str, Any]]
        読んだ内容. 入っていない, PyPI などから入れた, 読めない場合は None
    """
    try:
        text = importlib.metadata.distribution(distribution).read_text(
            "direct_url.json"
        )
    except importlib.metadata.PackageNotFoundError:
        return None
    direct_url = parse_direct_url(text)

    return direct_url


def parse_direct_url(text: Any) -> Optional[dict[str, Any]]:
    """
    direct_url.json の中身を辞書にする関数

    Parameters
    ----------
    text: Any
        ファイルの中身 (無ければ None)

    Returns
    ----------
    direct_url: Optional[dict[str, Any]]
        読んだ内容. 無いか読めない場合は None
    """
    if not isinstance(text, str):
        return None
    try:
        direct_url = json.loads(text)
    except ValueError:
        return None
    if not isinstance(direct_url, dict):
        return None

    return direct_url


def head_commit(directory: Path) -> Optional[str]:
    """
    ディレクトリの git の HEAD のコミットを読む関数

    コミットしていない変更があっても HEAD だけを読む (変更は学習の環境に
    入らない)

    Parameters
    ----------
    directory: Path
        パッケージを入れたディレクトリ

    Returns
    ----------
    commit: Optional[str]
        40 桁のコミット. git が無い, checkout でない場合は None
    """
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=directory, capture_output=True,
            text=True, timeout=GIT_TIMEOUT, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = done.stdout.strip()
    if COMMIT_PATTERN.fullmatch(commit) is None:
        return None

    return commit


def recorded_commit(
    direct_url: Optional[dict[str, Any]]
) -> tuple[Optional[str], bool]:
    """
    direct_url.json の内容から, 入れたパッケージのコミットを読む関数

    Parameters
    ----------
    direct_url: Optional[dict[str, Any]]
        direct_url.json の内容. PyPI などから入れたものは None

    Returns
    ----------
    commit: Optional[str]
        git の URL から入れた場合は記録されたコミット, ディレクトリから
        入れた場合はそのディレクトリの git の HEAD. 分からなければ None
    from_git: bool
        git の URL から入れたものか (ディレクトリから入れたものと, 記録の
        無いものは False)
    """
    commit = None
    from_git = False
    if direct_url is None:
        return commit, from_git
    vcs_info = direct_url.get("vcs_info")
    if isinstance(vcs_info, dict) and vcs_info.get("vcs") == "git":
        from_git = True
        recorded = vcs_info.get("commit_id")
        if isinstance(recorded, str) and COMMIT_PATTERN.fullmatch(recorded):
            commit = recorded
        return commit, from_git
    url = direct_url.get("url")
    if "dir_info" not in direct_url or not isinstance(url, str):
        return commit, from_git
    parsed = urlparse(url)
    if parsed.scheme != "file":
        return commit, from_git
    commit = head_commit(Path(unquote(parsed.path)))

    return commit, from_git


def installed_commit(distribution: str) -> Optional[str]:
    """
    ダッシュボードの Python に入っているパッケージのコミットを返す関数

    Parameters
    ----------
    distribution: str
        パッケージの名前

    Returns
    ----------
    commit: Optional[str]
        git の URL から入れた場合は記録されたコミット, ディレクトリから
        入れた場合はそのディレクトリの git の HEAD. 分からなければ None
    """
    commit, _ = recorded_commit(read_direct_url(distribution))

    return commit


@lru_cache(maxsize=1)
def library_revisions() -> dict[str, str]:
    """
    学習の環境に入れる自前のライブラリのコミットを返す関数

    動いている間にライブラリのディレクトリが替わっても, 動いているコードと
    同じものを入れるため, 初めて使うときに 1 度だけ読む

    Parameters
    ----------
    None

    Returns
    ----------
    revisions: dict[str, str]
        パッケージの名前からコミットへの対応 (ML-Found の
        environment_packages の revisions). 分からないライブラリは含めない
        (git の main から入る)
    """
    revisions = {}
    for distribution in LIBRARIES:
        commit = installed_commit(distribution)
        if commit is not None:
            revisions[distribution] = commit

    return revisions
