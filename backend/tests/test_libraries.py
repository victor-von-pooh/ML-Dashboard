import json
import subprocess
from pathlib import Path
from typing import Optional

import pytest

from ml_dashboard.core import environment, libraries

# 確認に使うコミット
COMMIT = "0123456789abcdef0123456789abcdef01234567"


def fake_direct_url(
    monkeypatch: pytest.MonkeyPatch, content: Optional[dict[str, object]]
) -> None:
    """
    パッケージの direct_url.json を決めた内容に差し替える関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        差し替えに使う
    content: Optional[dict]
        返す内容, None の場合は無いものとする

    Returns
    ----------
    None
    """
    monkeypatch.setattr(
        libraries, "read_direct_url", lambda distribution: content
    )


def test_commit_from_git_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    git の URL から入れたパッケージは, 記録されたコミットを返すことを
    確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        差し替えに使う

    Returns
    ----------
    None
    """
    fake_direct_url(monkeypatch, {
        "url": "https://github.com/victor-von-pooh/ML-EDA.git",
        "vcs_info": {"vcs": "git", "commit_id": COMMIT}
    })
    assert libraries.installed_commit("ml-eda") == COMMIT

    # コミットの形でない記録は使わない
    fake_direct_url(monkeypatch, {
        "url": "https://github.com/victor-von-pooh/ML-EDA.git",
        "vcs_info": {"vcs": "git", "commit_id": "main"}
    })
    assert libraries.installed_commit("ml-eda") is None


def test_commit_from_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """
    ディレクトリから入れたパッケージは, そのディレクトリの git の HEAD を
    返し, git の checkout でなければ None を返すことを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        差し替えに使う
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # コミットを 1 つ持つ git の checkout
    repo = tmp_path / "repo"
    repo.mkdir()
    git = [
        "git", "-c", "user.name=test", "-c", "user.email=test@example.com"
    ]
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(
        [*git, "commit", "-q", "--allow-empty", "-m", "init"], cwd=repo,
        check=True
    )
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True,
        capture_output=True, text=True
    ).stdout.strip()
    fake_direct_url(monkeypatch, {
        "url": repo.as_uri(), "dir_info": {"editable": True}
    })
    assert libraries.installed_commit("ml-found") == head

    # git の checkout でないディレクトリと, PyPI などから入れたもの
    plain = tmp_path / "plain"
    plain.mkdir()
    fake_direct_url(monkeypatch, {"url": plain.as_uri(), "dir_info": {}})
    assert libraries.installed_commit("ml-found") is None
    fake_direct_url(monkeypatch, None)
    assert libraries.installed_commit("ml-found") is None


def test_library_revisions(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    コミットが分かったライブラリだけを対応に入れることを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        差し替えに使う

    Returns
    ----------
    None
    """
    commits = {"ml-found": COMMIT, "ml-eda": None}
    monkeypatch.setattr(
        libraries, "installed_commit", lambda name: commits.get(name)
    )
    libraries.library_revisions.cache_clear()
    try:
        assert libraries.library_revisions() == {"ml-found": COMMIT}
    finally:
        libraries.library_revisions.cache_clear()


def test_read_direct_url_of_installed() -> None:
    """
    入っていないパッケージでは None を返し, 入っているパッケージでは
    JSON の辞書か None を返すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert libraries.read_direct_url("no-such-package-for-test") is None
    found = libraries.read_direct_url("ml-found")
    assert found is None or isinstance(json.loads(json.dumps(found)), dict)


def test_install_command_without_sources() -> None:
    """
    uv で入れるコマンドは, 段階のライブラリの tool.uv.sources を読まない
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    command = environment.install_command("python3", ["pkg"], "uv")
    assert command == [
        "uv", "pip", "install", "--no-sources", "--python", "python3", "pkg"
    ]
    pip = environment.install_command("python3", ["pkg"], None)
    assert pip == ["python3", "-m", "pip", "install", "pkg"]
