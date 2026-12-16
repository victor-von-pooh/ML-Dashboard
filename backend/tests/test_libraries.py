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
    fake_direct_url(monkeypatch, {
        "url": "https://github.com/victor-von-pooh/ML-EDA.git",
        "vcs_info": {"vcs": "git", "commit_id": f"{COMMIT}\n"}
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

    # コミットしていない変更があっても, HEAD のコミットを返す
    (repo / "changed.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "changed.py"], cwd=repo, check=True)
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


class FakeDistribution:
    def __init__(self, text: Optional[str]):
        # read_text が返す direct_url.json の中身を保存
        self.text = text

    def read_text(self, filename: str) -> Optional[str]:
        """
        決めた中身を返す関数

        Parameters
        ----------
        filename: str
            読むファイルの名前 (direct_url.json)

        Returns
        ----------
        text: Optional[str]
            中身, ファイルが無い場合は None
        """
        assert filename == "direct_url.json"
        text = self.text

        return text


@pytest.mark.parametrize(
    "text, expected",
    [
        (None, None),
        ("{broken", None),
        ('["not", "a", "dict"]', None),
        ('{"url": "file:///x", "dir_info": {}}',
         {"url": "file:///x", "dir_info": {}}),
    ]
)
def test_read_direct_url(
    monkeypatch: pytest.MonkeyPatch, text: Optional[str],
    expected: Optional[dict[str, object]]
) -> None:
    """
    direct_url.json が無い, 壊れている, 辞書でない場合は None を返し,
    辞書なら中身を返すことを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        差し替えに使う
    text: Optional[str]
        direct_url.json の中身, None の場合はファイルが無い
    expected: Optional[dict[str, object]]
        返るはずの値

    Returns
    ----------
    None
    """
    monkeypatch.setattr(
        libraries.importlib.metadata, "distribution",
        lambda name: FakeDistribution(text)
    )
    assert libraries.read_direct_url("ml-eda") == expected

    # 入っていないパッケージ
    monkeypatch.undo()
    assert libraries.read_direct_url("no-such-package-for-test") is None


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
