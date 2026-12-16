import json
import sys
from dataclasses import MISSING, dataclass, fields
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ml_dashboard.app import create_api
from ml_dashboard.core import projects
from ml_dashboard.core.projects import Project, ProjectError, ProjectStore

# 最初のバージョンから持つ項目 (既定値が無くてよいもの)
FIRST_FIELDS = ["id", "name", "path", "python", "created_at"]


def write_projects(home: Path, items: list[dict[str, object]]) -> Path:
    """
    projects.json を書く関数

    Parameters
    ----------
    home: Path
        ダッシュボードの保存場所
    items: list[dict[str, object]]
        書くプロジェクト

    Returns
    ----------
    path: Path
        書いたファイル
    """
    home.mkdir(parents=True, exist_ok=True)
    path = home / "projects.json"
    path.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")

    return path


def make_item(project_id: str, project_dir: Path) -> dict[str, object]:
    """
    今のバージョンの形の 1 件を作る関数

    Parameters
    ----------
    project_id: str
        プロジェクトの ID
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    item: dict[str, object]
        projects.json の 1 件
    """
    item: dict[str, object] = {
        "id": project_id, "name": project_id, "path": str(project_dir),
        "python": sys.executable, "created_at": "2026-01-01T00:00:00"
    }

    return item


def test_unknown_fields_are_kept(tmp_path: Path, project_dir: Path) -> None:
    """
    新しいバージョンが足した知らない項目があっても全てのプロジェクトが
    並び, 保存し直しても知らない項目が残ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    project_dir: Path
        ML-Found のプロジェクト

    Returns
    ----------
    None
    """
    home = tmp_path / "home"
    first = {**make_item("a", project_dir), "pinned": True}
    second = {**make_item("b", tmp_path / "gone"), "tags": ["x", "y"]}
    path = write_projects(home, [first, second])

    # ダッシュボードが開き, 登録した全てが並ぶ (知らない項目は返さない)
    client = TestClient(create_api(home))
    listed = client.get("/projects")
    assert listed.status_code == 200, listed.text
    assert [item["id"] for item in listed.json()] == ["a", "b"]
    assert "pinned" not in listed.json()[0]

    # 付け替え, 場所の変更, 登録を外すことで保存し直しても,
    # 残ったプロジェクトの知らない項目は消えない
    store = ProjectStore(home)
    assert store.set_python("b", sys.executable) is not None
    assert store.move("a", str(project_dir)) is not None
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved[0]["pinned"] is True and saved[1]["tags"] == ["x", "y"]
    assert store.remove("a")
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert [item["id"] for item in saved] == ["b"]
    assert saved[0]["tags"] == ["x", "y"]

    # 新しく登録しても, 前からあるプロジェクトの知らない項目は残る
    store.add(str(project_dir))
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved[0]["tags"] == ["x", "y"] and "tags" not in saved[1]


def test_missing_added_field_uses_default(
    tmp_path: Path, project_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    項目を足した新しいバージョンが, その項目の無い古い projects.json を
    既定値で読めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    project_dir: Path
        ML-Found のプロジェクト
    monkeypatch: pytest.MonkeyPatch
        pytest の差し替え

    Returns
    ----------
    None
    """
    # 既定値を持つ項目を足した, 新しいバージョンの Project に差し替え
    @dataclass
    class NewProject(Project):
        pinned: bool = False

    monkeypatch.setattr(projects, "Project", NewProject)
    home = tmp_path / "home"
    path = write_projects(
        home, [make_item("a", project_dir), make_item("b", project_dir)]
    )
    store = ProjectStore(home)
    loaded = store.load()
    assert [item.id for item in loaded] == ["a", "b"]
    assert [
        item.pinned for item in loaded if isinstance(item, NewProject)
    ] == [False, False]

    # 保存し直すと, 足した項目が既定値で書かれる
    assert store.set_python("a", sys.executable) is not None
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert [item["pinned"] for item in saved] == [False, False]


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("[", "理由:"),
        ('{"id": "a"}', "プロジェクトの一覧の形ではありません"),
        ('["a"]', "1 件目がプロジェクトの形ではありません"),
        (
            '[{"id": "a", "name": "a"}]',
            "1 件目に path, python, created_at の項目がありません"
        ),
    ],
)
def test_broken_file_message(tmp_path: Path, text: str, reason: str) -> None:
    """
    読めない projects.json の文が, 理由と直し方を挙げ, 消すことを
    勧めないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    text: str
        projects.json の中身
    reason: str
        文に含まれるはずの理由

    Returns
    ----------
    None
    """
    tmp_path.joinpath("projects.json").write_text(text, encoding="utf-8")
    with pytest.raises(ProjectError) as caught:
        ProjectStore(tmp_path).load()
    message = str(caught.value)
    assert reason in message
    assert "変える前のバージョンに戻して" in message
    assert "理由に書かれた行や項目を直して" in message
    assert "消してください" not in message


def test_added_fields_have_defaults() -> None:
    """
    最初のバージョンより後に足した Project の項目が, 全て既定値を持つ
    ことを確かめる関数 (古い projects.json を読めるようにするため)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    for item_field in fields(Project):
        if item_field.name in FIRST_FIELDS:
            continue
        assert (
            item_field.default is not MISSING
            or item_field.default_factory is not MISSING
        ), item_field.name
