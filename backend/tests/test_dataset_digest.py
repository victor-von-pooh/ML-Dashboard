import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

import pytest
from omegaconf import OmegaConf

from ml_dashboard.core.dataset_digest import dataset_sha256


def found_sha256(cfg: Any, project: Path) -> Optional[str]:
    """
    ML-Found の read_dataset_mark が hashed にする場合の sha256 を返す関数

    Parameters
    ----------
    cfg: Any
        config
    project: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    sha256: Optional[str]
        hashed なら sha256, 他は None
    """
    from ml_found.experiment.dataset_mark import read_dataset_mark

    record = read_dataset_mark(cfg, project)
    if record is None or record.get("status") != "hashed":
        return None
    sha256: Optional[str] = record.get("sha256")

    return sha256


@pytest.fixture
def place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """
    いろいろな書き方で指せるデータセットを置いたプロジェクトを作る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        ホームの差し替え (~ の書き方)

    Returns
    ----------
    project: Path
        プロジェクトのディレクトリ
    """
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    project = tmp_path / "proj"
    (project / "dataset").mkdir(parents=True)
    (project / "dataset" / "dataset.yaml").write_text("name: a\n")
    (project / "empty").mkdir()
    (project / "table.csv").write_text("a,b\n1,2\n")
    (tmp_path / "home" / "data").mkdir(parents=True)
    (tmp_path / "home" / "data" / "dataset.yaml").write_text("name: h\n")
    (tmp_path / "outside.csv").write_text("x\n")
    os.symlink(project / "table.csv", project / "linked.csv")
    os.symlink(project / "dataset", project / "linkdir")
    os.mkfifo(project / "pipe")

    return project


# 比べる書き方 (ディレクトリ, ファイル, 無い, 末尾の区切り, 絶対, 外,
# ホーム, リンク, リンクの後の .., 無い場所の後の .., FIFO, 空, 文字でない,
# NUL を含む)
VALUES: list[Any] = [
    "dataset", "dataset/", "dataset/.", "./dataset", "empty", "table.csv",
    "table.csv/", "table.csv/.", "missing", "missing/", "linked.csv",
    "linkdir", "linkdir/../table.csv", "missing/../table.csv",
    "dataset/../table.csv", "table.csv/../table.csv", "pipe",
    "../outside.csv", "~/data", "~/data/", "", "  ", 123, None,
    "a\x00b", "{abs}/table.csv", "{abs}/dataset",
]


@pytest.mark.parametrize("value", VALUES)
def test_same_as_ml_found(place: Path, value: Any) -> None:
    """
    データセットのハッシュ値が, ML-Found の read_dataset_mark と同じ規則に
    なることを確かめる関数

    Parameters
    ----------
    place: Path
        プロジェクトのディレクトリ
    value: Any
        data.dataset に書く値

    Returns
    ----------
    None
    """
    if isinstance(value, str):
        value = value.replace("{abs}", str(place))
    cfg = OmegaConf.create({"data": {"dataset": value}})
    assert dataset_sha256(cfg, place) == found_sha256(cfg, place)


def test_same_as_ml_found_other_forms(place: Path, tmp_path: Path) -> None:
    """
    参照, 解決できない参照, data の無い config, リンクで書いたプロジェクトの
    場所でも, ML-Found と同じになることを確かめる関数

    Parameters
    ----------
    place: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    forms = [
        OmegaConf.create({"name": "table.csv",
                          "data": {"dataset": "${name}"}}),
        OmegaConf.create({"data": {"dataset": "${nothing}"}}),
        OmegaConf.create({}),
        OmegaConf.create({"data": {"dataset": ["dataset"]}}),
    ]
    for cfg in forms:
        assert dataset_sha256(cfg, place) == found_sha256(cfg, place)
    assert dataset_sha256(forms[0], place) is not None

    # リンクで書いたプロジェクトの場所 (絶対の場所はリンクの先で書く)
    alias = tmp_path / "alias"
    os.symlink(place, alias)
    for value in ("dataset", str(place / "table.csv"), "table.csv"):
        cfg = OmegaConf.create({"data": {"dataset": value}})
        assert dataset_sha256(cfg, alias) == found_sha256(cfg, alias)


# 新しい Python で, 進捗を読んでも ML-Found と PyTorch を読み込まないことを
# 確かめる (データセットの比べは行う)
CHILD = """
import hashlib, json, sys
from pathlib import Path
import yaml
from fastapi.testclient import TestClient
from ml_dashboard.app import cookie_name, create_app
work = Path(sys.argv[1])
project = work / "proj"
(project / "configs" / "default").mkdir(parents=True)
(project / "configs" / "default" / "train.yaml").write_text(
    "experiment:\\n  name: demo\\n  output_dir: outputs\\n"
    "data:\\n  dataset: dataset\\n"
)
(project / "train.py").write_text("print('train')\\n")
(project / "dataset").mkdir()
(project / "dataset" / "dataset.yaml").write_text("b")
run = project / "outputs" / "demo" / "2026-11-08" / "10-00-00"
run.mkdir(parents=True)
(run / "config.yaml").write_text("experiment:\\n  name: demo\\n")
(run / "run.json").write_text('{"format_version": 1, "status": "completed"}')
(run / "source.yaml").write_text(yaml.safe_dump({"dataset": {
    "path": "dataset", "status": "hashed",
    "sha256": hashlib.sha256(b"a").hexdigest()}}))
problem = work / "pathfinder" / "problems" / "0123456789ab" / "problem.yaml"
problem.parent.mkdir(parents=True)
problem.write_text(yaml.safe_dump(
    {"format_version": 2, "name": "x", "project": {"path": str(project)}}
))
client = TestClient(
    create_app(work / "home", token="t", allowed_hosts=["testserver"]),
    cookies={cookie_name("t"): "t"}
)
body = client.get("/api/progress", params={"problem": "0123456789ab"}).json()
print(json.dumps([body["state"], body["back"], "torch" in sys.modules,
                  "ml_found" in sys.modules]))
"""


def test_progress_does_not_import_torch(tmp_path: Path) -> None:
    """
    進捗を読んでも ML-Found と PyTorch を読み込まず, データセットの
    ハッシュ値は比べることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    env = {**os.environ, "ML_PATHFINDER_HOME": str(tmp_path / "pathfinder")}
    result = subprocess.run(
        [sys.executable, "-c", CHILD, str(tmp_path)], capture_output=True,
        text=True, timeout=120, env=env
    )
    assert result.stdout.strip().splitlines()[-1:] == [
        '["stale", "data", false, false]'
    ], result.stdout + result.stderr
