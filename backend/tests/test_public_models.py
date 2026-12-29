"""
学習で使う公開のモデルの, 手元にあるかと大きさを調べる部分のテスト

Hugging Face には接続せず, 応答を読む関数を差し替える
"""

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, Optional

import pytest
from fastapi.testclient import TestClient
from ml_modelcontrol import clear_pretrained_cache, pretrained

from tests.test_requirements import register_with

# 言語モデルを 2 つ (調整するものと, 固定した手本) と, 画像のモデルを使う設定
CONFIG = """\
experiment:
  name: compose
  output_dir: outputs
compose:
  models:
    policy: {lora: 8}
    teacher: {frozen: true}
    see: {frozen: true}
networks:
  policy: {spec: models/policy.yaml, pretrained: owner/small}
  teacher: {spec: models/teacher.yaml, pretrained: owner/large}
  see:
    spec: models/see.yaml
    pretrained: owner/images
    reads: image
    gives: features
  mine: {spec: models/mine.yaml}
language:
  inference: true
"""

# 配布元の応答の代わり (重みのファイルの大きさ. 無い名前は読めない)
SIZES = {"owner/small": 270, "owner/large": 990, "owner/images": 88}

# 重みのファイルの名前が, ほかと違うモデル
NAMED = {"owner/images": "diffusion_pytorch_model.safetensors"}


@pytest.fixture
def asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[list[str]]:
    """
    空の保存場所と, 配布元の応答の代わりを用意する関数

    Parameters
    ----------
    tmp_path: Path
        テスト用の一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替えに使う pytest の fixture

    Yields
    ----------
    names: list[str]
        大きさを聞いたモデルの名前 (聞いた順)
    """
    names: list[str] = []

    def fetch(hub_id: str, revision: str) -> dict[str, Any]:
        names.append(hub_id)
        if hub_id not in SIZES:
            raise pretrained.HubError("ネットワークのエラー")
        return {"gated": hub_id == "owner/large" and "manual", "siblings": [
            {"rfilename": NAMED.get(hub_id, "model.safetensors"),
             "size": SIZES[hub_id]}
        ]}

    for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HUB_OFFLINE",
                 "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setattr(pretrained, "fetch_hub_metadata", fetch)
    clear_pretrained_cache()
    yield names
    clear_pretrained_cache()


@pytest.fixture
def find(
    client: TestClient, project_dir: Path
) -> Callable[..., dict[str, Any]]:
    """
    既定の学習の設定を書き, 公開のモデルを調べる関数を返す関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    ask: Callable[..., dict[str, Any]]
        画面で書き換えた中身と既定の設定を渡すと, 応答を返す関数
    """
    project_id = register_with(client, project_dir)

    def ask(text: str = "", default: str = CONFIG) -> dict[str, Any]:
        path = project_dir / "configs" / "default" / "train.yaml"
        path.write_text(default, encoding="utf-8")
        response = client.post(
            f"/api/projects/{project_id}/public-models", json={"text": text}
        )
        assert response.status_code == 200
        answer: dict[str, Any] = response.json()
        return answer

    return ask


def keep(folder: Path, sizes: dict[str, int], split: bool = False) -> None:
    """
    重みのファイルを, 決めた大きさで置く関数

    Parameters
    ----------
    folder: Path
        置くフォルダ
    sizes: dict[str, int]
        ファイルの名前から大きさ
    split: bool = False
        model.safetensors を 2 つに分けた重みの一覧も置くか

    Returns
    ----------
    None
    """
    folder.mkdir(parents=True, exist_ok=True)
    for name, size in sizes.items():
        (folder / name).write_bytes(b"0" * size)
    if split:
        (folder / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {"a": "one.safetensors", "b": "two.safetensors",
                           "c": "two.safetensors"}
        }))


def snapshot(tmp_path: Path, name: str) -> Path:
    """
    Hugging Face からダウンロードした形のフォルダを作る関数

    Parameters
    ----------
    tmp_path: Path
        テスト用の一時ディレクトリ
    name: str
        モデルの名前

    Returns
    ----------
    folder: Path
        ファイルを置くフォルダ
    """
    place = tmp_path / "hf" / "hub" / f"models--{name.replace('/', '--')}"
    (place / "refs").mkdir(parents=True)
    (place / "refs" / "main").write_text("abc123")
    folder = place / "snapshots" / "abc123"
    folder.mkdir(parents=True)

    return folder


def test_missing_models_are_measured(
    asked: list[str], find: Callable[..., dict[str, Any]]
) -> None:
    """
    手元に無いモデルは, 名前と大きさを返す. 推論パッケージの容量には, 学習する
    言語モデルだけを数える
    """
    found = find()
    assert asked == ["owner/small", "owner/large", "owner/images"]
    assert found["models"] == [
        {"name": name, "kept": False, "size_bytes": size, "error": None,
         "gated": name == "owner/large"} for name, size in SIZES.items()
    ]
    assert found["bundle"] == {"wanted": True, "size_bytes": 270}


@pytest.mark.parametrize("sizes, split, size", [
    ({"model.safetensors": 7, "pytorch_model.bin": 9}, False, 7),
    ({"diffusion_pytorch_model.safetensors": 5}, False, 5),
    ({"one.safetensors": 3, "two.safetensors": 4}, True, 7),
    # 設定だけか, 分けた重みの一部だけなら, 学習を始めるとダウンロードする
    ({"config.json": 2}, False, None), ({"one.safetensors": 3}, True, None)
])
def test_kept_weights_are_not_asked(
    asked: list[str], find: Callable[..., dict[str, Any]], tmp_path: Path,
    sizes: dict[str, int], split: bool, size: Optional[int]
) -> None:
    """
    重みがそろっているモデルは, Hugging Face に聞かずに大きさを返す
    """
    keep(snapshot(tmp_path, "owner/small"), sizes, split)
    model = find()["models"][0]
    assert (model["kept"], model["size_bytes"]) == (
        size is not None, SIZES["owner/small"] if size is None else size
    )
    assert ("owner/small" in asked) is (size is None)


def test_unread_sizes_are_told(
    asked: list[str], find: Callable[..., dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Hugging Face から読めないときは, 大きさの代わりに理由を返す. ネットワーク
    を使わない設定では, 接続しない
    """
    monkeypatch.setitem(SIZES, "owner/other", 1)
    monkeypatch.delitem(SIZES, "owner/small")
    found = find()
    assert found["models"][0] == {
        "name": "owner/small", "kept": False, "size_bytes": None,
        "error": "ネットワークのエラー", "gated": False
    }
    assert found["bundle"] == {"wanted": True, "size_bytes": None}

    asked.clear()
    clear_pretrained_cache()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    errors = {model["error"] for model in find()["models"]}
    assert errors == {"ネットワークを使わない設定"} and asked == []


def test_own_folder_is_not_downloaded(
    asked: list[str], find: Callable[..., dict[str, Any]], project_dir: Path
) -> None:
    """
    手元の重みのフォルダを書いたモデルは, ダウンロードするものに入れない. 容量
    は, フォルダの重みの大きさ
    """
    keep(project_dir / "mine", {"model.safetensors": 6})
    own = CONFIG.replace("owner/small", "mine")
    assert find(default=own) == {
        "models": find()["models"][1:],
        "bundle": {"wanted": True, "size_bytes": 6}
    }
    # 無いフォルダは, 公開のモデルの名前として聞かない
    asked.clear()
    lost = find(default=CONFIG.replace("owner/small", "../lost/mine"))
    assert [model["name"] for model in lost["models"]] == [
        "owner/large", "owner/images"
    ]
    assert lost["bundle"] == {"wanted": True, "size_bytes": None}
    assert not any("lost" in name for name in asked)


def test_edited_text_is_read(
    asked: list[str], find: Callable[..., dict[str, Any]]
) -> None:
    """
    画面で書き換えた中身を重ねて読む. 読めない中身と, 公開のモデルを使わない
    学習では, 何も返さない
    """
    off = find("language: {inference: false}")
    assert off["bundle"] == {"wanted": False, "size_bytes": 270}
    other = find("networks: {policy: {pretrained: owner/images}}")
    assert other["bundle"] == {"wanted": True, "size_bytes": 88}
    empty = {"models": [], "bundle": None}
    plain = "experiment:\n  name: demo\n  output_dir: outputs\n"
    assert find("a: [") == empty and find(default=plain) == empty
    # 項目の無い config (言語モデルを使わない学習) では, 容量を出さない
    silent = find(default=CONFIG.replace("language:\n  inference: true\n", ""))
    assert silent["bundle"] is None and len(silent["models"]) == 3


def test_model_spec_is_read(
    asked: list[str], find: Callable[..., dict[str, Any]], project_dir: Path
) -> None:
    """
    モデルの定義が重みを読むモデルも返す. 重みを読まない設定のものと, 自作の
    部品は除く
    """
    (project_dir / "models").mkdir(exist_ok=True)
    (project_dir / "models" / "spec.yaml").write_text("""\
nodes:
  body: {unit: hf.AutoModel, params: {model_name: owner/small}}
  mine: {unit: my.Unit, params: {}}
  bare: {unit: nn.ReLU}
subgraphs:
  part:
    nodes:
      again: {unit: hf.AutoModel, params: {model_name: owner/small}}
      large:
        unit: hf.AutoModel
        params: {model_name: owner/large, pretrained: false}
""")
    default = (
        "experiment:\n  name: demo\n  output_dir: outputs\n"
        "model:\n  spec: models/spec.yaml\n"
    )
    found = find(default=default)
    assert [model["name"] for model in found["models"]] == ["owner/small"]
    assert asked == ["owner/small"] and found["bundle"] is None
    (project_dir / "models" / "spec.yaml").write_text("nodes: [")
    assert find(default=default)["models"] == []
