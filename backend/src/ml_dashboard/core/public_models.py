"""
学習で使う公開のモデル (Hugging Face) の名前と大きさを調べる

重みをダウンロードするのは学習のスクリプト. ここでは, 重みがこの PC にあるかと
大きさだけを調べ, 学習を起動する画面が始める前に伝えられるようにする
"""

import json
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Optional

import yaml
from omegaconf import OmegaConf

from ml_dashboard.core.environment import MODEL_SPEC_KEY, read_config_path
from ml_dashboard.core.models import (
    LanguageBundle,
    PublicModel,
    PublicModels,
)

# 画像を潜在表現に移すモデルなど, diffusers の重みのファイルの名前
DIFFUSERS_FILES = (
    "diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.bin"
)

# 重みのファイルの名前 (ライブラリが読む順). 分けた重みは, 後ろに
# .index.json を付けた名前のファイルに並ぶ
WEIGHT_FILES = (
    "model.safetensors", "pytorch_model.bin", *DIFFUSERS_FILES
)

# 決めていないときのリビジョン
REVISION = "main"

# ML-ModelControl の hub_weights_info の, 配布元から読めなかったときの文から
# 理由を取り出す形
UNREAD = re.compile(r"\([^:]+: (?P<reason>.+)\)", re.DOTALL)


def plain(cfg: Any, key: str) -> dict[Any, Any]:
    """
    config の辞書の項目を, 値の参照を解決した普通の辞書にする関数

    Parameters
    ----------
    cfg: Any
        default と合わせた config (DictConfig)
    key: str
        項目の名前

    Returns
    ----------
    values: dict[Any, Any]
        項目の中身. 無いか, 辞書でないか, 参照を解決できなければ空 (config の
        エラーは起動の前の確認が伝える)
    """
    try:
        value = OmegaConf.to_container(cfg, resolve=False)
        value = value.get(key) if isinstance(value, dict) else None
        if isinstance(value, dict):
            value = OmegaConf.to_container(cfg[key], resolve=True)
    except Exception:
        value = None
    values = value if isinstance(value, dict) else {}

    return values


def hub_folder() -> Path:
    """
    Hugging Face からダウンロードしたものを置くフォルダを返す関数

    決め方は huggingface_hub と同じ. 学習のプロセスはダッシュボードの環境変数を
    引き継ぐので, 学習が使うフォルダと同じになる

    Parameters
    ----------
    None

    Returns
    ----------
    folder: Path
        フォルダ (無くても返す)
    """
    given = os.environ.get
    home = given("HF_HOME") or os.path.join(
        given("XDG_CACHE_HOME") or os.path.join("~", ".cache"), "huggingface"
    )
    written = (
        given("HF_HUB_CACHE") or given("HUGGINGFACE_HUB_CACHE")
        or os.path.join(home, "hub")
    )
    folder = Path(os.path.expandvars(os.path.expanduser(written)))

    return folder


def kept_folder(name: str, revision: str) -> Path:
    """
    ダウンロードしたモデルのファイルが並ぶフォルダを返す関数

    Parameters
    ----------
    name: str
        モデルの名前 (「持ち主/名前」)
    revision: str
        リビジョン (ブランチかコミット)

    Returns
    ----------
    folder: Path
        フォルダ (ダウンロードしていなくても返す)
    """
    place = hub_folder() / f"models--{name.replace('/', '--')}"

    # ブランチの名前なら, 前にダウンロードしたコミットが書いてある
    try:
        commit = (place / "refs" / revision).read_text(
            encoding="utf-8"
        ).strip()
    except (OSError, ValueError):
        commit = revision
    folder = place / "snapshots" / commit

    return folder


def weights_size(folder: Path) -> Optional[int]:
    """
    フォルダの中の, 学習で読む重みの大きさを返す関数

    設定のファイルだけがあるフォルダと, 分けた重みの一部だけがあるフォルダは,
    重みが無いものとする (学習を始めるとダウンロードが始まるため)

    Parameters
    ----------
    folder: Path
        モデルのフォルダ

    Returns
    ----------
    size: Optional[int]
        バイト数 (分けた重みは合計), 重みがそろっていなければ None
    """
    size = None
    for name in WEIGHT_FILES:
        index = folder / f"{name}.index.json"
        try:
            files = {name}
            if index.is_file():
                listed = json.loads(index.read_text(encoding="utf-8"))
                files = set(listed["weight_map"].values())
            size = sum((folder / file).stat().st_size for file in files)
            break
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue

    return size


def network_rows(cfg: Any) -> dict[Any, dict[Any, Any]]:
    """
    書いた式から組み立てる課題の config から, 学習済みのモデルの行を返す関数

    Parameters
    ----------
    cfg: Any
        default と合わせた config (DictConfig)

    Returns
    ----------
    rows: dict[Any, dict[Any, Any]]
        式での名前から, networks の行 (pretrained に名前か重みのフォルダ)
    """
    rows = {
        name: row for name, row in plain(cfg, "networks").items()
        if isinstance(row, dict) and isinstance(row.get("pretrained"), str)
        and row["pretrained"].strip()
    }

    return rows


def spec_nodes(path: Path) -> Iterator[dict[Any, Any]]:
    """
    モデルの定義のノードを順に返す関数

    Parameters
    ----------
    path: Path
        ML-ModelControl の定義の YAML

    Yields
    ----------
    node: dict[Any, Any]
        本体か部分モデルのノード. 読めない定義では何も返さない (定義のエラーは
        学習の準備と学習が伝える)
    """
    try:
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, yaml.YAMLError):
        return
    if not isinstance(spec, dict):
        return
    parts = spec.get("subgraphs")
    for graph in (spec, *(parts.values() if isinstance(parts, dict) else ())):
        nodes = graph.get("nodes") if isinstance(graph, dict) else None
        for node in nodes.values() if isinstance(nodes, dict) else ():
            if isinstance(node, dict):
                yield node


def spec_models(path: Path) -> list[tuple[str, str]]:
    """
    モデルの定義が重みを読む, 公開のモデルの名前を返す関数

    Parameters
    ----------
    path: Path
        ML-ModelControl の定義の YAML

    Returns
    ----------
    models: list[tuple[str, str]]
        名前とリビジョン (名前から保存場所が分からないものは除く)
    """
    from ml_modelcontrol import pretrained_info

    models = []
    for node in spec_nodes(path):
        # 自作の部品は, 名前だけではどこから重みを読むかが分からない
        try:
            info = pretrained_info(
                str(node.get("unit")), node.get("params"), fetch=False
            )
        except (KeyError, TypeError, ValueError):
            continue
        if info is not None and info["hub_id"]:
            models.append((info["hub_id"], info["revision"] or REVISION))

    return models


def describe_model(name: str, revision: str) -> Optional[PublicModel]:
    """
    公開のモデルの重みがこの PC にあるかと, 大きさを返す関数

    Parameters
    ----------
    name: str
        モデルの名前 (「持ち主/名前」)
    revision: str
        リビジョン

    Returns
    ----------
    model: Optional[PublicModel]
        調べた結果. モデルの名前の形でなければ None
    """
    size = weights_size(kept_folder(name, revision))
    if size is not None:
        model: Optional[PublicModel] = PublicModel(
            name=name, kept=True, size_bytes=size
        )
        return model

    # 手元に無いときだけ, 配布元に大きさを聞く
    from ml_modelcontrol import hub_weights_info

    info = hub_weights_info(name, revision)
    if info["unknown_reason"] == "local_file":
        model = None
        return model
    error = None
    if info["unknown_reason"] == "not_read":
        found = UNREAD.search(info["source"])
        error = found["reason"] if found else info["source"]
    size = info["size_bytes"]
    if size is None and error is None:
        # 応答は ML-ModelControl が覚えているので, もう一度は接続しない
        sizes = (
            hub_weights_info(name, revision, filename=file)["size_bytes"]
            for file in DIFFUSERS_FILES
        )
        size = next((value for value in sizes if value is not None), None)
    model = PublicModel(
        name=name, kept=False, size_bytes=size, error=error,
        gated=bool(info["gated"])
    )

    return model


def written_rows(cfg: Any) -> list[dict[Any, Any]]:
    """
    学習の後に文を書かせる言語モデルの行を返す関数

    Parameters
    ----------
    cfg: Any
        default と合わせた config (DictConfig)

    Returns
    ----------
    rows: list[dict[Any, Any]]
        networks の行. 手本にする固定したモデルと, 画像や音のモデル (読むものを
        reads に書く) は除く
    """
    listed = plain(cfg, "compose").get("models")
    options = listed if isinstance(listed, dict) else {}
    rows = [
        row for name, row in network_rows(cfg).items()
        if "reads" not in row
        and not (isinstance(options.get(name), dict)
                 and options[name].get("frozen"))
    ]

    return rows


def read_public_models(cfg: Any, project_dir: Path) -> PublicModels:
    """
    学習で使う公開のモデルと, 推論パッケージに写す重みの大きさを調べる関数

    Parameters
    ----------
    cfg: Any
        default と合わせた config (DictConfig)
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    found: PublicModels
        公開のモデルの並び (手元のフォルダを書いたものは除く) と, 言語モデルの
        推論パッケージの容量
    """
    names = [
        (row["pretrained"], REVISION) for row in network_rows(cfg).values()
        if not (project_dir / row["pretrained"]).is_dir()
    ]
    spec = read_config_path(cfg, MODEL_SPEC_KEY, project_dir)
    if spec.exists and spec.path is not None:
        names += spec_models(Path(spec.path))
    models = [
        model for model in (
            describe_model(*name) for name in dict.fromkeys(names)
        ) if model is not None
    ]

    # 言語モデルの推論パッケージは, 作るかを決める項目がある config だけ
    wanted = plain(cfg, "language").get("inference")
    rows = written_rows(cfg)
    if not isinstance(wanted, bool) or not rows:
        found = PublicModels(models=models)
        return found
    known = {model.name: model.size_bytes for model in models}
    sizes = [
        known.get(
            row["pretrained"], weights_size(project_dir / row["pretrained"])
        ) for row in rows
    ]
    total = sum(size for size in sizes if size is not None)
    found = PublicModels(models=models, bundle=LanguageBundle(
        wanted=wanted, size_bytes=None if None in sizes else total
    ))

    return found
