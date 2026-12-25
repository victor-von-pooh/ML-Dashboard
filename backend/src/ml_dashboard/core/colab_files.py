"""
Colab に送るファイルを選んで固め, Colab から届いた記録を手元に置くモジュール

Colab の計算機でも手元と同じ絶対パスにプロジェクトを置く. config と学習の
記録に書いた絶対パスを, どちらでも書き換えずに使えるようにするため
"""

import json
import os
import socket
import tarfile
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Optional

from omegaconf import OmegaConf

# 中身を送らないディレクトリ (名前が . で始まるものは全て送らない.
# 仮想環境, git の履歴, .env のような秘密のファイルが入るため)
SKIPPED_DIRS = frozenset({"__pycache__", "node_modules"})

# 送れる大きさの上限 (送る速さは 1 秒に 3 MB ほどで, 上限でも 30 分ほど)
MAX_SEND_BYTES = 5_000_000_000

# 送る速さの目安 (1 秒あたり). 画面で送る時間の目安を出すのに使う
SEND_BYTES_PER_SEC = 3_000_000

# 送る tar を分ける大きさ (Colab CLI はファイルを丸ごとメモリに読むため)
SEND_PART_BYTES = 64_000_000

# config の項目のうち, 値の場所を送らないもの (学習が作る出力先)
OUTPUT_KEY = "experiment.output_dir"

# 学習のプロセスの番号と計算機の名前を書く記録
PROCESS_FILES = frozenset({"run.json", "heartbeat.json"})

# 学習を止める要求のファイル (手元で置くものなので, 届いた記録で上書きしない)
STOP_FILE = "STOP"


class ColabFilesError(Exception):
    # 送るファイルを決められない場合と, 届いた記録を置けない場合のエラー
    pass


@dataclass(frozen=True)
class SendPlan:
    # Colab に送るファイル (手元の絶対パス) と, 大きさの合計
    files: list[Path]
    size: int
    # プロジェクトの外から送る場所 (画面でユーザーに見せる)
    outside: list[str]


def config_paths(cfg: Any, project_dir: Path) -> list[Path]:
    """
    config の値のうち, 手元にあるファイルかディレクトリを指すものを返す関数

    Parameters
    ----------
    cfg: Any
        学習に使う config
    project_dir: Path
        プロジェクトのディレクトリ (相対パスの基準)

    Returns
    ----------
    paths: list[Path]
        絶対パス (書いた順. 出力先と, 値の参照 (${...}) は除く)
    """
    container = OmegaConf.to_container(cfg, resolve=False)
    paths: list[Path] = []
    stack: list[tuple[str, Any]] = [("", container)]
    while stack:
        name, node = stack.pop()
        if isinstance(node, dict):
            stack.extend(
                (f"{name}.{key}" if name else str(key), value)
                for key, value in node.items()
            )
            continue
        if isinstance(node, list):
            stack.extend((name, value) for value in node)
            continue
        if (
            not isinstance(node, str) or os.sep not in node
            or "${" in node or "://" in node or name == OUTPUT_KEY
        ):
            continue
        try:
            path = Path(os.path.normpath(
                project_dir / Path(node).expanduser()
            ))
            if path.exists() and path not in paths:
                paths.append(path)
        except (OSError, RuntimeError, ValueError):
            # 無いユーザーの ~ など, 場所として読めない値
            continue

    return paths


def is_skipped(name: str) -> bool:
    """
    送らないファイルかディレクトリの名前かを判定する関数

    Parameters
    ----------
    name: str
        名前

    Returns
    ----------
    skipped: bool
        . で始まるか, SKIPPED_DIRS にあるかどうか
    """
    skipped = name.startswith(".") or name in SKIPPED_DIRS

    return skipped


def walk_files(
    top: Path, excluded: set[Path], outside: list[str], project_dir: Path
) -> Iterator[Path]:
    """
    送るファイルを, シンボリックリンクの先も含めて順に返す関数

    Parameters
    ----------
    top: Path
        探すディレクトリかファイル
    excluded: set[Path]
        送らないディレクトリ (前の実験)
    outside: list[str]
        プロジェクトの外を指すリンクの先を足すリスト
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    files: Iterator[Path]
        ファイルのパス (リンクの場合はリンクのパス)
    """
    if top.is_file():
        yield top
        return

    # リンクの輪で終わらなくならないように, 通った実体を記録
    root = project_dir.resolve()
    seen: set[Path] = set()
    stack = [top]
    while stack:
        directory = stack.pop()
        real = directory.resolve()
        if real in seen or directory in excluded:
            continue
        seen.add(real)
        for entry in sorted(directory.iterdir(), reverse=True):
            if is_skipped(entry.name):
                continue
            if entry.is_symlink():
                target = entry.resolve()
                if not target.is_relative_to(root):
                    check_outside(target, root)
                    outside.append(str(target))
            if entry.is_dir():
                stack.append(entry)
            elif entry.is_file():
                yield entry


def check_outside(path: Path, project_dir: Path) -> None:
    """
    プロジェクトの外の場所を送ってよいかを確認する関数

    Parameters
    ----------
    path: Path
        送る場所
    project_dir: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    None
    """
    # ホームやその上のディレクトリを送ると, 関係のないファイルまで外に出る
    if project_dir.is_relative_to(path) or Path.home().is_relative_to(path):
        raise ColabFilesError(
            f"学習の設定が指す場所が広すぎるので、Colab に送れません: {path}。"
            "学習に使うデータのフォルダを指すように直してください。"
        )
    # 隠しフォルダの中 (.ssh など) は, 設定が指していても送らない. 段階の
    # アプリの保存場所 (.ml-fathom など) はデータを置くので送信可能
    home = Path.home()
    inside = path.relative_to(home) if path.is_relative_to(home) else path
    if any(
        part.startswith(".") and not part.startswith(".ml-")
        for part in inside.parts
    ):
        raise ColabFilesError(
            "名前が . で始まるフォルダやファイルは、Colab に送れません: "
            f"{path}"
        )


def make_plan(
    project_dir: Path, cfg: Any, run_dirs: list[Path],
    extra: Optional[list[Path]] = None
) -> SendPlan:
    """
    Colab に送るファイルを決める関数

    プロジェクトのファイルのうち, 前の実験, 仮想環境, 隠しファイルを除いた
    ものと, config が指すプロジェクトの外のファイルを送る. 前の実験でも,
    config が指すもの (再開元のチェックポイントなど) は送る

    Parameters
    ----------
    project_dir: Path
        プロジェクトのディレクトリ
    cfg: Any
        学習に使う config
    run_dirs: list[Path]
        前の実験のディレクトリ
    extra: Optional[list[Path]] = None
        一緒に送るファイル (experiment の config など)

    Returns
    ----------
    plan: SendPlan
        送るファイル, 大きさ, プロジェクトの外の場所
    """
    outside: list[str] = []
    excluded = set(run_dirs)
    tops = [project_dir]
    for path in config_paths(cfg, project_dir):
        run_dir = next(
            (item for item in run_dirs if path.is_relative_to(item)), None
        )
        if run_dir is not None:
            # 再開では同じ実験の履歴も読むので, 実験ごと送信
            excluded.discard(run_dir)
        elif not path.is_relative_to(project_dir):
            check_outside(path, project_dir)
            outside.append(str(path))
            tops.append(path)

    # 同じファイルを 2 回送らないように, 書いた順に 1 つずつ収集
    files: dict[Path, None] = {}
    for top in tops:
        for path in walk_files(top, excluded, outside, project_dir):
            files[path] = None
    for path in extra or []:
        files[path] = None
    size = sum(path.stat().st_size for path in files)
    if size > MAX_SEND_BYTES:
        raise ColabFilesError(
            f"送るファイルが大きすぎます ({size / 1e9:.1f} GB)。Colab に"
            f"送れるのは {MAX_SEND_BYTES / 1e9:.0f} GB までです。"
        )
    plan = SendPlan(
        files=list(files), size=size, outside=sorted(set(outside))
    )

    return plan


def write_bundle(files: list[Path], directory: Path) -> list[Path]:
    """
    送るファイルを 1 つの tar.gz に固め, 分けて書く関数

    Parameters
    ----------
    files: list[Path]
        送るファイルの絶対パス
    directory: Path
        書く先のディレクトリ

    Returns
    ----------
    parts: list[Path]
        分けたファイル (順につなぐと tar.gz になる)
    """
    bundle = directory / "bundle.tar.gz"
    with tarfile.open(
        bundle, "w:gz", compresslevel=1, dereference=True
    ) as tar:
        for path in files:
            tar.add(path, arcname=str(path).lstrip("/"), recursive=False)
    parts: list[Path] = []
    with bundle.open("rb") as file:
        while data := file.read(SEND_PART_BYTES):
            part = directory / f"bundle.part-{len(parts)}"
            part.write_bytes(data)
            parts.append(part)
    bundle.unlink()

    return parts


def own_process(name: str, data: bytes, hostname: str) -> bytes:
    """
    Colab のプロセスの番号と計算機の名前を, 見守る手元のプロセスに替える関数

    ダッシュボードは, 記録の番号のプロセスが手元で動いているかで, 学習中か
    落ちたかを決める. Colab の番号のままだと, 学習中でも落ちたと読むため

    Parameters
    ----------
    name: str
        ファイルの名前
    data: bytes
        届いた中身
    hostname: str
        Colab の計算機の名前

    Returns
    ----------
    replaced: bytes
        番号と名前を替えた中身. 対象のファイルでない場合, 読めない場合,
        Colab で書いたものでない場合 (送った前の実験など) はそのまま
    """
    if name not in PROCESS_FILES:
        return data
    try:
        record = json.loads(data)
    except ValueError:
        return data
    if not isinstance(record, dict) or record.get("hostname") != hostname:
        return data
    record |= {"pid": os.getpid(), "hostname": socket.gethostname()}
    replaced = json.dumps(record, ensure_ascii=False, indent=2).encode()

    return replaced


def local_path(name: str, output_dirs: list[Path]) -> Path:
    """
    届いたファイルの置き場所を, 出力先の中に限って返す関数

    Parameters
    ----------
    name: str
        手元の絶対パス
    output_dirs: list[Path]
        実験の出力先 (リンクを解決した絶対パス)

    Returns
    ----------
    path: Path
        置く場所
    """
    # 届いた名前で出力先の外を書き換えないように, リンクも解決して確認
    path = Path(name)
    if ".." not in path.parts and path.is_absolute():
        parent = path.parent.resolve()
        if any(parent.is_relative_to(top) for top in output_dirs):
            return path

    raise ColabFilesError(f"出力先の外のファイルが届きました: {name}")


def place_file(
    path: Path, source: IO[bytes], mtime: float, hostname: str
) -> None:
    """
    届いたファイルを, 書きかけを読まれないように置く関数

    Parameters
    ----------
    path: Path
        置く場所
    source: IO[bytes]
        届いた中身
    mtime: float
        更新の時刻
    hostname: str
        Colab の計算機の名前

    Returns
    ----------
    None
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".", suffix=".tmp", delete=False
    ) as file:
        if path.name in PROCESS_FILES:
            file.write(own_process(path.name, source.read(), hostname))
        else:
            while data := source.read(1 << 20):
                file.write(data)
    os.chmod(file.name, 0o644)
    os.utime(file.name, (mtime, mtime))
    os.replace(file.name, path)


def apply_snapshot(
    archive: Path, removed: list[str], hostname: str,
    output_dirs: list[Path], output: IO[bytes]
) -> list[Path]:
    """
    届いたまとまりの記録を出力先に置き, 標準出力の続きを書く関数

    Parameters
    ----------
    archive: Path
        届いた tar
    removed: list[str]
        Colab で消えたファイル
    hostname: str
        Colab の計算機の名前
    output_dirs: list[Path]
        実験の出力先 (リンクを解決した絶対パス)
    output: IO[bytes]
        標準出力の書き込み先

    Returns
    ----------
    placed: list[Path]
        置いたファイル
    """
    placed = []
    with tarfile.open(archive, "r:") as tar:
        for member in tar:
            source = tar.extractfile(member) if member.isreg() else None
            if source is None:
                raise ColabFilesError(
                    f"普通のファイルでないものが届きました: {member.name}"
                )
            if member.name == "output":
                output.write(source.read())
                output.flush()
                continue
            path = local_path(member.name.removeprefix("files"), output_dirs)
            if path.name == STOP_FILE:
                continue
            place_file(path, source, member.mtime, hostname)
            placed.append(path)
    for name in removed:
        local_path(name, output_dirs).unlink(missing_ok=True)

    return placed
