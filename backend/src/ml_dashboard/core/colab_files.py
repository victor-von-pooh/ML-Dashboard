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

# Python の仮想環境のディレクトリの目印 (名前が . で始まらないものも送らない)
VENV_FILE = "pyvenv.cfg"

# 段階のアプリの保存場所の頭 (.ml-fathom など). データを置くので, 名前が
# . で始まっていても, 設定が指していれば送信可能
STORE_PREFIX = ".ml-"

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
    # プロジェクトの外から送る場所と, 送る前の実験 (画面でユーザーに見せる)
    outside: list[str]
    runs: list[str]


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
            not isinstance(node, str) or not node or "${" in node
            or "://" in node or name == OUTPUT_KEY
        ):
            continue
        try:
            path = Path(os.path.normpath(
                project_dir / Path(node).expanduser()
            ))
            # 区切りの無い値は名前や選択肢が多い. 直下のファイルは設定が
            # 指さなくても送るので, 前の実験を指しうるリンクだけを拾う
            if os.sep not in node and not path.is_symlink():
                continue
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
        送らないディレクトリ (前の実験. リンクを解決したパス)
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

    # リンクの循環で調べ終わらなくなるのを防ぐために, 上のディレクトリの実体を
    # 一緒に記録し, 同じ実体に戻ったら中を見ない処理
    root = project_dir.resolve()
    stack: list[tuple[Path, frozenset[Path]]] = [(top, frozenset())]
    while stack:
        directory, above = stack.pop()
        real = directory.resolve()
        if real in above or real in excluded or (
            directory != top and (directory / VENV_FILE).is_file()
        ):
            continue
        for entry in sorted(directory.iterdir(), reverse=True):
            if is_skipped(entry.name):
                continue
            if entry.is_symlink():
                # 先が無いリンクと, 自分を指すリンクは, 送るものが無い
                if not entry.exists():
                    continue
                target = entry.resolve()
                if excluded & {target, *target.parents}:
                    # 前の実験を, 別の名前で送らない処理
                    continue
                if not target.is_relative_to(root):
                    check_outside(target, root)
                    outside.append(str(target))
                elif any(map(is_skipped, target.relative_to(root).parts)):
                    # 送らないもの (.env など) を, 別の名前で送らない処理
                    continue
            if entry.is_dir():
                stack.append((entry, above | {real}))
            elif entry.is_file():
                yield entry


def check_hidden(path: Path, top: Path) -> None:
    """
    隠しファイルか, 隠しフォルダの中ではないことを確認する関数

    Parameters
    ----------
    path: Path
        送る場所
    top: Path
        ここより下の名前だけを見るディレクトリ

    Returns
    ----------
    None
    """
    inside = path.relative_to(top) if path.is_relative_to(top) else path
    if any(
        part.startswith(".") and not part.startswith(STORE_PREFIX)
        for part in inside.parts
    ):
        raise ColabFilesError(
            "名前が「.」で始まるフォルダやファイルは、Colab に送れません: "
            f"{path}"
        )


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
    # 書いたパスがリンクの場合は, 先の場所も同じように確認. ホームやその上の
    # ディレクトリを送ると, 関係のないファイルまで外に出る
    for place in (path, path.resolve()):
        if (
            project_dir.is_relative_to(place)
            or Path.home().is_relative_to(place)
        ):
            raise ColabFilesError(
                "学習の設定か、プロジェクトの中のリンクが指す場所が広すぎる"
                f"ので、Colab に送れません: {path}。学習に使うデータの"
                "フォルダだけを指すように直してください。"
            )
        # 隠しフォルダの中 (.ssh など) は, 設定が指していても送らない
        check_hidden(place, Path.home())


def outermost(places: list[str]) -> list[str]:
    """
    場所の一覧から, 別の場所の中にあるものを除く関数

    Parameters
    ----------
    places: list[str]
        絶対パス

    Returns
    ----------
    outer: list[str]
        名前の順の絶対パス
    """
    outer: list[str] = []
    for place in sorted(set(places), key=lambda item: Path(item).parts):
        if not is_inside(place, outer):
            outer.append(place)

    return outer


def is_inside(place: str, tops: list[str]) -> bool:
    """
    場所が, 一覧のどれかと同じか, その中にあるかを判定する関数

    Parameters
    ----------
    place: str
        絶対パス
    tops: list[str]
        絶対パスの一覧

    Returns
    ----------
    inside: bool
        同じか中にあるかどうか
    """
    inside = any(Path(place).is_relative_to(top) for top in tops)

    return inside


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
        送るファイル, 大きさ, プロジェクトの外の場所 (リンクを解決した
        パス), 送る前の実験
    """
    outside: list[str] = []
    runs: list[str] = []
    real_runs = {run_dir.resolve(): run_dir for run_dir in run_dirs}
    excluded = set(real_runs)
    root = project_dir.resolve()
    tops = [project_dir]
    for path in config_paths(cfg, project_dir):
        # リンクの名前で書いた場所は, 先が替わると送るものも変わる. 送って
        # よいかは, 必ずリンクを解決した場所で判断
        real = path.resolve()
        within = path.is_relative_to(project_dir)
        # プロジェクトのファイルを集めるだけでは入らない場所
        apart = not within or any(
            map(is_skipped, path.relative_to(project_dir).parts)
        )
        # 前の実験の中かは, 書いた場所とリンクの先の両方で判断 (実験の中の
        # 重みを別の場所に移し, リンクを置いていることがある)
        places = {real, *real.parents, *(up.resolve() for up in path.parents)}
        used = [run for run in real_runs if run in places]
        for run in used:
            # 再開では同じ実験の履歴も読むので, 実験ごと送信
            excluded.discard(run)
            run_dir = real_runs[run]
            runs.append(str(run_dir))
            if not run_dir.is_relative_to(project_dir):
                check_outside(run_dir, project_dir)
                tops.append(run_dir)
        if any(map(real.is_relative_to, used)):
            # 実験の外の名前で書いた場所は, 実験を集めるだけでは入らない
            if apart and not any(
                path.is_relative_to(real_runs[run]) for run in used
            ):
                tops.append(path)
            continue
        if within:
            # 隠しファイルは送らないので, 学習が途中で失敗する前に通知
            check_hidden(path, project_dir)
        if real.is_relative_to(root):
            check_hidden(real, root)
        else:
            # プロジェクトの中の名前は確認済み. プロジェクト自体が隠し
            # フォルダの下にあっても断らないように, リンクの先だけを確認
            check_outside(real if within else path, project_dir)
            outside.append(str(real))
        if apart:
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
        files=list(files), size=size, outside=outermost(outside),
        runs=sorted(set(runs))
    )

    return plan


def check_confirmed(plan: SendPlan, confirmed: list[str]) -> None:
    """
    送る場所が, ユーザーが画面で確認したものだけであることを確認する関数

    画面で確認した後に, 設定やリンクが変わって送る場所が増えることがある.
    前の学習をやり直す場合も, 設定のファイルが書き換わっていることがある

    Parameters
    ----------
    plan: SendPlan
        これから送るもの
    confirmed: list[str]
        ユーザーが確認した, プロジェクトの外の場所と前の実験

    Returns
    ----------
    None
    """
    added = [
        place for place in plan.outside + plan.runs
        if not is_inside(place, confirmed)
    ]
    if added:
        raise ColabFilesError(
            "確認した後で、Colab に送る場所が増えています: "
            f"{'、'.join(added)}。学習を起動する画面で、送るものを確認して"
            "から始めてください。"
        )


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
