"""
進捗で実験と比べるデータセットのハッシュ値を, 今の data.dataset から求める

ML-Found の read_dataset_mark (ml_found.experiment.dataset_mark) と同じ規則で,
実験の source.yaml に残る dataset.sha256 と比べられる値を求める. ML-Found を
通さないのは, ML-Found のパッケージを読み込むと PyTorch まで読み込み,
起動の直後の最初の進捗が数秒かかるため (docs/DESIGN.md の「学習・評価の
段階の進み」). 規則のずれは, ML-Found の submodule を上げたときに, 同じ
場所を両方で求めて比べるテストと, ML-Found の規則のソースのハッシュ値を
固定したテスト (tests/test_dataset_digest.py) で分かる
"""

import hashlib
import os
import stat
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException

# データセットの場所を書く config の項目
DATASET_KEY = "data.dataset"

# データセットのディレクトリが持つ説明のファイルの名前
DATASET_FILE = "dataset.yaml"

# 読み込みの 1 回の大きさ
CHUNK_BYTES = 1 << 20

# ディレクトリを表す場所の終わり (table.csv/ と table.csv/.)
TRAILING_SEPARATORS = ("/", "/.", os.sep, os.sep + ".")

# Windows のジャンクションの目印
JUNCTION_TAG = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)


def hash_file(path: Path) -> tuple[Optional[str], Optional[str]]:
    """
    普通のファイルの中身の sha256 を, 全体を持たずに求める関数

    Parameters
    ----------
    path: Path
        ファイルの場所 (リンクは辿る)

    Returns
    ----------
    sha256: Optional[str]
        中身の SHA-256 (16 進の小文字), 求められなかった場合は None
    reason: Optional[str]
        求められなかった理由 (missing, invalid, not_file, unreadable),
        求めた場合は None
    """
    # FIFO で止まらないように O_NONBLOCK で開き, 普通のファイルかは開いた
    # 後に確かめる (確かめてから開くと, その間に入れ替えられるため)
    flags = (
        os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    try:
        fd = os.open(path, flags)
    except (FileNotFoundError, NotADirectoryError):
        return None, "missing"
    except ValueError:
        return None, "invalid"
    except OSError:
        return None, "unreadable"

    # 一定の大きさずつ読み, 途中のエラーは読めないものとする
    digest = hashlib.sha256()
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None, "not_file"
        while chunk := os.read(fd, CHUNK_BYTES):
            digest.update(chunk)
    except (OSError, ValueError):
        return None, "unreadable"
    finally:
        os.close(fd)

    return digest.hexdigest(), None


def is_link(path: Path) -> bool:
    """
    場所がシンボリックリンクか Windows のジャンクションかを返す関数

    Parameters
    ----------
    path: Path
        場所

    Returns
    ----------
    linked: bool
        リンクかジャンクションなら True. 無い場合と確かめられない場合は
        False
    """
    try:
        info = os.lstat(path)
    except (OSError, ValueError):
        return False
    linked = stat.S_ISLNK(info.st_mode) or (
        getattr(info, "st_reparse_tag", 0) == JUNCTION_TAG
    )

    return linked


def check_climbs(path: Path) -> Optional[str]:
    """
    正規化する前の場所の .. が, OS の辿り方と同じ場所に上がるかを確かめる
    関数

    Parameters
    ----------
    path: Path
        正規化する前の絶対パス

    Returns
    ----------
    reason: Optional[str]
        .. の直前がリンクなら link, 無いかディレクトリでなければ missing.
        問題が無ければ None
    """
    # 先頭から 1 つずつ辿り, .. の直前の場所を確かめる
    current = Path(path.anchor)
    for part in path.parts[1:]:
        if part != "..":
            current = current / part
            continue
        if is_link(current):
            return "link"
        if not os.path.isdir(current):
            return "missing"
        current = current.parent

    return None


def rebase_on_project(path: Path, root: Path) -> Path:
    """
    プロジェクトの別の書き方から辿った絶対パスを, 解決したプロジェクトの
    場所からのパスに直す関数

    Parameters
    ----------
    path: Path
        正規化した絶対パス
    root: Path
        プロジェクトのディレクトリ (解決した絶対パス)

    Returns
    ----------
    rebased: Path
        プロジェクトの中なら root からのパス (macOS の /tmp と /private/tmp
        のように, 途中までがプロジェクトそのものを指す場合も). それ以外は
        元のパス
    """
    if path.is_relative_to(root):
        return path
    rebased = path
    for parent in reversed(path.parents):
        if os.path.realpath(parent) == str(root):
            rebased = root / path.relative_to(parent)
            break

    return rebased


def dataset_sha256(
    cfg: Any, project_dir: Path,
    hasher: Callable[[Path], tuple[Optional[str], Optional[str]]] = hash_file
) -> Optional[str]:
    """
    config の data.dataset が指すデータセットのハッシュ値を, ML-Found の
    read_dataset_mark が status を hashed にする場合だけ求める関数

    Parameters
    ----------
    cfg: Any
        default の config (DictConfig)
    project_dir: Path
        プロジェクトのディレクトリ
    hasher: Callable[[Path], tuple[Optional[str], Optional[str]]]
        ファイルの sha256 の求め方 (キャッシュのあるものに替えられる.
        hash_file と同じ値を返すこと)

    Returns
    ----------
    sha256: Optional[str]
        ハッシュ値. data.dataset が無い, 空, 文字でない, 参照を解決できない,
        場所として読めない, 場所に何も無い, 普通のファイルでない, 読めない
        場合は None
    """
    # 場所として読めない値は比べない
    try:
        value = OmegaConf.select(
            cfg, DATASET_KEY, throw_on_resolution_failure=True
        )
    except OmegaConfBaseException:
        return None
    if not isinstance(value, str) or not value.strip():
        return None

    # 相対パスはプロジェクトから辿り (~ はホームに展開), リンクを辿らずに
    # 正規化する. プロジェクトの場所を解決できない場合も読めないものとする
    try:
        root = project_dir.resolve()
        raw = Path(value).expanduser()
        if not raw.is_absolute():
            raw = root / raw
        path = rebase_on_project(Path(os.path.normpath(raw)), root)
        is_dir = os.path.isdir(path)
        climb = check_climbs(raw)
    except (OSError, ValueError, RuntimeError):
        return None

    # リンクの後の .. と, 末尾が区切りの書き方 (ディレクトリの書き方) の
    # ファイルは求めない
    if climb is not None:
        return None
    if not is_dir and value.endswith(TRAILING_SEPARATORS):
        return None

    # ディレクトリは中の dataset.yaml, ファイル 1 つのデータセットは
    # そのファイルの中身
    target = path / DATASET_FILE if is_dir else path
    sha256, _ = hasher(target)

    return sha256
