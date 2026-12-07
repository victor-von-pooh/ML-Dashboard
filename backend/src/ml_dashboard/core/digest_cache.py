"""
ファイルのハッシュ値を, 変わらない間はキャッシュした値で返す仕組み

大きなファイルを何度も読み直さないためのキャッシュ. 値が古くならないよう,
ファイルの識別情報 (デバイス, inode, 大きさ, 更新と変更の時刻) が全て同じ間だけ
使う
"""

import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path

# キャッシュするパスの数の上限
MAX_ENTRIES = 1000

# 更新か変更の時刻が今にこれより近いファイルはキャッシュしない時間 (ナノ秒)
# タイムスタンプの精度の範囲で続けて書き換えると, 識別情報が変わらないため
RACY_NS = 2_000_000_000


class DigestCache:
    def __init__(self, limit: int = MAX_ENTRIES) -> None:
        # パスごとの, ファイルの識別情報とハッシュ値 (古い順)
        self.entries: OrderedDict[str, tuple[tuple[int, ...], str]] = (
            OrderedDict()
        )
        self.limit = limit
        self.racy_ns = RACY_NS
        self.lock = threading.Lock()

    def digest(self, path: Path, compute: Callable[[Path], str]) -> str:
        """
        ファイルのハッシュ値を, 同じファイルならキャッシュした値で返す関数

        識別情報はリンクを辿った先のファイルのもの. 変更の時刻 (ctime) は
        書き込みで必ず進み, 更新の時刻を戻しても変えられないので, 大きさと
        更新の時刻が同じ書き換えも見分けられる. 更新か変更の時刻が今に近い
        (RACY_NS 以内の) ファイルはキャッシュせず, 毎回求める

        Parameters
        ----------
        path: Path
            ファイル
        compute: Callable[[Path], str]
            キャッシュに無い場合にハッシュ値を求める関数
            (エラーはキャッシュしない)

        Returns
        ----------
        digest: str
            ハッシュ値
        """
        # 求める前の識別情報
        # (求めている間の書き換えは, 次に呼んだときに見つかる)
        found = path.stat()
        identity = (
            found.st_dev, found.st_ino, found.st_size, found.st_mtime_ns,
            found.st_ctime_ns
        )
        key = str(path)
        with self.lock:
            cached = self.entries.get(key)
        if cached is not None and cached[0] == identity:
            return cached[1]

        digest = compute(path)
        recent = max(found.st_mtime_ns, found.st_ctime_ns)
        if time.time_ns() - recent < self.racy_ns:
            return digest
        with self.lock:
            self.entries.pop(key, None)
            self.entries[key] = (identity, digest)
            self.forget()

        return digest

    def forget(self) -> None:
        """
        キャッシュした数が上限を超えたら, 消えたファイルと古いものを捨てる関数

        呼ぶ側が lock を持つ

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        if len(self.entries) <= self.limit:
            return

        # 消えたファイルの分の破棄
        for key in list(self.entries):
            if not os.path.lexists(key):
                del self.entries[key]

        # 先にキャッシュしたものの破棄
        while len(self.entries) > self.limit:
            self.entries.popitem(last=False)
