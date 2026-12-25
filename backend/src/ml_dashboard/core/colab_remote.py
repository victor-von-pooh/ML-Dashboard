"""
Colab の計算機の中で学習を動かし, 学習の記録を少しずつ返すスクリプト

colab_runner がこのファイルを Colab の計算機に送り, ノートブックのカーネルの
中で動かす. 計算機に ML-Dashboard は入っていないので, 標準ライブラリだけを
使う.

記録は, 番号を付けたまとまり (snap-1.json, snap-2.json, ...) で返す. 前の
まとまりを受け取った印 (ack-1 など) が届いてから次を作るので, 接続が切れても
記録は抜けない. 学習はカーネルの外のプロセスで動かし, カーネルは学習が
終わるまで待つ (Colab は, カーネルの動きと手元からの接続で, 計算機を残すかを
決めるため. カーネルが動いていても, 接続が 20 分ほど無いと計算機は終了する)
"""

import base64
import hashlib
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Any, Optional

# 送ったファイルを置く先の頭 (テストでは一時ディレクトリに替える)
ROOT_ENV = "ML_DASHBOARD_COLAB_ROOT"

# やり取りのファイルを置くディレクトリ (ROOT からのパス). Colab CLI は無い
# ディレクトリに送れないので, 計算機に初めからある所を使用
BASE_DIR = "content"

# 学習を止める要求のファイル (手元から直接送るので, 記録として返さない)
STOP_FILE = "STOP"

# まとまりの中に直接入れて返す大きさの上限 (超える分は別のファイルに分ける)
INLINE_BYTES = 1_000_000

# 別のファイルに分けるときの 1 つの大きさ (Colab の API は中身を 1 つの JSON で
# 返すので, 大きいままだと計算機と手元のメモリを使い切るため)
PART_BYTES = 64_000_000

# 大きいファイル (重みなど) とみなす大きさと, 学習中に返す間隔の秒数
# (エポックごとに書き直す重みを毎回返すと, 進み具合が届くのが遅れるため)
LARGE_BYTES = 8_000_000
LARGE_INTERVAL_SEC = 60.0

# 変わったものが無くても, 動いていることを伝えるために返す間隔の秒数
BEAT_SEC = 30.0

# 学習のプロセスを見る間隔の秒数
TICK_SEC = 1.0

# 学習が終わった後に, 手元からの反応を待つ秒数の上限. 接続が無ければ Colab が
# 先に計算機を終了するが, その時間は決まっていないので, 自分でも上限を決める
PICKUP_SEC = 3600.0

# 大きいまとまりを受け取っている途中に, 手元が置き直すファイル
TAKEN_FILE = "taken"

# 手元の見守るプロセスが計算機を解放するのを待つ秒数. 過ぎたら自分で返す
LEAVE_SEC = 60.0

# 計算機の中から Colab の管理のサーバーに頼むための, アドレスの環境変数
RUNTIME_ENV = "TBE_RUNTIME_ADDR"

# 計算機を返すのに失敗したときにやり直す回数と, 1 回に待つ秒数の上限
LEAVE_TRIES = 5
LEAVE_TIMEOUT = 30.0

# 手元から届くシグナルの名前
SIGNALS = {"INT": signal.SIGINT, "TERM": signal.SIGTERM}

Stamp = tuple[int, int]


class Courier:
    def __init__(self, root: Path, base: Path, output_dirs: list[str]):
        # 置く先と, 記録を探すディレクトリ (手元の絶対パス)
        self.root = root
        self.base = base
        self.output_dirs = output_dirs

        # 返した番号, 受け取られた番号, ファイルごとの返したときの状態,
        # 返したことのあるファイル, 出力の返した位置
        self.sequence = 0
        self.received = 0
        self.stamps: dict[str, Stamp] = {}
        self.returned: set[str] = set()
        self.offset = 0

        # 大きいファイルを返した時刻と, 最後に返した時刻と状態
        self.large_at = -LARGE_INTERVAL_SEC
        self.beat_at = -BEAT_SEC
        self.state = ""

        # 手元から最後に届いたシグナル (ライブラリを入れている間に届いた
        # 場合に, 学習を始めないために使用)
        self.interrupted: Optional[signal.Signals] = None

    def scan(self) -> dict[str, Stamp]:
        """
        出力先にあるファイルの今の状態を調べる関数

        Parameters
        ----------
        None

        Returns
        ----------
        stamps: dict[str, Stamp]
            手元の絶対パスから (大きさ, 更新の時刻) への対応
        """
        stamps: dict[str, Stamp] = {}
        for output_dir in self.output_dirs:
            top = self.root / output_dir.lstrip("/")
            for directory, _, names in os.walk(top):
                for name in names:
                    path = Path(directory) / name
                    if name == STOP_FILE or path.is_symlink():
                        continue
                    try:
                        info = path.stat()
                    except OSError:
                        # 調べる間に置き換わった一時ファイル
                        continue
                    key = "/" + path.relative_to(self.root).as_posix()
                    stamps[key] = (info.st_size, info.st_mtime_ns)

        return stamps

    def ready(self) -> bool:
        """
        次のまとまりを作ってよいかを判定する関数

        Parameters
        ----------
        None

        Returns
        ----------
        ready: bool
            前のまとまりを受け取った印が届いているかどうか
        """
        # 受け取られた印を見つけたら番号を記録し, 不要になったファイルを削除
        if self.received < self.sequence and (
            self.base / f"ack-{self.sequence}"
        ).exists():
            self.received = self.sequence
            self.clear()
        ready = self.received == self.sequence

        return ready

    def heard(self) -> tuple[int, int]:
        """
        手元が受け取りをどこまで進めたかを調べる関数

        Parameters
        ----------
        None

        Returns
        ----------
        progress: tuple[int, int]
            受け取られた番号と, 受け取りの途中の印が置かれた時刻 (前と
            違えば, 手元は動いている)
        """
        self.ready()
        try:
            taken = (self.base / TAKEN_FILE).stat().st_mtime_ns
        except OSError:
            taken = 0

        return self.received, taken

    def publish(
        self, state: str, return_code: Optional[int] = None
    ) -> bool:
        """
        前に返してから変わった記録を, 次のまとまりとして書き出す関数

        Parameters
        ----------
        state: str
            今していること (installing, training, finished)
        return_code: Optional[int] = None
            学習のプロセスの終了コード (finished のとき)

        Returns
        ----------
        published: bool
            書き出したかどうか (前のまとまりが受け取られていない場合と,
            返すものが無い場合は False)
        """
        if not self.ready():
            return False

        # 変わったファイルのうち, 大きいものは間隔を空けて返却
        final = state == "finished"
        now = time.monotonic()
        with_large = final or now - self.large_at >= LARGE_INTERVAL_SEC
        stamps = self.scan()
        changed = [
            key for key, stamp in stamps.items()
            if self.stamps.get(key) != stamp
            and (with_large or stamp[0] < LARGE_BYTES)
        ]
        removed = sorted(self.returned - set(stamps))
        output = self.read_output()
        if not (
            changed or removed or output or state != self.state
            or now - self.beat_at >= BEAT_SEC
        ):
            return False

        # 出力とファイルを 1 つの tar に入れて書き出し
        number = self.sequence + 1
        archive = self.base / f"snap-{number}.tar"
        kept = self.pack(archive, sorted(changed), output)
        meta = {
            "sequence": number, "state": state, "return_code": return_code,
            "removed": removed, "hostname": os.uname().nodename
        } | self.split(archive, number)
        write_atomic(
            self.base / f"snap-{number}.json", json.dumps(meta).encode()
        )

        # 返したものの記録
        self.sequence = number
        self.offset += len(output)
        self.state = state
        self.beat_at = now
        for key in kept:
            self.stamps[key] = stamps[key]
            self.returned.add(key)
            if stamps[key][0] >= LARGE_BYTES:
                self.large_at = now
        for key in removed:
            self.returned.discard(key)
            self.stamps.pop(key, None)

        return True

    def try_publish(
        self, state: str, return_code: Optional[int] = None
    ) -> bool:
        """
        まとまりを書き出し, 書けなければ次の回に任せる関数

        ディスクの空きが一時的に無いだけで, 学習を止めないようにするため

        Parameters
        ----------
        state: str
            今していること (publish と同じ)
        return_code: Optional[int] = None
            学習のプロセスの終了コード (publish と同じ)

        Returns
        ----------
        published: bool
            書き出したかどうか
        """
        try:
            published = self.publish(state, return_code)
        except OSError:
            published = False

        return published

    def read_output(self) -> bytes:
        """
        まだ返していない標準出力を読む関数

        Parameters
        ----------
        None

        Returns
        ----------
        output: bytes
            前に返した位置から後ろの出力 (長い場合は続きを次に回す)
        """
        try:
            with (self.base / "output.log").open("rb") as file:
                file.seek(self.offset)
                output = file.read(INLINE_BYTES // 2)
        except FileNotFoundError:
            output = b""

        return output

    def pack(
        self, archive: Path, keys: list[str], output: bytes
    ) -> list[str]:
        """
        出力とファイルを tar に書く関数

        Parameters
        ----------
        archive: Path
            書く tar のパス
        keys: list[str]
            入れるファイルの手元の絶対パス
        output: bytes
            標準出力の続き

        Returns
        ----------
        kept: list[str]
            入れられたファイル (書き込みの途中で読めなかったものは除く)
        """
        kept = []
        copy = self.base / "copy.tmp"
        with tarfile.open(archive, "w") as tar:
            info = tarfile.TarInfo("output")
            info.size = len(output)
            tar.addfile(info, io.BytesIO(output))
            for key in keys:
                path = self.root / key.lstrip("/")
                try:
                    # 学習が書き足している途中でも, tar に書く大きさと
                    # 中身がずれないように, 写してから追加
                    info = tarfile.TarInfo("files" + key)
                    info.mtime = path.stat().st_mtime
                    shutil.copyfile(path, copy)
                except OSError:
                    continue
                info.size = copy.stat().st_size
                with copy.open("rb") as file:
                    tar.addfile(info, file)
                kept.append(key)
        copy.unlink(missing_ok=True)

        return kept

    def split(self, archive: Path, number: int) -> dict[str, Any]:
        """
        tar を, まとまりの中に入れるか別のファイルに分ける関数

        Parameters
        ----------
        archive: Path
            tar のパス (分けた後に消す)
        number: int
            まとまりの番号

        Returns
        ----------
        fields: dict[str, Any]
            sha256 と, 小さい場合は中身 (inline), 大きい場合は分けた数
            (parts)
        """
        digest = hashlib.sha256()
        fields: dict[str, Any] = {"inline": None, "parts": 0}
        if archive.stat().st_size <= INLINE_BYTES:
            data = archive.read_bytes()
            digest.update(data)
            fields["inline"] = base64.b64encode(data).decode("ascii")
        else:
            with archive.open("rb") as file:
                while data := file.read(PART_BYTES):
                    digest.update(data)
                    part = self.base / f"snap-{number}.part-{fields['parts']}"
                    part.write_bytes(data)
                    fields["parts"] += 1
        archive.unlink()
        fields["sha256"] = digest.hexdigest()

        return fields

    def clear(self) -> None:
        """
        受け取られたまとまりのファイルを消す関数 (ディスクを使い切らないため)

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        for path in self.base.glob(f"snap-{self.sequence}.*"):
            path.unlink(missing_ok=True)
        (self.base / f"ack-{self.sequence}").unlink(missing_ok=True)


def write_atomic(path: Path, data: bytes) -> None:
    """
    書きかけを読まれないように, 一時ファイルから置き換えて書く関数

    Parameters
    ----------
    path: Path
        書くパス
    data: bytes
        中身

    Returns
    ----------
    None
    """
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, path)


def unpack(root: Path, base: Path, parts: int) -> None:
    """
    手元から届いたプロジェクトとデータを, 手元と同じ絶対パスに置く関数

    Parameters
    ----------
    root: Path
        置く先の頭
    base: Path
        やり取りのファイルのディレクトリ
    parts: int
        分けて届いた tar の数

    Returns
    ----------
    None
    """
    bundle = base / "bundle.tar.gz"
    with bundle.open("wb") as file:
        for index in range(parts):
            part = base / f"bundle.part-{index}"
            with part.open("rb") as source:
                shutil.copyfileobj(source, file)
            part.unlink()
    with tarfile.open(bundle, "r:gz") as tar:
        tar.extractall(root, filter="data")
    bundle.unlink()


def install_command(packages: list[str]) -> list[str]:
    """
    計算機の Python にライブラリを入れるコマンドを返す関数

    Parameters
    ----------
    packages: list[str]
        pip に渡す指定

    Returns
    ----------
    command: list[str]
        引数のリスト (計算機に入っている PyTorch はそのまま使う)
    """
    uv = shutil.which("uv")
    if uv is None:
        command = [sys.executable, "-m", "pip", "install", *packages]
        return command
    command = [
        uv, "pip", "install", "--no-sources", "--python", sys.executable,
        "--break-system-packages", *packages
    ]

    return command


def forward_signals(
    courier: Courier, process: "subprocess.Popen[bytes]"
) -> None:
    """
    手元から届いたシグナルを, 届いた順に学習のプロセスへ送る関数

    Parameters
    ----------
    courier: Courier
        記録を返すもの
    process: subprocess.Popen[bytes]
        学習のプロセス

    Returns
    ----------
    None
    """
    requests = sorted(
        courier.base.glob("signal-*"),
        key=lambda path: int(path.name.split("-")[1])
    )
    for path in requests:
        name = path.read_text().strip()
        if name not in SIGNALS:
            # 届いている途中のファイル. 次の回に読むので残す決まり
            break
        path.unlink()
        courier.interrupted = SIGNALS[name]
        try:
            os.killpg(process.pid, SIGNALS[name])
        except (ProcessLookupError, PermissionError):
            # 既に終わったプロセス (macOS では PermissionError になる)
            pass


def watch(
    command: list[str], cwd: Path, env: dict[str, str], courier: Courier,
    state: str
) -> int:
    """
    コマンドを動かし, 終わるまで記録を返し続ける関数

    Parameters
    ----------
    command: list[str]
        動かすコマンド
    cwd: Path
        作業ディレクトリ
    env: dict[str, str]
        環境変数
    courier: Courier
        記録を返すもの
    state: str
        動かしている間の状態の名前

    Returns
    ----------
    return_code: int
        終了コード
    """
    with (courier.base / "output.log").open("ab") as output:
        process = subprocess.Popen(
            command, cwd=cwd, env=env, stdout=output,
            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            start_new_session=True
        )
    try:
        while process.poll() is None:
            forward_signals(courier, process)
            courier.try_publish(state)
            time.sleep(TICK_SEC)
    finally:
        # エラーで抜けるときに, 学習だけを残さない処理
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
    return_code = process.returncode

    return return_code


def train(
    job: dict[str, Any], root: Path, courier: Courier
) -> int:
    """
    プロジェクトを置き, ライブラリを入れて, 学習を動かす関数

    Parameters
    ----------
    job: dict[str, Any]
        手元から届いた学習の指定
    root: Path
        置く先の頭
    courier: Courier
        記録を返すもの

    Returns
    ----------
    return_code: int
        ライブラリを入れるコマンドか学習の終了コード. ライブラリを入れて
        いる間に中断された場合は, シグナルで終わったときの値
    """
    unpack(root, courier.base, job["parts"])

    # 送ったファイルは変わるまで返さないように, 今の状態を記録
    courier.stamps = courier.scan()

    # ノートブックの描画の設定は, 学習のプロセスでは使えないので除外
    env = {
        key: value for key, value in os.environ.items()
        if key != "MPLBACKEND"
    }
    project = root / job["project"].lstrip("/")
    if job["packages"]:
        command = install_command(job["packages"])
        return_code = watch(command, project, env, courier, "installing")
        if courier.interrupted is not None:
            return -courier.interrupted
        if return_code != 0:
            return return_code

    config = root / job["config"].lstrip("/")
    return_code = watch(
        [sys.executable, job["script"], "--experiment", str(config)],
        project, env | job["env"], courier, "training"
    )

    return return_code


def deliver(courier: Courier, return_code: int) -> None:
    """
    最後のまとまりを返し, 受け取られるのを待つ関数

    手元が受け取りを進めている間は, 待つ上限を数え直す. 大きい重みの受け取りに
    時間がかかっても, 途中で計算機を返して結果を失わないようにするため

    Parameters
    ----------
    courier: Courier
        記録を返すもの
    return_code: int
        学習の終了コード

    Returns
    ----------
    None
    """
    limit = time.monotonic() + PICKUP_SEC
    heard = courier.heard()
    published = False
    while time.monotonic() < limit:
        progress = courier.heard()
        if progress != heard:
            heard = progress
            limit = time.monotonic() + PICKUP_SEC
        if published:
            if courier.ready():
                return
        elif (
            (courier.base / "output.log").stat().st_size - courier.offset
            > INLINE_BYTES // 2
        ):
            # 出力の残りが長い場合は, 全て返してから最後のまとまりを作成
            courier.try_publish("training")
        else:
            published = courier.try_publish("finished", return_code)
        time.sleep(TICK_SEC)


def leave() -> None:
    """
    手元から解放されずに残った計算機を, Colab に返す関数

    計算機は手元の見守るプロセスが解放する. 手元から解放できず, Colab も
    終了しないと, 学習が終わった後も残高が減り続けるので, 自分でも返す.
    頼み方は Colab の google.colab.runtime.unassign と同じ

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    time.sleep(LEAVE_SEC)
    address = os.environ.get(RUNTIME_ENV)
    if address is None:
        return
    request = urllib.request.Request(
        f"http://{address}/unassign", method="POST"
    )
    for _ in range(LEAVE_TRIES):
        try:
            urllib.request.urlopen(request, timeout=LEAVE_TIMEOUT).close()
        except OSError:
            time.sleep(TICK_SEC)
        else:
            return


def main() -> None:
    """
    カーネルの中で動かす本体の関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 割り込みを無視する設定は子のプロセスに引き継がれ, 中断が学習に
    # 届かなくなるので, 受け付ける設定に変更
    signal.signal(signal.SIGINT, signal.default_int_handler)

    root = Path(os.environ.get(ROOT_ENV, "/"))
    base = root / BASE_DIR
    job = json.loads((base / "job.json").read_text(encoding="utf-8"))
    courier = Courier(root, base, job["output_dirs"])
    (base / "output.log").touch()
    try:
        return_code = train(job, root, courier)
    except Exception:
        # 理由を手元の標準出力で読めるように, 出力に書いてから終了
        with (base / "output.log").open("a", encoding="utf-8") as output:
            output.write(traceback.format_exc())
        return_code = 1
    try:
        deliver(courier, return_code)
    finally:
        leave()


if __name__ == "__main__":
    main()
