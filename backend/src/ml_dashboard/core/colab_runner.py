"""
Colab で動く学習を, 手元から見守るプロセス

ジョブの管理 (JobManager) は, 手元の学習のプロセスの代わりにこのプロセスを
起動する. このプロセスは, GPU の確保, プロジェクトとデータの送信, 学習の開始,
記録の受け取り, GPU の解放をする. 記録は手元で学習したときと同じ場所に置き,
終了コードも学習のプロセスと同じにするので, 進み具合, 中断, 結果の画面は
手元の学習と同じ仕組みで動く
"""

import base64
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import IO, Any, Optional

from ml_dashboard.core import colab_remote
from ml_dashboard.core.colab_cli import (
    TRANSFER_TIMEOUT,
    ColabError,
    Machine,
    MissingFileError,
    NoMachineError,
    last_line,
    stop_process,
)
from ml_dashboard.core.colab_files import (
    STOP_FILE,
    ColabFilesError,
    apply_snapshot,
    write_bundle,
)
from ml_dashboard.core.colab_spec import (
    MACHINE_FILE,
    MACHINE_LIFE_SEC,
    ColabSpec,
    read_machine,
    read_spec,
    write_machine,
    write_status,
)
from ml_dashboard.core.jobs import JOB_ENV, TELEMETRY_ENV
from ml_dashboard.core.run_files import RunFileError, read_plain

# 計算機でのやり取りのファイルの場所
REMOTE_DIR = "/" + colab_remote.BASE_DIR

# 次のまとまりを受け取りに行く間隔の秒数
POLL_SEC = 3.0

# まとまりが届かないときに, 計算機がまだあるかを確認するまでの秒数
QUIET_SEC = 90.0

# 計算機はあるのにまとまりを受け取れず, 学習が止まったとみなす秒数 (計算機は
# 変わったものが無くても 30 秒ごとに返す)
STALL_SEC = 600.0

# 届いたまとまりが壊れていたときに, 受け取り直す回数
FETCH_TRIES = 3

# 学習を始める CLI が先に終わったときに, 最初のまとまりを待つ秒数
START_SEC = 30.0

# カーネルにつないだ CLI の出力を書くファイル
EXEC_LOG = "colab_exec.log"

# 学習の間に, カーネルにつなぎ直す間隔の秒数と, つないだ CLI が先に終わって
# いた場合の間隔の秒数. Colab は, カーネルにつないだものが 20 分ほど無いと,
# 学習の途中でも計算機を終了する (ファイルの受け取りは, つないだことに
# ならない). PC のスリープなどで接続が切れても CLI は動いたままのことがあり,
# 切れたかが分からないので, 動いていてもつなぎ直す
HOLD_SEC = 300.0
HOLD_RETRY_SEC = 30.0

# 解放に失敗したときにやり直す回数と間隔の秒数
RELEASE_TRIES = 4
RELEASE_WAIT_SEC = 3.0

# 学習を続けられなかった理由の行の頭. 画面 (lib/failure.ts) が, 学習の
# スクリプトが書いた理由と区別するのに使用
FAILED_PREFIX = "失敗: "

# STOP のファイルの大きさの上限 (now と書くだけの小さいファイル)
STOP_BYTES = 1024

# 手元に届いたシグナルから, 学習のプロセスに送る名前への対応
SIGNAL_NAMES = {signal.SIGINT: "INT", signal.SIGTERM: "TERM"}


class StoppedError(Exception):
    # 学習を始める前に中断を要求されたエラー
    pass


def local_timezone() -> str:
    """
    手元のタイムゾーンを, 環境変数 TZ に書く形で返す関数

    ML-Found は実験のディレクトリの名前を学習のプロセスの時刻で付け,
    ダッシュボードは手元の時刻と比べて実験を探す. Colab の時刻は UTC なので,
    手元にそろえる

    Parameters
    ----------
    None

    Returns
    ----------
    timezone: str
        Asia/Tokyo のような名前, 分からない場合は UTC との差で書いた形
    """
    value = os.environ.get("TZ", "")
    if re.fullmatch(r"[A-Za-z_]+(/[A-Za-z0-9_+-]+)+", value):
        return value
    link = os.path.realpath("/etc/localtime")
    if "zoneinfo/" in link:
        return link.split("zoneinfo/", 1)[1]

    # TZ の符号は UTC より進んでいる場合に負
    offset = time.localtime().tm_gmtoff
    sign = "-" if offset >= 0 else "+"
    hours, minutes = divmod(abs(offset) // 60, 60)
    timezone = f"LOCAL{sign}{hours:02d}:{minutes:02d}"

    return timezone


def size_text(size: int) -> str:
    """
    ファイルの大きさを, 読みやすい単位の文字にする関数

    Parameters
    ----------
    size: int
        大きさ (バイト)

    Returns
    ----------
    text: str
        KB, MB, GB のどれかで書いた大きさ
    """
    if size < 1_000_000:
        text = f"{math.ceil(size / 1e3)} KB"
    elif size < 1_000_000_000:
        text = f"{size / 1e6:.1f} MB"
    else:
        text = f"{size / 1e9:.1f} GB"

    return text


def training_env(job_id: str) -> dict[str, str]:
    """
    Colab の学習のプロセスに足す環境変数を返す関数

    手元の環境変数は送らない (トークンなどの秘密を外に出さないため)

    Parameters
    ----------
    job_id: str
        ジョブの ID

    Returns
    ----------
    env: dict[str, str]
        環境変数. HOME は, config の ~ が手元と同じ場所を指すように
        手元と同じ場所
    """
    env = {
        "HOME": str(Path.home()), "TZ": local_timezone(), JOB_ENV: job_id,
        "PYTHONUNBUFFERED": "1", TELEMETRY_ENV[0]: TELEMETRY_ENV[1]
    }

    return env


class Runner:
    def __init__(
        self, job_dir: Path, spec: ColabSpec, machine: Machine,
        output: IO[bytes], poll_sec: float
    ):
        # 学習の指定, 計算機, 標準出力 (ジョブの output.log)
        self.job_dir = job_dir
        self.spec = spec
        self.machine = machine
        self.output = output
        self.poll_sec = poll_sec
        self.output_dirs = [Path(path).resolve() for path in spec.output_dirs]

        # 計算機のカーネルで学習を動かしている CLI のプロセスと, 最初の
        # まとまりが届いたか
        self.process: Optional[subprocess.Popen[bytes]] = None
        self.held_at = 0.0
        self.received = False

        # 届いたシグナルと, 計算機に送ったシグナルの数
        self.signals: list[str] = []
        self.sent_signals = 0

        # 届いた実験と, 計算機に送った STOP の中身
        self.run_dirs: set[Path] = set()
        self.stops: dict[Path, bytes] = {}

        # 接続が切れていることを伝えたか, 後片付けの様子を書かないか
        self.disconnected = False
        self.quiet = False

        # 学習が始まるまでの間に, 今していること (始まった後は None)
        self.stage: Optional[str] = None

    def say(self, text: str) -> None:
        """
        していることを標準出力に書く関数

        書けなくても止まらない. ディスクの空きが無いときに, 書けないことが
        原因で GPU の解放まで進めなくなるのを防ぐため

        Parameters
        ----------
        text: str
            画面で読む文

        Returns
        ----------
        None
        """
        if self.quiet:
            return
        try:
            self.output.write(f"[Colab] {text}\n".encode())
            self.output.flush()
        except OSError:
            pass

    def show(self, text: Optional[str]) -> None:
        """
        今していることを, 画面のジョブの状態に出す関数

        Parameters
        ----------
        text: Optional[str]
            画面で読む文, 出すことが無くなった場合は None

        Returns
        ----------
        None
        """
        try:
            write_status(self.job_dir, text)
        except OSError:
            # say と同じく, 書けなくても止まらない決まり
            pass

    def enter(self, stage: str) -> None:
        """
        学習を始める前の, 次の作業に移ったことを伝える関数

        Parameters
        ----------
        stage: str
            今していること

        Returns
        ----------
        None
        """
        self.stage = stage
        self.show(stage)
        self.say(stage)

    def on_signal(self, number: int, _frame: object) -> None:
        """
        届いたシグナルを記録する関数 (送るのは見守りの繰り返しの中)

        Parameters
        ----------
        number: int
            シグナルの番号
        _frame: object
            使わない

        Returns
        ----------
        None
        """
        self.signals.append(SIGNAL_NAMES[signal.Signals(number)])

    def check_stopped(self) -> None:
        """
        学習を始める前に中断を要求されていれば, 止める関数

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        if self.signals:
            raise StoppedError("学習を始める前に止めました。")

    def run(self) -> int:
        """
        GPU の確保から解放までを行う関数

        Parameters
        ----------
        None

        Returns
        ----------
        return_code: int
            学習のプロセスの終了コード
        """
        try:
            self.prepare()
            return_code = self.follow()
        finally:
            self.release()

        return return_code

    def prepare(self) -> None:
        """
        計算機を確保し, プロジェクトとデータを送って, 学習を始める関数

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        with tempfile.TemporaryDirectory() as directory:
            self.enter("送るファイルをまとめています。")
            parts = write_bundle(
                [Path(path) for path in self.spec.files], Path(directory)
            )
            self.check_stopped()

            # 確保の途中で止まっても解放できるように, 頼む前に記録
            self.enter(f"GPU ({self.spec.gpu}) を確保しています。")
            write_machine(self.job_dir, "allocating")
            try:
                self.machine.allocate(self.spec.gpu)
            except ColabError as error:
                # 断られた場合は, 解放するものは無い
                if isinstance(error, NoMachineError):
                    (self.job_dir / MACHINE_FILE).unlink()
                # 待っている間に中断を要求されていれば, 失敗ではなく中断
                self.check_stopped()
                raise
            write_machine(self.job_dir, "allocated")
            self.check_stopped()

            size = sum(part.stat().st_size for part in parts)
            self.enter(
                f"プロジェクトとデータを送っています ({size_text(size)})。"
            )
            for index, part in enumerate(parts):
                self.machine.upload(part, f"{REMOTE_DIR}/bundle.part-{index}")
                self.check_stopped()
            job = Path(directory) / "job.json"
            job.write_text(
                json.dumps({
                    "project": self.spec.project, "script": self.spec.script,
                    "config": self.spec.config,
                    "output_dirs": self.spec.output_dirs,
                    "packages": self.spec.packages, "parts": len(parts),
                    "env": training_env(self.spec.job_id)
                }), encoding="utf-8"
            )
            self.machine.upload(job, f"{REMOTE_DIR}/job.json")
            self.machine.upload(
                Path(colab_remote.__file__), f"{REMOTE_DIR}/remote.py"
            )

            # カーネルに送るのは, 置いたスクリプトを動かす行だけ
            self.check_stopped()
            launcher = self.job_dir / "colab_launch.py"
            launcher.write_text(
                "import runpy\n"
                f'runpy.run_path("{REMOTE_DIR}/remote.py", '
                'run_name="__main__")\n'
            )
            self.enter(
                "学習に使うライブラリを Colab に入れています。終わると学習が"
                "始まります。"
            )
            self.process = self.machine.execute(
                launcher, self.job_dir / EXEC_LOG
            )
            self.held_at = time.time()

    def follow(self) -> int:
        """
        学習が終わるまで, 記録を受け取り続ける関数

        Parameters
        ----------
        None

        Returns
        ----------
        return_code: int
            学習のプロセスの終了コード
        """
        sequence = 1
        while True:
            meta = self.receive(sequence)
            self.received = True
            if self.stage is not None and meta["state"] != "installing":
                self.stage = None
                self.show(None)
            if meta["state"] == "finished":
                # 失敗した学習では, 画面が出力の最後の行から理由を読む.
                # 後片付けの行を続けて書かない
                self.quiet = int(meta["return_code"]) != 0
                self.say("学習の記録を全て受け取りました。")
                return int(meta["return_code"])
            sequence += 1
            time.sleep(self.poll_sec)

    def receive(self, sequence: int) -> dict[str, Any]:
        """
        次のまとまりが届くのを待ち, 手元に置いて, 受け取った印を送る関数

        Parameters
        ----------
        sequence: int
            まとまりの番号

        Returns
        ----------
        meta: dict[str, Any]
            まとまりの説明 (状態, 終了コードなど)
        """
        with tempfile.TemporaryDirectory() as directory:
            place = Path(directory)
            archive = place / "snap.tar"
            for _ in range(FETCH_TRIES):
                meta = self.fetch(sequence, archive)
                if meta is not None:
                    break
            else:
                raise ColabError(
                    f"Colab から届いた記録が、{FETCH_TRIES} 回続けて壊れて"
                    "いました。受け取った所までの記録は残っています。"
                )
            placed = apply_snapshot(
                archive, meta["removed"], meta["hostname"], self.output_dirs,
                self.output
            )
            self.run_dirs |= {
                path.parent for path in placed if path.name == "run.json"
            }
            ack = place / "ack"
            ack.write_text("ok")
            self.wait(partial(
                self.machine.upload, ack, f"{REMOTE_DIR}/ack-{sequence}"
            ))

        return meta

    def fetch(
        self, sequence: int, archive: Path
    ) -> Optional[dict[str, Any]]:
        """
        まとまりを受け取り, 壊れていないかを確認する関数

        Parameters
        ----------
        sequence: int
            まとまりの番号
        archive: Path
            書く tar のパス

        Returns
        ----------
        meta: Optional[dict[str, Any]]
            まとまりの説明, 壊れていた場合は None
        """
        meta_path = archive.with_name("meta.json")
        self.wait(partial(
            self.machine.download, f"{REMOTE_DIR}/snap-{sequence}.json",
            meta_path
        ))
        try:
            meta: dict[str, Any] = json.loads(meta_path.read_bytes())
        except ValueError:
            return None
        if meta["inline"] is not None:
            archive.write_bytes(base64.b64decode(meta["inline"]))
        else:
            taken = archive.with_name("taken")
            taken.write_text("ok")
            with archive.open("wb") as file:
                for index in range(meta["parts"]):
                    # 受け取りの途中で, 計算機が自分を返さないように通知
                    self.wait(partial(
                        self.machine.upload, taken,
                        f"{REMOTE_DIR}/{colab_remote.TAKEN_FILE}"
                    ))
                    part = archive.with_name("part")
                    remote = f"{REMOTE_DIR}/snap-{sequence}.part-{index}"
                    self.wait(partial(self.machine.download, remote, part))
                    with part.open("rb") as source:
                        shutil.copyfileobj(source, file)
        with archive.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if digest != meta["sha256"]:
            return None

        return meta

    def wait(self, action: Callable[[], None]) -> None:
        """
        送受信が通るまで, 中断の要求を送りながら繰り返す関数

        接続できない間は待ち続ける. 計算機が残っている間 (接続が切れてから
        20 分ほど) は学習も続き, 接続が戻れば続きを受け取れるため. ログイン
        を求められた場合も待つ. CLI は, スリープから戻った直後などにログイン
        の更新に 1 回失敗しただけでも, ログインを求めるため

        Parameters
        ----------
        action: Callable[[], None]
            送受信

        Returns
        ----------
        None
        """
        # 計算機はあるのに受け取れない間の長さ, 前の回の時刻, 計算機が
        # あるかを前に確認した時刻
        waited = 0.0
        before = time.monotonic()
        checked = before
        while True:
            reason = None
            try:
                self.forward()
                action()
            except MissingFileError:
                self.report_connection(True)
                self.hold()
                self.check_started(waited)
            except ColabError as error:
                reason = str(error)
            else:
                self.report_connection(True)
                self.hold()
                return

            # 接続が切れて 1 回の送受信が長く待たされることがある. 学習が
            # 止まったとみなさないように, 1 回で数える長さを制限
            now = time.monotonic()
            waited += min(now - before, QUIET_SEC)
            before = now
            if now - checked >= QUIET_SEC:
                exists = self.machine.exists()
                checked = time.monotonic()
                if exists is False:
                    raise ColabError(
                        "Colab の計算機が無くなりました。この PC が 20 分ほど"
                        " Colab に接続できなかったか、Colab の残高が無くなった"
                        "か、Colab を続けて使える時間の上限を超えた可能性が"
                        "あります。受け取った所までの記録は残っています。"
                    )
                if exists is None:
                    self.report_connection(False)
                    waited = 0.0
            if waited >= STALL_SEC:
                detail = f" ({reason})" if reason else ""
                raise ColabError(
                    f"Colab からの記録が届かなくなりました{detail}。学習が"
                    "途中で止まった可能性があります。受け取った所までの記録は"
                    "残っています。もう一度学習を始めてください。"
                )
            time.sleep(self.poll_sec)

    def hold(self) -> None:
        """
        学習の間, 計算機のカーネルにつないだままにする関数

        カーネルは学習が終わるまで空かないので, 何もしないスクリプトを
        送ると, CLI はつないだまま順番を待つ. 呼ぶのは送受信が通った直後
        だけにする. 接続が切れている間に起動すると, CLI が計算機を無くなった
        と取り違えて, 手元の記録を消すことがあるため

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        if not self.received or self.process is None:
            return

        # スリープの間も進む時計で数え, 戻ったらすぐにつなぎ直す処理
        age = time.time() - self.held_at
        ended = self.process.poll() is not None
        if 0 <= age < (HOLD_RETRY_SEC if ended else HOLD_SEC):
            return
        self.held_at = time.time()
        stop_process(self.process)
        try:
            script = self.job_dir / "colab_hold.py"
            script.write_text("pass\n")
            self.process = self.machine.execute(
                script, self.job_dir / EXEC_LOG
            )
        except (ColabError, OSError):
            # 記録は受け取れるので, 止めずに次の回でやり直す決まり
            pass

    def check_started(self, waited: float) -> None:
        """
        学習を始められずに CLI が終わっていれば, 理由を付けてエラーにする関数

        まとまりが届いた後は確認しない. 接続が切れると CLI は先に終わるが,
        学習は Colab で続くため

        Parameters
        ----------
        waited: float
            まとまりを待っている秒数

        Returns
        ----------
        None
        """
        if (
            self.received or self.process is None
            or self.process.poll() is None or waited < START_SEC
        ):
            return
        log = (self.job_dir / EXEC_LOG).read_text(errors="replace")

        raise ColabError(
            f"Colab で学習を始められませんでした: {last_line(log)}"
        )

    def report_connection(self, connected: bool) -> None:
        """
        接続が切れたときと戻ったときに, 1 回だけ伝える関数

        Parameters
        ----------
        connected: bool
            接続できているかどうか

        Returns
        ----------
        None
        """
        if connected == (not self.disconnected):
            return
        self.disconnected = not connected
        if connected:
            self.show(self.stage)
            self.say("Colab に接続できました。続きを受け取ります。")
            return
        text = (
            "Colab に接続できません。接続が戻るまで待ちます。学習は Colab で"
            "続いていますが、20 分ほど接続できないと、Colab が計算機を終了"
            "します。ネットワークにつながっているのに続く場合は、学習を起動"
            "する画面で「Google Colab の GPU」を選び、ログインしているかを"
            "確認してください。"
        )
        self.show(text)
        self.say(text)

    def forward(self) -> None:
        """
        手元で要求された中断を, 計算機に送る関数

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        while self.sent_signals < len(self.signals):
            with tempfile.NamedTemporaryFile("w", suffix=".txt") as file:
                file.write(self.signals[self.sent_signals])
                file.flush()
                self.machine.upload(
                    Path(file.name),
                    f"{REMOTE_DIR}/signal-{self.sent_signals}"
                )
            self.sent_signals += 1

        # 画面が実験のディレクトリに置いた STOP を, 同じ場所に送信
        for run_dir in self.run_dirs:
            try:
                content = read_plain(run_dir / STOP_FILE, STOP_BYTES)
            except (OSError, RunFileError):
                # まだ要求が無い
                continue
            if self.stops.get(run_dir) == content:
                continue
            self.machine.upload(run_dir / STOP_FILE, str(run_dir / STOP_FILE))
            self.stops[run_dir] = content

    def release(self) -> None:
        """
        計算機を解放する関数

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        state, _ = read_machine(self.job_dir)
        if state is None:
            self.show(None)
            return
        self.show("GPU を解放しています。")
        self.say("GPU を解放しています。")
        released = release_machine(self.job_dir, self.machine)
        if self.process is not None:
            stop_process(self.process)
        self.show(None)
        if released:
            self.say("GPU を解放しました。")
            return
        self.quiet = False
        self.say(
            (
                "GPU を確保できたかを確認できませんでした。確保されていれば、"
                "このアプリを開いている間に解放します。"
                if state == "allocating" else
                "GPU を解放できませんでした。このアプリを開いている間に、"
                "もう一度解放します。"
            )
            + "残高が減り続ける場合は、Colab のページの「ランタイム」から"
            "「セッションの管理」を開き、残っているセッションを終了して"
            "ください。"
        )


def release_machine(job_dir: Path, machine: Machine) -> bool:
    """
    計算機を解放し, 確保の記録を消す関数

    Parameters
    ----------
    job_dir: Path
        ジョブのディレクトリ
    machine: Machine
        計算機

    Returns
    ----------
    released: bool
        解放したか, もう無いことを確認できたかどうか
    """
    state, age = read_machine(job_dir)
    for index in range(RELEASE_TRIES):
        if index > 0:
            time.sleep(RELEASE_WAIT_SEC)
        try:
            machine.release()
        except ColabError:
            # 既に回収されていれば, 解放の失敗ではない
            if machine.exists() is not False:
                continue
            # 確保を頼んでいる途中なら, 後から計算機ができることがある.
            # 記録を残し, ジョブの管理が後でもう一度確認
            if state == "allocating" and age < TRANSFER_TIMEOUT:
                return False
        (job_dir / MACHINE_FILE).unlink(missing_ok=True)
        return True
    if age < MACHINE_LIFE_SEC:
        return False
    (job_dir / MACHINE_FILE).unlink(missing_ok=True)

    return True


def end_by_signal(number: int) -> None:
    """
    学習のプロセスと同じシグナルで, このプロセスを終える関数

    Parameters
    ----------
    number: int
        シグナルの番号

    Returns
    ----------
    None
    """
    sys.stdout.flush()
    if number != signal.SIGKILL:
        signal.signal(number, signal.SIG_DFL)
    os.kill(os.getpid(), number)


def main() -> int:
    """
    見守るプロセスの本体の関数 (引数はジョブのディレクトリ)

    Parameters
    ----------
    None

    Returns
    ----------
    return_code: int
        終了コード
    """
    job_dir = Path(sys.argv[1])
    spec = read_spec(job_dir)
    machine = Machine(f"ml-dashboard-{spec.job_id}")
    runner = Runner(job_dir, spec, machine, sys.stdout.buffer, POLL_SEC)
    if "--release" in sys.argv[2:]:
        runner.release()
        return 0

    for number in SIGNAL_NAMES:
        signal.signal(number, runner.on_signal)
    try:
        return_code = runner.run()
    except StoppedError as error:
        runner.say(str(error))
        return_code = -signal.SIGINT
    except (ColabError, ColabFilesError) as error:
        # 画面が最後の行から理由を読むので, 後片付けの後に出力
        runner.say(FAILED_PREFIX + str(error))
        return_code = 1
    except OSError as error:
        runner.say(
            f"{FAILED_PREFIX}この PC のファイルを読み書きできませんでした: "
            f"{error}"
        )
        return_code = 1

    # シグナルで終わった学習は, 手元の学習と同じ終わり方に変更
    if return_code < 0:
        end_by_signal(-return_code)

    return return_code


if __name__ == "__main__":
    sys.exit(main())
