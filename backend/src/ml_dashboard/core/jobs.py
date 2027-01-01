import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

from ml_dashboard.core import keep_awake
from ml_dashboard.core.colab_spec import (
    MACHINE_FILE,
    ColabSpec,
    runner_command,
    start_release,
    write_spec,
)
from ml_dashboard.core.keep_awake import AwakeStart, AwakeState
from ml_dashboard.core.projects import (
    Project,
    ProjectError,
    get_output_dirs,
    read_output_dir,
)
from ml_dashboard.core.run_files import open_plain, replace_with_plain
from ml_dashboard.core.runs import (
    JOB_STALL_GAP_SEC,
    RunNotFoundError,
    StallSeen,
    count_stall,
    find_run_dirs,
    load_yaml,
    make_run_id,
    parse_started_at,
    pid_alive,
    process_started,
    read_json,
    resolve_run_dir,
    run_stamp,
    started_by,
)

# 中断の要求として実験のディレクトリに置くファイル (ML-Found と同じ名前)
STOP_FILE = "STOP"

# 出力の末尾として返す最大の文字数
OUTPUT_TAIL = 20000

# ジョブの ID の形 (このクラスで作る 12 桁の 16 進数)
JOB_ID = re.compile(r"^[0-9a-f]{12}$")

# 学習のプロセスにジョブの ID を渡す環境変数 (ML-Found が値を実験の
# source.yaml の job に書く)
JOB_ENV = "ML_FOUND_JOB_ID"

# プロジェクトのコードを動かすプロセスに渡さないトークン (ML-Studio と
# 段階のアプリの画面の API の鍵. 学習, 環境づくり, 確認のプロセスは画面の
# API を呼ばない. 使わない鍵を渡すと, プロジェクトのコード (依存の
# パッケージを含む) が画面の API を操作できてしまう. Hugging Face の
# トークン HF_TOKEN は, 学習済みの重みを取るのに使うので渡す)
SECRET_ENV = (
    "ML_STUDIO_TOKEN", "ML_STUDIO_MOBILE_TOKEN", "ML_PATHFINDER_TOKEN",
    "ML_FATHOM_TOKEN", "ML_CREATEARCHITECTURE_TOKEN", "ML_DASHBOARD_TOKEN",
    "ML_PROVIDE_TOKEN"
)

# 学習のプロセスに引き継がない環境変数 (ダッシュボードの Python の設定,
# ダッシュボード自身の環境に残るジョブの ID, 上のトークン. ジョブの ID は,
# 依存の確認やインストールのプロセスに関係のない ID を渡さないため外す)
DROPPED_ENV = (
    "VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME", JOB_ENV
) + SECRET_ENV

# huggingface_hub の利用の統計の送信を止める環境変数と, 値が無いときに
# 入れる値 (ユーザーが知らないうちに外へ送らないため. ユーザーが値を
# 決めていれば, その値のまま渡す)
TELEMETRY_ENV = ("HF_HUB_DISABLE_TELEMETRY", "1")

# 強制の中断を繰り返した回数ごとに送るシグナル
FORCE_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGKILL)

# 自分で起動したジョブに SIGINT を送ってから, 止まり始めた様子が無ければ
# 1 回だけ送り直すまでの秒数 (起動の直後の子の Python は, スクリプトを動かす
# 前の準備の途中で受けた割り込みを, まれに traceback を出すだけで捨てる.
# 準備は 1 秒より十分短く, 受けた割り込みはすぐにプロセスの終わりか実験の
# 状態に現れるので, CI の遅れを見込んでも受けた割り込みを取り違えない長さ)
STOP_RESEND_SEC = 3.0

# 送り直しの対象にする SIGINT の, プロセスの起動からの秒数 (割り込みが消える
# のはスクリプトを動かす前の準備の間だけで, 準備は普通は 0.1 秒に満たない.
# CI の負荷で数十倍に延びても覆い, 学習が進んでから押した中断の後片付けには
# 割り込まない長さ)
STOP_RESEND_WINDOW_SEC = 5.0

# 学習の終了処理の間に ML-Found が書き直す心拍のファイル
HEARTBEAT_FILE = "heartbeat.json"

# 心拍の連番が変わらないまま終了処理が止まったとみなす, 書き直す間隔の
# 倍数 (ML-Found の約束の目安. GIL を離さない処理などで遅れる分の余裕)
HEARTBEAT_STALL_FACTOR = 6

# 心拍の書き直す間隔として使う最小の秒数 (心拍のファイルに短い間隔が
# 書かれても, 目安を GIL やディスクの遅れより短くしないため)
HEARTBEAT_MIN_INTERVAL = 1.0

# 心拍で終了処理を終えたかを決める run.json の状態 (ML-Found が fit を
# この状態で終えたときに心拍を書き始める)
POST_STATES = ("completed", "stopped")

# 終わった Colab のジョブの GPU を解放できなかったときに, やり直すまでの秒数と,
# 残っている GPU が無いかを調べる間隔の秒数
RELEASE_RETRY_SEC = 300.0
RELEASE_CHECK_SEC = 60.0

JobStatus = Literal["running", "finished"]

# 学習する場所 (このダッシュボードの PC か, Google Colab の計算機)
JobPlace = Literal["local", "colab"]


@dataclass(frozen=True, eq=False)
class Interrupt:
    # 自分で起動したジョブに送った SIGINT の記録 (送り直すかの確認に使う)
    # 送った後の強制の中断の回数 (その後に強めていれば送り直さない)
    force_count: int
    # ジョブのプロジェクト (実験の状態を読む), 分からない場合は None
    project: Optional[Project]


def project_env(dropped: tuple[str, ...] = SECRET_ENV) -> dict[str, str]:
    """
    プロジェクトのコードを動かすプロセスの環境変数を作る関数

    ダッシュボードの環境変数から dropped を除き, huggingface_hub の利用の
    統計の送信を止める値を, ユーザーが決めていなければ入れる

    Parameters
    ----------
    dropped: tuple[str, ...]
        引き継がない環境変数の名前 (既定はトークンだけ)

    Returns
    ----------
    env: dict[str, str]
        環境変数
    """
    env = {
        key: value for key, value in os.environ.items()
        if key not in dropped
    }
    env.setdefault(*TELEMETRY_ENV)

    return env


def child_env() -> dict[str, str]:
    """
    プロジェクトの Python で動かすプロセスの環境変数を作る関数

    ダッシュボードの Python の設定 (仮想環境, PYTHONPATH) とトークンを
    引き継がない. 学習と追加の依存の確認で同じ環境にするため

    Parameters
    ----------
    None

    Returns
    ----------
    env: dict[str, str]
        環境変数 (出力はバッファしない設定)
    """
    env = project_env(DROPPED_ENV)
    env["PYTHONUNBUFFERED"] = "1"

    return env


@dataclass
class Job:
    id: str
    project_id: str
    script: str
    config: str
    created_at: str
    pid: Optional[int]
    status: JobStatus
    return_code: Optional[int]
    run_id: Optional[str]
    finished_at: Optional[str]
    stop_requested: bool
    force_count: int = 0
    hostname: str = field(default_factory=socket.gethostname)
    # 起動の前の確認に使った default の config (プロジェクトからの相対パス).
    # None はスクリプトから選んだもの
    default_config: Optional[str] = None
    # 起動の時刻から pid の使い回しと一度でも読んだか (読んだ後は, 起動の
    # 時刻を読めないときにシグナルを送らない. 起動し直しても残すので記録に
    # 置き, 消さない)
    pid_reused: bool = False
    # 学習の間のスリープを止めるプロセスを起動できたかと, その pid (この
    # 欄より前のジョブは None. core/keep_awake.py)
    awake: Optional[AwakeStart] = None
    awake_pid: Optional[int] = None
    # 学習する場所と, Colab の GPU の種類. Colab の学習では, pid は見守る
    # 手元のプロセス (core/colab_runner.py)
    place: JobPlace = "local"
    gpu: Optional[str] = None


def now_iso() -> str:
    """
    今の日時をタイムゾーン付きの ISO 8601 の文字列で取得する関数

    Parameters
    ----------
    None

    Returns
    ----------
    now: str
        マイクロ秒までの日時
    """
    now = datetime.now().astimezone().isoformat(timespec="microseconds")

    return now


def source_job_id(run_dir: Path) -> Optional[str]:
    """
    実験の source.yaml に ML-Found が書いたジョブの ID を返す関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    job_id: Optional[str]
        ジョブの ID. ファイルが無い, 読めない, 項目が無い, ジョブの ID の
        形に合わない場合は None
    """
    try:
        source = load_yaml(run_dir / "source.yaml")
    except Exception:
        return None
    value = source.get("job")
    if not isinstance(value, str) or JOB_ID.fullmatch(value) is None:
        return None

    return value


def is_job_id(job_id: str) -> bool:
    """
    ジョブの ID の形かを判定する関数

    Parameters
    ----------
    job_id: str
        判定する文字列

    Returns
    ----------
    valid: bool
        12 桁の 16 進数かどうか (パスの外への移動の防止)
    """
    valid = JOB_ID.match(job_id) is not None

    return valid


class JobSignalError(Exception):
    # ジョブのプロセスにシグナルを送れなかったエラー
    pass


def same_process(job: Job) -> Optional[bool]:
    """
    ジョブの pid のプロセスが, ジョブが起動したプロセスかを確かめる関数

    ダッシュボードを起動し直した後は, 記録の pid を別のプロセスが使い回して
    いる場合があるので, プロセスが始まった時刻とジョブの開始の時刻を比べる

    Parameters
    ----------
    job: Job
        ジョブ

    Returns
    ----------
    same: Optional[bool]
        started_by の結果 (ジョブの開始の時刻から PROCESS_START_SLACK_SEC
        より後に始まっていれば False). 別の端末のジョブは None
    """
    if job.pid is None or job.hostname != socket.gethostname():
        return None
    same = started_by(process_started(job.pid), job.created_at)

    return same


def post_end(run_dir: Path) -> Optional[datetime]:
    """
    実験の学習の終了処理が終わった時刻を取得する関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    ended: Optional[datetime]
        心拍の ended_at か, 無ければ run.json の finished_at を, 実験の
        ディレクトリの名前と同じ形 (学習のプロセスのタイムゾーンの壁時計のまま,
        タイムゾーンの無い秒までの時刻) にしたもの. どちらも読めない場合は
        None. ML-Found は名前を学習のプロセスのタイムゾーンの今の時刻で付け,
        時刻もそのタイムゾーンで書くので, タイムゾーンを除くだけで名前と
        比べられる (ダッシュボードとタイムゾーンが違っても)
    """
    for name, key in (
        (HEARTBEAT_FILE, "ended_at"), ("run.json", "finished_at")
    ):
        value = read_json(run_dir / name).get(key)
        if not isinstance(value, str):
            continue
        try:
            moment = datetime.fromisoformat(value)
        except ValueError:
            continue
        return moment.replace(tzinfo=None, microsecond=0)

    return None


class JobManager:
    def __init__(self, data_dir: Path):
        # ジョブの記録と出力を置くディレクトリを保存
        self.jobs_dir = data_dir / "jobs"

        # このプロセスで起動したプロセスと, 読み書きの排他のロックを用意
        # 一覧の読み直しと中断が同時でも, 読み込みから保存までを 1 つずつ実行
        self.processes: dict[str, subprocess.Popen[bytes]] = {}
        self.lock = threading.RLock()

        # pid を使い回したと読んだ学習中のジョブごとの, 最後に変わったと
        # 見た実験の記録, そのときと前に読んだときの単調な時計 (休止と時計の
        # 合わせ直しで進まない. 起動し直すと比べられないのでメモリだけに保持)
        self.stalls: dict[str, StallSeen] = {}
        self.clock = time.monotonic

        # 起動の時刻を読めない学習の終了処理中のジョブごとの, 最後に変わった
        # と見た心拍の連番, そのときと前に読んだときの単調な時計
        # (stalls と同じくメモリだけに保持)
        self.beats: dict[str, tuple[int, float, float]] = {}

        # 自分で起動したジョブごとの, 最後に送った SIGINT の記録 (送り直すか
        # を確かめる時までの間だけ. 自分で起動したプロセスにだけ送り直すので
        # メモリだけに保持)
        self.interrupts: dict[str, Interrupt] = {}

        # 自分で起動したジョブごとの, プロセスを起動した単調な時計
        # (送り直しの対象を起動の直後の SIGINT に限るため. processes と
        # 同じくメモリだけに保持)
        self.launched: dict[str, float] = {}

        # 自分で起動したジョブごとの, 学習の間のスリープを止めるプロセス
        # (学習の終わりで自分で終わる. 起動し直した後は awake_pid で確認)
        self.awake: dict[str, subprocess.Popen[bytes]] = {}

        # 見守るプロセスが強制終了されて残った Colab の GPU を, ジョブごとに
        # 解放するプロセスと, 起動した単調な時計
        self.releases: dict[
            str, tuple[subprocess.Popen[bytes], float]
        ] = {}

        # このプロセスで起動した, Colab の学習を見守るプロセスと, 残った GPU が
        # 無いかを調べるスレッド. 前に閉じたときに残った GPU があれば,
        # 画面を開かなくても解放するために, ここで開始
        self.runners: dict[str, subprocess.Popen[bytes]] = {}
        self.watcher: Optional[threading.Thread] = None
        self.watch_releases()

    def job_dir(self, job_id: str) -> Path:
        """
        ジョブのディレクトリを取得する関数

        Parameters
        ----------
        job_id: str
            ジョブの ID

        Returns
        ----------
        path: Path
            ジョブの記録, config, 出力を置くディレクトリ
        """
        path = self.jobs_dir / job_id

        return path

    def save(self, job: Job) -> None:
        """
        ジョブの記録を書き込む関数

        Parameters
        ----------
        job: Job
            保存するジョブ

        Returns
        ----------
        None
        """
        # 一時ファイルに書いてから置き換え, 書きかけを読まれないように設定
        path = self.job_dir(job.id) / "job.json"
        with tempfile.NamedTemporaryFile(
            "w", dir=path.parent, suffix=".tmp", delete=False,
            encoding="utf-8"
        ) as file:
            json.dump(asdict(job), file, ensure_ascii=False, indent=2)
        os.replace(file.name, path)

    def load(self, job_id: str) -> Optional[Job]:
        """
        ジョブの記録を読み込む関数

        Parameters
        ----------
        job_id: str
            ジョブの ID

        Returns
        ----------
        job: Optional[Job]
            ジョブ, 無い場合は None
        """
        if not is_job_id(job_id):
            return None

        data = read_json(self.job_dir(job_id) / "job.json")
        try:
            job = Job(**data) if data else None
        except TypeError:
            return None

        return job

    def create(self) -> str:
        """
        新しいジョブの ID とディレクトリを作る関数

        Parameters
        ----------
        None

        Returns
        ----------
        job_id: str
            12 桁の 16 進数の ID
        """
        job_id = uuid.uuid4().hex[:12]
        self.job_dir(job_id).mkdir(parents=True)

        return job_id

    def discard(self, job_id: str) -> None:
        """
        起動できなかったジョブのディレクトリを消す関数

        Parameters
        ----------
        job_id: str
            ジョブの ID

        Returns
        ----------
        None
        """
        if is_job_id(job_id):
            shutil.rmtree(self.job_dir(job_id), ignore_errors=True)

    def start(
        self, job_id: str, project: Project, script: str, config_path: Path,
        default_config: Optional[str] = None,
        colab: Optional[ColabSpec] = None
    ) -> Job:
        """
        学習のスクリプトを別のプロセスで起動する関数

        Parameters
        ----------
        job_id: str
            create で作ったジョブの ID
        project: Project
            学習するプロジェクト
        script: str
            プロジェクトのディレクトリにある学習のスクリプトの名前
        config_path: Path
            experiment の config のパス
        default_config: Optional[str] = None
            起動の前の確認に使った default の config, None はスクリプトから
            選んだもの
        colab: Optional[ColabSpec] = None
            Colab で学習する場合の指定. 学習の代わりに, Colab の学習を見守る
            プロセスを起動する

        Returns
        ----------
        job: Job
            起動したジョブ
        """
        # 実験との結び付けに使う開始時刻は, プロセスを作る前に記録
        created_at = now_iso()

        # ダッシュボードの Python の設定は引き継がず, 出力はバッファしない設定.
        job_dir = self.job_dir(job_id)
        if colab is None:
            # 実験とジョブを結び付けるために, ジョブの ID は学習のプロセスに
            # だけ渡す (依存の確認とインストールには渡さない)
            command = [
                project.python, script, "--experiment", str(config_path)
            ]
            cwd = Path(project.path)
            env = child_env()
            env[JOB_ENV] = job_id
        else:
            # 見守るプロセスはダッシュボードの Python で動かし, プロジェクトの
            # モジュールを読まないようにジョブのディレクトリで起動
            write_spec(job_dir, colab)
            command = runner_command(job_dir)
            cwd = job_dir
            env = project_env()

        # 出力はファイルに残し, Ctrl-C を送れるように別のグループで起動
        with (job_dir / "output.log").open("wb") as output:
            process = subprocess.Popen(
                command, cwd=cwd, stdout=output, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, env=env, start_new_session=True
            )

        # 学習のプロセスが終わるまで, 計算機のスリープを止める
        awake, awake_process = keep_awake.start_keep_awake(process.pid)

        job = Job(
            id=job_id, project_id=project.id, script=script,
            config=str(config_path), created_at=created_at, pid=process.pid,
            status="running", return_code=None, run_id=None,
            finished_at=None, stop_requested=False,
            default_config=default_config, awake=awake,
            awake_pid=awake_process.pid if awake_process else None,
            place="local" if colab is None else "colab",
            gpu=None if colab is None else colab.gpu
        )
        with self.lock:
            self.processes[job_id] = process
            self.launched[job_id] = self.clock()
            if colab is not None:
                self.runners[job_id] = process
                self.watch_releases()
            if awake_process is not None:
                self.awake[job_id] = awake_process
            self.save(job)

        return job

    def release_colab(self, job: Job) -> None:
        """
        終わった Colab のジョブの GPU が残っていれば, 解放する関数

        GPU は見守るプロセスが解放する. 強制終了や PC の再起動で解放できな
        かった場合に, 使っていない GPU で残高が減り続けないようにするため

        Parameters
        ----------
        job: Job
            終わったジョブ

        Returns
        ----------
        None
        """
        if job.place != "colab" or not self.holds_colab(job.id):
            return

        # 見守るプロセスが動いていれば任せる. PC の名前はネットワークを
        # 替えると変わることがあるので, 名前では判断しない
        process = self.runners.get(job.id)
        if process is not None:
            if process.poll() is None:
                return
        elif (
            job.pid is not None and pid_alive(job.pid)
            and started_by(process_started(job.pid), job.created_at)
            is not False
        ):
            return
        now = self.clock()
        if job.id in self.releases:
            process, started = self.releases[job.id]
            if process.poll() is None or now - started < RELEASE_RETRY_SEC:
                return
        try:
            process = start_release(self.job_dir(job.id), project_env())
        except OSError:
            # ディスクの空きが無いなど. 記録は残るので, 次に調べる回に任せる
            return
        self.releases[job.id] = (process, now)

    def holds_colab(self, job_id: str) -> bool:
        """
        ジョブが Colab の GPU をまだ解放していないかを確認する関数

        Parameters
        ----------
        job_id: str
            ジョブの ID

        Returns
        ----------
        holds: bool
            確保の記録が残っているかどうか
        """
        holds = (self.job_dir(job_id) / MACHINE_FILE).exists()

        return holds

    def watch_releases(self) -> None:
        """
        Colab の GPU が残っていないかを調べるスレッドを, 必要なら始める関数

        スレッドは, 見守るプロセスも残った GPU も無くなると自分で終わる

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        if self.watcher is None and self.release_leftovers():
            self.watcher = threading.Thread(
                target=self.keep_releasing, daemon=True
            )
            self.watcher.start()

    def keep_releasing(self) -> None:
        """
        残った GPU を, 無くなるまで一定の間隔で調べて解放する関数

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        while True:
            time.sleep(RELEASE_CHECK_SEC)
            with self.lock:
                if not self.release_leftovers():
                    self.watcher = None
                    return

    def release_leftovers(self) -> bool:
        """
        見守るプロセスが居なくなったジョブの, 残った GPU の解放を始める関数

        Parameters
        ----------
        None

        Returns
        ----------
        remaining: bool
            動いている見守るプロセスか, 解放していない GPU があるかどうか
        """
        self.runners = {
            job_id: process for job_id, process in self.runners.items()
            if process.poll() is None
        }
        held = [
            path.parent.name
            for path in self.jobs_dir.glob(f"*/{MACHINE_FILE}")
        ]
        for job_id in held:
            job = self.load(job_id)
            if job is not None:
                self.release_colab(job)
        remaining = bool(self.runners or held)

        return remaining

    def reap_awake(self) -> None:
        """
        終わったスリープを止めるプロセスを片付ける関数

        止めるプロセスは学習の終わりで自分で終わるので, 終わったものは
        終了コードを受け取って記録から外す (終わったプロセスを残さない
        ため). 学習が終わった直後でまだ動いているもの (学習の終わりに
        気付く前) は残し, 次の読み直しで受け取る. 学習が動いて
        いる間に先に終わったものは, 状態を off と返すために残す

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        for job_id, process in list(self.awake.items()):
            if job_id not in self.processes and process.poll() is not None:
                self.awake.pop(job_id, None)

    def keep_awake_state(self, job: Job) -> Optional[AwakeState]:
        """
        動いている学習のジョブが, 計算機のスリープを止めているかを返す関数

        Parameters
        ----------
        job: Job
            ジョブ

        Returns
        ----------
        state: Optional[AwakeState]
            止めるプロセスが動いていれば on, 起動できなかったか先に
            終わっていれば off, 仕組みが無ければ unsupported. 終わった
            ジョブと, 記録の無いジョブは None
        """
        if job.status != "running" or job.awake is None:
            return None
        if job.awake == "unsupported":
            return "unsupported"
        if job.awake == "failed" or job.awake_pid is None:
            return "off"

        # このプロセスで起動した場合は終了コードで判定
        process = self.awake.get(job.id)
        if process is not None:
            return "on" if process.poll() is None else "off"

        # 起動し直した後は, 別の端末のジョブは分からず, pid の使い回しを
        # 開始の時刻で外す
        if job.hostname != socket.gethostname():
            return None
        if not pid_alive(job.awake_pid):
            return "off"
        same = started_by(process_started(job.awake_pid), job.created_at)
        state: AwakeState = "off" if same is False else "on"

        return state

    def output_dirs(self, job: Job, project: Project) -> list[Path]:
        """
        ジョブの実験の出力先の候補を取得する関数

        Parameters
        ----------
        job: Job
            ジョブ
        project: Project
            ジョブのプロジェクト

        Returns
        ----------
        output_dirs: list[Path]
            プロジェクトの出力先と, ジョブの config で変えた出力先
        """
        output_dirs = get_output_dirs(Path(project.path))
        value = read_output_dir(Path(job.config))
        if value:
            extra = (Path(project.path) / value).resolve()
            if extra not in output_dirs:
                output_dirs.append(extra)

        return output_dirs

    def find_run(self, job: Job, project: Project) -> Optional[Path]:
        """
        ジョブの学習が作った実験のディレクトリを探す関数

        Parameters
        ----------
        job: Job
            ジョブ, 見つけた場合は run_id を記録
        project: Project
            ジョブのプロジェクト

        Returns
        ----------
        run_dir: Optional[Path]
            source.yaml の job がジョブの ID と同じ実験. 無ければ run.json の
            pid がジョブと同じ実験. 見つからない場合は None
        """
        try:
            output_dirs = self.output_dirs(job, project)
        except ProjectError:
            return None

        # 一度見つけた実験は ID からの取得
        if job.run_id is not None:
            try:
                run_dir = resolve_run_dir(output_dirs, job.run_id)
            except RunNotFoundError:
                return None
            return run_dir

        # ジョブより後に始まった実験から, source.yaml の job がジョブの ID
        # と同じ実験を選び, 無ければ同じプロセスのものを選択 (1 つの
        # プロセスが実験を 2 つ以上作ると, pid では見分けられないため.
        # ML-Found はジョブの ID を最初の実験にだけ書く)
        started = job.created_at[:19]
        candidates = [
            (output_dir, run_dir)
            for output_dir, run_dir in find_run_dirs(output_dirs)[:20]
            if parse_started_at(run_dir) >= started
        ]
        for output_dir, run_dir in candidates:
            if source_job_id(run_dir) == job.id:
                job.run_id = make_run_id(output_dir, run_dir)
                return run_dir
        for output_dir, run_dir in candidates:
            status = read_json(run_dir / "run.json")
            if status.get("pid") == job.pid:
                job.run_id = make_run_id(output_dir, run_dir)
                return run_dir

        # run.json を書かないバージョンの ML-Found の場合は, 終わった後に限り
        # ジョブの後に始まった最初の実験と結び付け (学習中は他のジョブの可能性)
        legacy = [
            item for item in candidates
            if not (item[1] / "run.json").exists()
        ]
        if job.status == "finished" and legacy:
            output_dir, run_dir = legacy[-1]
            job.run_id = make_run_id(output_dir, run_dir)
            return run_dir

        return None

    def poll(
        self, job: Job, run_dir: Optional[Path] = None,
        project: Optional[Project] = None
    ) -> tuple[bool, Optional[int]]:
        """
        ジョブのプロセスが終わったかを確かめる関数

        Parameters
        ----------
        job: Job
            ジョブ
        run_dir: Optional[Path] = None
            ジョブの実験のディレクトリ, 見つからない場合は None
        project: Optional[Project] = None
            ジョブのプロジェクト (心拍で終えたと読んだジョブが, 同じ
            プロセスで次の学習を続けていないかを出力先で確かめる),
            分からない場合は None

        Returns
        ----------
        finished: bool
            終わったかどうか
        return_code: Optional[int]
            終了コード, 分からない場合は None
        """
        # このプロセスで起動した場合は終了コードの取得
        process = self.processes.get(job.id)
        if process is not None:
            return_code = process.poll()
            return return_code is not None, return_code

        # ダッシュボードを起動し直した場合は, 別の端末のジョブは終了扱い
        # 同じ端末では, プロセスが残っている場合だけ実行中とみなす
        if job.hostname != socket.gethostname() or job.pid is None:
            return True, None
        if not pid_alive(job.pid):
            return True, None

        # pid を別のプロセスが使い回していれば終了扱い. ただし実験の run.json
        # が実行中なら, 学習の記録が止まったと分かるまで実行中のまま (時計の
        # 合わせ直しで ps の時刻がずれた本物を終わったものにすると戻せない
        # ため). 確かめられない場合は, 学習の終了処理の心拍が終えたか止まった
        # と分かり, 同じプロセスが次の学習を続けていないときだけ終了扱い
        # (心拍が無ければ実行中のまま)
        same = self.check_process(job)
        status = read_json(run_dir / "run.json") if run_dir else {}
        if same is not False:
            self.stalls.pop(job.id, None)
            if (
                same is None and run_dir is not None and project is not None
                and status.get("status") in POST_STATES
                and self.post_ended(job, run_dir)
                and not self.continued(job, run_dir, project)
            ):
                return True, None
            if same is True or status.get("status") not in POST_STATES:
                self.beats.pop(job.id, None)
            return False, None
        if status.get("status") != "running":
            return True, None
        if run_dir is not None and self.stalled(job, run_dir):
            return True, None

        return False, None

    def check_process(self, job: Job) -> Optional[bool]:
        """
        ジョブの pid のプロセスが, ジョブが起動したプロセスかを確かめ,
        使い回しと読んだらジョブに目印を付ける関数

        目印は消さない. pid は本物が終わった後にしか使い回されないので,
        使い回しと読んだ後に本物へ戻ることは無いため (同じプロセスと読めた
        ときは目印に関わらず送れるので, 消さなくても本物を止められる)

        目印を書き換えるのはロックの中の読み直し (poll. refresh が保存し,
        中断も中で読み直す) だけ. owns は目印を書き換えず判定だけをする

        Parameters
        ----------
        job: Job
            ジョブ (使い回しと読んだら pid_reused を True にする. 保存は
            呼ぶ側が行う)

        Returns
        ----------
        same: Optional[bool]
            same_process の結果
        """
        same = same_process(job)
        if same is False:
            job.pid_reused = True

        return same

    def stalled(self, job: Job, run_dir: Path) -> bool:
        """
        pid を使い回したと読んだ学習中のジョブの, 実験の記録が止まったかを
        確かめる関数

        記録の時刻の値は時計に頼るので比べず, ダッシュボードの単調な時計で
        記録が変わらない間の長さを測る. 読み直しの間が JOB_STALL_GAP_SEC
        以上空いた場合は, 一時停止から再開した直後の 1 回で決めないように
        数え直す

        Parameters
        ----------
        job: Job
            ジョブ
        run_dir: Path
            ジョブの実験のディレクトリ

        Returns
        ----------
        stalled: bool
            学習中に ML-Found が書き直す記録が, どれも変わらないまま
            JOB_STALL_SEC 以上たったかどうか. 初めて見た場合, 前に見た
            ときから変わった場合, 前に読んでから JOB_STALL_GAP_SEC 以上
            空いた場合は, そこから数え直して False
        """
        self.stalls[job.id], stalled = count_stall(
            self.stalls.get(job.id), run_stamp(run_dir), self.clock()
        )

        return stalled

    def post_ended(self, job: Job, run_dir: Path) -> bool:
        """
        起動の時刻を読めない学習の終了処理中のジョブの, 終了処理を終えたか
        止まったかを心拍のファイルから確かめる関数

        stalled と同じく, 心拍の時刻の値は比べず, ダッシュボードの単調な
        時計で連番が変わらない間の長さを測る. 読み直しの間が
        JOB_STALL_GAP_SEC 以上空いた場合は数え直す

        Parameters
        ----------
        job: Job
            ジョブ
        run_dir: Path
            ジョブの実験のディレクトリ

        Returns
        ----------
        ended: bool
            心拍の pid とホスト名がジョブと同じで, 状態が ended か,
            running のまま連番が変わらずに interval_sec の
            HEARTBEAT_STALL_FACTOR 倍以上たったかどうか. 心拍のファイルが
            無い, 読めない, 形が違う場合は False. 間隔は
            HEARTBEAT_MIN_INTERVAL より短く数えない
        """
        heartbeat = read_json(run_dir / HEARTBEAT_FILE)
        state = heartbeat.get("state")
        beat = heartbeat.get("beat")
        interval = heartbeat.get("interval_sec")
        if not (
            heartbeat.get("pid") == job.pid
            and heartbeat.get("hostname") == job.hostname
            and state in ("running", "ended")
        ):
            self.beats.pop(job.id, None)
            return False

        # 終えた心拍は, 終了処理を終えた後にしか書かれない (成否は表さない)
        if state == "ended":
            return True

        # 連番と間隔の形を確かめてから, 連番が変わらない間の長さの計測
        if (
            not isinstance(beat, int) or isinstance(beat, bool)
            or not isinstance(interval, (int, float))
            or isinstance(interval, bool)
            or not math.isfinite(interval) or interval <= 0
        ):
            self.beats.pop(job.id, None)
            return False
        now = self.clock()
        seen = self.beats.get(job.id)
        if (
            seen is None or seen[0] != beat
            or now - seen[2] >= JOB_STALL_GAP_SEC
        ):
            self.beats[job.id] = (beat, now, now)
            return False
        self.beats[job.id] = (beat, seen[1], now)
        limit = max(interval, HEARTBEAT_MIN_INTERVAL) * HEARTBEAT_STALL_FACTOR
        ended = now - seen[1] >= limit

        return ended

    def continued(self, job: Job, run_dir: Path, project: Project) -> bool:
        """
        ジョブのプロセスが, ジョブの実験の後に同じプロセスで次の学習か
        終了処理を続けているかを確かめる関数

        ML-Found は同じプロセスで次の start_experiment か fit を始めると,
        前の実験の心拍を ended にする. そのため心拍で終えたと読んだ後も,
        出力先の新しい実験を見て, 同じプロセスのものが動いていれば続けて
        いるとする. ML-Found は start_experiment で実験のディレクトリと
        config.yaml を作り, run.json は fit の中で書くので, その間 (データの
        読み込み, モデルの作成など) の実験は run.json も心拍も持たない

        Parameters
        ----------
        job: Job
            ジョブ
        run_dir: Path
            ジョブの実験のディレクトリ
        project: Project
            ジョブのプロジェクト

        Returns
        ----------
        active: bool
            ジョブの実験より新しい実験 (新しい順の先頭 20 件まで) のうち,
            run.json の pid とホスト名がジョブと同じで状態が実行中か,
            心拍の pid とホスト名がジョブと同じで running のものか,
            run.json も心拍も無く (同じプロセスの準備中かもしれない), 名前の
            時刻がジョブの実験の終わり (post_end の時刻) 以降のものがあるか.
            出力先を読めない場合は True (終わったものにしない)
        """
        ended = post_end(run_dir)
        try:
            output_dirs = self.output_dirs(job, project)
        except ProjectError:
            return True

        # 新しい順に, ジョブの実験に着くまでの実験を確認
        current = run_dir.resolve()
        for _, other in find_run_dirs(output_dirs)[:20]:
            if other.resolve() == current:
                break
            for name, key, value in (
                ("run.json", "status", "running"),
                (HEARTBEAT_FILE, "state", "running")
            ):
                data = read_json(other / name)
                if (
                    data.get("pid") == job.pid
                    and data.get("hostname") == job.hostname
                    and data.get(key) == value
                ):
                    return True

            # run.json も心拍も無い実験は, ジョブの実験が終わった後に
            # 作られたものだけを準備中とみなす (前からの残りを拾わないため)
            if any(
                os.path.lexists(other / name)
                for name in ("run.json", HEARTBEAT_FILE)
            ):
                continue
            try:
                started = datetime.fromisoformat(parse_started_at(other))
            except ValueError:
                continue
            if ended is None or started >= ended:
                return True

        return False

    def is_active(self, job: Job, project: Optional[Project]) -> bool:
        """
        ジョブが今も動いているかを, 記録を書かずに確かめる関数

        refresh と同じ終わりの判定 (poll) を, ジョブのコピーに使う. 記録の
        保存はせず, 呼んだ側のジョブも変えない

        Parameters
        ----------
        job: Job
            ジョブ (読み込んだ記録)
        project: Optional[Project]
            ジョブのプロジェクト, 登録を外した場合は None

        Returns
        ----------
        active: bool
            記録が running で, プロセスも終わっていなければ True
        """
        if job.status != "running":
            return False

        # コピーに実験の結び付けと使い回しの目印を付け, 元は変えない
        copy = replace(job)
        with self.lock:
            run_dir = self.find_run(copy, project) if project else None
            finished, _ = self.poll(copy, run_dir, project)
        active = not finished

        return active

    def refresh(self, job: Job, project: Optional[Project]) -> Job:
        """
        プロセスと実験の状態からジョブの状態を更新する関数

        Parameters
        ----------
        job: Job
            ジョブ
        project: Optional[Project]
            ジョブのプロジェクト, 登録を外した場合は None

        Returns
        ----------
        job: Job
            更新したジョブ
        """
        self.reap_awake()
        if job.status != "running":
            self.release_colab(job)
            return job

        before = asdict(job)

        # 実験のディレクトリを探して記録 (プロセスの確認に run.json を使用)
        run_dir = self.find_run(job, project) if project else None

        # プロセスが終わっていれば終了コードを記録
        finished, return_code = self.poll(job, run_dir, project)
        if finished:
            job.status = "finished"
            job.return_code = return_code
            job.finished_at = now_iso()
            self.processes.pop(job.id, None)
            self.stalls.pop(job.id, None)
            self.beats.pop(job.id, None)
            self.interrupts.pop(job.id, None)
            self.launched.pop(job.id, None)

            self.release_colab(job)

            # run.json を書かないバージョンの実験は終わった後に結び付け
            if project is not None and run_dir is None:
                self.find_run(job, project)

        # 変わった場合だけ保存
        if asdict(job) != before:
            self.save(job)

        return job

    def get(
        self, job_id: str, project_of: dict[str, Project]
    ) -> Optional[Job]:
        """
        ジョブを読み込んで状態を更新する関数

        Parameters
        ----------
        job_id: str
            ジョブの ID
        project_of: dict[str, Project]
            ID ごとの登録したプロジェクト

        Returns
        ----------
        job: Optional[Job]
            更新したジョブ, 無い場合は None
        """
        with self.lock:
            job = self.load(job_id)
            if job is None:
                return None
            job = self.refresh(job, project_of.get(job.project_id))

        return job

    def list_jobs(self, project_of: dict[str, Project]) -> list[Job]:
        """
        全てのジョブを新しい順に取得する関数

        Parameters
        ----------
        project_of: dict[str, Project]
            ID ごとの登録したプロジェクト

        Returns
        ----------
        jobs: list[Job]
            状態を更新したジョブ
        """
        jobs = []
        for path in self.jobs_dir.glob("*/job.json"):
            job = self.get(path.parent.name, project_of)
            if job is not None:
                jobs.append(job)
        jobs.sort(key=lambda item: item.created_at, reverse=True)

        return jobs

    def active_jobs(self, project_of: dict[str, Project]) -> list[Job]:
        """
        動いているジョブを取得する関数

        Parameters
        ----------
        project_of: dict[str, Project]
            ID ごとの登録したプロジェクト

        Returns
        ----------
        jobs: list[Job]
            状態を更新した後に記録が running のジョブ (state が running,
            finishing, unknown のもの)
        """
        active = [
            job for job in self.list_jobs(project_of)
            if job.status == "running"
        ]

        return active

    def stop(
        self, job_id: str, project_of: dict[str, Project], force: bool,
        now: bool = False
    ) -> Optional[Job]:
        """
        ジョブの学習を止める関数

        Parameters
        ----------
        job_id: str
            止めるジョブの ID
        project_of: dict[str, Project]
            ID ごとの登録したプロジェクト
        force: bool
            True の場合はエポックの区切りを待たずにプロセスに割り込み,
            繰り返すと SIGTERM, SIGKILL の順に強くする
        now: bool = False
            True の場合は STOP に now と書き, ML-Found にエポックの途中でも
            止めてもらう (途中のエポックは捨て, 最後に終えたエポックに戻る)

        Returns
        ----------
        job: Optional[Job]
            更新したジョブ, 無い場合は None
        """
        with self.lock:
            job = self.get(job_id, project_of)
            if job is None or job.status != "running":
                return job
            project = project_of.get(job.project_id)

            # まずは止める要求を実験のディレクトリに配置
            # (中身が無ければエポックの区切りで, now ならエポックの途中でも)
            # STOP を置くのは, 実験が run.json を書いた (fit を始めた) 後だけ.
            # source.yaml の job で準備中の実験とも結び付くが, 準備中は
            # STOP を読まないので, シグナルを送る
            run_dir = self.find_run(job, project) if project else None
            started = run_dir is not None and (run_dir / "run.json").is_file()
            if run_dir is not None and started and not force:
                # 先にあるリンクや FIFO は開かずに消し, 新しい普通の
                # ファイルとして作る (実験の外を書き換えないため)
                replace_with_plain(
                    run_dir / STOP_FILE, b"now\n" if now else b""
                )

            # 実験の run.json が無い場合と強制の場合は, このサーバーが起動
            # したものに限りシグナルを送信 (起動し直した後の pid は別の
            # プロセスの可能性)
            if (not started or force) and self.owns(job, run_dir):
                number = min(job.force_count, len(FORCE_SIGNALS) - 1)
                try:
                    os.killpg(job.pid or 0, FORCE_SIGNALS[number])
                except ProcessLookupError:
                    pass
                except PermissionError as error:
                    # 別のユーザーのプロセスには送れないので, 理由を返却
                    raise JobSignalError(
                        "プロセスに割り込む権限がありません (別のユーザーの"
                        "プロセス)。端末で止めてください。"
                    ) from error
                if force:
                    job.force_count += 1

                # 自分で起動したプロセスへの SIGINT は, 消えた場合に送り直す
                # ように確かめる時を予約
                if FORCE_SIGNALS[number] == signal.SIGINT:
                    self.watch_interrupt(job, project)

            # 中断を要求した目印を保存
            job.stop_requested = True
            self.save(job)

        return job

    def watch_interrupt(self, job: Job, project: Optional[Project]) -> None:
        """
        自分で起動したジョブに起動の直後に送った SIGINT を記録し,
        STOP_RESEND_SEC 後に送り直すかを確かめる時を予約する関数

        プロセスの起動から STOP_RESEND_WINDOW_SEC より後に送った SIGINT は
        予約しない (割り込みが消えるのは起動の準備の間だけで, その後の
        中断の後片付けに 2 回目で割り込まないため)

        Parameters
        ----------
        job: Job
            SIGINT を送ったジョブ (force_count は送った後の値)
        project: Optional[Project]
            ジョブのプロジェクト, 分からない場合は None

        Returns
        ----------
        None
        """
        launched = self.launched.get(job.id)
        if (
            job.id not in self.processes or launched is None
            or self.clock() - launched > STOP_RESEND_WINDOW_SEC
        ):
            return

        interrupt = Interrupt(force_count=job.force_count, project=project)
        self.interrupts[job.id] = interrupt

        # 確かめるのは別のスレッド (画面がジョブを読み直さなくても送り直す)
        timer = threading.Timer(
            STOP_RESEND_SEC, self.resend_interrupt, (job.id, interrupt)
        )
        timer.daemon = True
        timer.start()

    def resend_interrupt(self, job_id: str, interrupt: Interrupt) -> bool:
        """
        SIGINT を送ったジョブが止まり始めた様子も無く生きていれば, SIGINT
        を 1 回だけ送り直す関数

        Parameters
        ----------
        job_id: str
            ジョブの ID
        interrupt: Interrupt
            watch_interrupt で記録した SIGINT (後に送ったものに置き換わって
            いれば, 置き換えたものの確認に任せる)

        Returns
        ----------
        resent: bool
            送り直したかどうか
        """
        with self.lock:
            # 最後に送った SIGINT の確認だけを実行
            if self.interrupts.get(job_id) is not interrupt:
                return False
            del self.interrupts[job_id]

            # 自分で起動して終わっていないプロセスだけが対象
            # (回収していないので pid は使い回されていない)
            process = self.processes.get(job_id)
            if process is None or process.poll() is not None:
                return False

            # 中断の要求のまま, その後に強めていないジョブだけが対象
            job = self.load(job_id)
            if (
                job is None or job.status != "running"
                or not job.stop_requested
                or job.force_count != interrupt.force_count
            ):
                return False

            # 止まり始めたジョブへの 2 回目は中断を強めるので送らない決まり
            if self.stopping(job, interrupt):
                return False

            try:
                os.killpg(process.pid, signal.SIGINT)
            except (ProcessLookupError, PermissionError):
                return False

        return True

    def stopping(self, job: Job, interrupt: Interrupt) -> bool:
        """
        SIGINT を送ったジョブが, 受けて止まり始めた様子があるかを確かめる
        関数

        ジョブの出力は見ない. 割り込みが消えて学習が続く場合も, 起動の途中の
        表示や進み具合で出力は増え, Python はスクリプトを動かす前に捨てた
        割り込みの traceback (最後の行が KeyboardInterrupt) も出すため

        Parameters
        ----------
        job: Job
            ジョブ
        interrupt: Interrupt
            送った SIGINT の記録

        Returns
        ----------
        stopping: bool
            ジョブの実験の run.json が実行中でない (ML-Found が割り込みで
            書く中断か失敗, または完了) かどうか. 実験が無い場合は False
        """
        if interrupt.project is None:
            return False
        run_dir = self.find_run(job, interrupt.project)
        if run_dir is None:
            return False
        state = read_json(run_dir / "run.json").get("status")
        stopping = state is not None and state != "running"

        return stopping

    def owns(self, job: Job, run_dir: Optional[Path]) -> bool:
        """
        ジョブのプロセスにシグナルを送ってよいかを確かめる関数

        Parameters
        ----------
        job: Job
            ジョブ
        run_dir: Optional[Path]
            ジョブの実験のディレクトリ

        Returns
        ----------
        owned: bool
            このサーバーが起動したプロセスか, 起動し直した後でも実験の
            run.json の pid とホスト名がジョブと同じで, プロセスが動いていて,
            次のどちらかかどうか. 同じプロセスと確かめられた. run.json が
            実行中で, 確かめられず, 前に使い回しと読んでいない. Colab の
            学習は, 実験の記録が届く前でも, 同じプロセスと確認できれば True
        """
        if job.id in self.processes:
            return True
        if job.place == "colab" and same_process(job) is True:
            return True
        if run_dir is None or job.pid is None:
            return False

        status = read_json(run_dir / "run.json")
        state = status.get("status")
        if not (
            state in ("running", "completed")
            and status.get("pid") == job.pid
            and status.get("hostname") == socket.gethostname()
            and pid_alive(job.pid)
        ):
            return False

        # 別のプロセスと分かれば送らない. 確かめられない場合は, 実行中は
        # 学習のプロセスが居る見込みが高いので送り, 終了処理中は run.json
        # だけでは使い回しと見分けられないので送らない決まり. ただし前に
        # 使い回しと読んだジョブは, 一度の読み損ないで送らないため送らない.
        # 目印は書き換えない (ロックの外の画面の情報からも呼ぶため. 目印を
        # 付けるのはロックの中の poll)
        same = same_process(job)
        owned = same is True or (
            state == "running" and same is None and not job.pid_reused
        )

        return owned

    def output_tail(self, job: Job) -> str:
        """
        ジョブの標準出力の末尾を取得する関数

        Parameters
        ----------
        job: Job
            ジョブ

        Returns
        ----------
        text: str
            出力の末尾
        """
        text = output_tail(self.job_dir(job.id) / "output.log")

        return text


def output_tail(path: Path) -> str:
    """
    プロセスの出力のファイルの末尾を読む関数

    Parameters
    ----------
    path: Path
        出力のファイル

    Returns
    ----------
    text: str
        出力の末尾, ファイルが無い場合は空
    """
    # 大きな出力でも末尾だけの読み込み (リンクと普通でないファイルは空)
    text = ""
    try:
        with open_plain(path, None) as file:
            size = os.fstat(file.fileno()).st_size
            file.seek(max(0, size - OUTPUT_TAIL))
            raw = file.read(OUTPUT_TAIL).decode("utf-8", errors="replace")
    except OSError:
        return text

    # 進捗バーが \r で同じ行を書き直した分と, 端末の制御文字の除去
    raw = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", raw)
    lines = [
        line.rstrip("\r").rsplit("\r", 1)[-1] for line in raw.split("\n")
    ]
    text = "\n".join(lines)

    return text
