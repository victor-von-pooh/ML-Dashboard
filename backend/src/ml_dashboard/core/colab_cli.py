"""
Google 公式の Colab CLI (google-colab-cli) を呼び出すモジュール

ログイン, GPU の確保と解放, ファイルの送受信, 実行を, CLI のコマンドで
行う. CLI は Python 3.12 以上が必要なので, ダッシュボードの依存には入れず,
uv が用意する別の環境で決めたバージョンを動かす
"""

import os
import re
import select
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Literal, Optional

from ml_dashboard.core.jobs import child_env

# 使う Colab CLI のバージョン
CLI_PACKAGE = "google-colab-cli==0.8.1"

# Colab CLI を動かす Python (ダッシュボードの 3.11 では動かない)
CLI_PYTHON = ">=3.12"

# Colab CLI の代わりに動かすコマンドのパス (テスト用)
CLI_ENV = "ML_DASHBOARD_COLAB_CLI"

# 選べる GPU と, GPU のメモリ (GB)
ColabGpu = Literal["T4", "L4", "A100", "H100"]
GPU_MEMORY: dict[ColabGpu, int] = {
    "T4": 16, "L4": 24, "A100": 40, "H100": 80
}

# 短いコマンドを待つ秒数の上限 (初めての 1 回は uv が CLI を取ってくる)
COMMAND_TIMEOUT = 180.0

# ファイルの送受信と GPU の確保を待つ秒数の上限
TRANSFER_TIMEOUT = 900.0

# ログインのコードを待つ秒数の上限 (過ぎたら待つプロセスを止める)
LOGIN_TIMEOUT = 600.0

# ログインの URL が出るのを待つ秒数の上限
URL_TIMEOUT = 120.0

# ログインの URL の形 (これ以外の URL は画面に出さない)
LOGIN_URL = re.compile(r"https://accounts\.google\.com/\S+")

# 残高と, 1 時間あたりに減る量の行
BALANCE = re.compile(r"Current balance:\s*([\d.,]+)")
RATE = re.compile(r"Usage rate:\s*([\d.,]+)")

# ログインしていないときに CLI が出す文
LOGIN_PROMPT = "authorization code"

# 保存したログインの情報を, OS から読めなかったときに CLI が出す文. 読めないと
# CLI はログインしていない場合と同じようにコードを求めるので, 区別に使用
KEYRING_ERROR = "Could not read the OAuth token"

# ログインの情報を読めなかったときに, コマンドを動かす回数
KEYRING_TRIES = 2

# 出力のうち, 画面とログに出さない値. CLI は失敗した要求の URL をそのまま
# 出すことがあり, URL には計算機に入るためのトークンが入る
SECRET = re.compile(
    r"((?:token|secret|key|state|(?<![a-z_])code)=|bearer\s+)[^\s&'\")]+",
    re.IGNORECASE
)

# 計算機の確保を断られたときに CLI が出す文と, 画面に出す理由
ALLOCATION_ERRORS = {
    "Allocation refused": (
        "Colab で GPU を確保できませんでした。同時に使える GPU の数の"
        "上限に達しているか、選んだ GPU に空きがありません。動いている "
        "Colab の学習が終わるのを待つか、別の GPU を選んでください。"
    ),
    "Backend rejected accelerator": (
        "選んだ GPU は、今の Google アカウントでは使えません。別の GPU を"
        "選んでください。"
    ),
    "while allocating": (
        "Colab で GPU を確保できませんでした。GPU の空きが一時的に無い"
        "可能性があります。少し待ってからもう一度始めるか、別の GPU を"
        "選んでください。Colab を初めて使う場合は、先にブラウザで Colab の"
        "ページを開き、利用規約に同意してください。"
    ),
}

# 確保の要求への返事が届かなかったときに CLI が出す文と, 画面に出す理由.
# 計算機ができている場合があり, CLI は名前を知らないので解放できない
ALLOCATION_TIMEOUT = "Allocation request for"
ALLOCATION_TIMEOUT_REASON = (
    "GPU の確保を頼みましたが、Colab から返事が届きませんでした。GPU だけが"
    "確保されている場合があります。Colab のページの「ランタイム」から"
    "「セッションの管理」を開き、使っていないセッションがあれば終了して"
    "ください。その後で、もう一度始めてください。"
)


class ColabError(Exception):
    # Colab CLI のコマンドが失敗したエラー (文は画面とログに出す)
    pass


class NoMachineError(ColabError):
    # 計算機を確保するときに起きたなら, 計算機は残っていないと分かるエラー
    pass


class LoginRequiredError(NoMachineError):
    # ログインが必要なエラー
    pass


class MissingFileError(ColabError):
    # Colab の計算機に, 受け取るファイルが無いエラー
    pass


def cli_command() -> Optional[list[str]]:
    """
    Colab CLI を動かすコマンドを返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    command: Optional[list[str]]
        引数のリストの頭, uv が無い場合は None
    """
    override = os.environ.get(CLI_ENV)
    if override:
        return [override]
    uv = shutil.which("uv")
    if uv is None:
        return None
    command = [
        uv, "tool", "run", "--python", CLI_PYTHON, "--from", CLI_PACKAGE,
        "colab"
    ]

    return command


def require_command() -> list[str]:
    """
    Colab CLI を動かすコマンドを返し, 動かせなければエラーにする関数

    Parameters
    ----------
    None

    Returns
    ----------
    command: list[str]
        引数のリストの頭
    """
    command = cli_command()
    if command is None:
        raise ColabError(
            "Colab を使うには uv が必要です。uv を入れてから、"
            "このアプリを起動し直してください。"
        )

    return command


def run_colab(
    arguments: list[str], timeout: float = COMMAND_TIMEOUT
) -> str:
    """
    Colab CLI のコマンドを動かし, 出力を返す関数

    Parameters
    ----------
    arguments: list[str]
        colab の後ろの引数
    timeout: float = COMMAND_TIMEOUT
        待つ秒数の上限

    Returns
    ----------
    output: str
        標準出力と標準エラー出力
    """
    for _ in range(KEYRING_TRIES):
        done = start_colab(arguments, timeout)
        if done.returncode == 0:
            return done.stdout
        if KEYRING_ERROR not in done.stdout:
            break
    else:
        raise NoMachineError(
            "この PC に保存したログインの情報を読めませんでした。許可を"
            "求めるダイアログが出ていれば、許可してください。その後で、"
            "もう一度試してください。"
        )
    if LOGIN_PROMPT in done.stdout:
        raise LoginRequiredError("Google アカウントでのログインが必要です。")
    if "not found:" in done.stdout:
        raise MissingFileError(last_line(done.stdout))
    for text, reason in ALLOCATION_ERRORS.items():
        if text in done.stdout:
            raise NoMachineError(reason)
    if ALLOCATION_TIMEOUT in done.stdout:
        raise ColabError(ALLOCATION_TIMEOUT_REASON)

    raise ColabError(f"Colab のエラー: {last_line(done.stdout)}")


def start_colab(
    arguments: list[str], timeout: float
) -> "subprocess.CompletedProcess[str]":
    """
    Colab CLI のコマンドを 1 回動かし, 終わるのを待つ関数

    Parameters
    ----------
    arguments: list[str]
        colab の後ろの引数
    timeout: float
        待つ秒数の上限

    Returns
    ----------
    done: subprocess.CompletedProcess[str]
        終了コードと, 標準出力と標準エラー出力をまとめた出力
    """
    # ログインしていないと CLI はコードの入力を待つので, 入力は閉じて起動.
    # 中断のシグナルが CLI に届いて途中で止まらないように, 別のグループで起動
    try:
        process = subprocess.Popen(
            require_command() + arguments, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            env=child_env(), start_new_session=True
        )
    except OSError as error:
        raise ColabError(f"Colab CLI を動かせません: {error}") from error
    with process:
        try:
            output, _ = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            raise ColabError(
                f"{timeout:.0f} 秒待っても、Colab から応答がありません"
                "でした。"
            ) from None
        finally:
            stop_process(process)
    done = subprocess.CompletedProcess(
        process.args, process.returncode, output.decode(errors="replace")
    )

    return done


def last_line(output: str) -> str:
    """
    コマンドの出力の最後の行を, 秘密の値を伏せて返す関数

    Parameters
    ----------
    output: str
        コマンドの出力

    Returns
    ----------
    line: str
        空でない最後の行, 無ければその旨の文
    """
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    line = lines[-1].removeprefix("[colab] ") if lines else "出力がありません"
    line = SECRET.sub(r"\1***", line)

    return line


def read_number(pattern: re.Pattern[str], output: str) -> Optional[float]:
    """
    コマンドの出力から数を読む関数

    Parameters
    ----------
    pattern: re.Pattern[str]
        数を 1 つ目の組にした形
    output: str
        コマンドの出力

    Returns
    ----------
    number: Optional[float]
        数, 無いか読めない場合は None
    """
    match = pattern.search(output)
    if match is None:
        return None
    try:
        number = float(match[1].replace(",", ""))
    except ValueError:
        return None

    return number


def read_usage() -> tuple[Optional[float], Optional[float]]:
    """
    ログインしたアカウントの残高を読む関数

    Parameters
    ----------
    None

    Returns
    ----------
    balance: Optional[float]
        残高 (コンピューティング ユニット)
    rate: Optional[float]
        1 時間あたりに減る量
    """
    output = run_colab(["usage"])
    balance = read_number(BALANCE, output)
    rate = read_number(RATE, output)

    return balance, rate


class Machine:
    def __init__(self, name: str):
        # Colab の計算機の名前 (CLI の session の名前)
        self.name = name

    def allocate(self, gpu: str) -> None:
        """
        GPU の付いた計算機を確保する関数

        Parameters
        ----------
        gpu: str
            GPU の種類

        Returns
        ----------
        None
        """
        run_colab(["new", "-s", self.name, "--gpu", gpu], TRANSFER_TIMEOUT)

    def upload(self, local: Path, remote: str) -> None:
        """
        ファイルを計算機に送る関数

        Parameters
        ----------
        local: Path
            手元のファイル
        remote: str
            計算機での絶対パス

        Returns
        ----------
        None
        """
        run_colab(
            ["upload", "-s", self.name, str(local), remote], TRANSFER_TIMEOUT
        )

    def download(self, remote: str, local: Path) -> None:
        """
        計算機のファイルを受け取る関数

        Parameters
        ----------
        remote: str
            計算機での絶対パス
        local: Path
            手元に置くパス

        Returns
        ----------
        None
        """
        run_colab(
            ["download", "-s", self.name, remote, str(local)],
            TRANSFER_TIMEOUT
        )

    def execute(self, script: Path, log: Path) -> "subprocess.Popen[bytes]":
        """
        スクリプトを計算機のカーネルで動かし始める関数

        Parameters
        ----------
        script: Path
            手元のスクリプト
        log: Path
            CLI の出力を書くファイル

        Returns
        ----------
        process: subprocess.Popen[bytes]
            終わるまで待つ CLI のプロセス (先に止まっても, 計算機の
            カーネルは動き続ける)
        """
        with log.open("wb") as output:
            process = subprocess.Popen(
                require_command() + [
                    "exec", "-s", self.name, "--timeout", "0",
                    "-f", str(script)
                ],
                stdin=subprocess.DEVNULL, stdout=output,
                stderr=subprocess.STDOUT, env=child_env(),
                start_new_session=True
            )

        return process

    def exists(self) -> Optional[bool]:
        """
        計算機がまだ確保されているかを確認する関数

        Parameters
        ----------
        None

        Returns
        ----------
        exists: Optional[bool]
            確保されているかどうか. Colab に接続できず, 分からない場合は
            None
        """
        try:
            output = run_colab(["sessions"])
        except ColabError:
            return None
        exists = re.search(
            rf"(?<![\w-]){re.escape(self.name)}(?![\w-])", output
        ) is not None

        return exists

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
        run_colab(["stop", "-s", self.name])


class LoginFlow:
    def __init__(self) -> None:
        # コードの入力を待っている CLI のプロセスと, 読み書きの排他のロック
        self.process: Optional[subprocess.Popen[bytes]] = None
        self.lock = threading.Lock()

    def start(self) -> str:
        """
        ログインを始め, ユーザーが開く Google のページの URL を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        url: str
            Google のログインのページ
        """
        with self.lock:
            self.close()
            try:
                self.process = subprocess.Popen(
                    require_command() + ["usage"], stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    env=child_env(), start_new_session=True
                )
            except OSError as error:
                raise ColabError(
                    f"Colab CLI を動かせません: {error}"
                ) from error

            # 画面を閉じてコードが届かない場合も, 待つプロセスを残さない設定
            timer = threading.Timer(
                LOGIN_TIMEOUT, stop_process, [self.process]
            )
            timer.daemon = True
            timer.start()
            output = self.read_until(LOGIN_PROMPT.encode() + b": ")
            match = LOGIN_URL.search(output)
            if match is None:
                self.close()
                raise ColabError(
                    "ログインのページを開けませんでした: "
                    f"{last_line(output)}"
                )
            url = match[0]

        return url

    def read_until(self, mark: bytes) -> str:
        """
        CLI の出力を, 目印が出るか終わるまで読む関数

        Parameters
        ----------
        mark: bytes
            読むのをやめる目印

        Returns
        ----------
        output: str
            読んだ出力
        """
        assert self.process is not None and self.process.stdout is not None
        stream = self.process.stdout.fileno()
        limit = time.monotonic() + URL_TIMEOUT
        output = b""
        while mark not in output and time.monotonic() < limit:
            readable, _, _ = select.select([stream], [], [], 0.5)
            if not readable:
                continue
            data = os.read(stream, 65536)
            if not data:
                break
            output += data

        return output.decode(errors="replace")

    def finish(self, code: str) -> None:
        """
        ユーザーが貼り付けたコードを CLI に渡し, ログインを終える関数

        Parameters
        ----------
        code: str
            Google のページに出たコード

        Returns
        ----------
        None
        """
        with self.lock:
            process = self.process
            if process is None or process.poll() is not None:
                self.close()
                raise ColabError(
                    "ログインの待ち時間が過ぎました。もう一度"
                    "「Google アカウントでログイン」を押してください。"
                )
            try:
                process.communicate(
                    code.strip().encode() + b"\n", timeout=COMMAND_TIMEOUT
                )
            except (subprocess.TimeoutExpired, OSError):
                pass
            succeeded = process.poll() == 0
            self.close()
            if not succeeded:
                # CLI の出力には認証の細部が入るので, 画面には出さない
                raise ColabError(
                    "ログインできませんでした。コードを全て写したかを確認し、"
                    "もう一度ログインしてください。"
                )

    def close(self) -> None:
        """
        コードを待っているプロセスを片付ける関数

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        if self.process is not None:
            stop_process(self.process)
            for stream in (self.process.stdin, self.process.stdout):
                if stream is not None and not stream.closed:
                    try:
                        stream.close()
                    except OSError:
                        pass
        self.process = None


def stop_process(process: "subprocess.Popen[bytes]") -> None:
    """
    動いていればプロセスを止める関数

    CLI は uv の子のプロセスで動くので, uv だけを止めると残る. 別のグループで
    起動しているので, グループごと止める

    Parameters
    ----------
    process: subprocess.Popen[bytes]
        止めるプロセス

    Returns
    ----------
    None
    """
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            process.kill()
        process.wait()
