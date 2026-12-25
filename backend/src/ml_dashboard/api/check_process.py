import builtins
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

from ml_dashboard.core.jobs import JobPlace, project_env
from ml_dashboard.core.requirements import stop_group

# 確認のプロセスを待つ秒数 (自作のクラスの読み込みが止まった場合の上限)
CHECK_TIMEOUT = 120

# 結果を返さずに終わった場合に, 理由に添える標準エラー出力の文字数
STDERR_CHARS = 1000


def make_exception(name: str, message: str) -> Exception:
    """
    種類の名前と文から, 同じ名前の種類のエラーを作る関数

    Parameters
    ----------
    name: str
        エラーの種類の名前
    message: str
        エラーの文

    Returns
    ----------
    error: Exception
        組み込みの種類はその種類, 他は同じ名前の種類のエラー (文は同じ)
    """
    # 画面の文は種類の名前と文だけで作るので, 名前と文が同じものを作成
    cls = getattr(builtins, name, None)
    if not (isinstance(cls, type) and issubclass(cls, Exception)):
        cls = type(name, (Exception,), {})
    error: Exception
    try:
        error = cls(message)
    except Exception:
        error = type(name, (Exception,), {})(message)
    if str(error) != message:
        error = type(name, (Exception,), {})(message)

    return error


def describe_exception(error: BaseException) -> dict[str, Any]:
    """
    エラーの種類の名前と文と原因を, 受け渡せる形にする関数

    Parameters
    ----------
    error: BaseException
        確認のエラー

    Returns
    ----------
    info: dict[str, Any]
        type, message と, 原因 (cause. 無ければ None) の辞書
    """
    cause = error.__cause__
    info = {
        "type": type(error).__name__,
        "message": str(error),
        "cause": None if cause is None else {
            "type": type(cause).__name__, "message": str(cause)
        }
    }

    return info


def rebuild_exception(info: dict[str, Any]) -> Exception:
    """
    受け取った種類の名前と文と原因から, エラーを作り直す関数

    Parameters
    ----------
    info: dict[str, Any]
        describe_exception で作った辞書

    Returns
    ----------
    error: Exception
        種類の名前と文が同じエラー (原因も同じ形で付ける)
    """
    error = make_exception(str(info["type"]), str(info["message"]))
    cause = info.get("cause")
    if isinstance(cause, dict):
        error.__cause__ = make_exception(
            str(cause["type"]), str(cause["message"])
        )

    return error


def run_check_process(
    project_dir: Path, default_path: Path, path: Path,
    python: Optional[str] = None, place: JobPlace = "local"
) -> tuple[list[str], list[str], Optional[str]]:
    """
    自作のクラスを読む確認を, プロジェクトのディレクトリで別のプロセスと
    して行う関数

    学習のスクリプトと同じく, プロジェクトのディレクトリを sys.path の
    先頭に置いて読むので, モジュールの探し方が学習と同じになる

    Parameters
    ----------
    project_dir: Path
        プロジェクトのディレクトリ
    default_path: Path
        元にする default の config
    path: Path
        experiment の config のパス
    python: Optional[str] = None
        プロジェクトの Python (デバイスの確認に使用), None の場合は
        ダッシュボードの Python で確認
    place: JobPlace = "local"
        学習する場所

    Returns
    ----------
    warnings: list[str]
        注意
    notes: list[str]
        通知
    value_error: Optional[str]
        引数の値のエラー, 無ければ None
    """
    # 結果と標準エラー出力は一時ファイルで受け取り (自作のモジュールの print
    # と分け, 標準エラー出力を受け継いだ孫のプロセスの終わりを待たないため)
    # -m で動かすと, 作業ディレクトリ (プロジェクト) が sys.path の先頭
    with tempfile.TemporaryDirectory() as directory:
        result_path = Path(directory) / "result.json"
        stderr_path = Path(directory) / "stderr.txt"
        command = [
            sys.executable, "-m", "ml_dashboard.api.check_process",
            str(default_path), str(path), str(result_path),
            str(project_dir), place
        ] + ([] if python is None else [python])
        with stderr_path.open("w", encoding="utf-8") as stderr_file:
            try:
                process = subprocess.Popen(
                    command, cwd=project_dir, stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL, stderr=stderr_file,
                    text=True, start_new_session=True, env=project_env()
                )
            except OSError as error:
                raise ValueError(
                    f"確認のプロセスを動かせません: {error}"
                ) from error
            try:
                process.wait(timeout=CHECK_TIMEOUT)
            except subprocess.TimeoutExpired:
                raise ValueError(
                    f"自作のクラスの確認が {CHECK_TIMEOUT} 秒で"
                    "終わりませんでした。"
                ) from None
            finally:
                # 自作のモジュールが起こして残った孫のプロセスも停止
                stop_group(process)
        stderr = stderr_path.read_text(encoding="utf-8", errors="replace")
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            result = None

    # 結果を書かずに終わった場合 (sys.exit など) は, 標準エラー出力の末尾を
    # 理由に追加
    if not isinstance(result, dict):
        tail = stderr.strip()[-STDERR_CHARS:]
        raise ValueError(
            "自作のクラスを確認するプロセスが結果を返さずに終わりました "
            f"(終了コード {process.returncode})"
            + (f": {tail}" if tail else "")
        )
    if isinstance(result.get("error"), dict):
        raise rebuild_exception(result["error"])
    value_error = result.get("value_error")
    checked = (
        [str(text) for text in result.get("warnings", [])],
        [str(text) for text in result.get("notes", [])],
        None if value_error is None else str(value_error)
    )

    return checked


def main() -> None:
    """
    確認のプロセスの本体の関数 (引数は default, experiment, 結果のパス,
    プロジェクトのディレクトリ, 学習する場所と, 省略できるプロジェクトの
    Python)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # ダッシュボードの確認と同じ関数で, 読み込みから確かめまでを実行
    from ml_dashboard.api.jobs import check_loaded
    from ml_dashboard.core.loader import import_ml_found

    default_path, path, result_path, project_dir = sys.argv[1:5]
    place: JobPlace = "colab" if sys.argv[5] == "colab" else "local"
    python = sys.argv[6] if len(sys.argv) > 6 else None
    result: dict[str, Any]
    try:
        import_ml_found()
        from ml_found.config import load_config

        cfg, _ = load_config(default_path, path)
        warnings, notes, value_error = check_loaded(
            cfg, Path(project_dir), python, place
        )
        result = {
            "warnings": warnings, "notes": notes, "value_error": value_error
        }
    except Exception as error:
        result = {"error": describe_exception(error)}
    Path(result_path).write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
