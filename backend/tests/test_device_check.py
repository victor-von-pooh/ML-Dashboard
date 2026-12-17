"""
学習を始める前のデバイスの確認を, プロジェクトの Python (学習の環境) で
行うことを確認するテスト

macOS の手元では CUDA を試せないので, cuda の経路はプロジェクトの Python を
決まった結果を返す偽物に差し替えて確認する
"""

import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from ml_dashboard.core.device_check import (
    DEVICE_CACHE,
    DEVICE_MARK,
    check_device,
    is_dashboard_python,
    run_device_check,
)


@pytest.fixture(autouse=True)
def clear_cache() -> Iterator[None]:
    """
    テストの間で, 確かめた結果を持ち越さないようにする関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    DEVICE_CACHE.clear()
    yield
    DEVICE_CACHE.clear()


def local_get_device(mps: bool = False) -> Callable[[str], torch.device]:
    """
    ダッシュボードのプロセスの get_device の代わりを作る関数 (CUDA の無い
    PyTorch が入った Linux のダッシュボードか, MPS の使える Mac)

    Parameters
    ----------
    mps: bool = False
        MPS を使える場合は True

    Returns
    ----------
    get_device: Callable[[str], torch.device]
        ML-Found の get_device と同じ文のエラーを出す関数
    """
    def get_device(name: str) -> torch.device:
        if name == "auto":
            return torch.device("mps" if mps else "cpu")
        try:
            device = torch.device(name)
        except RuntimeError as error:
            raise ValueError(
                f"デバイス名が正しくありません: {name}"
            ) from error
        if device.type == "cuda":
            raise ValueError("CUDA が使えません。")
        if device.type == "mps" and not mps:
            raise ValueError("MPS が使えません。")
        return device

    return get_device


@pytest.fixture(autouse=True)
def no_local_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    ダッシュボードのプロセスでは cuda と mps を使えなくする関数 (Mac でも
    Linux のダッシュボードと同じ経路を通すため)

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        ML-Found の get_device を差し替えるのに使用

    Returns
    ----------
    None
    """
    monkeypatch.setattr("ml_found.utils.get_device", local_get_device())


def write_fake_python(directory: Path, output: str, code: int = 0) -> str:
    """
    呼ばれたデバイスの名前を記録し, 決まった出力を返す Python の代わりの
    実行ファイルを作る関数

    Parameters
    ----------
    directory: Path
        置くディレクトリ (呼ばれた名前は calls.txt に追記)
    output: str
        標準出力に出す行
    code: int = 0
        終了コード

    Returns
    ----------
    python: str
        実行ファイルのパス
    """
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "python3"
    calls = directory / "calls.txt"
    path.write_text(
        "#!/bin/sh\n"
        f"echo \"$3\" >> '{calls}'\n"
        f"echo '{output}'\n"
        "echo 'Traceback: 落ちた' >&2\n"
        f"exit {code}\n",
        encoding="utf-8"
    )
    path.chmod(0o755)
    python = str(path)

    return python


def calls_of(python: str) -> list[str]:
    """
    偽物の Python が呼ばれたときのデバイスの名前を読む関数

    Parameters
    ----------
    python: str
        偽物の Python のパス

    Returns
    ----------
    calls: list[str]
        呼ばれた順のデバイスの名前
    """
    path = Path(python).with_name("calls.txt")
    calls = path.read_text().split() if path.is_file() else []

    return calls


def register_with(
    client: TestClient, project_dir: Path, python: str
) -> str:
    """
    Python を指定してプロジェクトを登録する関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    python: str
        プロジェクトの Python

    Returns
    ----------
    project_id: str
        登録したプロジェクトの ID
    """
    response = client.post(
        "/api/projects", json={"path": str(project_dir), "python": python}
    )
    assert response.status_code == 201
    project_id: str = response.json()["id"]

    return project_id


def test_is_dashboard_python(tmp_path: Path) -> None:
    """
    ダッシュボードの Python かをリンクを辿らずに判定することを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    assert is_dashboard_python(None)
    assert is_dashboard_python(sys.executable)
    # 仮想環境の Python のように, ダッシュボードの Python へのリンクは別物
    link = tmp_path / "venv" / "bin" / "python"
    link.parent.mkdir(parents=True)
    link.symlink_to(sys.executable)
    assert not is_dashboard_python(str(link))


def test_validate_cuda_in_project_python(
    client: TestClient, project_dir: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    ダッシュボードで CUDA が使えなくても, プロジェクトの Python で cuda が
    使えれば起動の前の確認を通ることを確認する関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        bf16 の確認を記録するのに使用 (ダッシュボードの側の CUDA は
        no_local_gpu で使えない)

    Returns
    ----------
    None
    """
    import ml_found.experiment

    devices: list[torch.device] = []

    def record(cfg: object, device: torch.device) -> None:
        devices.append(device)

    monkeypatch.setattr(ml_found.experiment, "check_precision", record)
    python = write_fake_python(
        tmp_path / "env", DEVICE_MARK + '{"device": "cuda"}'
    )
    project_id = register_with(client, project_dir, python)
    url = f"/api/projects/{project_id}/validate"

    text = "experiment:\n  device: cuda\ntrainer:\n  precision: bf16\n"
    result = client.post(url, json={"text": text}).json()
    assert result["ok"] is True, result["error"]
    assert result["warnings"] == []
    # cuda では bf16 をサーバーで確かめない (学習のプロセスで確認)
    assert devices == []
    # 2 回目はキャッシュした結果を使い, プロジェクトの Python を動かさない
    result = client.post(url, json={"text": text}).json()
    assert result["ok"] is True, result["error"]
    assert calls_of(python) == ["cuda"]

    # 環境に入れ直した後は確かめ直す
    DEVICE_CACHE.forget(python)
    result = client.post(url, json={"text": text}).json()
    assert result["ok"] is True, result["error"]
    assert calls_of(python) == ["cuda", "cuda"]


def test_validate_auto_and_cpu_in_project_python(
    client: TestClient, project_dir: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    auto はプロジェクトの Python で選んだデバイスを使い, cpu はプロジェクトの
    Python を動かさずに確かめることを確認する関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        bf16 の確認を記録するのに使用

    Returns
    ----------
    None
    """
    import ml_found.experiment

    devices: list[torch.device] = []

    def record(cfg: object, device: torch.device) -> None:
        devices.append(device)

    monkeypatch.setattr(ml_found.experiment, "check_precision", record)
    python = write_fake_python(
        tmp_path / "env", DEVICE_MARK + '{"device": "cpu"}'
    )
    project_id = register_with(client, project_dir, python)
    url = f"/api/projects/{project_id}/validate"

    # auto でプロジェクトの Python が cpu を選べば, bf16 を cpu で確認
    text = "experiment:\n  device: auto\ntrainer:\n  precision: bf16\n"
    result = client.post(url, json={"text": text}).json()
    assert result["ok"] is True, result["error"]
    assert calls_of(python) == ["auto"]
    assert devices == [torch.device("cpu")]

    # cpu はどの環境でも使えるので, プロジェクトの Python を動かさない
    text = "experiment:\n  device: cpu\ntrainer:\n  precision: bf16\n"
    result = client.post(url, json={"text": text}).json()
    assert result["ok"] is True, result["error"]
    assert calls_of(python) == ["auto"]
    assert devices == [torch.device("cpu")] * 2

    # 書き方の違う名前は, プロジェクトの Python を動かさずに値のエラー
    text = "experiment:\n  device: gpu\n"
    result = client.post(url, json={"text": text}).json()
    assert result["ok"] is False
    assert "experiment.device のエラー" in result["error"]
    assert calls_of(python) == ["auto"]


def test_validate_unavailable_device_in_project_python(
    client: TestClient, project_dir: Path, tmp_path: Path
) -> None:
    """
    プロジェクトの Python で使えないデバイスは, 確かめた Python と次の手を
    添えた値のエラーになることを確認する関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    python = write_fake_python(
        tmp_path / "env",
        DEVICE_MARK + '{"value_error": "CUDA が使えません。"}'
    )
    project_id = register_with(client, project_dir, python)
    text = "experiment:\n  device: cuda\n"
    result = client.post(
        f"/api/projects/{project_id}/validate", json={"text": text}
    ).json()
    assert result["ok"] is False
    assert result["error"] == (
        f"experiment.device のエラー: CUDA が使えません (プロジェクトの "
        f"Python: {python})。デバイスを auto か cpu に替えると学習を"
        "始められます。"
    )
    # フォームで直せるように config も返す
    assert result["config"]["experiment"]["device"] == "cuda"


def test_validate_device_check_failures(
    client: TestClient, project_dir: Path, tmp_path: Path
) -> None:
    """
    プロジェクトの Python で確かめられない場合は, 起動を止めずに理由と
    次の手の注意を出すことを確認する関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # Python が落ちた場合 (結果の行が無い) は, 終了コードと標準エラー出力
    python = write_fake_python(tmp_path / "crash", "", code=1)
    project_id = register_with(client, project_dir, python)
    text = (
        "experiment:\n  device: cuda\n"
        "optimizer:\n  name: SGD\n  params:\n    lr: 0.1\n"
        "    nesterov: true\n"
    )
    url = f"/api/projects/{project_id}/validate"
    result = client.post(url, json={"text": text}).json()
    # 注意があっても, 仮のパラメータで作る確認は今までどおり
    assert result["ok"] is False
    assert "SGD を作れません" in result["error"]
    text = "experiment:\n  device: cuda\n"
    result = client.post(url, json={"text": text}).json()
    assert result["ok"] is True, result["error"]
    assert result["warnings"] == [
        "プロジェクトの Python で、デバイス cuda が使えるかを確認できません"
        "でした (終了コード 1: Traceback: 落ちた)。学習を始めると、学習の中で"
        "もう一度確認します。プロジェクトの Python に PyTorch と ML-Found が"
        "入っているかを確認してください。"
    ]
    # 確かめられなかった結果はキャッシュしない
    client.post(url, json={"text": text})
    assert calls_of(python) == ["cuda", "cuda", "cuda"]


def test_device_check_reasons(tmp_path: Path) -> None:
    """
    確かめられない理由 (ML-Found が無い, 動かせない, 環境がまだ無い) を
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    python = write_fake_python(
        tmp_path / "old",
        DEVICE_MARK + '{"error": "ModuleNotFoundError: ml_found"}'
    )
    check = check_device(python, tmp_path, "cuda")
    assert check.device is None
    assert check.failure == (
        "ML-Found を読み込めません: ModuleNotFoundError: ml_found"
    )

    # 実行できないファイル
    broken = tmp_path / "broken" / "python3"
    broken.parent.mkdir()
    broken.write_text("not a program\n")
    check = check_device(str(broken), tmp_path, "cuda")
    assert check.failure is not None
    assert check.failure.startswith("Python を動かせません: ")


def test_validate_without_environment(
    client: TestClient, project_dir: Path, tmp_path: Path
) -> None:
    """
    プロジェクトの Python がまだ無い場合は, 確かめずに, 学習の環境を作った
    後に確かめることを通知する (auto は通知しない) ことを確認する関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    python = write_fake_python(
        tmp_path / "env", DEVICE_MARK + '{"device": "cuda"}'
    )
    project_id = register_with(client, project_dir, python)
    Path(python).unlink()
    url = f"/api/projects/{project_id}/validate"
    result = client.post(
        url, json={"text": "experiment:\n  device: cuda\n"}
    ).json()
    assert result["ok"] is True, result["error"]
    assert result["warnings"] == []
    assert result["notes"] == [
        "プロジェクトの Python がまだ無いので、デバイス cuda が使えるかは今は"
        "確認できません。学習の環境を作った後、学習を始める前に確認します。"
    ]
    result = client.post(
        url, json={"text": "experiment:\n  device: auto\n"}
    ).json()
    assert result["ok"] is True, result["error"]
    assert result["warnings"] == [] and result["notes"] == []


def test_validate_custom_optimizer_uses_project_python(
    client: TestClient, project_dir: Path, tmp_path: Path
) -> None:
    """
    自作のクラスを別のプロセスで確かめる場合も, デバイスはプロジェクトの
    Python で確かめることを確認する関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    (project_dir / "my_device_optim.py").write_text(
        "from torch import optim\n\n\nclass Mine(optim.SGD):\n    pass\n"
    )
    python = write_fake_python(
        tmp_path / "env", DEVICE_MARK + '{"device": "cuda"}'
    )
    project_id = register_with(client, project_dir, python)
    text = (
        "experiment:\n  device: cuda\n"
        "optimizer:\n  name: my_device_optim.Mine\n"
    )
    result = client.post(
        f"/api/projects/{project_id}/validate", json={"text": text}
    ).json()
    assert result["ok"] is True, result["error"]
    assert calls_of(python) == ["cuda"]


def test_device_check_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    時間内に終わらない確認は, 子のプロセスごと止めて理由を返すことを
    確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        待ち時間の上限を短くするのに使用

    Returns
    ----------
    None
    """
    import ml_dashboard.core.device_check as device_check

    monkeypatch.setattr(device_check, "CHECK_TIMEOUT", 1)
    python = tmp_path / "slow" / "python3"
    python.parent.mkdir()
    python.write_text("#!/bin/sh\nsleep 30\n")
    python.chmod(0o755)
    check = check_device(str(python), tmp_path, "cuda")
    assert check.timed_out
    assert check.failure == "1 秒で終わりませんでした"


def test_validate_local_device_skips_project_python(
    client: TestClient, project_dir: Path, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    ダッシュボードのプロセスで使えると出たデバイスは, プロジェクトの
    Python を動かさずに済ませることを確認する関数 (Mac の auto と mps)

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    project_dir: Path
        プロジェクトのディレクトリ
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        ダッシュボードの側の MPS を使えるようにするのに使用

    Returns
    ----------
    None
    """
    monkeypatch.setattr(
        "ml_found.utils.get_device", local_get_device(mps=True)
    )
    python = write_fake_python(
        tmp_path / "env", DEVICE_MARK + '{"device": "cpu"}'
    )
    project_id = register_with(client, project_dir, python)
    url = f"/api/projects/{project_id}/validate"
    for name in ["auto", "mps"]:
        result = client.post(
            url, json={"text": f"experiment:\n  device: {name}\n"}
        ).json()
        assert result["ok"] is True, result["error"]
        assert result["warnings"] == [] and result["notes"] == []
    assert calls_of(python) == []


def test_device_script_in_real_python(tmp_path: Path) -> None:
    """
    確認のスクリプトを本物の Python で動かし, 選ばれたデバイスと使えない
    理由を読めることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    check = run_device_check(sys.executable, tmp_path, "cpu")
    assert check.device == "cpu", check.failure
    check = run_device_check(sys.executable, tmp_path, "gpu")
    assert check.device is None and check.failure is None
    assert check.value_error is not None
    assert "デバイス名が正しくありません" in check.value_error
