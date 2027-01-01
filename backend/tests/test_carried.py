from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

import ml_quest
import pytest
from fastapi.testclient import TestClient
from omegaconf import OmegaConf

from ml_dashboard.core.carried import (
    ABSENT,
    ANSWERED,
    CARRIED_KEYS,
    CHAINED,
    CHANGED,
    FILE_KEYS,
    LOST_RUN,
    MONITOR_KEYS,
    NAMED_OPTIMIZERS,
    NO_PROJECT,
    NO_RUN,
    OTHER_FILE,
    PARAM_HEADS,
    POLICY,
    REBASED,
    UNREAD,
    UNSURE,
    UNSURE_BEFORE,
)
from ml_dashboard.core.env_refs import flatten

from test_api import register

BEFORE, AFTER = "before", "after"
RUN = "churned/2026-12-20/10-00-00"
CONFIG = "configs/experiment/train.yaml"
EXAMPLE = "解約の引き止め"

# ML-Found の設定のうち, 引き継がず, 引き継がないことも知らせないもの
# (出力先, 計算機, 記録や保存の仕方, 進捗の表示と, 上の設定に付く細かい設定)
SILENT_KEYS = {
    "experiment.name", "experiment.output_dir", "experiment.deterministic",
    "experiment.device", "experiment.log_format",
    "trainer.log_grad_norm", "trainer.valid_grad", "trainer.eval_train",
    "trainer.resume_scheduler", "trainer.progress_bar",
    "trainer.progress_bar_batches", "trainer.checkpoint.save_best",
    "trainer.checkpoint.save_last", "trainer.checkpoint.every_n_epochs",
    "trainer.checkpoint.best_weights_only",
    "trainer.checkpoint.last_with_best", "trainer.checkpoint.trainable_only",
    "trainer.checkpoint.final_trainable_only",
    "trainer.init_weights.source_prefix", "trainer.init_weights.target_prefix",
    "trainer.init_weights.strict",
}


class Place:
    def __init__(self, client: TestClient, home: Path, root: Path):
        # API を呼ぶクライアント, 問題の保存場所と, プロジェクトを置く場所
        self.client = client
        self.problems = home / "problems"
        self.root = root

    def file(self, ident: str) -> Path:
        """
        問題の設定のファイルの場所を返す関数

        Parameters
        ----------
        ident: str
            問題の識別子

        Returns
        ----------
        path: Path
            problem.yaml
        """
        path = self.problems / ident / "problem.yaml"

        return path

    def write(
        self, ident: str,
        change: Optional[Callable[[dict[str, Any]], None]] = None,
        example: str = EXAMPLE
    ) -> None:
        """
        ML-Quest の例の問題と, そのテンプレートを書く関数

        Parameters
        ----------
        ident: str
            問題の識別子
        change: Optional[Callable[[dict[str, Any]], None]] = None
            書いた後に問題の設定を書き換える関数 (無ければそのまま)
        example: str = EXAMPLE
            例の名前

        Returns
        ----------
        None
        """
        problem = ml_quest.example_problem(example)
        problem["created_at"] = f"2026-12-01T00:00:00+09:00 {ident}"
        project = self.root / ident
        if not project.exists():
            ml_quest.make_project(problem, project, accept_errors=True)
        problem["project"] = {"path": str(project)}
        if change is not None:
            change(problem)
        ml_quest.save_problem(problem, self.file(ident))

    def train(self, text: str) -> Path:
        """
        前の問題のテンプレートに設定を重ねて, 学習した実験の記録を書く関数

        Parameters
        ----------
        text: str
            experiment の config の中身

        Returns
        ----------
        run_dir: Path
            実験のディレクトリ
        """
        from ml_found.config import load_config, save_config

        project = self.root / BEFORE
        chosen = project / "chosen.yaml"
        chosen.write_text(text)
        default = project / "configs" / "default" / "train.yaml"
        cfg, diff = load_config(str(default), str(chosen))
        run_dir = project / "outputs" / RUN
        run_dir.mkdir(parents=True, exist_ok=True)
        save_config(cfg, diff, str(run_dir))

        return run_dir

    def carry(self, run: Optional[str] = RUN) -> dict[str, Any]:
        """
        次の問題の始まりの設定を預ける関数

        Parameters
        ----------
        run: Optional[str] = RUN
            選んだモデルを学習した実験

        Returns
        ----------
        body: dict[str, Any]
            応答の JSON
        """
        response = self.client.post("/api/problems/carry", json={
            "path": str(self.file(AFTER)),
            "previous": str(self.file(BEFORE)), "run": run,
        })
        assert response.status_code == 200, response.text
        body: dict[str, Any] = response.json()

        return body

    def start(self, project_id: str) -> Any:
        """
        学習を始める画面が読む設定を返す関数

        Parameters
        ----------
        project_id: str
            次の問題のプロジェクトの ID

        Returns
        ----------
        body: Any
            応答の JSON (預かっていなければ None)
        """
        response = self.client.get(
            f"/api/projects/{project_id}/carried",
            params={"config_path": CONFIG, "script": "train.py"}
        )
        assert response.status_code == 200, response.text
        body = response.json()

        return body


@pytest.fixture
def place(client: TestClient, pathfinder_home: Path, tmp_path: Path) -> Place:
    """
    同じ種類の前の問題と次の問題と, それぞれのテンプレートを用意する関数

    Parameters
    ----------
    client: TestClient
        API を呼ぶクライアント
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    place: Place
        用意したもの
    """
    made = Place(client, pathfinder_home, tmp_path / "projects")
    made.write(BEFORE)
    made.write(AFTER)

    return made


def values_of(items: list[dict[str, Any]]) -> dict[str, tuple[Any, Any]]:
    """
    入れる設定か引き継がなかった設定を, 項目から値と理由を引く形にする関数

    Parameters
    ----------
    items: list[dict[str, Any]]
        応答の entries か skipped

    Returns
    ----------
    values: dict[str, tuple[Any, Any]]
        項目から, 前の値と, 理由 (無ければテンプレートの値) への辞書
    """
    values = {
        item["key"]: (item["value"], item.get("reason", item["template"]))
        for item in items
    }

    return values


def split_parts(problem: dict[str, Any]) -> None:
    """
    問題を 2 つの段に分ける関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (書き換える)

    Returns
    ----------
    None
    """
    # プロジェクトの記録は段ごと
    parts = problem["ml"]["parts"]
    parts.append({**parts[0], "id": "second"})
    parts[0].update(id="first", project=problem.pop("project"))


def test_changed_settings_are_carried(place: Place) -> None:
    """
    前の問題でテンプレートから変えた, 結果に関わる設定だけを入れることを確かめ
    る関数

    Parameters
    ----------
    place: Place
        前の問題と次の問題

    Returns
    ----------
    None
    """
    default = place.root / BEFORE / "configs" / "default" / "train.yaml"
    default.write_text(f"{default.read_text()}\nown:\n  extra: 1\n")
    place.train(
        "experiment: {name: other, output_dir: outputs, seed: 7}\n"
        "optimizer: {params: {lr: 0.01, weight_decay: 0.1, foreach: true}}\n"
        "trainer: {epochs: 200, progress_bar: false, monitor: valid/acc,"
        " mode: max, early_stopping: {patience: 3}}\n"
        "data: {batch_size: 16, dataset: /somewhere/else}\n"
        "model: {spec: candidates/a.yaml}\nown: {extra: 3}\n"
    )
    carried = place.carry()
    assert carried["name"] == EXAMPLE
    assert carried["reason"] is None
    assert carried["settings"]["trainer.epochs"] == 200
    assert not MONITOR_KEYS & set(carried["settings"])

    project = place.root / AFTER
    before = {
        path: path.read_bytes() for path in project.rglob("*.yaml")
    }
    body = place.start(register(place.client, project))
    assert body["name"] == EXAMPLE
    assert body["reason"] is None
    assert values_of(body["entries"]) == {
        "trainer.epochs": (200, 50),
        "optimizer.params.lr": (0.01, 0.001),
        "optimizer.params.weight_decay": (0.1, None),
        "data.batch_size": (16, 64),
        "trainer.early_stopping.patience": (3, 10),
        "experiment.seed": (7, 0),
    }
    # 引き継がなかったものは, 前の値と理由が分かる
    assert values_of(body["skipped"]) == {
        "trainer.monitor": ("valid/acc", ANSWERED),
        "trainer.mode": ("max", ANSWERED),
        "own.extra": (3, ABSENT),
    }
    # プロジェクトのファイルは書き換えない
    assert before == {
        path: path.read_bytes() for path in project.rglob("*.yaml")
    }


def test_edited_template_is_carried(place: Place) -> None:
    """
    前の問題でテンプレートのファイルを直していても,
    その値を入れることを確かめる関数

    Parameters
    ----------
    place: Place
        前の問題と次の問題

    Returns
    ----------
    None
    """
    default = place.root / BEFORE / "configs" / "default" / "train.yaml"
    default.write_text(default.read_text().replace("epochs: 50", "epochs: 80"))
    place.train("{}\n")
    place.carry()
    body = place.start(register(place.client, place.root / AFTER))
    assert values_of(body["entries"]) == {"trainer.epochs": (80, 50)}
    assert body["skipped"] == []


def test_unchanged_settings(place: Place) -> None:
    """
    前の問題でテンプレートのまま学習していれば, 何も入れないことを確かめる関数

    Parameters
    ----------
    place: Place
        前の問題と次の問題

    Returns
    ----------
    None
    """
    place.train("{}\n")
    place.carry()
    body = place.start(register(place.client, place.root / AFTER))
    assert body == {
        "name": EXAMPLE, "entries": [], "skipped": [], "reason": None
    }


def test_optimizer_and_scheduler_change(place: Place) -> None:
    """
    Optimizer と Scheduler の種類を変えていれば, 引数を全て一緒に入れ, 入れた
    設定が ML-Found で前と同じ設定に読めることを確かめる関数

    Parameters
    ----------
    place: Place
        前の問題と次の問題

    Returns
    ----------
    None
    """
    run_dir = place.train(
        "optimizer: {name: SGD, params: {lr: 0.001, momentum: 0.9}}\n"
        "scheduler: {name: CosineAnnealingLR, params: {T_max: auto},"
        " interval: step, warmup_ratio: 0.1}\n"
    )
    place.carry()
    project = place.root / AFTER
    body = place.start(register(place.client, project))
    # テンプレートと値が同じ学習率も, 種類が違うと使われないので入れる
    assert values_of(body["entries"]) == {
        "optimizer.name": ("SGD", "Adam"),
        "optimizer.params.lr": (0.001, 0.001),
        "optimizer.params.momentum": (0.9, None),
        "scheduler.name": ("CosineAnnealingLR", None),
        "scheduler.params.T_max": ("auto", None),
        "scheduler.interval": ("step", "epoch"),
        "scheduler.warmup_ratio": (0.1, None),
    }

    from ml_found.config import load_config
    chosen = OmegaConf.create({})
    for item in body["entries"]:
        OmegaConf.update(chosen, item["key"], item["value"])
    OmegaConf.save(chosen, project / CONFIG)
    default = project / "configs" / "default" / "train.yaml"
    cfg, _ = load_config(str(default), str(project / CONFIG))
    past = OmegaConf.load(run_dir / "config.yaml")
    for name in ("optimizer", "scheduler"):
        assert OmegaConf.to_container(cfg[name]) == past[name]


def test_other_files_and_named_optimizers(place: Place) -> None:
    """
    前の問題のファイルを使う設定と, 名前を付けた複数の Optimizer は入れず,
    理由を返すことを確かめる関数

    Parameters
    ----------
    place: Place
        前の問題と次の問題

    Returns
    ----------
    None
    """
    default = place.root / BEFORE / "configs" / "default" / "train.yaml"
    text = default.read_text()
    start, end = text.index("optimizer:"), text.index("trainer:")
    default.write_text(
        f"{text[:start]}optimizers:\n  body:\n    modules: [body]\n"
        f"{text[end:]}"
    )
    place.train(
        "trainer: {epochs: 60, init_weights: {path: outputs/first.pt}}\n"
    )
    place.carry()
    body = place.start(register(place.client, place.root / AFTER))
    assert values_of(body["entries"]) == {"trainer.epochs": (60, 50)}
    assert values_of(body["skipped"]) == {
        "trainer.init_weights.path": ("outputs/first.pt", OTHER_FILE),
        "optimizers": (None, NAMED_OPTIMIZERS),
    }


def test_own_settings_follow_the_template(place: Place) -> None:
    """
    テンプレートだけにある設定は, 前と今のテンプレートで元の値が同じときだけ入
    れることを
    確かめる関数 (問題の答えから決まる値を, 前の値で上書きしないため)

    Parameters
    ----------
    place: Place
        前の問題と次の問題

    Returns
    ----------
    None
    """
    for ident, levels in ((BEFORE, 3), (AFTER, 9)):
        path = place.root / ident / "configs" / "default" / "train.yaml"
        path.write_text(
            f"{path.read_text()}\nown:\n  ridge: 1.0\n  levels: {levels}\n"
        )
    place.train("own: {ridge: 0.5, levels: 4}\n")
    place.carry()
    body = place.start(register(place.client, place.root / AFTER))
    assert values_of(body["entries"]) == {"own.ridge": (0.5, 1.0)}
    assert values_of(body["skipped"]) == {"own.levels": (4, REBASED)}


def test_reasons_for_carrying_nothing(place: Place) -> None:
    """
    実験を読めなければ, 失敗にせず理由を返し, 画面にも同じ理由を出すことを
    確かめる関数

    Parameters
    ----------
    place: Place
        前の問題と次の問題

    Returns
    ----------
    None
    """
    project_id = register(place.client, place.root / AFTER)
    assert place.start(project_id) is None
    run_dir = place.train("trainer: {epochs: 60}\n")
    assert place.carry(None)["reason"] == NO_RUN
    assert place.carry("churned/2026-12-20/11-00-00")["reason"] == LOST_RUN
    assert place.carry("../../secret")["reason"] == LOST_RUN
    (run_dir / "config.yaml").write_text("a: [\n")
    assert place.carry()["reason"] == UNREAD
    (run_dir.parents[2]).rename(place.root / "gone")
    (place.root / BEFORE).rename(place.root / "moved")
    refused = place.carry()
    assert refused == {
        "name": EXAMPLE, "settings": {}, "reason": NO_PROJECT
    }
    assert place.start(project_id) == {
        "name": EXAMPLE, "entries": [], "skipped": [], "reason": NO_PROJECT
    }


def test_changed_answers(place: Place) -> None:
    """
    次の問題の答えを後から変えて種類や作り方が違えば入れず, 戻せば入れることを
    確かめる関数

    Parameters
    ----------
    place: Place
        前の問題と次の問題

    Returns
    ----------
    None
    """
    place.train("trainer: {epochs: 60}\n")
    place.carry()
    project_id = register(place.client, place.root / AFTER)

    regression = "総菜を作る量"
    based = "話した数字の聞き分け (学習済みの重みを元に学ぶ)"
    for example, change, reason in (
        (regression, None, CHANGED["kind"]),
        (based, None, CHANGED["method"]),
        (EXAMPLE, lambda body: body["ml"].update(use=None), UNSURE),
        (EXAMPLE, split_parts, CHAINED),
        (EXAMPLE, None, None),
    ):
        place.write(AFTER, change, example)
        body = place.start(project_id)
        assert body["reason"] == reason
        assert bool(body["entries"]) == (reason is None)

    # 同じ識別子で作り直した別の問題には使わない
    place.write(AFTER, lambda body: body.update(created_at="2026-12-31"))
    assert place.start(project_id) is None


def test_previous_that_cannot_be_carried(
    place: Place, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    前の問題が段に分けた問題, 答えの揃わない問題, 強化学習なら, 理由を返す
    ことを確かめる関数

    Parameters
    ----------
    place: Place
        前の問題と次の問題
    monkeypatch: pytest.MonkeyPatch
        ML-Quest の受け渡しを強化学習のものに替えるもの

    Returns
    ----------
    None
    """
    place.train("trainer: {epochs: 60}\n")
    place.write(BEFORE, split_parts)
    assert place.carry()["reason"] == CHAINED
    place.write(BEFORE, lambda body: body["ml"].update(use=None))
    assert place.carry()["reason"] == UNSURE_BEFORE

    place.write(BEFORE)
    handoff = ml_quest.handoff
    monkeypatch.setattr(ml_quest, "handoff", lambda problem: {
        **handoff(problem), "policy": {"env_id": "CartPole-v1"}
    })
    assert place.carry()["reason"] == POLICY


def test_refused_requests(place: Place, tmp_path: Path) -> None:
    """
    保存場所の外のファイルと無い問題は 404, 読めない問題と学習の設定は 422 に
    し, 何も残さないことを確かめる関数

    Parameters
    ----------
    place: Place
        前の問題と次の問題
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    place.train("trainer: {epochs: 60}\n")
    outside = tmp_path / AFTER / "problem.yaml"
    outside.parent.mkdir()
    outside.write_bytes(place.file(AFTER).read_bytes())
    good = str(place.file(BEFORE))
    for path in (str(outside), str(place.file("none")), "", "../problem.yaml"):
        for body in (
            {"path": path, "previous": good}, {"path": good, "previous": path}
        ):
            response = place.client.post("/api/problems/carry", json=body)
            assert response.status_code == 404, path
    assert not (tmp_path / "home" / "carried").exists()

    project_id = register(place.client, place.root / AFTER)
    url = f"/api/projects/{project_id}/carried"
    params = {"config_path": "../secret.yaml"}
    assert place.client.get(url, params=params).status_code == 404
    place.carry()
    (place.root / AFTER / CONFIG).write_text("trainer: [\n")
    params = {"config_path": CONFIG}
    assert place.client.get(url, params=params).status_code == 422
    place.file(AFTER).write_text("a: [\n")
    body = {"path": str(place.file(AFTER)), "previous": good, "run": RUN}
    response = place.client.post("/api/problems/carry", json=body)
    assert response.status_code == 422


def test_deleted_with_the_problem(place: Place, tmp_path: Path) -> None:
    """
    問題を消すと預かった設定も消え, 消し残しは次に預かるときに片付くことを
    確かめる関数

    Parameters
    ----------
    place: Place
        前の問題と次の問題
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    from conftest import api_app

    place.train("trainer: {epochs: 60}\n")
    place.carry()
    store = api_app(place.client).state.carried
    kept = store.root / f"{AFTER}.json"
    assert kept.is_file()
    for problem in (f"../carried/{AFTER}", "other", AFTER):
        assert kept.is_file()
        response = place.client.post("/api/problems/owned/delete", json={
            "problem_id": problem, "projects": []
        })
        assert response.status_code == 200
        assert response.json()["remove"] == []
    assert not kept.exists()

    # 消す API を呼ばずに問題が無くなったとき. 別の保存場所の問題の記録と,
    # 読めない記録は残す
    gone, elsewhere = place.file("gone"), tmp_path / "other" / "problem.yaml"
    store.keep("gone", {"path": str(gone.resolve())})
    store.keep("elsewhere", {"path": str(elsewhere.resolve())})
    place.carry()
    assert sorted(path.stem for path in store.root.iterdir()) == [
        AFTER, "elsewhere"
    ]


def test_every_library_setting_is_decided() -> None:
    """
    ML-Found の全ての設定について, 引き継ぐか, 引き継がないかを決めてあることを
    確かめる関数 (設定が増えたときに, 黙って引き継がないままにしないため)

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    from ml_found.config.schema import Config

    schema = OmegaConf.to_container(OmegaConf.structured(Config))
    known = {
        key for key in flatten(schema) if not key.startswith(PARAM_HEADS)
    }
    decided = {
        *(key for key in CARRIED_KEYS if not key.startswith(
            ("data.", "model.")
        )),
        *MONITOR_KEYS, *FILE_KEYS, *SILENT_KEYS
    }
    assert known == decided
