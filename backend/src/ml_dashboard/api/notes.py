import logging
import os
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Request

from ml_dashboard.api.routes import (
    NOT_FOUND,
    RUN_PATH,
    get_project,
    get_run_data,
)
from ml_dashboard.core.loader import import_ml_found
from ml_dashboard.core.notes import NoteStore, RunNote
from ml_dashboard.core.projects import ProjectError, get_output_dirs
from ml_dashboard.core.runs import find_run_dirs

router = APIRouter()

LOGGER = logging.getLogger(__name__)

# 実験の名前のファイル (ML-Found の NAME_FILE と同じ. 起動時に ML-Found と
# PyTorch を読み込まずに有る無しを見るため)
NAME_FILE = "name.yaml"


def get_notes(request: Request) -> NoteStore:
    """
    アプリに保存したメモの保存先を取得する関数

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    notes: NoteStore
        メモの保存先
    """
    notes: NoteStore = request.app.state.notes

    return notes


@router.get("/projects/{project_id}/notes", responses=NOT_FOUND)
def list_notes(request: Request, project_id: str) -> dict[str, RunNote]:
    """
    プロジェクトの実験の名前, メモ, タグ, 星を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    project_id: str
        プロジェクトの ID

    Returns
    ----------
    notes: dict[str, RunNote]
        実験の ID ごとのメモ (名前かメモを書いた実験だけ)
    """
    project = get_project(request, project_id)
    notes = get_notes(request).load(project.id)

    # 名前は保存場所の名前を先に使い, 無ければ実験のディレクトリの
    # name.yaml (ダッシュボードで付けた名前は保存場所が正で, name.yaml は
    # 推論の段階に渡す写しのため. 書き込みに失敗した古い name.yaml を出さ
    # ない. 保存場所に名前の無い実験だけ name.yaml の名前を出す)
    try:
        output_dirs = get_output_dirs(Path(project.path))
    except ProjectError:
        return notes
    # 出力先が重なって同じ ID の実験が複数あるときは, 先の出力先を使う
    seen: set[str] = set()
    for output_dir in output_dirs:
        # 同じ ID の実験は, 詳細と同じく先の出力先のものを使う
        for _, run_dir in find_run_dirs([output_dir]):
            run_id = run_dir.relative_to(output_dir).as_posix()
            if run_id in seen:
                continue
            seen.add(run_id)
            stored = notes.get(run_id)
            if stored is not None and stored.title:
                continue
            title = read_title(run_dir)
            if title is None:
                continue
            note = with_title(stored, title)
            if note is not None:
                notes[run_id] = note

    return notes


def read_title(run_dir: Path) -> Optional[str]:
    """
    実験のディレクトリの name.yaml から実験の名前を読む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    title: Optional[str]
        実験の名前. name.yaml が無いか読めない場合は None
    """
    # name.yaml がある実験だけ ML-Found (と PyTorch) を読み込み (名前の
    # 無い一覧を軽く保つため)
    if not os.path.lexists(run_dir / NAME_FILE):
        return None
    try:
        import_ml_found()
        from ml_found import read_experiment_name

        title: Optional[str] = read_experiment_name(run_dir)
    except Exception as error:
        LOGGER.warning(
            "実験の名前を読めません: %s", run_dir, exc_info=error
        )
        return None

    return title


def with_title(note: Optional[RunNote], title: str) -> Optional[RunNote]:
    """
    保存場所に名前の無いメモに, 実験のディレクトリの名前を入れる関数

    Parameters
    ----------
    note: Optional[RunNote]
        保存場所のメモ (無ければ None)
    title: str
        実験のディレクトリの name.yaml の名前

    Returns
    ----------
    replaced: Optional[RunNote]
        名前を置き換えたメモ. 名前がダッシュボードの決まり (60 文字まで)
        に合わなければ, 元のメモ
    """
    base = note if note is not None else RunNote()
    try:
        replaced = RunNote.model_validate(
            {**base.model_dump(), "title": title}
        )
    except ValueError:
        return note

    return replaced


@router.put(RUN_PATH + "/note", responses=NOT_FOUND)
def save_note(
    request: Request, project_id: str, name: str, date: str, time: str,
    body: RunNote
) -> RunNote:
    """
    実験の名前, メモ, タグ, 星を保存する関数

    Parameters
    ----------
    request: Request
        リクエスト
    project_id: str
        プロジェクトの ID
    name: str
        実験の名前
    date: str
        日付のディレクトリ名
    time: str
        時刻のディレクトリ名
    body: RunNote
        保存するメモ, 空にすると削除

    Returns
    ----------
    note: RunNote
        保存したメモ
    """
    # 実在する実験にだけ保存 (メモ, タグ, 星は実験のディレクトリに書かない)
    data = get_run_data(request, project_id, name, date, time)
    run_id = f"{name}/{date}/{time}"
    store = get_notes(request)
    before = store.load(project_id).get(run_id)
    note = store.save(project_id, run_id, body)

    # 名前を変えていない保存 (メモや星だけ) では name.yaml に触らない
    # (保存場所に名前の無い実験の name.yaml を消さないため)
    if (before.title if before is not None else "") == note.title:
        return note

    # 推論の段階も同じ名前を使えるように, 名前は実験のディレクトリの
    # name.yaml にも書く (名前が空なら消す). 書けなくても保存場所には
    # 残すので, 画面は止めずにログだけ
    try:
        import_ml_found()
        from ml_found import write_experiment_name

        write_experiment_name(data.run_dir, note.title or None)
    except Exception as error:
        LOGGER.warning(
            "実験のディレクトリに名前を書けません: %s", data.run_dir,
            exc_info=error
        )

    return note
