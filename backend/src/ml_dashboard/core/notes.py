import json
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

# メモとタグの大きさの上限
MAX_NOTE = 20_000
MAX_TAGS = 20
MAX_TAG = 40

# 実験に付ける名前の長さの上限 (一覧と比較の見出しに出すので短く)
MAX_TITLE = 60


# 保存は全体の置き換え (省略した項目は既定値)
class RunNote(BaseModel):
    # title はユーザーが実験に付けた名前 (例: rain の列を足した). 空なら
    # 付けていない
    title: str = Field(default="", max_length=MAX_TITLE)
    note: str = Field(default="", max_length=MAX_NOTE)
    tags: list[str] = Field(default_factory=list, max_length=MAX_TAGS)
    starred: bool = False

    @field_validator("title", mode="before")
    @classmethod
    def clean_title(cls, title: Any) -> Any:
        """
        名前の空白を 1 つにまとめ, 前後の空白を除く関数

        長さの上限は整えた後の名前で見る (型の検査より先に呼ぶ)

        Parameters
        ----------
        title: Any
            送られた名前

        Returns
        ----------
        cleaned: Any
            整えた名前 (文字列でなければそのまま返し, 型の検査で弾く)
        """
        if not isinstance(title, str):
            return title
        cleaned = re.sub(r"\s+", " ", title).strip()

        return cleaned

    @field_validator("tags")
    @classmethod
    def clean_tags(cls, tags: list[str]) -> list[str]:
        """
        タグの前後の空白を除き, 空と重複を除く関数

        Parameters
        ----------
        tags: list[str]
            送られたタグ

        Returns
        ----------
        cleaned: list[str]
            整えたタグ, 順は保持
        """
        cleaned: list[str] = []
        for tag in tags:
            value = re.sub(r"\s+", " ", tag).strip()
            if len(value) > MAX_TAG:
                raise ValueError(f"タグは {MAX_TAG} 文字までです: {value}")
            if value and value not in cleaned:
                cleaned.append(value)

        return cleaned

    def is_empty(self) -> bool:
        """
        何も書かれていないかを判定する関数

        Parameters
        ----------
        None

        Returns
        ----------
        empty: bool
            名前もメモもタグも星も無いかどうか
        """
        empty = (
            not self.title and not self.note and not self.tags
            and not self.starred
        )

        return empty


class NoteStore:
    def __init__(self, data_dir: Path):
        # プロジェクトごとのメモを置くディレクトリを保存
        self.notes_dir = data_dir / "notes"

        # 同時の書き込みで更新が失われないようにロックを用意
        self.lock = threading.Lock()

    def path(self, project_id: str) -> Path:
        """
        プロジェクトのメモのファイルを取得する関数

        Parameters
        ----------
        project_id: str
            プロジェクトの ID (英数字とハイフン)

        Returns
        ----------
        path: Path
            メモを保存するファイル
        """
        path = self.notes_dir / f"{project_id}.json"

        return path

    def read(self, project_id: str) -> Any:
        """
        プロジェクトのメモのファイルを読み込む関数

        Parameters
        ----------
        project_id: str
            プロジェクトの ID

        Returns
        ----------
        data: Any
            ファイルの中身, ファイルが無い場合は空の辞書
        """
        path = self.path(project_id)
        if not path.exists():
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))

        return data

    def load(self, project_id: str) -> dict[str, RunNote]:
        """
        プロジェクトの実験のメモを読み込む関数

        Parameters
        ----------
        project_id: str
            プロジェクトの ID

        Returns
        ----------
        notes: dict[str, RunNote]
            実験の ID ごとのメモ, 壊れた項目は除外
        """
        try:
            data = self.read(project_id)
        except (OSError, ValueError):
            return {}

        notes = {}
        for run_id, value in data.items() if isinstance(data, dict) else []:
            try:
                notes[str(run_id)] = RunNote.model_validate(value)
            except ValueError:
                continue

        return notes

    def save(self, project_id: str, run_id: str, note: RunNote) -> RunNote:
        """
        実験のメモを保存する関数

        Parameters
        ----------
        project_id: str
            プロジェクトの ID
        run_id: str
            実験の ID
        note: RunNote
            保存するメモ, 空の場合は削除

        Returns
        ----------
        note: RunNote
            保存したメモ
        """
        with self.lock:
            # 壊れたファイルを空として上書きしないように, 読めない場合は退避
            try:
                self.read(project_id)
            except (OSError, ValueError):
                path = self.path(project_id)
                if path.exists():
                    os.replace(path, path.with_suffix(".corrupt"))
            notes = self.load(project_id)
            if note.is_empty():
                notes.pop(run_id, None)
            else:
                notes[run_id] = note

            # 一時ファイルに書いてから置き換え, 書きかけを読まれないように設定
            self.notes_dir.mkdir(parents=True, exist_ok=True)
            text = json.dumps(
                {key: value.model_dump() for key, value in notes.items()},
                ensure_ascii=False, indent=2
            )
            with tempfile.NamedTemporaryFile(
                "w", dir=self.notes_dir, suffix=".tmp", delete=False,
                encoding="utf-8"
            ) as file:
                file.write(text)
            try:
                os.replace(file.name, self.path(project_id))
            finally:
                Path(file.name).unlink(missing_ok=True)

        return note

    def remove(self, project_id: str) -> None:
        """
        プロジェクトのメモを消す関数 (登録を外したとき)

        Parameters
        ----------
        project_id: str
            プロジェクトの ID

        Returns
        ----------
        None
        """
        with self.lock:
            self.path(project_id).unlink(missing_ok=True)
