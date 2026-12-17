"""
段に分けた問題の最後の段の実験に, 推論の段階が数えた段をつないだ判定を添える

推論の段階 (ML-Provide) は, 段をつないだ結果の結論の判定のコピーを, 自分の
保存場所の results/<id>/result.yaml の chain_verdict に残す. ここでは, 実験の
問題と段を元の問題の設定から確認し, その実験を最後の段に使った結果のうち
一番新しいもののコピーを読む. 判定の言葉と文はコピーのまま出し, ここでは
作らない (ML-Studio の docs/DESIGN.md の R33)
"""

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Optional

import yaml
from ml_quest.handoff import origin_part, problem_origin
from ml_quest.parts import linked_columns, part_index, parts_of

from ml_dashboard.core.briefs import read_problem_file
from ml_dashboard.core.models import ChainVerdict
from ml_dashboard.core.settings import get_provide_results_dir
from ml_dashboard.unexpected import log_caught

# コピーが無いときの文 (ML-Provide の docs/DESIGN.md の「15. 段に分けた
# 問題の推論」と同じ文)
CHAIN_MISSING = "段をつないだ判定は、推論の段階で段を順に推論すると出ます。"

# 実験の場所のうち, 結果に残す部分の起点になるディレクトリの名前
# (ML-Provide の result_names.run_label と同じ決め方)
OUTPUTS = "outputs"

# 読む結果の記録の大きさの上限 (予測の表は別のファイルなので, 超えるものは
# 結果の記録とみなさない)
MAX_RESULT_BYTES = 4 * 1024 * 1024

# 判定の色
LEVELS = ("good", "unclear", "bad", "unknown")


def run_label(run_dir: Path) -> str:
    """
    実験の場所を, 推論の段階が結果に残す実験の場所の形にする関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    label: str
        最も深い outputs の下の <名前>/<日付>/<時刻>. outputs の下で
        なければ実験のディレクトリの名前
    """
    parts = run_dir.parts
    found = [i for i, part in enumerate(parts) if part == OUTPUTS]
    if found and found[-1] + 1 < len(parts):
        label = "/".join(parts[found[-1] + 1:])
    else:
        label = run_dir.name

    return label


def last_part_problem(problem: dict[str, Any]) -> Optional[str]:
    """
    実験の段が, 段に分けた問題の最後の段で前の段からつないだ入力を持つなら,
    問題の識別子を返す関数

    Parameters
    ----------
    problem: dict[str, Any]
        実験にコピーした問題の設定

    Returns
    ----------
    problem_id: Optional[str]
        問題の識別子 (元の問題の設定のフォルダの名前). 段に分けた問題で
        ないか, 最後の段でないか, つないだ入力が無いか, 元の問題の設定を
        読めなければ None
    """
    name = origin_part(problem)
    place = problem_origin(problem)
    if name is None or place is None:
        return None
    origin = read_problem_file(Path(place))
    if origin is None:
        return None
    try:
        index = part_index(origin, name)
        last = len(parts_of(origin)) - 1
        linked = bool(linked_columns(origin, index))
    except (ValueError, TypeError, KeyError, IndexError):
        return None
    if index != last or index < 1 or not linked:
        return None
    problem_id = Path(place).parent.name

    return problem_id


def read_result_meta(
    path: Path, problem_id: str
) -> Optional[dict[str, Any]]:
    """
    推論の段階の結果の記録 (result.yaml) を読む関数

    YAML を解く前に, 本文に問題の識別子があるかを見る (実験を開くたびに
    全ての結果を読むので, 他の問題の結果を解かずに飛ばすため)

    Parameters
    ----------
    path: Path
        result.yaml
    problem_id: str
        問題の識別子

    Returns
    ----------
    meta: Optional[dict[str, Any]]
        中身 (リンク, 普通のファイルでないもの, 大きすぎるもの, 問題の
        識別子を含まないもの, 読めないものは None)
    """
    try:
        if path.is_symlink() or not path.is_file():
            return None
        if path.stat().st_size > MAX_RESULT_BYTES:
            return None
        text = path.read_text(encoding="utf-8")
        if problem_id not in text:
            return None
        meta = yaml.safe_load(text)
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        log_caught(error, f"推論の結果を読めません: {path}", logging.INFO)
        return None

    return meta if isinstance(meta, dict) else None


def matched_chain(
    meta: dict[str, Any], problem_id: str, label: str
) -> bool:
    """
    結果が, この問題を段をつないで推論したもので, 最後の段にこの実験を
    使ったかを返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    problem_id: str
        問題の識別子
    label: str
        実験の場所 (run_label)

    Returns
    ----------
    matched: bool
        chain.problem_id が問題で, chain.parts の最後の experiment が
        実験の場所なら True
    """
    chain = meta.get("chain")
    if not isinstance(chain, dict) or chain.get("problem_id") != problem_id:
        return False
    parts = chain.get("parts")
    if not isinstance(parts, list) or not parts:
        return False
    last = parts[-1]
    matched = isinstance(last, dict) and last.get("experiment") == label

    return matched


def stored_verdict(meta: dict[str, Any]) -> Optional[ChainVerdict]:
    """
    結果に残した結論の判定のコピーを, 応答の形にする関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    verdict: Optional[ChainVerdict]
        コピーした判定の色, ラベル, 理由の見出し, 理由の文 (コピーが
        無いか形が違えば None)
    """
    found = meta.get("chain_verdict")
    if not isinstance(found, dict) or found.get("level") not in LEVELS:
        return None
    texts = [found.get(key) for key in ("label", "heading", "reason")]
    if not all(isinstance(text, str) and text for text in texts):
        return None
    verdict = ChainVerdict(
        level=found["level"], label=found["label"],
        heading=found["heading"], reason=found["reason"],
    )

    return verdict


def created_time(value: Any) -> datetime:
    """
    結果の推論した時刻を, 比べられる時刻にする関数

    Parameters
    ----------
    value: Any
        result.yaml の created_at

    Returns
    ----------
    created: datetime
        時刻帯の付いた時刻 (時刻帯の無い値は協定世界時とみなす). 読めない
        値は一番古い時刻
    """
    oldest = datetime.min.replace(tzinfo=UTC)
    try:
        created = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return oldest
    if created.tzinfo is None:
        created = created.replace(tzinfo=UTC)

    return created


def newest_chain_verdict(
    problem_id: str, label: str, results_dir: Path
) -> ChainVerdict:
    """
    実験を最後の段に使った結果のうち, 一番新しい結果の段をつないだ判定を
    返す関数

    Parameters
    ----------
    problem_id: str
        問題の識別子
    label: str
        実験の場所 (run_label)
    results_dir: Path
        推論の段階の保存場所の results

    Returns
    ----------
    verdict: ChainVerdict
        一番新しい結果 (created_at の新しい順) のコピー. 結果が無いか,
        一番新しい結果にコピーが無ければ, 推論の段階で出ると案内する文
        (note)
    """
    newest: Optional[tuple[datetime, dict[str, Any]]] = None
    places = (
        sorted(results_dir.iterdir()) if results_dir.is_dir()
        and not results_dir.is_symlink() else []
    )
    for place in places:
        meta = read_result_meta(place / "result.yaml", problem_id)
        if meta is None or not matched_chain(meta, problem_id, label):
            continue
        created = created_time(meta.get("created_at"))
        if newest is None or created >= newest[0]:
            newest = (created, meta)
    found = stored_verdict(newest[1]) if newest is not None else None
    verdict = found or ChainVerdict(note=CHAIN_MISSING)

    return verdict


def chain_verdict(
    run_dir: Path, problem: Optional[dict[str, Any]],
    results_dir: Optional[Path] = None
) -> Optional[ChainVerdict]:
    """
    判定のカードに並べる, 段をつないだ判定を返す関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    problem: Optional[dict[str, Any]]
        実験にコピーした問題の設定 (無ければ None)
    results_dir: Optional[Path] = None
        推論の段階の保存場所の results (省くと環境変数か既定の場所)

    Returns
    ----------
    verdict: Optional[ChainVerdict]
        段に分けた問題の最後の段の実験なら, コピーした判定か, 推論の
        段階で出ると案内する文. 他の実験と, 予期しないエラーでは None
        (補助の情報なので画面を止めない)
    """
    try:
        problem_id = (
            last_part_problem(problem) if problem is not None else None
        )
        if problem_id is None:
            return None
        verdict: Optional[ChainVerdict] = newest_chain_verdict(
            problem_id, run_label(run_dir),
            results_dir or get_provide_results_dir(),
        )
    except Exception as error:
        log_caught(error, "段をつないだ判定を読めません")
        verdict = None

    return verdict
