"""
段に分けた問題の最後の段の実験に, 推論の段階が数えた段をつないだ判定を添える

推論の段階 (ML-Provide) は, 段をつないだ結果の結論の判定のコピーを, 自分の
保存場所の results/<id>/result.yaml の chain_verdict に残す. ここでは, 実験の
問題と段を元の問題の設定から確認し, その実験を最後の段に使った結果のうち
一番新しいもののコピーを読む. 判定の言葉と文はコピーのまま出し, ここでは
作らない (ML-Studio の docs/DESIGN.md の R33). コピーは ML-Provide が起動の
後と読むたびに今の判定に保つ. まだ決め直していないコピーは, 実験の評価の
ファイルとコピーで判定を確かめた時刻 (written_at) を比べて見分け, 文を添える
"""

import logging
from dataclasses import dataclass, field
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

# 元の実験の評価がコピーで判定を確かめた時刻より後に変わったときの文
# (ML-Provide の docs/DESIGN.md の「15. 段に分けた問題の推論」と同じ文)
CHAIN_STALE = (
    "推論の後に元の実験の評価が変わりました。"
    "推論の段階で結果を開くと今の判定になります。"
)

# 実験の評価のファイルを置くディレクトリの名前
EVALUATIONS_DIR = "evaluations"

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


def evaluation_time(run_dir: Path) -> Optional[float]:
    """
    実験の評価のファイルのうち, 最も新しい更新時刻を返す関数

    ML-Provide がコピーで判定を確かめた時刻 (written_at) と比べるファイルと
    同じものを, 同じ方法で見る (ML-Provide の docs/DESIGN.md の「15. 段に
    分けた問題の推論」. 比べ方が違うと, ML-Provide が書き直さないのに文が
    出続けるか, 出るべき文が出ないため)

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    newest: Optional[float]
        evaluations/ の直下の .json のファイル (名前が . で始まるもの,
        ディレクトリ, リンクを除く) の, リンクをたどらない更新時刻の最大
        (エポックからの秒). evaluations/ が無いかリンクか, ファイルが
        無ければ None
    """
    folder = run_dir / EVALUATIONS_DIR
    if folder.is_symlink() or not folder.is_dir():
        return None
    times = [
        path.lstat().st_mtime for path in folder.glob("*.json")
        if not path.name.startswith(".") and not path.is_symlink()
        and path.is_file()
    ]
    newest = max(times, default=None)

    return newest


def stale_copy(found: dict[str, Any], run_dir: Path) -> bool:
    """
    コピーが, 今の元の実験の評価で確かめる前のものかを返す関数

    ML-Provide の api.stale_copy のうち, 評価のファイルと書いた時刻を比べる
    所と同じ決まりにする

    Parameters
    ----------
    found: dict[str, Any]
        result.yaml の chain_verdict
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    stale: bool
        評価のファイルの更新時刻の最大が written_at より新しいか. 評価の
        ファイルが無いか, 評価のファイルの時刻を読めなければ偽.
        written_at が無いか読めなければ, 評価のファイルがあるときに真
        (ML-Provide が次に読むときに書き直すため)
    """
    # (時刻を読めなくても, 文を添えないだけで判定は出す)
    try:
        newest = evaluation_time(run_dir)
    except OSError as error:
        log_caught(
            error, f"評価のファイルの時刻を読めません: {run_dir}",
            logging.INFO,
        )
        return False
    if newest is None:
        return False
    try:
        written = datetime.fromisoformat(str(found["written_at"]))
    except (KeyError, ValueError):
        return True
    # (時刻帯の無い値は, ML-Provide と同じくこの機械の時刻帯とみなす)
    if written.tzinfo is None:
        written = written.astimezone()
    stale = newest > written.timestamp()

    return stale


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


@dataclass
class ChainCache:
    """
    1 回の応答の間, 推論の段階の結果と元の問題の設定を読み直さないための
    入れ物 (実験の一覧は実験の数だけ判定を読むため)

    Attributes
    ----------
    results_dir: Optional[Path]
        推論の段階の保存場所の results (None なら環境変数か既定の場所)
    results: dict[str, dict[str, tuple[datetime, dict[str, Any]]]]
        問題の識別子ごとの, 最後の段の実験の場所から一番新しい結果
    problems: dict[tuple[str, str], Optional[str]]
        元の問題の設定の場所と段の名前の組ごとの, 最後の段なら問題の識別子
    """
    results_dir: Optional[Path] = None
    results: dict[str, dict[str, tuple[datetime, dict[str, Any]]]] = field(
        default_factory=dict
    )
    problems: dict[tuple[str, str], Optional[str]] = field(
        default_factory=dict
    )


def newest_results(
    problem_id: str, results_dir: Path
) -> dict[str, tuple[datetime, dict[str, Any]]]:
    """
    問題を段をつないで推論した結果を, 最後の段の実験ごとに一番新しいもの
    だけ集める関数

    Parameters
    ----------
    problem_id: str
        問題の識別子
    results_dir: Path
        推論の段階の保存場所の results

    Returns
    ----------
    newest: dict[str, tuple[datetime, dict[str, Any]]]
        最後の段の実験の場所 (run_label) から, 推論した時刻と結果の中身.
        時刻が同じなら, 名前の順で後の結果
    """
    newest: dict[str, tuple[datetime, dict[str, Any]]] = {}
    places = (
        sorted(results_dir.iterdir()) if results_dir.is_dir()
        and not results_dir.is_symlink() else []
    )
    for place in places:
        meta = read_result_meta(place / "result.yaml", problem_id)
        if meta is None:
            continue
        chain = meta.get("chain")
        parts = chain.get("parts") if isinstance(chain, dict) else None
        last = parts[-1] if isinstance(parts, list) and parts else None
        label = last.get("experiment") if isinstance(last, dict) else None
        if not isinstance(label, str):
            continue
        if not matched_chain(meta, problem_id, label):
            continue
        created = created_time(meta.get("created_at"))
        if label not in newest or created >= newest[label][0]:
            newest[label] = (created, meta)

    return newest


def newest_chain_verdict(
    problem_id: str, run_dir: Path, results_dir: Path,
    cache: Optional[ChainCache] = None
) -> ChainVerdict:
    """
    実験を最後の段に使った結果のうち, 一番新しい結果の段をつないだ判定を
    返す関数

    Parameters
    ----------
    problem_id: str
        問題の識別子
    run_dir: Path
        実験のディレクトリ
    results_dir: Path
        推論の段階の保存場所の results
    cache: Optional[ChainCache] = None
        読んだ結果を使い回す入れ物 (None なら毎回読む)

    Returns
    ----------
    verdict: ChainVerdict
        一番新しい結果 (created_at の新しい順) のコピー. 実験の評価が
        コピーで判定を確かめた時刻より後に変わっていれば, そのことを伝える文
        (stale_note) も添える. 結果が無いか, 一番新しい結果にコピーが
        無ければ, 推論の段階で出ると案内する文 (note)
    """
    if cache is None:
        found_results = newest_results(problem_id, results_dir)
    else:
        if problem_id not in cache.results:
            cache.results[problem_id] = newest_results(
                problem_id, results_dir
            )
        found_results = cache.results[problem_id]
    newest = found_results.get(run_label(run_dir))
    found = stored_verdict(newest[1]) if newest is not None else None
    if found is None or newest is None:
        return ChainVerdict(note=CHAIN_MISSING)
    if stale_copy(newest[1]["chain_verdict"], run_dir):
        found.stale_note = CHAIN_STALE
    verdict = found

    return verdict


def cached_last_part(
    problem: dict[str, Any], cache: Optional[ChainCache]
) -> Optional[str]:
    """
    last_part_problem を, 同じ元と段の組では 1 回だけ求める関数

    Parameters
    ----------
    problem: dict[str, Any]
        実験にコピーした問題の設定
    cache: Optional[ChainCache]
        求めた値を使い回す入れ物 (None なら毎回求める)

    Returns
    ----------
    problem_id: Optional[str]
        last_part_problem と同じ
    """
    name = origin_part(problem)
    place = problem_origin(problem)
    if cache is None or name is None or place is None:
        return last_part_problem(problem)
    key = (str(place), str(name))
    if key not in cache.problems:
        cache.problems[key] = last_part_problem(problem)
    problem_id = cache.problems[key]

    return problem_id


def chain_verdict(
    run_dir: Path, problem: Optional[dict[str, Any]],
    results_dir: Optional[Path] = None, cache: Optional[ChainCache] = None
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
        推論の段階の保存場所の results (省くと入れ物の場所, 無ければ
        環境変数か既定の場所)
    cache: Optional[ChainCache] = None
        1 回の応答の間, 読んだ結果と元の問題の設定を使い回す入れ物
        (None なら毎回読む)

    Returns
    ----------
    verdict: Optional[ChainVerdict]
        段に分けた問題の最後の段の実験なら, コピーした判定か, 推論の
        段階で出ると案内する文. 他の実験と, 予期しないエラーでは None
        (補助の情報なので画面を止めない)
    """
    try:
        problem_id = (
            cached_last_part(problem, cache) if problem is not None
            else None
        )
        if problem_id is None:
            return None
        place = (
            results_dir or (cache.results_dir if cache else None)
            or get_provide_results_dir()
        )
        verdict: Optional[ChainVerdict] = newest_chain_verdict(
            problem_id, run_dir, place, cache
        )
    except Exception as error:
        log_caught(error, "段をつないだ判定を読めません")
        verdict = None

    return verdict
