"""
学習の後の評価のうち, できていないものの記録を読む

ML-Quest が書き出す学習のスクリプトは, 学習の後の評価でエラーが出ると, その
評価だけをやめて推論パッケージまで作り, 終了コード 1 で終わる. できていない
評価は evaluations/failed_evaluations.json に残る. 終了コードだけで見ると, 学習
そのものの失敗と見分けられないので, 実験に残ったファイルで見分ける
"""

import os
from pathlib import Path
from typing import Optional

from ml_quest.verdict import MISSING_EVALUATION
from ml_quest.verdict_files import EVALUATIONS_DIR, load_evaluations

from ml_dashboard.core.run_inputs import read_mapping

# できていない評価の記録のファイルの名前
RECORD_FILE = f"{MISSING_EVALUATION}.json"

# 推論パッケージの場所と, 中の説明と重みの名前 (ML-Inference の仕様)
BUNDLE_DIR = "inference"
BUNDLE_SPEC = "inference.yaml"
BUNDLE_WEIGHTS = "final_model.pt"


def read_missing_evaluations(run_dir: Path) -> Optional[list[str]]:
    """
    推論パッケージまで出来た実験の, できていない評価の名前を読む関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    names: Optional[list[str]]
        評価の名前 (記録はあるが名前を読めなければ空). 記録が無いか, 推論
        パッケージが出来ていなければ None. 記録は評価を始める前にも書くので,
        途中で止まった実験にもある. 推論パッケージは評価の後に作るので, 出来て
        いれば, 学習のスクリプトは最後まで進んでいる
    """
    if not has_missing_record(run_dir) or not has_bundle(run_dir):
        return None

    folder = run_dir / EVALUATIONS_DIR
    found = [
        row.get("name")
        for evaluation in load_evaluations(folder, [folder / RECORD_FILE])
        for row in evaluation.rows
    ]
    names = list(dict.fromkeys(
        name for name in found if isinstance(name, str) and name.strip()
    ))

    return names


def has_missing_record(run_dir: Path) -> bool:
    """
    できていない評価の記録があるかを返す関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    found: bool
        あるかどうか. 読めない記録 (リンクなど) も, 評価がそろっている印に
        しないために True. evaluations/ がリンクなら, 評価を 1 つも読まないので
        False
    """
    folder = run_dir / EVALUATIONS_DIR
    found = not folder.is_symlink() and os.path.lexists(folder / RECORD_FILE)

    return found


def has_bundle(run_dir: Path) -> bool:
    """
    実験の推論パッケージが出来ているかを返す関数

    ML-Inference は隣の一時ディレクトリに全て書いてから名前を変えるので, 説明の
    ファイルがあれば書き終えている. ただし Colab の学習では大きい重みが後から
    届くので, 途中で接続が切れると説明だけが残る. そのため重みがあるかも見る

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    ready: bool
        説明と, 説明が指す重みの両方があるかどうか
    """
    folder = run_dir / BUNDLE_DIR
    if not (folder / BUNDLE_SPEC).is_file():
        return False
    # 重みはたいていこの名前なので, 説明の YAML を読まずに済ませる (ジョブの
    # 一覧は何度も読み直すため)
    if (folder / BUNDLE_WEIGHTS).is_file():
        return True

    # 重みをコピーしない推論パッケージは, 元の重みの場所を説明に持つ
    model = (read_mapping(folder / BUNDLE_SPEC)[0] or {}).get("model")
    weights = model.get("weights") if isinstance(model, dict) else None
    ready = isinstance(weights, str) and (folder / weights).is_file()

    return ready
