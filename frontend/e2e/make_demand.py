"""
画面の E2E テスト用に, 需要の予測と発注の確認用のプロジェクトの 2 つの
実験 (学習率を変えたもの) へ, ML-Quest の需要の予測と発注の骨組みと同じ形の
評価 (分割ごとの需要の誤差と発注の数の損の比べの表と, 水準ごとの pinball loss の
表) を ML-Found の save_evaluation で書き, 商品ごとの発注の数の表
(demand_orders.csv) を書くスクリプト

使い方: python make_demand.py <確認用のプロジェクトのディレクトリ>
"""
import csv
import sys
from pathlib import Path

from ml_found import save_evaluation

# 骨組みの学ぶ水準, 発注に使う水準 τ (4 / (4 + 1)), 発注の数の上限 (config の
# demand.levels, order と同じ値)
LEVELS = [0.1, 0.5, 0.8, 0.9]
TAU = 0.8
MAX_ORDER = 60.0

# 骨組みの評価の説明 (ML-Quest の EVALUATION_TEXT と LEVELS_TEXT と同じ形)
TEXT = (
    "{split}の発注を決める日の行は {rows} 行 (商品 {products}) です。mae は"
    "先の 7 日の需要の 0.5 の分位点の MAE です。pinball_loss は学んだ水準 "
    "{levels} の pinball loss の平均です。order_cost は、水準 τ = {level} "
    "の分位点から在庫の数を引き、0 から上限 {max_order} の間の整数にした発注"
    "の数での実際の損の和です (品切れの損 4 × 足りない数 + 売れ残りの損 1 ×"
    " 余った数。売れる数は在庫の数 + 発注の数)。前の期間と同じ数を発注した"
    "ときの損の和は order_cost_baseline、その差 (order_cost − "
    "order_cost_baseline) は order_cost_diff で、小さいほど良い値です。"
    "order_cost_ratio は損の比で、小さいほど良く、前の期間の損が 0 なら空"
    "です。capped は上限で切った行の数です ({weights})。"
)
LEVELS_TEXT = ("{split}の発注を決める日の行の、学んだ水準ごとの pinball loss "
               "(小さいほど良い。{weights})。")

# 骨組みの評価の向き
BETTER = {"mae": "lower", "pinball_loss": "lower", "order_cost": "lower",
          "order_cost_baseline": "lower", "order_cost_diff": "lower",
          "order_cost_ratio": "lower"}

# 分割の名前と, 骨組みの評価の説明に入る分割の日本語の名前
SPLITS = {"valid": "検証用", "test": "テスト用"}

# 実験ごとの (評価した重み, エポック, 分割ごとの (行の数, 商品の数, mae,
# 水準ごとの pinball loss, 選んだ発注の数での損, 前の期間と同じ数の発注での
# 損, 上限で切った行の数))
RUNS = {
    "outputs/weekly_demand/2026-11-26/09-00-00": (
        "最良のモデル", 3,
        {"valid": (480, 24, 3.38, [0.82, 1.69, 1.47, 1.34], 934.0, 1201.0, 2),
         "test": (480, 24, 3.421, [0.79, 1.72, 1.43, 1.31], 912.5, 1188.0,
                  3)},
    ),
    "outputs/weekly_demand/2026-11-26/09-10-00": (
        "最良のモデル", 2,
        {"valid": (480, 24, 4.02, [1.04, 2.05, 1.72, 1.63], 1041.0, 1201.0, 5),
         "test": (480, 24, 4.087, [1.07, 2.11, 1.76, 1.66], 1019.0, 1188.0,
                  6)},
    ),
}

# 商品ごとの発注の数の表の行 (ML-Inference の需要の推論パッケージが実験で作った成果物の列.
# 商品の id の列は item, 日付の列は date)
ORDERS = [
    ("item", "date", "split", "stock", "quantile", "order", "previous",
     "demand"),
    ("A", "2026-03-01", "test", 2, 13.6, 12, 11, 14),
    ("B", "2026-03-01", "test", 0, 71.3, 60, 58, 66),
    ("C", "2026-03-01", "test", 5, 7.2, 2, 6, ""),
]


def main(project: Path) -> None:
    """
    実験ごとに需要の予測と発注の評価と発注の数の表を書く関数

    Parameters
    ----------
    project: Path
        確認用のプロジェクトのディレクトリ

    Returns
    ----------
    None
    """
    for run, (weights, epoch, splits) in RUNS.items():
        for split, values in splits.items():
            rows, products, mae, losses, cost, baseline, capped = values
            names = {"split": SPLITS[split], "rows": rows,
                     "products": products, "levels": LEVELS, "level": TAU,
                     "max_order": MAX_ORDER, "weights": weights}
            save_evaluation(
                project / run, f"demand_{split}",
                {"rows": rows, "products": products, "mae": mae,
                 "pinball_loss": round(sum(losses) / len(losses), 6),
                 "order_cost": cost, "order_cost_baseline": baseline,
                 "order_cost_diff": round(cost - baseline, 6),
                 "order_cost_ratio": round(cost / baseline, 6),
                 "capped": capped, "level": TAU, "max_order": MAX_ORDER},
                split, description=TEXT.format(**names), epoch=epoch,
                better=BETTER
            )
            save_evaluation(
                project / run, f"demand_levels_{split}",
                {"level": LEVELS, "loss": losses}, split,
                description=LEVELS_TEXT.format(**names), epoch=epoch,
                better={"loss": "lower"}
            )
        with open(project / run / "demand_orders.csv", "w",
                  newline="") as file:
            csv.writer(file).writerows(ORDERS)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
