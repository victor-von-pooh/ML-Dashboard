#!/usr/bin/env bash
# 画面の E2E テスト (Playwright) 用に, デモのプロジェクトで実験を 2 つ作り,
# 強化学習, 見本, 表を作る課題, 推薦, 群分け, 異常の検知, 効果を見積もる, 価格の
# 最適化, 需要の予測と発注の確認用のプロジェクトを写してからダッシュ
# ボードを起動する. 画面は pnpm build で作っておく
set -euo pipefail

cd "$(dirname "$0")"
WORK="$PWD/.work"
PORT="${E2E_PORT:-8791}"

# 前回の結果を消し, デモのプロジェクトを作業用のディレクトリに写す
rm -rf "$WORK"
mkdir -p "$WORK"
rsync -a --exclude outputs ../../demo/ "$WORK/demo/"
# 強化学習の実験 (Gymnasium を入れずに方策パッケージを見るため, 学習せずに置いたもの)
rsync -a fixtures/rl/ "$WORK/rl/"
# 領域と点群の見本の確認用のプロジェクト (見本は下で ML-Found の save_sample で書く)
rsync -a fixtures/samples/ "$WORK/samples/"
# 表を作る課題の確認用のプロジェクト (評価と見本は下で ML-Found の
# save_evaluation と save_sample で書く)
rsync -a fixtures/tables/ "$WORK/tables/"
# 推薦 (並べる課題) の確認用のプロジェクト (評価は下で ML-Found の
# save_evaluation で書く)
rsync -a fixtures/ranking/ "$WORK/ranking/"
# 群分け (まとめる課題) の確認用のプロジェクト (評価は下で ML-Found の
# save_evaluation で書く)
rsync -a fixtures/groups/ "$WORK/groups/"
# 異常の検知 (予測で, 異常) の確認用のプロジェクト (評価は下で ML-Found の
# save_evaluation で書く)
rsync -a fixtures/anomaly/ "$WORK/anomaly/"
# 効果を見積もる (今ある記録から) の確認用のプロジェクト (評価は下で ML-Found
# の save_evaluation で書く)
rsync -a fixtures/uplift/ "$WORK/uplift/"
# 価格の最適化 (効果の見積もりで, 今ある記録で値段を変えた) の確認用の
# プロジェクト (評価は下で ML-Found の save_evaluation で書く)
rsync -a fixtures/price/ "$WORK/price/"
# 需要の予測と発注 (予測で, 先の期間の需要) の確認用のプロジェクト
# (評価と発注の数の表は下で ML-Found の save_evaluation などで書く)
rsync -a fixtures/demand/ "$WORK/demand/"

# 書き出したプロジェクトの一覧の確認用に, ML-Pathfinder の保存場所と, そこに
# 記録した (まだ登録していない) 学習のプロジェクトと, 記録の無い問題の設定.
# 監視する指標を受け取る確認用に, どちらのプロジェクトも default の config
# に trainer.monitor を書かない (own は問題の設定に記録の無い骨組みの外のもの).
# ML-Quest の骨組み (make_project) は default に trainer.monitor を書き, 欄が
# 働かないので, default は手で書く
for name in exported own; do
  mkdir -p "$WORK/$name/configs/default" "$WORK/$name/configs/experiment"
  printf 'experiment:\n  name: %s\n  output_dir: outputs\n' "$name" \
    > "$WORK/$name/configs/default/train.yaml"
  printf '{}\n' > "$WORK/$name/configs/experiment/train.yaml"
  printf 'print("train")\n' > "$WORK/$name/train.py"
done
mkdir -p "$WORK/pathfinder/problems/draft"
printf 'format_version: 2\nname: e2e の下書き\n' \
  > "$WORK/pathfinder/problems/draft/problem.yaml"

# config の違う 2 つの実験 (どちらも 3 エポック)
cd ../../backend
# 学習の出力は残し, 失敗した場合は表示してから止める
for config in quick.yaml quick_sgd.yaml; do
  log="$WORK/train-${config%.yaml}.log"
  if ! uv run python "$WORK/demo/train.py" \
    --experiment "configs/experiment/examples/$config" > "$log" 2>&1; then
    cat "$log"
    exit 1
  fi
done

# 領域と点群の見本 (新しいバージョンの一覧の見本も)
uv run python "$WORK/../make_samples.py" "$WORK/samples"

# 表を作る課題の列ごとの分布の近さの評価と, 作った表と本物の表の CSV の見本
uv run python "$WORK/../make_tables.py" "$WORK/tables"

# 推薦の Recall@K と NDCG の, 人気順との差の評価
uv run python "$WORK/../make_ranking.py" "$WORK/ranking"

# 群分けの群の数 3 と 4 の実験の, 群の安定性と群の要約の評価
uv run python "$WORK/../make_groups.py" "$WORK/groups"

# 分析の画面の確認用に, 同じ名前 (group_k) で群の数だけが違う 2 つの実験の
# プロジェクト (群分けの実験のコピーで, 名前を group_k にそろえる)
rsync -a "$WORK/groups/configs" "$WORK/groups/train.py" "$WORK/groups_k/"
for run in group_3/2026-11-24/10-00-00 group_4/2026-11-24/10-10-00; do
  mkdir -p "$WORK/groups_k/outputs/group_k/2026-11-24"
  rsync -a "$WORK/groups/outputs/$run/" \
    "$WORK/groups_k/outputs/group_k/2026-11-24/$(basename "$run")/"
done
sed -i.bak 's/^  name: group_[34]$/  name: group_k/' \
  "$WORK"/groups_k/outputs/group_k/2026-11-24/*/config.yaml
rm -f "$WORK"/groups_k/outputs/group_k/2026-11-24/*/config.yaml.bak

# 異常の検知の, Precision@K と PR-AUC, 度合いの分布と上位の行の要約の評価
uv run python "$WORK/../make_anomaly.py" "$WORK/anomaly"

# 効果の見積もりの, Qini 係数と上位 K 割の効果の差, Qini の曲線の評価
uv run python "$WORK/../make_uplift.py" "$WORK/uplift"

# 価格の最適化の, 売れた数の予測の誤差, 弾力性, 見込みの利益の比べの評価
uv run python "$WORK/../make_price.py" "$WORK/price"

# 需要の予測と発注の, 需要の誤差と発注の損の比べ, 水準ごとの
# pinball loss の評価と, 商品ごとの発注の数の表
uv run python "$WORK/../make_demand.py" "$WORK/demand"

# ML-Quest で書く問題の設定 (exported を記録した e2e の売上, 記録の無い
# e2e の解約, 選べなくなった作り方の答えが残った e2e の写真)
uv run python "$WORK/../make_problems.py" "$WORK/pathfinder/problems" \
  "$WORK/exported"

# 学習を起動する確認のプロジェクト (デモと強化学習) の環境 (プロジェクトの
# .venv) は, ダッシュボードの環境の Python を呼ぶだけのものにする (「学習を開始」は
# .venv が無ければ作ってから始めるので, 確認のたびにネットワークから取得しない
# ため). .venv の無いプロジェクトの確認には, .venv を持たないコピー bare を使う
PYTHON="$(uv run python -c 'import sys; print(sys.executable)')"
for name in demo rl; do
  mkdir -p "$WORK/$name/.venv/bin"
  printf '#!/bin/sh\nexec "%s" "$@"\n' "$PYTHON" > "$WORK/$name/.venv/bin/python"
  chmod +x "$WORK/$name/.venv/bin/python"
done
rsync -a --exclude outputs --exclude .venv "$WORK/demo/" "$WORK/bare/"
# ユーザーが自分で選んだ Python を使うプロジェクトの確認には, 強化学習のコピー
# rl_own と, プロジェクトの外に置いた Python を使う (アプリからは入れない)
rsync -a --exclude .venv "$WORK/rl/" "$WORK/rl_own/"
mkdir -p "$WORK/own_python/bin"
cp "$WORK/rl/.venv/bin/python" "$WORK/own_python/bin/python"

# データの保存場所と ML-Pathfinder の保存場所も作業用のディレクトリにし,
# 決まったトークンで起動. 確認の学習で計算機のスリープを止めない
ML_DASHBOARD_HOME="$WORK/home" ML_DASHBOARD_TOKEN=e2e-token \
  ML_DASHBOARD_KEEP_AWAKE=0 \
  ML_PATHFINDER_HOME="$WORK/pathfinder" exec uv run ml-dashboard --port "$PORT"
