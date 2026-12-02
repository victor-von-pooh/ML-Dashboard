"""
テストが土台にする ML-Quest の見本の名前

見本の名前は ML-Quest が決めるので, 名前を写さず, 問題の設定の答え
(作り方と受け持ち, タスク) で選ぶ (ML-Quest の find_example).
見本の名前を変えても, 取り込みのたびにテストが落ちないため
"""
from ml_quest import find_example

# 表の分類, 時系列の予測 (どちらも一から学習する列の予測), 既製のモデルを使う
# 列の予測, 機械学習を使わない見本
CLASSIFICATION_SAMPLE = find_example("scratch", "predict", "classification")
FORECAST_SAMPLE = find_example("scratch", "predict", "forecasting")
READY_SAMPLE = find_example("pretrained", "predict")
NO_ML_SAMPLE = find_example(None, None)
