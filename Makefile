# よく使うコマンドをまとめる. 詳しくは README を参照

# 待ち受けるポート (make serve PORT=8800 のように変更)
PORT ?= 8765

# 開発用のサーバーは変更のたびに作り直されるので, make を実行した間は同じトークンを使用
# (:= で 1 回だけ作る. ?= では参照のたびに作り直され, 表示と起動で値が変わる)
DEV_TOKEN := $(or $(DEV_TOKEN),$(shell python3 -c 'import secrets; print(secrets.token_urlsafe(16))'))

.PHONY: setup dev-backend dev-frontend build serve api check demo e2e screenshots

# 依存のインストール. 既定で問題の設定から学習の監視する指標と向きを受け取る
# ML-Quest (problem) も入れる (make setup EXTRAS= で外すと, その欄は使えない)
EXTRAS ?= problem
setup:
	git submodule update --init
	cd backend && uv sync $(foreach extra,$(EXTRAS),--extra $(extra))
	cd frontend && pnpm install

# 開発用のサーバー (2 つの端末で起動)
dev-backend:
	@echo "画面を開く: http://localhost:5173/api/auth?token=$(DEV_TOKEN)"
	cd backend && ML_DASHBOARD_TOKEN=$(DEV_TOKEN) uv run uvicorn ml_dashboard.app:create_app --factory --reload --port $(PORT)

dev-frontend:
	cd frontend && API_PORT=$(PORT) pnpm dev

# 画面をビルドしてバックエンドのパッケージに入れる
build:
	cd frontend && pnpm build

# ビルドした画面ごと起動
serve: build
	cd backend && uv run ml-dashboard --port $(PORT)

# API の型を作り直す
api:
	cd frontend && pnpm gen:api

# lint, 型検査, テスト
check:
	cd backend && uv run ruff check . && uv run mypy src && uv run pytest -q
	cd frontend && pnpm lint && pnpm format:check && pnpm typecheck && pnpm test

# デモのプロジェクトで, config を変えた 4 つの実験を作る
demo:
	cd backend && for config in train.yaml examples/sgd.yaml examples/small.yaml examples/eval_train.yaml; do \
		uv run python ../demo/train.py --experiment configs/experiment/$$config || exit 1; \
	done

# 画面の E2E テスト (手元では入っている Chrome を使う)
e2e: build
	cd frontend && pnpm e2e

# README の画面の図 (7 枚) と操作ガイドのプロジェクトの登録, 実験の一覧, 実験の詳細, 止めたジョブの図を撮り直す
screenshots: build
	cd frontend && bash e2e/screenshots.sh
