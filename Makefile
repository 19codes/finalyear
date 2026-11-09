# Windows without `make`: just run the commands on the right-hand side directly.
.PHONY: setup check test lint types mlflow data

setup:
	uv sync --extra dev

check:
	uv run python scripts/verify_env.py

lint:
	uv run ruff check . && uv run ruff format --check .

types:
	uv run pyright

test:
	uv run pytest -q

mlflow:
	uv run mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --port 5000

data:
	uv run kaggle datasets download -d felixzhao/productdemandforecasting -p data/raw --unzip
