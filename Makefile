.PHONY: run test benchmark serve docker-test screenshots

run:
docker build -t yubi-bond-engine . && docker run --rm yubi-bond-engine

test:
uv run pytest -v

benchmark:
uv run python -m src.benchmark --bonds 100000

serve:
uv run python -m src.cli serve --host 127.0.0.1 --port 8000

docker-test:
docker build -t yubi-bond-engine . && docker run --rm yubi-bond-engine pytest -v

screenshots:
uv run python scripts/capture_ui_screenshots.py
