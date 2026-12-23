.PHONY: install train test lint serve docker
install:
	pip install -e ".[dev]"
train:
	mlsvc-train
test:
	pytest -q
lint:
	ruff check .
serve:
	uvicorn mlsvc.api:app --host 0.0.0.0 --port 8000
docker:
	docker build -t mlsvc . && docker run -p 8000:8000 mlsvc
