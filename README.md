# mlsvc

![ci](https://github.com/Shauryakamal19/mlsvc/actions/workflows/ci.yml/badge.svg)

Production-style ML service. Reproducible training pipeline with quality gates and a typed FastAPI inference server. Containerized and tested in CI.

Demo task: tumor classification on the scikit-learn breast cancer dataset. Educational only and not for medical use.

## Layout

```
src/mlsvc/   config data train schemas api
tests/       quality gate and API tests
Dockerfile   trains at build time and serves as non-root
.github/     CI on Python 3.10 to 3.12 plus Docker build
```

## Quickstart

```
make install
make train
make serve
```

Or with Docker:

```
make docker
```

## API

```
curl localhost:8000/health
curl localhost:8000/metrics
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"features": [30 floats]}'
```

Interactive docs at /docs.

## Design notes

- Pipeline bundles scaling and model so serving cannot drift from training
- Fixed seed and stratified split for reproducibility
- Test enforces minimum ROC AUC and accuracy so regressions fail CI
- Input validated with pydantic and returns 422 on bad shape
- Model path set by MODEL_DIR and seed by SEED
- Metrics and feature schema saved next to the model artifact

## Roadmap

- Swap in your own dataset in data.py
- Add MLflow tracking and a model registry
- Add drift monitoring on /predict inputs
