import json
import logging
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from . import __version__, config
from .data import TARGET_NAMES
from .schemas import PredictRequest, PredictResponse

log = logging.getLogger("mlsvc.api")
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        state["model"] = joblib.load(config.model_path())
        state["meta"] = json.loads(config.metrics_path().read_text())
        log.info("model loaded")
    except FileNotFoundError:
        log.error("model artifact missing: run mlsvc-train first")
    yield
    state.clear()


app = FastAPI(title="mlsvc", version=__version__, lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok" if "model" in state else "no_model", "version": __version__}


@app.get("/metrics")
def metrics() -> dict:
    if "meta" not in state:
        raise HTTPException(503, "model not loaded")
    return {k: v for k, v in state["meta"].items() if k != "features"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    if "model" not in state:
        raise HTTPException(503, "model not loaded")
    row = pd.DataFrame([req.features], columns=state["meta"]["features"])
    p = float(state["model"].predict_proba(row)[0, 1])
    return PredictResponse(
        label=TARGET_NAMES[int(p >= 0.5)], probability_benign=p, model_version=__version__
    )
