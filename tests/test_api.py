from fastapi.testclient import TestClient

from mlsvc.api import app
from mlsvc.data import load_data


def test_health_and_predict():
    X, _ = load_data()
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "ok"
        r = c.post("/predict", json={"features": X.iloc[0].tolist()})
        assert r.status_code == 200
        body = r.json()
        assert body["label"] in {"malignant", "benign"}
        assert 0 <= body["probability_benign"] <= 1
        assert c.get("/metrics").status_code == 200


def test_validation_rejects_bad_input():
    with TestClient(app) as c:
        assert c.post("/predict", json={"features": [1.0]}).status_code == 422
