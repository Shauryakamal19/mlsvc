import json
import logging

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import __version__, config
from .data import load_data

log = logging.getLogger("mlsvc.train")


def build_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, random_state=config.SEED)),
        ]
    )


def train() -> dict:
    X, y = load_data()
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=config.SEED
    )
    pipe = build_pipeline()
    cv = cross_val_score(pipe, X_tr, y_tr, cv=5, scoring="roc_auc")
    pipe.fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    proba = pipe.predict_proba(X_te)[:, 1]
    metrics = {
        "version": __version__,
        "features": list(X.columns),
        "cv_roc_auc_mean": float(cv.mean()),
        "cv_roc_auc_std": float(cv.std()),
        "test_accuracy": float(accuracy_score(y_te, pred)),
        "test_f1": float(f1_score(y_te, pred)),
        "test_roc_auc": float(roc_auc_score(y_te, proba)),
        "n_train": len(X_tr),
        "n_test": len(X_te),
    }
    config.model_dir().mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, config.model_path())
    config.metrics_path().write_text(json.dumps(metrics, indent=2))
    log.info("saved model to %s", config.model_path())
    return metrics


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    print(json.dumps(train(), indent=2))


if __name__ == "__main__":
    main()
