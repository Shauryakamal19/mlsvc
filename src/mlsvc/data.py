import pandas as pd
from sklearn.datasets import load_breast_cancer


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    ds = load_breast_cancer(as_frame=True)
    return ds.data, ds.target


TARGET_NAMES = {0: "malignant", 1: "benign"}
