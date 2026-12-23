import pytest

from mlsvc import train


@pytest.fixture(scope="session", autouse=True)
def trained(tmp_path_factory):
    import os

    d = tmp_path_factory.mktemp("artifacts")
    os.environ["MODEL_DIR"] = str(d)
    return train.train()
