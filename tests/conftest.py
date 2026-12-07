import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import pytest  # noqa: E402
import requests  # noqa: E402

from app import train  # noqa: E402

ES = "http://localhost:9200"


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    """The model and reference, trained the same way the image build does."""
    out = tmp_path_factory.mktemp("model")
    train.main(out)
    return out


def pytest_collection_modifyitems(config, items):
    try:
        up = requests.get(f"{ES}/monitoring/_count", timeout=2).ok
    except requests.RequestException:
        up = False
    if not up:
        skip = pytest.mark.skip(reason="the stack is not running, start it and run the replay first")
        for item in items:
            if "stack" in item.keywords:
                item.add_marker(skip)
