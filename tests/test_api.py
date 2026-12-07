"""The API: predictions, labels, input checks, and what it logs for Logstash."""

import json

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import data
from app.api import create_app

ROW = {"hr": 8, "weekday": 2, "workingday": 1, "holiday": 0, "weathersit": 1,
       "temp": 0.7, "atemp": 0.65, "hum": 0.6, "windspeed": 0.2}


@pytest.fixture
def setup(model_dir, tmp_path):
    return TestClient(create_app(model_dir, tmp_path)), tmp_path


def logged(log_dir, name):
    path = log_dir / f"{name}.log"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_health_reports_the_model(setup, model_dir):
    client, _ = setup
    info = json.loads((model_dir / "reference.json").read_text())

    assert client.get("/health").json() == {"status": "ok", "model_version": info["model_version"],
                                            "test_mae": info["test_mae"]}


def test_prediction_is_the_models_and_is_logged(setup, model_dir):
    client, logs = setup
    r = client.post("/predict", json={"timestamp": "2011-07-05T08:00:00Z", "features": ROW})
    model = joblib.load(model_dir / "model.joblib")
    expected = model.predict(pd.DataFrame([ROW], columns=data.FEATURES))[0]

    assert r.status_code == 200
    assert r.json()["prediction"] == pytest.approx(expected)
    [line] = logged(logs, "predictions")
    assert line["request_id"] == r.json()["request_id"]
    assert line["timestamp"] == "2011-07-05T08:00:00.000Z"
    assert line["features"] == ROW
    assert line["prediction"] == r.json()["prediction"]
    assert line["latency_ms"] >= 0
    assert line["model_version"] == r.json()["model_version"]


def test_a_given_request_id_is_kept(setup):
    client, logs = setup
    client.post("/predict", json={"request_id": "abc", "timestamp": "2011-07-05T08:00:00Z", "features": ROW})

    assert logged(logs, "predictions")[0]["request_id"] == "abc"


def test_label_is_logged_against_its_request(setup):
    client, logs = setup
    r = client.post("/labels", json={"request_id": "abc", "timestamp": "2011-07-05T08:00:00Z", "actual": 412})

    assert r.status_code == 202
    [line] = logged(logs, "labels")
    assert (line["request_id"], line["timestamp"], line["actual"]) == ("abc", "2011-07-05T08:00:00.000Z", 412)


@pytest.mark.parametrize("change", [
    {"hr": 24}, {"weekday": 7}, {"weathersit": 0}, {"holiday": 2}, {"temp": 1.5}, {"hum": -0.1},
    {"hr": "8"}, {"hr": 8.5}, {"holiday": True}, {"pressure": 1.0},
], ids=lambda c: next(iter(c)) + "=" + repr(next(iter(c.values()))))
def test_bad_features_are_refused_and_not_logged(setup, change):
    client, logs = setup
    r = client.post("/predict", json={"timestamp": "2011-07-05T08:00:00Z", "features": {**ROW, **change}})

    assert r.status_code == 422
    assert logged(logs, "predictions") == []


def test_a_missing_feature_is_refused(setup):
    client, _ = setup
    features = {k: v for k, v in ROW.items() if k != "temp"}

    assert client.post("/predict", json={"timestamp": "2011-07-05T08:00:00Z", "features": features}).status_code == 422


def test_a_negative_label_is_refused(setup):
    client, logs = setup
    r = client.post("/labels", json={"request_id": "abc", "timestamp": "2011-07-05T08:00:00Z", "actual": -1})

    assert r.status_code == 422
    assert logged(logs, "labels") == []
