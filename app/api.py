"""Serves the demand model and logs every prediction and label as a JSON line for Logstash.

Run: uvicorn app.api:create_app --factory --port 8000
"""

import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from app.data import FEATURES

DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[1] / "model"

Share = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class Features(BaseModel):
    """One hour of weather and calendar data, scaled as in the dataset (0 to 1)."""

    model_config = ConfigDict(extra="forbid")
    hr: Annotated[int, Field(ge=0, le=23, strict=True)]
    weekday: Annotated[int, Field(ge=0, le=6, strict=True)]
    workingday: Annotated[int, Field(ge=0, le=1, strict=True)]
    holiday: Annotated[int, Field(ge=0, le=1, strict=True)]
    weathersit: Annotated[int, Field(ge=1, le=4, strict=True)]
    temp: Share
    atemp: Share
    hum: Share
    windspeed: Share


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    timestamp: datetime
    features: Features
    request_id: str | None = None


class LabelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str
    timestamp: datetime
    actual: Annotated[int, Field(ge=0, strict=True)]


def json_lines(log_dir, name):
    """A logger that appends one JSON object per line to log_dir/name.log."""
    logger = logging.getLogger(f"monitoring.{name}")
    for old in list(logger.handlers):
        logger.removeHandler(old)
        old.close()
    handler = logging.FileHandler(log_dir / f"{name}.log", delay=True)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


def iso(ts):
    """UTC timestamp in ISO 8601 with a Z. Times without a zone are taken as UTC."""
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def create_app(model_dir=None, log_dir=None):
    model_dir = Path(model_dir or os.environ.get("MODEL_DIR", DEFAULT_MODEL_DIR))
    log_dir = Path(log_dir or os.environ.get("LOG_DIR", "/logs"))
    model = joblib.load(model_dir / "model.joblib")
    info = json.loads((model_dir / "reference.json").read_text())
    version = info["model_version"]
    predictions, labels = json_lines(log_dir, "predictions"), json_lines(log_dir, "labels")
    app = FastAPI(title="Bike demand model")

    @app.get("/health")
    def health():
        return {"status": "ok", "model_version": version, "test_mae": info["test_mae"]}

    @app.post("/predict")
    def predict(req: PredictRequest):
        start = time.perf_counter()
        row = req.features.model_dump()
        value = float(model.predict(pd.DataFrame([row], columns=FEATURES))[0])
        request_id = req.request_id or uuid.uuid4().hex
        predictions.info(json.dumps({
            "request_id": request_id,
            "timestamp": iso(req.timestamp),
            "served_at": iso(datetime.now(timezone.utc)),
            "model_version": version,
            "features": row,
            "prediction": value,
            "latency_ms": (time.perf_counter() - start) * 1000,
        }))
        return {"request_id": request_id, "prediction": value, "model_version": version}

    @app.post("/labels", status_code=202)
    def label(req: LabelRequest):
        labels.info(json.dumps({
            "request_id": req.request_id,
            "timestamp": iso(req.timestamp),
            "received_at": iso(datetime.now(timezone.utc)),
            "actual": req.actual,
        }))
        return {"request_id": req.request_id}

    return app
