"""The bike sharing data, the model's features, and the training and serving periods."""

from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "hour.csv"

# Allowed values of the discrete features. The API rejects anything outside them.
DOMAINS = {
    "hr": list(range(24)),
    "weekday": list(range(7)),
    "workingday": [0, 1],
    "holiday": [0, 1],
    "weathersit": [1, 2, 3, 4],
}
DISCRETE = list(DOMAINS)
CONTINUOUS = ["temp", "atemp", "hum", "windspeed"]
FEATURES = DISCRETE + CONTINUOUS

TRAIN_START, SERVE_START, SERVE_END = "2011-01-01", "2011-07-01", "2013-01-01"


def load(path=DATA):
    """All 17,379 hours, with a timestamp column for the hour each row covers."""
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")
    return df


def training_period(df):
    return df[(df.timestamp >= TRAIN_START) & (df.timestamp < SERVE_START)]


def serving_period(df):
    return df[(df.timestamp >= SERVE_START) & (df.timestamp < SERVE_END)]


def week_start(ts):
    """Monday 00:00 of the week ts falls in."""
    ts = pd.Timestamp(ts)
    return (ts - pd.Timedelta(days=ts.weekday())).normalize()


def weekly(df, min_hours):
    """(Monday, rows) for each week with at least min_hours hours of data, in order."""
    starts = df.timestamp.map(week_start)
    for start, rows in df.groupby(starts, sort=True):
        if len(rows) >= min_hours:
            yield start, rows
