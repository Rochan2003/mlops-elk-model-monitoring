"""Replays July 2011 to December 2012 through the API, one request per hour of data.

Each hour's real rental count goes to /labels a day later, the way labels arrive in practice.
Usage: python -m app.replay --api http://localhost:8000 --rate 100
"""

import argparse
import time
from collections import deque

import pandas as pd
import requests

from app import data

LABEL_DELAY = pd.Timedelta(hours=24)


def schedule(rows, delay=LABEL_DELAY):
    """("predict", row) for every hour in order, with ("label", row) once the replay is delay past it."""
    pending = deque()
    for row in rows.itertuples(index=False):
        yield "predict", row
        pending.append(row)
        while pending and pending[0].timestamp <= row.timestamp - delay:
            yield "label", pending.popleft()
    while pending:
        yield "label", pending.popleft()


def request_id(row):
    return f"bike-{row.timestamp:%Y-%m-%dT%H}"


def stamp(row):
    return row.timestamp.isoformat() + "Z"


def body(kind, row):
    if kind == "predict":
        features = {f: int(getattr(row, f)) for f in data.DISCRETE}
        features |= {f: float(getattr(row, f)) for f in data.CONTINUOUS}
        return {"request_id": request_id(row), "timestamp": stamp(row), "features": features}
    return {"request_id": request_id(row), "timestamp": stamp(row), "actual": int(row.cnt)}


def main(api, rate, start=data.SERVE_START, end=data.SERVE_END):
    df = data.load()
    rows = df[(df.timestamp >= start) & (df.timestamp < end)].sort_values("timestamp")
    session = requests.Session()
    sent = {"predict": 0, "label": 0}
    began = time.perf_counter()
    month, in_month = None, 0
    for kind, row in schedule(rows):
        if kind == "predict":
            if rate:
                time.sleep(max(0.0, began + sent["predict"] / rate - time.perf_counter()))
            if month and row.timestamp.strftime("%Y-%m") != month:
                print(f"[replay] {month}: {in_month} hours sent")
                in_month = 0
            month = row.timestamp.strftime("%Y-%m")
            in_month += 1
        path = "/predict" if kind == "predict" else "/labels"
        session.post(api + path, json=body(kind, row), timeout=10).raise_for_status()
        sent[kind] += 1
    print(f"[replay] {month}: {in_month} hours sent")
    print(f"[replay] sent {sent['predict']} predictions and {sent['label']} labels "
          f"in {time.perf_counter() - began:.1f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--rate", type=float, default=100, help="predictions a second, 0 for no limit")
    args = parser.parse_args()
    main(args.api.rstrip("/"), args.rate)
