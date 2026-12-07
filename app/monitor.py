"""Checks each finished week of predictions for drift and error, and writes the result to Elasticsearch.

Run: python -m app.monitor
A week is checked once the labels for its last hour have arrived.
"""

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from elasticsearch import Elasticsearch, NotFoundError

from app import data, drift

PREDICTIONS, LABELS, MONITORING = "predictions", "labels", "monitoring"
WEEK = pd.Timedelta(days=7)
HOUR = pd.Timedelta(hours=1)


def iso(ts):
    return pd.Timestamp(ts).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def latest(es, index):
    """The newest @timestamp in an index, or None if it is empty or missing."""
    try:
        r = es.search(index=index, size=0, aggs={"t": {"max": {"field": "@timestamp"}}})
    except NotFoundError:
        return None
    value = r["aggregations"]["t"]["value"]
    return None if value is None else pd.Timestamp(int(value), unit="ms")


def between(es, index, start, end):
    r = es.search(index=index, size=2000, sort=[{"@timestamp": "asc"}],
                  query={"range": {"@timestamp": {"gte": iso(start), "lt": iso(end)}}})
    return [hit["_source"] for hit in r["hits"]["hits"]]


def first_week(es):
    """The week after the last one already checked, or the week of the first prediction."""
    done = latest(es, MONITORING)
    if done is not None:
        return done + WEEK
    first = None
    try:
        r = es.search(index=PREDICTIONS, size=0, aggs={"t": {"min": {"field": "@timestamp"}}})
        if r["aggregations"]["t"]["value"] is not None:
            first = pd.Timestamp(int(r["aggregations"]["t"]["value"]), unit="ms")
    except NotFoundError:
        pass
    return None if first is None else data.week_start(first)


def check_week(es, info, start):
    """Scores one week. Returns the report, "skipped" if the week is too short, or None if not ready."""
    preds = between(es, PREDICTIONS, start, start + WEEK)
    labels = {d["request_id"]: d["actual"] for d in between(es, LABELS, start, start + WEEK)}
    if not set(labels) <= {p["request_id"] for p in preds}:
        return None  # a label has been indexed before its prediction, wait for Logstash
    if len(preds) < drift.MIN_HOURS:
        print(f"[monitor] week of {start.date()}: {len(preds)} hours, too few to check", flush=True)
        return "skipped"
    features = {f: [p["features"][f] for p in preds] for f in data.FEATURES}
    report = drift.report(info["reference"], info["thresholds"], info["test_mae"],
                          drift.columns(features, [p["prediction"] for p in preds]),
                          [labels.get(p["request_id"]) for p in preds])
    doc = {"week": start.date().isoformat(), "@timestamp": iso(start), "week_end": iso(start + WEEK),
           "checked_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
           "model_version": info["model_version"], **report,
           "error_text": "no labels" if report["error_ratio"] is None else f"{report['error_ratio']:.1f}x"}
    es.index(index=MONITORING, id=doc["week"], document=doc, refresh=True)
    drifted = f"drift in {report['drifted_text']}" if report["data_drift"] else "no data drift"
    print(f"[monitor] week of {doc['week']}: error {report['error_ratio']:.2f}x the test error, {drifted}",
          flush=True)
    return report


def run(es, info, poll):
    week = None
    while True:
        week = week if week is not None else first_week(es)
        labels_up_to = latest(es, LABELS) if week is not None else None
        while labels_up_to is not None and labels_up_to >= week + WEEK - HOUR:
            if check_week(es, info, week) is None:
                break
            week += WEEK
        time.sleep(poll)


def main():
    es = Elasticsearch(os.environ.get("ES_URL", "http://localhost:9200"))
    model_dir = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parents[1] / "model"))
    info = json.loads((model_dir / "reference.json").read_text())
    print(f"[monitor] watching {PREDICTIONS} and {LABELS}, model {info['model_version']}", flush=True)
    run(es, info, float(os.environ.get("POLL_SECONDS", "2")))


if __name__ == "__main__":
    main()
