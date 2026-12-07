"""Creates the indices, the Kibana dashboard and the two alert rules. Safe to run again.

Run: python -m app.setup
"""

import json
import os
import time

import requests

from app import data
from app.kibana import rules, saved_objects

ES = os.environ.get("ES_URL", "http://localhost:9200")
KIBANA = os.environ.get("KIBANA_URL", "http://localhost:5601")
HEADERS = {"kbn-xsrf": "true"}
COLUMNS = data.FEATURES + ["prediction"]


def typed(kind, names):
    return {n: {"type": kind} for n in names}


INDICES = {
    "predictions": {"dynamic": False, "properties": {
        **typed("keyword", ["request_id", "model_version"]),
        **typed("date", ["@timestamp", "served_at"]),
        **typed("double", ["prediction", "latency_ms"]),
        "features": {"properties": {**typed("integer", data.DISCRETE), **typed("double", data.CONTINUOUS)}},
    }},
    "labels": {"dynamic": False, "properties": {
        **typed("keyword", ["request_id"]), **typed("date", ["@timestamp", "received_at"]),
        "actual": {"type": "integer"},
    }},
    "monitoring": {"properties": {
        **typed("keyword", ["week", "model_version", "drifted_features", "drifted_text", "error_text"]),
        **typed("date", ["@timestamp", "week_end", "checked_at"]),
        **typed("integer", ["n_predictions", "n_labels", "n_drifted"]),
        **typed("double", ["mae", "error_ratio", "mean_prediction", "mean_actual"]),
        **typed("boolean", ["data_drift", "prediction_drift", "error_alert"]),
        "psi": {"properties": typed("double", COLUMNS)},
        "drift_score": {"properties": typed("double", COLUMNS)},
    }},
    "alerts": {"properties": {**typed("date", ["@timestamp"]), **typed("keyword", ["rule"]),
                              "weeks": {"type": "text"}}},
}


def wait_for(url, ok, what, timeout=300):
    deadline = time.time() + timeout
    while True:
        try:
            if ok(requests.get(url, headers=HEADERS, timeout=5)):
                return
        except requests.RequestException:
            pass
        if time.time() > deadline:
            raise SystemExit(f"[setup] {what} did not come up within {timeout} s")
        time.sleep(2)


def create_indices():
    for name, mappings in INDICES.items():
        body = {"settings": {"number_of_shards": 1, "number_of_replicas": 0}, "mappings": mappings}
        r = requests.put(f"{ES}/{name}", json=body, timeout=30)
        if r.status_code == 400 and "resource_already_exists_exception" in r.text:
            continue
        r.raise_for_status()


def import_objects():
    ndjson = "".join(json.dumps(o) + "\n" for o in saved_objects())
    r = requests.post(f"{KIBANA}/api/saved_objects/_import", params={"overwrite": "true"}, headers=HEADERS,
                      files={"file": ("monitoring.ndjson", ndjson, "application/ndjson")}, timeout=60)
    r.raise_for_status()
    body = r.json()
    if not body.get("success"):
        raise SystemExit(f"[setup] Kibana import failed: {json.dumps(body.get('errors'))[:2000]}")
    return body["successCount"]


def connector(name, type_id, config=None):
    for c in requests.get(f"{KIBANA}/api/actions/connectors", headers=HEADERS, timeout=30).json():
        if c["name"] == name:
            return c["id"]
    body = {"name": name, "connector_type_id": type_id, **({"config": config} if config else {})}
    r = requests.post(f"{KIBANA}/api/actions/connector", headers=HEADERS, json=body, timeout=30)
    r.raise_for_status()
    return r.json()["id"]


def replace_rules(index_id, log_id):
    found = requests.get(f"{KIBANA}/api/alerting/rules/_find", headers=HEADERS, timeout=30,
                         params={"per_page": 100, "filter": "alert.attributes.tags:monitoring"}).json()
    for old in found.get("data", []):
        requests.delete(f"{KIBANA}/api/alerting/rule/{old['id']}", headers=HEADERS, timeout=30).raise_for_status()
    names = []
    for rule in rules(index_id, log_id):
        r = requests.post(f"{KIBANA}/api/alerting/rule", headers=HEADERS, json=rule, timeout=30)
        r.raise_for_status()
        names.append(rule["name"])
    return names


def main():
    wait_for(f"{ES}/_cluster/health", lambda r: r.ok, "Elasticsearch")
    wait_for(f"{KIBANA}/api/status", lambda r: r.ok and '"available"' in r.text, "Kibana")
    create_indices()
    print(f"[setup] indices ready: {', '.join(INDICES)}", flush=True)
    print(f"[setup] imported {import_objects()} Kibana objects, including the Model monitoring dashboard",
          flush=True)
    index_id = connector("Write to the alerts index", ".index",
                         {"index": "alerts", "refresh": True, "executionTimeField": "@timestamp"})
    log_id = connector("Kibana server log", ".server-log")
    print(f"[setup] alert rules: {', '.join(replace_rules(index_id, log_id))}", flush=True)


if __name__ == "__main__":
    main()
