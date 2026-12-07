"""Waits for the monitor and both alert rules to finish, then saves what they wrote to evidence/.

Usage: python scripts/export_evidence.py   (after docker compose run --rm replay)
"""

import json
import re
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
ES, KIBANA = "http://localhost:9200", "http://localhost:5601"
HEADERS = {"kbn-xsrf": "true"}
RULES = {"Data drift": "data_drift", "Model error over 2x": "error_alert"}


def search(index, sort):
    r = requests.post(f"{ES}/{index}/_search", json={"size": 1000, "sort": sort}, timeout=30)
    r.raise_for_status()
    return [hit["_source"] for hit in r.json()["hits"]["hits"]]


def count(index):
    return requests.get(f"{ES}/{index}/_count", timeout=30).json()["count"]


def weeks_in(text):
    """The week dates an alert message lists."""
    return set(re.findall(r"\d{4}-\d{2}-\d{2}", text))


def unalerted(weeks, alerts):
    """Flagged weeks that no alert from the matching rule has listed yet."""
    missing = {}
    for rule, field in RULES.items():
        sent = set().union(*(weeks_in(a["weeks"]) for a in alerts if a["rule"] == rule))
        missing[rule] = sorted({w["week"] for w in weeks if w[field]} - sent)
    return missing


def wait(expected, timeout=600):
    deadline = time.time() + timeout
    while True:
        weeks, alerts = search("monitoring", ["week"]), search("alerts", ["@timestamp"])
        missing = unalerted(weeks, alerts)
        if len(weeks) == expected and not any(missing.values()):
            return weeks, alerts
        if time.time() > deadline:
            raise SystemExit(f"[export] gave up: {len(weeks)} of {expected} weeks checked, not alerted yet: {missing}")
        time.sleep(2)


def rules():
    r = requests.get(f"{KIBANA}/api/alerting/rules/_find", headers=HEADERS, timeout=30,
                     params={"per_page": 100, "filter": "alert.attributes.tags:monitoring"})
    r.raise_for_status()
    return [{"name": x["name"], "enabled": x["enabled"], "schedule": x["schedule"]["interval"],
             "query": x["params"]["esQuery"], "last_status": x["execution_status"]["status"],
             "last_outcome": x["last_run"]["outcome"],
             "actions": sorted(a["connector_type_id"] for a in x["actions"])}
            for x in sorted(r.json()["data"], key=lambda x: x["name"])]


def dashboard():
    r = requests.get(f"{KIBANA}/api/saved_objects/dashboard/model-monitoring", headers=HEADERS, timeout=30)
    r.raise_for_status()
    attributes = r.json()["attributes"]
    return {"title": attributes["title"], "panels": len(json.loads(attributes["panelsJSON"]))}


def write(name, value):
    (EVIDENCE / name).write_text(json.dumps(value, indent=1) + "\n")


def main():
    expected = json.loads((EVIDENCE / "evaluation.json").read_text())["serving_weeks"]
    weeks, alerts = wait(expected)
    stack = {
        "elasticsearch": requests.get(ES, timeout=30).json()["version"]["number"],
        "documents": {name: count(name) for name in ("predictions", "labels", "monitoring", "alerts")},
        "model_version": sorted({w["model_version"] for w in weeks}),
        "rules": rules(),
        "dashboard": dashboard(),
    }
    write("live-monitoring.json", weeks)
    write("alerts.json", alerts)
    write("stack.json", stack)
    docs = stack["documents"]
    print(f"[export] {len(weeks)} weeks checked from {docs['predictions']} predictions and {docs['labels']} labels")
    for rule, field in RULES.items():
        sent = [a for a in alerts if a["rule"] == rule]
        print(f"[export] {rule}: {len(sent)} alerts listing all {sum(w[field] for w in weeks)} flagged weeks")
    print("[export] wrote evidence/live-monitoring.json, evidence/alerts.json and evidence/stack.json")


if __name__ == "__main__":
    main()
