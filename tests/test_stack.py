"""Checks on the running stack after a full replay: what Logstash indexed, the monitor's weeks, the rules
and the dashboard. Start the stack and run the replay first (see the README).
"""

import json

import pytest
import requests
from elasticsearch import Elasticsearch, helpers

from app import data, drift, replay

pytestmark = pytest.mark.stack

ES, KIBANA, API = "http://localhost:9200", "http://localhost:5601", "http://localhost:8000"
HEADERS = {"kbn-xsrf": "true"}
PREDICTION_FIELDS = {"request_id", "@timestamp", "served_at", "model_version", "features", "prediction",
                     "latency_ms"}
LABEL_FIELDS = {"request_id", "@timestamp", "received_at", "actual"}


@pytest.fixture(scope="module")
def es():
    return Elasticsearch(ES)


@pytest.fixture(scope="module")
def served():
    return data.serving_period(data.load())


def indexed(es, index):
    return {hit["_id"]: hit["_source"] for hit in helpers.scan(es, index=index, query={"query": {"match_all": {}}})}


@pytest.mark.parametrize("index, fields", [("predictions", PREDICTION_FIELDS), ("labels", LABEL_FIELDS)])
def test_every_served_hour_was_indexed_once_with_only_the_logged_fields(es, served, index, fields):
    docs = indexed(es, index)

    assert set(docs) == {replay.request_id(row) for row in served.itertuples(index=False)}
    for request_id, doc in docs.items():
        assert set(doc) == fields, request_id
        assert doc["request_id"] == request_id
        assert doc["@timestamp"] == request_id.removeprefix("bike-") + ":00:00.000Z"


def test_the_monitor_checked_every_full_week(es, served):
    version = requests.get(f"{API}/health", timeout=10).json()["model_version"]
    weeks = {w["week"]: w for w in (hit["_source"] for hit in helpers.scan(es, index="monitoring"))}
    full = {start.date().isoformat(): len(rows) for start, rows in data.weekly(served, drift.MIN_HOURS)}

    assert sorted(weeks) == sorted(full)
    for week, hours in full.items():
        assert weeks[week]["n_predictions"] == weeks[week]["n_labels"] == hours
        assert weeks[week]["model_version"] == version


def test_both_rules_ran_and_wrote_alerts(es):
    found = requests.get(f"{KIBANA}/api/alerting/rules/_find", headers=HEADERS, timeout=30,
                         params={"per_page": 100, "filter": "alert.attributes.tags:monitoring"}).json()["data"]

    assert sorted(r["name"] for r in found) == ["Data drift", "Model error over 2x"]
    for rule in found:
        assert rule["enabled"] and rule["last_run"]["outcome"] == "succeeded", rule["name"]
        assert es.count(index="alerts", query={"term": {"rule": rule["name"]}})["count"] > 0, rule["name"]


def test_the_dashboard_and_everything_it_shows_load():
    dashboard = requests.get(f"{KIBANA}/api/saved_objects/dashboard/model-monitoring", headers=HEADERS,
                             timeout=30).json()
    refs = [{"type": r["type"], "id": r["id"]} for r in dashboard["references"]]
    loaded = requests.post(f"{KIBANA}/api/saved_objects/_bulk_get", headers=HEADERS, json=refs,
                           timeout=30).json()["saved_objects"]

    assert len(json.loads(dashboard["attributes"]["panelsJSON"])) == len(refs) == 10
    assert [o.get("error") for o in loaded] == [None] * 10
