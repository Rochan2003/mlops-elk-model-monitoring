"""The committed evidence: the offline evaluation, what the live monitor wrote, and the alerts it raised."""

import json
import re
from pathlib import Path

import pytest

from scripts import evaluate

EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"
RULES = {"Data drift": "data_drift", "Model error over 2x": "error_alert"}


def load(name):
    return json.loads((EVIDENCE / name).read_text())


def assert_close(expected, actual, where="", tol=1e-9):
    """Equal everywhere, except that floats only have to agree to tol."""
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), where
        for key in expected:
            assert_close(expected[key], actual[key], f"{where}.{key}", tol)
    elif isinstance(expected, list):
        assert len(actual) == len(expected), where
        for i, (e, a) in enumerate(zip(expected, actual)):
            assert_close(e, a, f"{where}[{i}]", tol)
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=tol, abs=tol), where
    else:
        assert actual == expected, where


@pytest.fixture(scope="module")
def evaluation():
    return load("evaluation.json")


def test_the_evaluation_is_reproducible(evaluation):
    assert_close(evaluation, json.loads(json.dumps(evaluate.evaluate())))


def test_a_fixed_psi_cutoff_flags_every_week(evaluation):
    assert (evaluation["serving_weeks"], evaluation["training_weeks"]) == (78, 25)
    assert evaluation["fixed_rule_flags"] == {"serving": 78, "training": 25}


def test_drift_alarms_catch_few_of_the_weeks_where_error_doubled(evaluation):
    assert evaluation["data_drift"] == {"alarms": 18, "error_weeks": 64, "caught": 11, "missed": 53,
                                        "false_alarms": 7}
    assert evaluation["prediction_drift"]["alarms"] == 0


def test_the_live_monitor_matches_the_evaluation(evaluation):
    live = load("live-monitoring.json")

    assert [w["week"] for w in live] == [w["week"] for w in evaluation["weeks"]]
    for expected, actual in zip(evaluation["weeks"], live):
        assert_close(expected, {key: actual[key] for key in expected}, expected["week"])


def test_every_flagged_week_was_alerted_by_its_rule(evaluation):
    alerts = load("alerts.json")
    for rule, field in RULES.items():
        listed = set()
        for alert in (a for a in alerts if a["rule"] == rule):
            listed |= set(re.findall(r"\d{4}-\d{2}-\d{2}", alert["weeks"]))
        assert listed == {w["week"] for w in evaluation["weeks"] if w[field]}, rule


def test_the_replay_sent_every_hour_once():
    docs = load("stack.json")["documents"]

    assert (docs["predictions"], docs["labels"], docs["monitoring"]) == (13129, 13129, 78)
