"""Runs the monitor's weekly checks over July 2011 to December 2012 without the stack.

Usage: python scripts/evaluate.py
Writes evidence/evaluation.json. The live monitor's results are tested against it.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import data, drift, train  # noqa: E402

FIXED_PSI = 0.2  # the usual rule of thumb for a significant shift
OUT = ROOT / "evidence" / "evaluation.json"


def weekly_reports(model, info, rows_by_week):
    reports = []
    for start, rows in rows_by_week:
        pred = model.predict(rows[data.FEATURES])
        r = drift.report(info["reference"], info["thresholds"], info["test_mae"],
                         drift.columns(rows, pred), rows.cnt.tolist())
        reports.append({"week": start.date().isoformat(), **r})
    return reports


def fixed_rule(reports):
    """Weeks where any feature's PSI is above 0.2."""
    return [r["week"] for r in reports if any(r["psi"][f] > FIXED_PSI for f in data.FEATURES)]


def compare(reports, alarm):
    """How an alarm lines up with the weeks where the error more than doubled."""
    bad = {r["week"] for r in reports if r["error_alert"]}
    fired = {r["week"] for r in reports if alarm(r)}
    return {"alarms": len(fired), "error_weeks": len(bad), "caught": len(fired & bad),
            "missed": len(bad - fired), "false_alarms": len(fired - bad)}


def evaluate():
    df = data.load()
    model, info = train.build(df)
    serving = weekly_reports(model, info, data.weekly(data.serving_period(df), drift.MIN_HOURS))
    training = weekly_reports(model, info, data.weekly(data.training_period(df), drift.MIN_HOURS))
    return {
        "test_mae": info["test_mae"],
        "thresholds": info["thresholds"],
        "serving_weeks": len(serving),
        "training_weeks": len(training),
        "fixed_rule_flags": {"serving": len(fixed_rule(serving)), "training": len(fixed_rule(training))},
        "data_drift": compare(serving, lambda r: r["data_drift"]),
        "prediction_drift": compare(serving, lambda r: r["prediction_drift"]),
        "weeks": serving,
    }


def main():
    result = evaluate()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    n = result["serving_weeks"]
    print(f"[evaluate] {n} weeks served, test MAE {result['test_mae']:.1f}")
    print(f"[evaluate] error more than doubled in {result['data_drift']['error_weeks']} weeks")
    for name in ("data_drift", "prediction_drift"):
        c = result[name]
        print(f"[evaluate] {name}: {c['alarms']} alarms, caught {c['caught']}, missed {c['missed']}, "
              f"false {c['false_alarms']}")
    f = result["fixed_rule_flags"]
    print(f"[evaluate] PSI > {FIXED_PSI} on any feature: {f['serving']} of {n} served weeks, "
          f"{f['training']} of {result['training_weeks']} training weeks")


if __name__ == "__main__":
    main()
