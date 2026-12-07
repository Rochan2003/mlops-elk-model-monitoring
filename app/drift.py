"""Population stability index (PSI) per feature, and the weekly report the monitor writes.

The same functions run in the live monitor and in scripts/evaluate.py.
"""

import numpy as np

from app.data import DOMAINS, FEATURES

BINS = 10
FLOOR = 1e-4        # stands in for an empty bin so the log stays finite
MIN_HOURS = 120     # a week needs this many of its 168 hours to be checked
ERROR_RATIO = 2.0   # error alert when the weekly MAE is more than twice the test MAE


def describe(values, domain=None):
    """How values are split up: by category for a discrete feature, by decile otherwise."""
    if domain is not None:
        return {"kind": "discrete", "categories": list(domain)}
    edges = np.unique(np.quantile(np.asarray(values, float), np.linspace(0, 1, BINS + 1)[1:-1]))
    return {"kind": "continuous", "edges": edges.tolist()}


def shares(values, spec):
    """Share of the values in each category or bin."""
    values = np.asarray(values, float)
    if spec["kind"] == "discrete":
        counts = np.array([np.sum(values == c) for c in spec["categories"]], float)
    else:
        bins = np.searchsorted(spec["edges"], values, side="right")
        counts = np.bincount(bins, minlength=len(spec["edges"]) + 1).astype(float)
    total = counts.sum()
    return counts / total if total else counts


def psi(expected, actual):
    """Population stability index between two sets of shares."""
    e = np.clip(np.asarray(expected, float), FLOOR, None)
    a = np.clip(np.asarray(actual, float), FLOOR, None)
    return float(np.sum((a - e) * np.log(a / e)))


def columns(features, predictions):
    """The columns the monitor scores: each feature plus the model's predictions."""
    cols = {f: np.asarray(features[f], float) for f in FEATURES}
    cols["prediction"] = np.asarray(predictions, float)
    return cols


def build_reference(cols):
    """Binning and shares of each column in the training data."""
    ref = {}
    for name, values in cols.items():
        spec = describe(values, DOMAINS.get(name))
        spec["expected"] = shares(values, spec).tolist()
        ref[name] = spec
    return ref


def psi_by_column(reference, cols):
    return {name: psi(spec["expected"], shares(cols[name], spec)) for name, spec in reference.items()}


def calibrate(reference, weeks):
    """Threshold per column: the largest PSI that any week of the training period reached."""
    scores = [psi_by_column(reference, cols) for cols in weeks]
    return {name: max(s[name] for s in scores) for name in reference}


def report(reference, thresholds, test_mae, cols, actuals):
    """Drift and error for one week. actuals lines up with cols["prediction"], None where no label came."""
    scores = psi_by_column(reference, cols)
    drifted = [f for f in FEATURES if scores[f] > thresholds[f]]
    pred = cols["prediction"]
    labeled = [(p, a) for p, a in zip(pred, actuals) if a is not None]
    mae = float(np.mean([abs(a - p) for p, a in labeled])) if labeled else None
    ratio = mae / test_mae if mae is not None else None
    return {
        "n_predictions": int(len(pred)),
        "n_labels": len(labeled),
        "mae": mae,
        "error_ratio": ratio,
        "mean_prediction": float(np.mean(pred)),
        "mean_actual": float(np.mean([a for _, a in labeled])) if labeled else None,
        "psi": scores,
        "drift_score": {name: scores[name] / thresholds[name] for name in scores},
        "drifted_features": drifted,
        "drifted_text": ", ".join(drifted),
        "n_drifted": len(drifted),
        "data_drift": bool(drifted),
        "prediction_drift": scores["prediction"] > thresholds["prediction"],
        "error_alert": ratio is not None and ratio > ERROR_RATIO,
    }
