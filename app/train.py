"""Trains the demand model on January to June 2011 and saves it with the monitor's reference.

Usage: python -m app.train --out model
"""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from app import data, drift

SEED = 42


def fit(df):
    """The model, plus the training period split into training and test hours."""
    period = data.training_period(df)
    train, test = train_test_split(period, test_size=0.2, random_state=SEED)
    model = HistGradientBoostingRegressor(loss="poisson", random_state=SEED)
    model.fit(train[data.FEATURES], train.cnt)
    return model, period, train, test


def build(df):
    """Trains the model and works out the reference and thresholds the monitor compares against."""
    model, period, train, test = fit(df)
    test_mae = float(mean_absolute_error(test.cnt, model.predict(test[data.FEATURES])))
    reference = drift.build_reference(drift.columns(train, model.predict(train[data.FEATURES])))
    weeks = [drift.columns(rows, model.predict(rows[data.FEATURES]))
             for _, rows in data.weekly(period, drift.MIN_HOURS)]
    return model, {
        "test_mae": test_mae,
        "train_hours": len(train),
        "test_hours": len(test),
        "calibration_weeks": len(weeks),
        "reference": reference,
        "thresholds": drift.calibrate(reference, weeks),
    }


def main(out):
    model, info = build(data.load())
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")
    info["model_version"] = hashlib.sha256((out / "model.joblib").read_bytes()).hexdigest()[:12]
    (out / "reference.json").write_text(json.dumps(info, indent=1) + "\n")
    print(f"[train] {info['train_hours']} training hours, test MAE {info['test_mae']:.1f} bikes an hour")
    print(f"[train] drift thresholds from {info['calibration_weeks']} weeks of January to June 2011, "
          f"model {info['model_version']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("model"))
    main(parser.parse_args().out)
