"""The drift and error checks the monitor runs each week."""

import math

import pytest

from app import data, drift, train


@pytest.fixture(scope="module")
def built():
    df = data.load()
    model, info = train.build(df)
    return df, model, info


def week_columns(model, rows):
    return drift.columns(rows, model.predict(rows[data.FEATURES]))


def flat_week(predictions):
    """Columns for a made-up week: the same valid hour repeated, with the given predictions."""
    hour = {"hr": 8, "weekday": 2, "workingday": 1, "holiday": 0, "weathersit": 1,
            "temp": 0.5, "atemp": 0.5, "hum": 0.5, "windspeed": 0.2}
    n = len(predictions)
    return drift.columns({f: [v] * n for f, v in hour.items()}, predictions)


def test_psi_is_zero_for_the_same_shares():
    assert drift.psi([0.2, 0.3, 0.5], [0.2, 0.3, 0.5]) == 0


def test_psi_matches_a_hand_calculation():
    expected = (0.25 - 0.5) * math.log(0.25 / 0.5) + (0.75 - 0.5) * math.log(0.75 / 0.5)

    assert drift.psi([0.5, 0.5], [0.25, 0.75]) == pytest.approx(expected)


def test_an_empty_bin_keeps_psi_finite():
    assert math.isfinite(drift.psi([0.5, 0.5], [0.0, 1.0]))


def test_values_on_an_edge_go_in_the_upper_bin():
    spec = {"kind": "continuous", "edges": [1.0, 2.0]}

    assert drift.shares([0.5, 1.0, 2.0, 3.0], spec).tolist() == [0.25, 0.25, 0.5]


def test_discrete_features_are_split_by_their_allowed_values():
    spec = drift.describe([1, 1, 2], data.DOMAINS["weathersit"])

    assert drift.shares([1, 1, 2, 4], spec).tolist() == [0.5, 0.25, 0.0, 0.25]


def test_no_training_week_passes_its_own_threshold(built):
    """Thresholds are the largest PSI seen in training, so the training weeks never alarm."""
    df, model, info = built
    weeks = list(data.weekly(data.training_period(df), drift.MIN_HOURS))
    for _, rows in weeks:
        r = drift.report(info["reference"], info["thresholds"], info["test_mae"],
                         week_columns(model, rows), rows.cnt.tolist())
        assert not r["data_drift"] and not r["prediction_drift"]
    assert len(weeks) == info["calibration_weeks"] == 25


def test_every_threshold_was_reached_by_some_training_week(built):
    df, model, info = built
    scores = [drift.psi_by_column(info["reference"], week_columns(model, rows))
              for _, rows in data.weekly(data.training_period(df), drift.MIN_HOURS)]
    for name, threshold in info["thresholds"].items():
        assert max(s[name] for s in scores) == threshold


def test_error_only_counts_hours_with_a_label(built):
    _, _, info = built
    cols = flat_week([10.0, 20.0, 30.0, 40.0])
    r = drift.report(info["reference"], info["thresholds"], 10.0, cols, [12, None, 27, None])

    assert r["n_predictions"] == 4 and r["n_labels"] == 2
    assert r["mae"] == pytest.approx(2.5)
    assert r["error_ratio"] == pytest.approx(0.25)
    assert not r["error_alert"]


def test_error_alert_is_above_twice_the_test_error(built):
    _, _, info = built
    cols = flat_week([0.0, 0.0])

    assert drift.report(info["reference"], info["thresholds"], 10.0, cols, [21, 21])["error_alert"]
    assert not drift.report(info["reference"], info["thresholds"], 10.0, cols, [20, 20])["error_alert"]


def test_a_week_without_labels_has_no_error(built):
    _, _, info = built
    cols = flat_week([1.0, 2.0])
    r = drift.report(info["reference"], info["thresholds"], 10.0, cols, [None, None])

    assert r["mae"] is None and r["error_ratio"] is None and not r["error_alert"]
