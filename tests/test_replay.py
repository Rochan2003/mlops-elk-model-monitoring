"""The replay's order: every hour is predicted, and its label follows a day later."""

import pandas as pd

from app import data, replay
from app.api import LabelRequest, PredictRequest


def rows(hours):
    df = data.load()
    return df[df.timestamp >= data.SERVE_START].sort_values("timestamp").head(hours)


def test_each_label_comes_a_day_after_its_prediction():
    predicted, latest = set(), None
    for kind, row in replay.schedule(rows(100)):
        if kind == "predict":
            predicted.add(row.timestamp)
            latest = row.timestamp
        else:
            assert row.timestamp in predicted
            at_the_end = len(predicted) == 100
            assert at_the_end or latest - row.timestamp >= pd.Timedelta(hours=24)


def test_every_hour_gets_one_prediction_and_one_label():
    order = list(replay.schedule(rows(200)))

    assert sum(kind == "predict" for kind, _ in order) == 200
    assert sum(kind == "label" for kind, _ in order) == 200


def test_the_full_replay_covers_july_2011_to_december_2012():
    df = data.load()
    served = data.serving_period(df)

    assert len(served) == 13129
    assert served.timestamp.min() == pd.Timestamp("2011-07-01 00:00")
    assert served.timestamp.max() == pd.Timestamp("2012-12-31 23:00")


def test_request_bodies_pass_the_apis_checks():
    row = next(rows(1).itertuples(index=False))

    PredictRequest.model_validate(replay.body("predict", row))
    LabelRequest.model_validate(replay.body("label", row))
