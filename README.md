# Monitoring a Served Model with the ELK Stack

IE 7374 MLOps, Lab Assignment 6

Based on the [ELK lab](https://github.com/raminmohammadi/MLOps/tree/main/Labs/ELK_Labs/ELK_Docker)
from the course repo, with the changes listed below.

A bike demand model served behind an API, with every prediction and every label
logged as a JSON line, shipped by Logstash into Elasticsearch, checked each week
for data drift, prediction drift and error, and shown in Kibana with two alert
rules. Eighteen months of real hourly data are replayed through the API in about
two minutes, so the model can be watched getting worse.

## How it fits together

```
replay --> api (FastAPI) --> predictions.log, labels.log     one JSON object per line
                                       |
                                   logstash                  request id becomes the document id
                                       |
                        elasticsearch: predictions, labels
                                       |
                                    monitor                  scores each week once its labels are in
                                       |
                           elasticsearch: monitoring
                                       |
                    kibana: dashboard, 2 alert rules --> alerts index, Kibana server log
```

| Service | What it does |
|---|---|
| `api` | Serves the model and logs each prediction and each label as one JSON line |
| `logstash` | Tails both log files and indexes every line into `predictions` or `labels` |
| `elasticsearch` | Holds the predictions, labels, weekly checks and alerts |
| `monitor` | Scores each week once its last label is in, and writes the result to `monitoring` |
| `kibana` | The dashboard and the two alert rules |
| `setup` | Creates the indices, imports the dashboard and creates the rules, then exits |
| `replay` | Sends July 2011 to December 2012 through the API, each label a day after its prediction |

The app services all run from one image, which trains the model while it is built.

## The data and the model

The [UCI Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)
dataset: 17,379 hours of bike rentals in Washington D.C. over 2011 and 2012, with
the weather and calendar for each hour (Fanaee-T and Gama, 2013,
doi:10.1007/s13748-013-0040-3, CC BY 4.0).

| | Period | Hours |
|---|---|---|
| Training | January to June 2011 | 3,400 train, 850 test |
| Served | July 2011 to December 2012 | 13,129 |

The model is a `HistGradientBoostingRegressor` with Poisson loss on nine features:
hour, weekday, working day, holiday, weather type, temperature, feels-like
temperature, humidity and wind speed. Its test MAE is 19.9 bikes an hour.

## What the monitor checks

Every week, Monday to Sunday, with at least 120 of its 168 hours:

| Check | Measure | Fires when |
|---|---|---|
| Data drift | PSI of each feature against the training data: deciles for the continuous features, one bin per allowed value for the discrete ones | any feature is above its threshold |
| Prediction drift | PSI of the week's predictions against the model's predictions on the training data | it is above its threshold |
| Error | MAE over the week, from the labels that arrive a day after each prediction | it is more than 2x the test MAE |

Each PSI threshold is the largest value any of the 25 training weeks reached, so
the weeks the model was trained on never fire:

| hr | weekday | workingday | holiday | weathersit | temp | atemp | hum | windspeed | prediction |
|---|---|---|---|---|---|---|---|---|---|
| 0.032 | 0.105 | 0.089 | 0.280 | 0.792 | 5.686 | 5.660 | 2.304 | 1.006 | 1.623 |

## Results

![Weekly error and the weeks each check fired](evidence/weekly-error-and-drift.png)

| Check | Weeks it fired (of 78) | Weeks over 2x it caught (of 64) | Weeks it fired with the error under 2x |
|---|---|---|---|
| Error over 2x the test MAE | 64 | 64 | 0 |
| Data drift, calibrated thresholds | 18 | 11 | 7 |
| Prediction drift, calibrated threshold | 0 | 0 | 0 |
| Data drift, PSI over 0.2 on any feature | 78 | 64 | 14 |

The usual rule of thumb, PSI over 0.2, fires every week, and it also fires on
all 25 training weeks. One week of weather is always narrow next to six months
of it: the temperature PSI reached 5.7 inside the training period. With the
calibrated thresholds, data drift fires in 18 weeks instead of 78.

One of those 18 points at a problem in the data rather than the weather: weekday
drift in the week of 29 October 2012, which is missing 36 hours from the Monday
and Tuesday. The dataset's readme links 30 October 2012 to Hurricane Sandy.

The live run through the stack and `scripts/evaluate.py`, which runs the same
checks straight on the CSV, agree on every week: the same drifted features, the
same drift and error flags, and every number within 4e-15.

## The thing I did not expect

The drift checks stayed quiet while the model got worse. The weekly error went
from 1.5x the test MAE in the first week to 7.6x at its worst, but prediction
drift never fired and data drift fired in only 11 of the 64 weeks over 2x. Data
drift followed the weather instead:

| Summer | Weeks with temp or atemp drift | Error in those weeks |
|---|---|---|
| 2011, 4 July to 8 August | 6 of 6 | 1.1x to 1.5x |
| 2012, 2 July to 6 August | 6 of 6 | 3.9x to 5.2x |

The same hot weeks fire in both years. In 2012 they count as catches only
because the error was already high.

What changed was demand. The same week a year apart:

| Week of | Predicted per hour | Actual per hour | Error | Features drifted |
|---|---|---|---|---|
| 10 October 2011 | 167 | 172 | 1.9x | none |
| 8 October 2012 | 136 | 287 | 7.6x | none |

From July to December the average went from 162 rentals an hour in 2011 to 255 in
2012, while the model's average prediction stayed at 147 and 150. More people
were using the bikes in the same weather, so there was nothing for the input
checks to see. Only the labels showed it.

This is the argument for logging the labels next to the predictions. Drift
checks need no labels, which makes them cheap, but they can only see the inputs.
When the inputs stay the same and the world around them changes, only the error
shows it.

## Prerequisites

| Requirement | Version used |
|---|---|
| Docker Desktop, or Docker Engine with Compose | Docker 29.5.2, Compose 5.1.4 |
| Memory for Docker | about 3 GB while the stack runs |
| Disk | about 6.5 GB for the images |
| Python | 3.12, for the tests and the scripts |

No cloud account and no credentials are needed. Everything runs on localhost.

## Setup

```bash
git clone <this-repo-url>
cd mlops-elk-model-monitoring

python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

The virtual environment is only for the tests and the scripts. The stack itself
only needs Docker.

## Running it

```bash
# Elasticsearch, Kibana, setup, the API and the monitor
docker compose up --build --wait api monitor

# Logstash, then 13,129 hours through the API at 100 a second
docker compose run --rm replay
```

The first run downloads the Elastic images, which takes a few minutes. After
that, open the dashboard at
[localhost:5601/app/dashboards#/view/model-monitoring](http://localhost:5601/app/dashboards#/view/model-monitoring).
The monitor checks the last week a few seconds after the replay ends.

To stop everything and delete the data:

```bash
docker compose down -v
```

## What a successful run looks like

The model trains while the image builds. The build output, saved in
`evidence/logs/compose-up.log`, includes:

```
[train] 3400 training hours, test MAE 19.9 bikes an hour
[train] drift thresholds from 25 weeks of January to June 2011, model 299b3ccb1341
```

`docker compose logs --no-log-prefix setup` prints these lines twice, because
setup runs twice (see below):

```
[setup] indices ready: predictions, labels, monitoring, alerts
[setup] imported 15 Kibana objects, including the Model monitoring dashboard
[setup] alert rules: Data drift, Model error over 2x
```

The replay:

```
[replay] 2011-07: 744 hours sent
...
[replay] 2012-12: 742 hours sent
[replay] sent 13129 predictions and 13129 labels in 131.3 s
```

`docker compose logs --no-log-prefix monitor`:

```
[monitor] week of 2011-06-27: 72 hours, too few to check
[monitor] week of 2011-07-04: error 1.53x the test error, drift in temp, atemp
...
[monitor] week of 2012-12-24: error 1.33x the test error, no data drift
```

`python scripts/export_evidence.py` waits for the last week and its alerts, then
saves what the stack wrote:

```
[export] 78 weeks checked from 13129 predictions and 13129 labels
[export] Data drift: 8 alerts listing all 18 flagged weeks
[export] Model error over 2x: 23 alerts listing all 64 flagged weeks
[export] wrote evidence/live-monitoring.json, evidence/alerts.json and evidence/stack.json
```

Five things should be true afterwards:

- `predictions` and `labels` hold 13,129 documents each, one per hour
- `monitoring` holds 78 weeks, 18 with data drift and 64 with the error over 2x
- every one of those weeks is listed by its rule, in the `alerts` index and in Kibana's server log
- the dashboard looks like the screenshot below
- `pytest -v` passes all 45 tests

The number of alert documents changes between runs (31 in the committed run),
because each rule runs every 5 seconds and one alert lists every week checked
since its last run. The weeks covered do not change.

## The dashboard

![The Model monitoring dashboard](evidence/screenshots/dashboard.png)

The data views, charts and dashboard are defined in `app/kibana.py` and imported
by setup, so every `docker compose up` gives the same dashboard. Its time range is
July 2011 to December 2012, because each document's time is the hour it is
about, not the moment the replay sent it.

## The alert rules

| Rule | Query on `monitoring` | Actions |
|---|---|---|
| Data drift | `data_drift: true` | a document in the `alerts` index and a warning in the Kibana server log |
| Model error over 2x | `error_alert: true` | the same |

Both are Elasticsearch query rules that run every 5 seconds and only report
weeks that are new since their last run. Each alert lists the weeks with their
detail, for example `2012-07-23 (weathersit, temp, atemp)` or `2012-10-08 (7.6x)`.

![The Data drift rule](evidence/screenshots/rule-data-drift.png)

![The alerts in Discover](evidence/screenshots/alerts-in-discover.png)

## Sending your own requests

```bash
curl -s localhost:8000/health
```

```json
{"status":"ok","model_version":"299b3ccb1341","test_mae":19.898534034198}
```

A real hour from October 2012:

```bash
curl -s -X POST localhost:8000/predict -H 'content-type: application/json' -d '{
  "request_id": "bike-2012-10-09T08", "timestamp": "2012-10-09T08:00:00Z",
  "features": {"hr": 8, "weekday": 2, "workingday": 1, "holiday": 0, "weathersit": 2,
               "temp": 0.42, "atemp": 0.4242, "hum": 0.8, "windspeed": 0.194}}'
```

```json
{"request_id":"bike-2012-10-09T08","prediction":274.78486616633694,"model_version":"299b3ccb1341"}
```

Its label, which the replay sends a day later:

```bash
curl -s -X POST localhost:8000/labels -H 'content-type: application/json' -d '{
  "request_id": "bike-2012-10-09T08", "timestamp": "2012-10-09T08:00:00Z", "actual": 713}'
```

713 bikes were rented in that hour, against 275 predicted. Invalid requests get a
422 and are not logged, for example `"hr": 24`, `"temp": 1.5`, `"hr": "8"` or an
extra feature.

## Checking the results without the stack

```bash
python scripts/evaluate.py
python scripts/report.py
```

```
[evaluate] 78 weeks served, test MAE 19.9
[evaluate] error more than doubled in 64 weeks
[evaluate] data_drift: 18 alarms, caught 11, missed 53, false 7
[evaluate] prediction_drift: 0 alarms, caught 0, missed 64, false 0
[evaluate] PSI > 0.2 on any feature: 78 of 78 served weeks, 25 of 25 training weeks
[report] wrote evidence/weekly-error-and-drift.png
```

`evaluate.py` trains the model the same way the image does and runs the
monitor's checks from `app/drift.py` over every week of the CSV.

## Running the tests

```bash
pytest -m "not stack" -v     # 40 tests, no stack needed
pytest -v                    # all 45, with the stack up and the replay finished
```

They cover the PSI maths and the thresholds, the API's input checks and what it
logs, the replay order, the committed evidence (re-running the whole evaluation,
the live run against it, every flagged week alerted), the compose file (ports on
localhost only, locked down containers, the app image never pulled, pinned
images), and with the stack up,
what Logstash indexed, the monitor's weeks, the rules and the dashboard. The
stack tests expect exactly the replayed hours, so run them before sending
requests of your own. Warnings count as failures.

## CI

`.github/workflows/ci.yml` runs two jobs on every push to main. The first runs the 40
tests that need no stack, which includes re-running the evaluation and comparing
it with the committed `evidence/evaluation.json`. The second starts the whole
stack on the runner, replays the 18 months, waits until every week is checked and
alerted, runs all 45 tests on that run's results, and uploads the compose logs
and the exported files. Building the image for x86 gives the same model file as
on my arm64 Mac (`299b3ccb1341`), so CI checks the same model.

## Evidence

| File | What it is |
|---|---|
| `evidence/weekly-error-and-drift.png` | The chart above, drawn by `scripts/report.py` |
| `evidence/evaluation.json` | All 78 weekly checks, computed without the stack by `scripts/evaluate.py` |
| `evidence/live-monitoring.json` | The 78 weekly checks the live monitor wrote to Elasticsearch |
| `evidence/alerts.json` | The 31 alert documents the two rules wrote |
| `evidence/stack.json` | Document counts, the rules with their last result, and the dashboard |
| `evidence/logs/compose-up.log` | Building the image, training included, and starting the stack (36 s) |
| `evidence/logs/replay.log` | The replay month by month (147 s, Logstash starting included) |
| `evidence/logs/setup.log` | Setup's output, from both of its runs |
| `evidence/logs/monitor.log` | The monitor's line for every week |
| `evidence/logs/export.log` | The export summary |
| `evidence/logs/kibana-server-log-alerts.log` | The 31 alerts as Kibana logged them |
| `evidence/test-run.txt` | All 45 tests passing against the live stack |
| `evidence/screenshots/` | The dashboard, the Data drift rule, and the alerts in Discover |

## What I changed from the original lab

The original runs Elasticsearch, Logstash, Kibana and Metricbeat 7.16.2, with two
scripts that write text logs for Logstash to parse with grok: one retrains a
logistic regression on Iris every two minutes and logs its metrics, the other
adds drift to batches of synthetic data and logs where it added it.

| Change | What it does |
|---|---|
| **A served model** | A FastAPI service with strict input checks, so what gets monitored is prediction traffic. Invalid requests get a 422 and are never logged |
| **Real data over time** | 18 months of hourly bike rentals replayed in order, each label arriving a day after its prediction |
| **Drift measured with PSI** | Per feature and on the predictions, against the training data, with thresholds calibrated on the 25 training weeks |
| **Error from delayed labels** | Weekly MAE against the test MAE, the check that caught the decay |
| **JSON lines instead of grok** | Logstash reads the API's logs with the json codec and uses the request id as the document id, so a line read twice is stored once |
| **Kibana from code** | The data views, Lens charts, dashboard and rules are created by a setup container |
| **Alerting** | Two rules writing to an alerts index and the Kibana server log |
| **Elastic 9.5.7** | Images pinned by digest, ports bound to localhost, app containers read only with no Linux capabilities |
| **Tests and CI** | 45 tests, with CI running the full stack and the replay on every push to main |
| **Committed evidence** | Logs, exported results, screenshots and the chart |

## Things that caught me out

**Kibana 9 would not import my Lens charts without a migration version.** Without
`typeMigrationVersion` on each saved object, Kibana treats it as the oldest
format and runs every Lens migration on it. The import failed with a 500, and
Kibana's log showed `Cannot read properties of undefined (reading 'layers')` from
inside those migrations. Marking the Lens, dashboard and search objects as 8.9.0,
so only the later migrations run, fixed it.

**Kibana's settings API is closed to outside clients in version 9.** Setting the
time zone and the first day of the week through `/api/kibana/settings` returned a
400, so both are set with `uiSettings.overrides` in `kibana.yml`. The monitor's
weeks run Monday to Sunday in UTC, and Kibana has to bucket them the same way.

**Setup runs twice.** `docker compose run --rm replay` starts Logstash, Logstash
depends on setup finishing, and compose runs the finished setup container again.
It is safe to repeat: indices are only created if missing, the Kibana objects are
overwritten and the two rules are replaced. `evidence/logs/setup.log` shows both
runs.

**Compose tried to pull my own image from Docker Hub.** setup, monitor and replay
run the image the api service builds. On a machine where it had not been built
yet, compose tried to pull it first, printed two `pull access denied` errors, then
built it and carried on. My own runs never showed this, because the image was
already there. `pull_policy: never` on those three services stops it, and
`tests/test_compose.py` checks for it.

**The model version depended on the number of CPU threads.** The version is a
hash of `model.joblib`, and training on several threads gave a different file
depending on the thread count, even though every prediction was the same.
`OMP_NUM_THREADS=1` in the Dockerfile, `evaluate.py` and the tests gives the same
file every time, on arm64 and on x86.

## Layout

```
app/api.py                    the API: /predict, /labels, /health, JSON line logs
app/data.py                   the dataset, the features, training and serving periods
app/drift.py                  PSI, the reference, the thresholds and the weekly report
app/train.py                  trains the model and writes the reference (run in the image build)
app/replay.py                 sends July 2011 to December 2012 through the API
app/monitor.py                checks each finished week and writes it to Elasticsearch
app/kibana.py                 data views, Lens charts, the dashboard and the alert rules
app/setup.py                  creates the indices, imports the Kibana objects, creates the rules
elk/                          Kibana and Logstash config and the Logstash pipeline
scripts/evaluate.py           the same weekly checks without the stack
scripts/export_evidence.py    waits for the monitor and the alerts, saves their output
scripts/report.py             draws the chart
tests/                        45 tests
data/hour.csv                 UCI Bike Sharing, hourly
evidence/                     committed output, logs and screenshots
docker-compose.yml            the stack
Dockerfile                    the app image, which trains the model while it builds
```

## Limitations

- Elasticsearch runs as a single node with security off, bound to localhost. Fine
  on a laptop, not for anything shared
- The replay squeezes 18 months into about two minutes, so "a day later" for the
  labels is in event time, not wall clock time
- Alerts go to an index and the Kibana server log. Email, Slack and webhook
  connectors need a paid Elastic license
- Nothing retrains the model when the error alert fires. That is where a
  retraining pipeline like the one in my first lab would hook in
- The model and its reference only cover January to June, so every summer week is
  outside what the model saw and fires data drift whether or not the error moves
- The log files are never rotated
- No host or container metrics, which the original collected with Metricbeat
