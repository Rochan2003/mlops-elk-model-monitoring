"""The Kibana data views, Lens charts, dashboard and alert rules, defined in code."""

import json

BLUE, GREY, ORANGE = "#2a78d6", "#8a8983", "#d4682a"
TIME_FROM, TIME_TO = "2011-07-01T00:00:00.000Z", "2013-01-01T00:00:00.000Z"


def data_view(id_, index, name, time_field="@timestamp"):
    attributes = {"title": index, "name": name, "allowNoIndex": True}
    if time_field:
        attributes["timeFieldName"] = time_field
    return {"type": "index-pattern", "id": id_, "attributes": attributes, "references": []}


def _lens(id_, title, vis_type, layers, visualization, view):
    return {
        "type": "lens", "id": id_,
        "attributes": {
            "title": title, "description": "", "visualizationType": vis_type,
            "state": {
                "datasourceStates": {"formBased": {"layers": layers}},
                "visualization": visualization,
                "query": {"query": "", "language": "kuery"},
                "filters": [], "adHocDataViews": {}, "internalReferences": [],
            },
        },
        "references": [{"type": "index-pattern", "id": view, "name": f"indexpattern-datasource-layer-{name}"}
                       for name in layers],
    }


def _week(field="@timestamp", interval="1w"):
    return {"label": "Week", "dataType": "date", "operationType": "date_histogram", "sourceField": field,
            "isBucketed": True, "scale": "interval",
            "params": {"interval": interval, "includeEmptyRows": False, "dropPartials": False}}


def _value(field, label, operation="max", params=None):
    return {"label": label, "customLabel": True, "dataType": "number", "operationType": operation,
            "sourceField": field, "isBucketed": False, "scale": "ratio",
            "params": params or {"emptyAsNull": True}}


def metric(id_, title, view, label, kql=""):
    col = _value("___records___", label, "count", {"emptyAsNull": False})
    if kql:
        col["filter"] = {"query": kql, "language": "kuery"}
    layers = {"m": {"columns": {"c": col}, "columnOrder": ["c"], "incompleteColumns": {}, "sampling": 1}}
    return _lens(id_, title, "lnsMetric", layers,
                 {"layerId": "m", "layerType": "data", "metricAccessor": "c"}, view)


def xy(id_, title, view, series, kind="line", reference=None, interval="1w", y_title=""):
    """series: (field, label, color, operation). reference: (value, label) drawn as a dashed line."""
    cols, order = {"x": _week(interval=interval)}, ["x"]
    for i, (field, label, _, op) in enumerate(series):
        cols[f"y{i}"] = _value(field, label, op[0], op[1]) if isinstance(op, tuple) else _value(field, label, op)
        order.append(f"y{i}")
    layers = {"data": {"columns": cols, "columnOrder": order, "incompleteColumns": {}, "sampling": 1}}
    vis_layers = [{
        "layerId": "data", "layerType": "data", "seriesType": kind, "xAccessor": "x",
        "accessors": order[1:],
        "yConfig": [{"forAccessor": f"y{i}", "color": s[2]} for i, s in enumerate(series)],
    }]
    if reference is not None:
        value, label = reference
        ref = {"label": label, "customLabel": True, "dataType": "number", "operationType": "static_value",
               "isStaticValue": True, "isBucketed": False, "scale": "ratio",
               "params": {"value": str(value)}, "references": []}
        layers["ref"] = {"columns": {"r": ref}, "columnOrder": ["r"], "incompleteColumns": {},
                         "linkToLayers": [], "sampling": 1}
        vis_layers.append({"layerId": "ref", "layerType": "referenceLine", "accessors": ["r"],
                           "yConfig": [{"forAccessor": "r", "axisMode": "left", "lineStyle": "dashed",
                                        "lineWidth": 2, "color": GREY, "textVisibility": False}]})
    visualization = {
        "legend": {"isVisible": len(series) > 1, "position": "top", "showSingleSeries": False},
        "valueLabels": "hide", "preferredSeriesType": kind, "fittingFunction": "None",
        "yTitle": y_title, "axisTitlesVisibilitySettings": {"x": False, "yLeft": bool(y_title), "yRight": False},
        "gridlinesVisibilitySettings": {"x": False, "yLeft": True, "yRight": False},
        "layers": vis_layers,
    }
    return _lens(id_, title, "lnsXY", layers, visualization, view)


def table(id_, title, view, kql):
    cols = {
        "w": {"label": "Week", "customLabel": True, "dataType": "string", "operationType": "terms",
              "sourceField": "week", "isBucketed": True, "scale": "ordinal",
              "params": {"size": 100, "orderBy": {"type": "alphabetical", "fallback": True},
                         "orderDirection": "asc", "otherBucket": False, "missingBucket": False}},
        "f": {"label": "Features past their threshold", "customLabel": True, "dataType": "string",
              "operationType": "terms", "sourceField": "drifted_text", "isBucketed": True, "scale": "ordinal",
              "params": {"size": 1, "orderBy": {"type": "alphabetical", "fallback": True},
                         "orderDirection": "asc", "otherBucket": False, "missingBucket": False}},
        "e": _value("error_ratio", "Error vs test", "max",
                    {"emptyAsNull": True, "format": {"id": "number", "params": {"decimals": 2}}}),
    }
    layers = {"t": {"columns": cols, "columnOrder": ["w", "f", "e"], "incompleteColumns": {}, "sampling": 1}}
    visualization = {"layerId": "t", "layerType": "data",
                     "columns": [{"columnId": "w"}, {"columnId": "f"}, {"columnId": "e"}],
                     "paging": {"size": 20, "enabled": True}}
    obj = _lens(id_, title, "lnsDatatable", layers, visualization, view)
    obj["attributes"]["state"]["query"] = {"query": kql, "language": "kuery"}
    return obj


def alerts_search(id_, view):
    source = {"query": {"query": "", "language": "kuery"}, "filter": [],
              "indexRefName": "kibanaSavedObjectMeta.searchSourceJSON.index"}
    return {"type": "search", "id": id_,
            "attributes": {"title": "Alerts", "description": "", "columns": ["@timestamp", "rule", "weeks"],
                           "sort": [["@timestamp", "desc"]],
                           "kibanaSavedObjectMeta": {"searchSourceJSON": json.dumps(source)}},
            "references": [{"name": "kibanaSavedObjectMeta.searchSourceJSON.index", "type": "index-pattern",
                            "id": view}]}


def dashboard(id_, title, description, panels):
    """panels: (object, x, y, w, h). Number tiles hide the panel title, since the tile shows it."""
    rows, refs = [], []
    for i, (obj, x, y, w, h) in enumerate(panels):
        is_tile = obj["attributes"].get("visualizationType") == "lnsMetric"
        rows.append({"type": obj["type"], "gridData": {"x": x, "y": y, "w": w, "h": h, "i": f"p{i}"},
                     "panelIndex": f"p{i}", "embeddableConfig": {"hidePanelTitles": True} if is_tile else {},
                     "panelRefName": f"panel_p{i}"})
        refs.append({"name": f"panel_p{i}", "type": obj["type"], "id": obj["id"]})
    return {"type": "dashboard", "id": id_, "references": refs, "attributes": {
        "title": title, "description": description, "panelsJSON": json.dumps(rows),
        "optionsJSON": json.dumps({"useMargins": True, "syncColors": False, "syncCursor": True,
                                   "syncTooltips": False, "hidePanelTitles": False}),
        "timeRestore": True, "timeFrom": TIME_FROM, "timeTo": TIME_TO,
        "refreshInterval": {"pause": False, "value": 5000},
        "kibanaSavedObjectMeta": {"searchSourceJSON": json.dumps(
            {"query": {"query": "", "language": "kuery"}, "filter": []})},
    }}


# Without a version Kibana runs every migration since 7.x on import, and the old Lens ones fail
# on charts written in today's format. 8.9.0 is the last version before Kibana's newer migration scheme.
VERSIONS = {"index-pattern": "8.0.0", "lens": "8.9.0", "dashboard": "8.9.0", "search": "8.9.0"}


def versioned(obj):
    return {**obj, "typeMigrationVersion": VERSIONS[obj["type"]], "coreMigrationVersion": "8.8.0"}


def saved_objects():
    return [versioned(o) for o in _objects()]


def _objects():
    views = [data_view("dv-monitoring", "monitoring", "Weekly checks"),
             data_view("dv-predictions", "predictions", "Predictions"),
             data_view("dv-labels", "labels", "Labels"),
             data_view("dv-alerts", "alerts", "Alerts", time_field=None)]
    m = "dv-monitoring"
    charts = [
        metric("m-hours", "Hours served", "dv-predictions", "Hours served"),
        metric("m-weeks", "Weeks checked", m, "Weeks checked"),
        metric("m-drift", "Weeks with data drift", m, "Weeks with data drift", "data_drift : true"),
        metric("m-error", "Weeks with error over 2x", m, "Weeks with error over 2x", "error_alert : true"),
        xy("c-error", "Weekly error as a multiple of the test error (alert above the dashed line at 2x)", m,
           [("error_ratio", "Error vs test", BLUE, "max")], reference=(2, "Alert above 2x")),
        xy("c-drift", "Features past their drift threshold", m,
           [("n_drifted", "Features past their threshold", ORANGE, "max")], kind="bar"),
        xy("c-mean", "Mean rentals per hour: predicted and actual", m,
           [("mean_actual", "Actual", GREY, "max"), ("mean_prediction", "Predicted", BLUE, "max")]),
        xy("c-latency", "Prediction latency, 95th percentile (ms)", "dv-predictions",
           [("latency_ms", "p95 latency", BLUE, ("percentile", {"percentile": 95}))], interval="1w"),
        table("t-drift", "Weeks with data drift", m, "data_drift : true"),
        alerts_search("s-alerts", "dv-alerts"),
    ]
    by_id = {c["id"]: c for c in charts}
    board = dashboard("model-monitoring", "Model monitoring",
                      "Bike demand model trained on January to June 2011, served July 2011 to December 2012.", [
                          (by_id["m-hours"], 0, 0, 12, 6), (by_id["m-weeks"], 12, 0, 12, 6),
                          (by_id["m-drift"], 24, 0, 12, 6), (by_id["m-error"], 36, 0, 12, 6),
                          (by_id["c-error"], 0, 6, 48, 12), (by_id["c-drift"], 0, 18, 48, 9),
                          (by_id["c-mean"], 0, 27, 32, 12), (by_id["c-latency"], 32, 27, 16, 12),
                          (by_id["t-drift"], 0, 39, 24, 14), (by_id["s-alerts"], 24, 39, 24, 14)])
    return views + charts + [board]


def rules(index_connector, log_connector):
    """Two Elasticsearch query rules on the weekly checks: data drift, and error over 2x."""
    def rule(name, field, detail):
        weeks = "{{#context.hits}}{{_source.week}} (" + detail + ") {{/context.hits}}"
        return {
            "name": name, "rule_type_id": ".es-query", "consumer": "stackAlerts", "tags": ["monitoring"],
            "schedule": {"interval": "5s"},
            "params": {"searchType": "esQuery", "index": ["monitoring"], "timeField": "checked_at",
                       "esQuery": json.dumps({"query": {"term": {field: True}}}), "size": 100,
                       "threshold": [0], "thresholdComparator": ">", "timeWindowSize": 1,
                       "timeWindowUnit": "m", "excludeHitsFromPreviousRun": True},
            "actions": [
                {"group": "query matched", "id": index_connector,
                 "frequency": {"summary": False, "notify_when": "onActiveAlert", "throttle": None},
                 "params": {"documents": [{"rule": "{{rule.name}}", "weeks": weeks}]}},
                {"group": "query matched", "id": log_connector,
                 "frequency": {"summary": False, "notify_when": "onActiveAlert", "throttle": None},
                 "params": {"level": "warn", "message": "{{rule.name}}: " + weeks}},
            ],
        }
    return [rule("Data drift", "data_drift", "{{_source.drifted_text}}"),
            rule("Model error over 2x", "error_alert", "{{_source.error_text}}")]
