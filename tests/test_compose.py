"""The compose file: Elasticsearch runs without security, so nothing may be reachable from outside this
machine, and the app containers run locked down.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(shutil.which("docker") is None, reason="needs the docker CLI")

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def services():
    out = subprocess.run(["docker", "compose", "--profile", "replay", "config", "--format", "json"],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return json.loads(out)["services"]


def test_ports_are_only_published_on_localhost(services):
    published = [(name, p["host_ip"]) for name, s in services.items() for p in s.get("ports", [])]

    assert sorted(name for name, _ in published) == ["api", "elasticsearch", "kibana"]
    assert {ip for _, ip in published} == {"127.0.0.1"}


def test_app_containers_are_locked_down(services):
    app = [name for name, s in services.items() if s["image"] == "monitoring-app:latest"]

    assert sorted(app) == ["api", "monitor", "replay", "setup"]
    for name in app:
        s = services[name]
        assert s["read_only"] and s["cap_drop"] == ["ALL"], name
        assert "no-new-privileges:true" in s["security_opt"], name


def test_the_app_image_is_built_by_the_api_and_never_pulled(services):
    assert "build" in services["api"]
    for name in ("setup", "monitor", "replay"):
        assert "build" not in services[name] and services[name]["pull_policy"] == "never", name


def test_elastic_images_are_pinned_by_digest(services):
    for name in ("elasticsearch", "kibana", "logstash"):
        assert ":9.5.7@sha256:" in services[name]["image"], name
