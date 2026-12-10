"""Reports go through a relay Function when the status URL names one.

A workload whose dashboard ingress admits only one sender sets
``MODAL_DOJO_FRAMEWORK_STATUS_URL`` to
``modal-function://<environment>/<app>/<function>/api/framework-status``. Both
report senders must then call that Function, never open an HTTP connection, and
fail the way an HTTP POST fails.
"""

from __future__ import annotations

import json
from urllib.error import HTTPError, URLError

import pytest

from modal_dojo.common import report_relay, reporting, status_reporter

RELAY = "modal-function://main/dashboard-relay/relay"


class _Relay:
    def __init__(self, result):
        self.result = result
        self.calls = []
        self.timeouts = []

    def spawn(self, route, body, authorization, timeout):
        self.calls.append((route, json.loads(body), authorization, timeout))
        return self

    def get(self, timeout):
        self.timeouts.append(timeout)
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


@pytest.fixture
def relay(monkeypatch):
    def install(result):
        fake = _Relay(result)
        lookups = []

        def lookup(environment, app, function):
            lookups.append((environment, app, function))
            return fake

        monkeypatch.setattr(report_relay, "_relay_function", lookup)
        fake.lookups = lookups
        return fake

    def no_http(*_args, **_kwargs):
        raise AssertionError("a relay URL must not open an HTTP connection")

    monkeypatch.setattr(status_reporter, "urlopen", no_http)
    monkeypatch.setattr(reporting, "urlopen", no_http)
    monkeypatch.delenv("MODAL_KEY", raising=False)
    monkeypatch.delenv("MODAL_SECRET", raising=False)
    return install


def test_both_senders_call_the_relay_with_route_body_and_bearer(relay, monkeypatch):
    fake = relay(200)
    status_reporter.post_item(
        {
            "_url": f"{RELAY}/api/framework-status",
            "_timeout": 2,
            "_token": "run-token",
            "training_run_id": "run-1",
            "phase": "training",
        }
    )
    monkeypatch.setenv("MODAL_DOJO_FRAMEWORK_STATUS_TOKEN", "run-token")
    delivered = reporting._post(
        {
            "_url": f"{RELAY}/api/training-rollouts",
            "_timeout": 30,
            "training_run_id": "run-1",
        }
    )

    assert delivered is True
    assert fake.lookups == [("main", "dashboard-relay", "relay")] * 2
    assert fake.calls == [
        (
            "/api/framework-status",
            {"training_run_id": "run-1", "phase": "training"},
            "Bearer run-token",
            2.0,
        ),
        (
            "/api/training-rollouts",
            {"training_run_id": "run-1"},
            "Bearer run-token",
            30.0,
        ),
    ]
    assert 0 < fake.timeouts[0] <= 2 and 2 < fake.timeouts[1] <= 30


@pytest.mark.parametrize(
    ("result", "error", "status"),
    [
        (401, HTTPError, 401),
        (500, HTTPError, 500),
        (TimeoutError(), URLError, None),
        (RuntimeError("function not found"), URLError, None),
        (None, URLError, None),
    ],
)
def test_a_failed_delivery_fails_like_an_http_post(relay, result, error, status):
    relay(result)
    url = f"{RELAY}/api/framework-status"

    with pytest.raises(error) as raised:
        report_relay.post_through_relay(url, b"{}", "Bearer run-token", 1.0)
    assert getattr(raised.value, "code", None) == status

    # The senders swallow the failure: a lost report never stops training.
    status_reporter.post_item({"_url": url, "_timeout": 1, "_token": "run-token"})
    assert reporting._post({"_url": url, "_timeout": 1}) is False


@pytest.mark.parametrize(
    "url",
    [
        "modal-function://main/dashboard-relay/api",
        "modal-function://main//relay/api/framework-status",
        "modal-function://",
    ],
)
def test_a_malformed_relay_url_is_rejected_before_any_lookup(relay, url):
    fake = relay(200)

    with pytest.raises(URLError):
        report_relay.post_through_relay(url, b"{}", "", 1.0)
    assert fake.lookups == []
