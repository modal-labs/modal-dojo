"""Send dashboard reports through a Modal Function instead of over HTTP.

A status URL of the form
``modal-function://<environment>/<app>/<function>/api/framework-status`` names a
deployed Modal Function that relays reports to the dashboard. Reporters reach it
with Modal's own authentication, so a training workload needs no network route
to the dashboard, and the relay can be the only sender that the dashboard's
ingress admits (for example, a Function with a fixed-egress ``modal.Proxy``).

The relay Function takes ``(route, body, authorization, timeout)``: the path
under the status URL (``/api/framework-status``, ``/api/training-rollouts``,
...), the JSON body, the ``Authorization`` header value, and the seconds the
reporter allows for the request, which the relay should apply to its own request
so that it stops working on a report when a direct POST would have. It returns
the HTTP status that the dashboard answered.
"""

from __future__ import annotations

import threading
import time
from typing import Any
from urllib.error import HTTPError, URLError

RELAY_URL_SCHEME = "modal-function://"

_FUNCTIONS: dict[tuple[str, str, str], Any] = {}
_FUNCTIONS_LOCK = threading.Lock()


def is_relay_url(url: str) -> bool:
    """Whether ``url`` names a relay Function instead of an HTTP endpoint."""
    return url.startswith(RELAY_URL_SCHEME)


def parse_relay_url(url: str) -> tuple[str, str, str, str]:
    """Split a relay URL into ``(environment, app, function, route)``."""
    parts = url[len(RELAY_URL_SCHEME) :].split("/", 3)
    if not is_relay_url(url) or len(parts) != 4 or not all(parts):
        raise URLError(
            f"expected {RELAY_URL_SCHEME}<environment>/<app>/<function>/<route>, got {url!r}"
        )
    environment, app, function, route = parts
    return environment, app, function, "/" + route


def _relay_function(environment: str, app: str, function: str) -> Any:
    key = (environment, app, function)
    with _FUNCTIONS_LOCK:
        if key not in _FUNCTIONS:
            import modal

            _FUNCTIONS[key] = modal.Function.from_name(
                app, function, environment_name=environment
            )
        return _FUNCTIONS[key]


def post_through_relay(
    url: str, body: bytes, authorization: str, timeout: float
) -> None:
    """Deliver one report through the relay Function that ``url`` names.

    Fails the way an HTTP POST does: ``HTTPError`` when the dashboard answers
    outside 2xx, ``URLError`` for anything else, including no answer within
    ``timeout`` seconds. The relay may still deliver a report after the wait
    ends, as a dashboard may still process a request whose client gave up.
    """
    deadline = time.monotonic() + timeout
    try:
        environment, app, function, route = parse_relay_url(url)
        call = _relay_function(environment, app, function).spawn(
            route, body, authorization, timeout
        )
        status = call.get(timeout=max(0.0, deadline - time.monotonic()))
    except URLError:
        raise
    except Exception as exc:
        raise URLError(f"relay call failed: {type(exc).__name__}: {exc}") from exc
    if not isinstance(status, int):
        raise URLError(f"relay returned {status!r} instead of an HTTP status")
    if not 200 <= status < 300:
        raise HTTPError(url, status, "relay reported a failed delivery", {}, None)  # type: ignore[arg-type]
