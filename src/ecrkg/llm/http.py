"""HTTP POST with bounded retries for the extractor and generator endpoints.

Engineering only (not part of the method): a request that fails with a
connection error, a timeout, HTTP 429 or HTTP 5xx is retried up to
``max_retries`` times with exponential back-off (``backoff_s * 2**attempt``).
Any other HTTP error is raised immediately. The request body is identical on
every attempt.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional

import requests

RETRY_STATUS = frozenset({429, 500, 502, 503, 504})


def post_json(
    url: str,
    body: Dict[str, Any],
    headers: Optional[Dict[str, str]] = None,
    timeout: Optional[float] = None,
    max_retries: int = 3,
    backoff_s: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
    post: Optional[Callable[..., Any]] = None,
) -> Any:
    """POST ``body`` as JSON and return the decoded JSON response."""
    post = post or requests.post
    attempt = 0
    while True:
        try:
            r = post(url, json=body, headers=headers, timeout=timeout)
            if r.status_code in RETRY_STATUS and attempt < max_retries:
                raise _Retryable(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r.json()
        except (_Retryable, requests.ConnectionError, requests.Timeout):
            if attempt >= max_retries:
                raise
            sleep(backoff_s * (2**attempt))
            attempt += 1


class _Retryable(Exception):
    pass
