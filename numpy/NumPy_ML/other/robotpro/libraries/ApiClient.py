"""HTTP API keywords built on requests.

- Named sessions with a base URL, a default timeout and retries with exponential backoff
  (on 429 and 5xx, idempotent methods only, honouring Retry-After).
- Bearer tokens per session.
- Every request and response goes to log.html as pretty JSON, with secrets masked.
- Status checks accept exact codes, classes and lists: 200, 2xx, "200,201", any.
- JSON schema validation against data/api/schemas, and response-time checks.
"""

from __future__ import annotations

import contextlib
import json
from functools import cache
from pathlib import Path
from typing import Any

import requests
from jsonschema import Draft202012Validator
from requests.adapters import HTTPAdapter
from robot.api import logger
from robot.api.deco import keyword, library
from urllib3.util.retry import Retry

SCHEMA_DIR = Path(__file__).resolve().parent.parent / "data" / "api" / "schemas"
SECRET_FIELDS = {"authorization", "cookie", "set-cookie", "password", "token", "accesstoken", "refreshtoken"}
MASK = "***"
MAX_BODY_CHARS = 5000
RETRY_STATUSES = (429, 500, 502, 503, 504)


@cache
def _validator(schema_name: str) -> Draft202012Validator:
    schema = json.loads((SCHEMA_DIR / schema_name).read_text(encoding="utf-8"))
    return Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER)


def _mask(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: MASK if str(key).lower() in SECRET_FIELDS else _mask(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_mask(item) for item in value]
    return value


def _format_body(raw: bytes | str | None) -> str:
    if not raw:
        return "(no body)"
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
    with contextlib.suppress(ValueError):  # not JSON: log it as it is
        text = json.dumps(_mask(json.loads(text)), indent=2, ensure_ascii=False)
    if len(text) > MAX_BODY_CHARS:
        return f"{text[:MAX_BODY_CHARS]}\n... ({len(text) - MAX_BODY_CHARS} more characters)"
    return text


def _status_matches(status: int, expected: str) -> bool:
    for part in str(expected).replace(" ", "").lower().split(","):
        if part in ("any", str(status)) or (part.endswith("xx") and part[0] == str(status)[0]):
            return True
    return False


@library(scope="SUITE")
class ApiClient:
    """Sessions live for one suite, so one suite's token never leaks into another."""

    def __init__(self):
        self._sessions: dict[str, requests.Session] = {}
        self._settings: dict[str, dict] = {}
        self._current: str | None = None

    @keyword
    def create_api_session(
        self,
        alias: str,
        base_url: str,
        timeout: float = 10,
        retries: int = 3,
        backoff_factor: float = 0.5,
        verify_tls: bool = True,
    ):
        """Creates a session and makes it the current one.

        POST and PATCH are never retried, because repeating them could create duplicates.
        """
        retry = Retry(
            total=retries,
            backoff_factor=backoff_factor,
            status_forcelist=RETRY_STATUSES,
            raise_on_status=False,
            respect_retry_after_header=True,
        )
        adapter = HTTPAdapter(max_retries=retry)
        session = requests.Session()
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        session.headers.update({"Accept": "application/json", "User-Agent": "robotpro-tests/1.0"})
        session.verify = verify_tls
        self._sessions[alias] = session
        self._settings[alias] = {"base_url": base_url.rstrip("/"), "timeout": timeout}
        self._current = alias
        logger.info(f"API session '{alias}': {base_url} (timeout {timeout}s, {retries} retries)")

    @keyword
    def switch_api_session(self, alias: str):
        self._get(alias)
        self._current = alias

    @keyword
    def set_bearer_token(self, token: str, alias: str | None = None):
        self._get(alias)[0].headers["Authorization"] = f"Bearer {token}"

    @keyword
    def clear_authentication(self, alias: str | None = None):
        """Removes the bearer token and all cookies (some APIs also set the token as a cookie)."""
        session = self._get(alias)[0]
        session.headers.pop("Authorization", None)
        session.cookies.clear()

    @keyword
    def close_all_api_sessions(self):
        for session in self._sessions.values():
            session.close()
        self._sessions.clear()
        self._settings.clear()
        self._current = None

    @keyword
    def send_request(
        self,
        method: str,
        path: str,
        body: Any = None,
        params: dict | None = None,
        headers: dict | None = None,
        expected_status: str = "2xx",
        timeout: float | None = None,
        alias: str | None = None,
    ) -> requests.Response:
        """Sends ``body`` as JSON and checks the status. ``path`` is relative to the base URL.

        ``expected_status`` takes 200, 2xx, "200,201" or any.
        """
        session, settings = self._get(alias)
        method = method.upper()
        url = path if path.startswith(("http://", "https://")) else f"{settings['base_url']}/{path.lstrip('/')}"
        timeout = timeout or settings["timeout"]
        try:
            response = session.request(method, url, json=body, params=params, headers=headers, timeout=timeout)
        except requests.exceptions.RequestException as error:
            if isinstance(error, requests.exceptions.Timeout) or "timed out" in str(error).lower():
                raise AssertionError(f"{method} {url} timed out after {timeout}s") from None
            raise AssertionError(f"{method} {url} failed: {error}") from None
        self._log_exchange(response)
        if not _status_matches(response.status_code, expected_status):
            raise AssertionError(
                f"{method} {response.url} returned {response.status_code}, expected {expected_status}.\n"
                f"Response body: {_format_body(response.content)}"
            )
        return response

    @keyword
    def response_should_match_schema(self, data: Any, schema_name: str):
        """Validates a response (or already parsed JSON) against ``data/api/schemas/<schema_name>``."""
        payload = data.json() if isinstance(data, requests.Response) else data
        errors = sorted(_validator(schema_name).iter_errors(payload), key=lambda e: list(e.absolute_path))
        if errors:
            details = "\n".join(
                f"- {'/'.join(map(str, error.absolute_path)) or '(root)'}: {error.message}" for error in errors[:20]
            )
            raise AssertionError(f"JSON does not match {schema_name}:\n{details}")
        logger.info(f"JSON matches {schema_name}")

    @keyword
    def response_time_should_be_below(self, response, max_ms: float):
        elapsed_ms = response.elapsed.total_seconds() * 1000
        if elapsed_ms > max_ms:
            raise AssertionError(f"Response took {elapsed_ms:.0f} ms, the budget is {max_ms:.0f} ms")
        logger.info(f"Response time {elapsed_ms:.0f} ms (budget {max_ms:.0f} ms)")

    @keyword
    def get_json_value(self, data: Any, path: str) -> Any:
        """Reads a value by dotted path, e.g. ``products.0.price``. Accepts a response or parsed JSON."""
        value = data.json() if isinstance(data, requests.Response) else data
        for part in path.split("."):
            value = value[int(part)] if isinstance(value, list) else value[part]
        return value

    def _get(self, alias: str | None):
        name = alias or self._current
        if name not in self._sessions:
            raise RuntimeError(f"No API session '{name}'. Create it first with Create Api Session.")
        return self._sessions[name], self._settings[name]

    @staticmethod
    def _log_exchange(response: requests.Response):
        request = response.request
        elapsed_ms = response.elapsed.total_seconds() * 1000
        logger.info(
            f"{request.method} {request.url}\n"
            f"Request body:\n{_format_body(request.body)}\n\n"
            f"Response: {response.status_code} {response.reason} in {elapsed_ms:.0f} ms\n"
            f"Response body:\n{_format_body(response.content)}"
        )
        logger.debug(
            f"Request headers: {json.dumps(_mask(dict(request.headers)), indent=2)}\n"
            f"Response headers: {json.dumps(_mask(dict(response.headers)), indent=2)}"
        )
