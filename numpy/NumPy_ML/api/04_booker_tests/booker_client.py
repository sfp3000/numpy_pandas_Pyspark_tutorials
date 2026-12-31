"""A thin client for the Restful-booker API. Tests use these methods instead of building URLs."""
import re

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import config


def to_curl(request):
    """Turn a sent request into a curl command for bug reports, with tokens and passwords masked."""
    parts = [f"curl -X {request.method} '{request.url}'"]
    for name, value in request.headers.items():
        if name.lower() in ("user-agent", "accept-encoding", "connection", "content-length"):
            continue
        masked = re.sub(r"token=\w+", "token=<TOKEN>", value)
        parts.append(f"-H '{name}: {masked}'")
    if request.body:
        body = request.body.decode() if isinstance(request.body, bytes) else request.body
        body = re.sub(r'"password": "[^"]*"', '"password": "<PASSWORD>"', body)
        parts.append(f"-d '{body}'")
    return " \\\n  ".join(parts)


class BookerClient:
    def __init__(self, base_url=config.BASE_URL, timeout=config.TIMEOUT):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.token = None
        self.history = []   # every response, newest last; conftest.py prints these when a test fails
        self.session = requests.Session()
        self.session.headers["Accept"] = "application/json"
        # Retry only safe GETs on gateway errors: a shared public server sometimes hiccups
        retry = Retry(total=2, backoff_factor=0.5, status_forcelist=[502, 503, 504], allowed_methods=["GET"])
        self.session.mount("https://", HTTPAdapter(max_retries=retry))
        self.session.mount("http://", HTTPAdapter(max_retries=retry))

    def request(self, method, path, **kwargs):
        response = self.session.request(method, self.base_url + path, timeout=self.timeout, **kwargs)
        self.history.append(response)
        return response

    def _auth(self, use_token):
        return {"token": self.token} if use_token and self.token else None

    def ping(self):
        return self.request("GET", "/ping")

    def login(self, username=config.USERNAME, password=config.PASSWORD):
        response = self.request("POST", "/auth", json={"username": username, "password": password})
        self.token = response.json().get("token")
        return response

    def create(self, booking):
        return self.request("POST", "/booking", json=booking)

    def get(self, booking_id):
        return self.request("GET", f"/booking/{booking_id}")

    def find(self, **filters):
        return self.request("GET", "/booking", params=filters)

    def replace(self, booking_id, booking, use_token=True):
        return self.request("PUT", f"/booking/{booking_id}", json=booking, cookies=self._auth(use_token))

    def update(self, booking_id, changes, use_token=True):
        return self.request("PATCH", f"/booking/{booking_id}", json=changes, cookies=self._auth(use_token))

    def delete(self, booking_id, use_token=True):
        return self.request("DELETE", f"/booking/{booking_id}", cookies=self._auth(use_token))
