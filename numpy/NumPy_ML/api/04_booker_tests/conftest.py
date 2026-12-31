import pytest

from booker_client import BookerClient, to_curl
from booker_data import RUN_TAG, booking


@pytest.fixture(scope="session")
def admin():
    client = BookerClient()
    response = client.login()
    assert client.token, f"admin login failed: {response.text}"
    yield client
    # Safety net: delete anything from this run that a test didn't clean up
    for row in client.find(lastname=RUN_TAG).json():
        client.delete(row["bookingid"])


@pytest.fixture
def api():
    """A client with no token, like an anonymous user."""
    return BookerClient()


@pytest.fixture
def make_booking(admin):
    created = []

    def _make(**overrides):
        body = booking(**overrides)
        response = admin.create(body)
        assert response.status_code == 200, f"setup failed: {response.status_code} {response.text}"
        created.append(response.json()["bookingid"])
        return created[-1], body

    yield _make
    for booking_id in created:
        admin.delete(booking_id)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    """When a test fails, attach its last HTTP exchanges (with a curl to reproduce) to the report."""
    report = yield
    if report.when == "call" and report.failed:
        lines = []
        for name in ("api", "admin"):
            client = item.funcargs.get(name)
            for response in (client.history[-2:] if client else []):
                lines += [f"--- {name}: {response.status_code} {response.reason} in "
                          f"{response.elapsed.total_seconds() * 1000:.0f} ms",
                          to_curl(response.request), f"response body: {response.text[:300]}", ""]
        if lines:
            report.sections.append(("HTTP exchanges", "\n".join(lines)))
    return report
