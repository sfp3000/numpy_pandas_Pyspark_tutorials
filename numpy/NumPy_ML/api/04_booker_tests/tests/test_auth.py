import csv

import pytest

from booker_data import DATA, booking, known_bug

pytestmark = pytest.mark.regression

with open(DATA / "login_cases.csv", newline="", encoding="utf-8") as f:
    LOGIN_CASES = list(csv.DictReader(f))


@pytest.mark.parametrize("row", LOGIN_CASES, ids=[row["case"] for row in LOGIN_CASES])
def test_login(api, row):
    api.login(row["username"], row["password"])

    assert bool(api.token) == (row["should_get_token"] == "yes")


@known_bug("BUG-009")
def test_wrong_password_gets_401(api):
    assert api.login("admin", "wrong").status_code == 401


@known_bug("BUG-010")
@pytest.mark.parametrize("method", ["replace", "delete"])
def test_unknown_id_gets_404(admin, method):
    args = (99999999,) if method == "delete" else (99999999, booking())

    assert getattr(admin, method)(*args).status_code == 404
