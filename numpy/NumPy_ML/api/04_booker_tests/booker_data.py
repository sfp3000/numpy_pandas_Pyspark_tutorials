"""Realistic, unique, tagged test data, plus the known-bug catalog."""
import copy
import json
import uuid
from datetime import timedelta
from pathlib import Path

import pytest
from faker import Faker

DATA = Path(__file__).parent / "data"
KNOWN_BUGS = json.loads((DATA / "known_bugs.json").read_text(encoding="utf-8"))


def known_bug(bug_id):
    """Mark a test as failing because of a logged bug. With xfail_strict, a fixed bug makes the run fail as a reminder."""
    return pytest.mark.xfail(reason=f"{bug_id}: {KNOWN_BUGS[bug_id]}", strict=True)


fake = Faker()
RUN_TAG = f"QA-{uuid.uuid4().hex[:6]}"   # every booking from this run has this last name
REMOVE = object()                        # an override value meaning "leave this field out"


def booking(**overrides):
    checkin = fake.date_between(start_date="+30d", end_date="+300d")
    body = {
        "firstname": fake.first_name(),
        "lastname": RUN_TAG,
        "totalprice": fake.random_int(50, 2000),
        "depositpaid": fake.boolean(),
        "bookingdates": {"checkin": checkin.isoformat(),
                         "checkout": (checkin + timedelta(days=fake.random_int(1, 14))).isoformat()},
        "additionalneeds": fake.random_element(["Breakfast", "Late checkout", "Airport transfer"]),
    }
    for key, value in overrides.items():
        if value is REMOVE:
            body.pop(key, None)
        else:
            body[key] = copy.deepcopy(value)
    return body
