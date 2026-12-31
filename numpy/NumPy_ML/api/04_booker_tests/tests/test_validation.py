import json

import pytest

from booker_data import DATA, REMOVE, booking, known_bug

pytestmark = pytest.mark.validation


def invalid_cases():
    for case in json.loads((DATA / "invalid_bookings.json").read_text(encoding="utf-8")):
        yield pytest.param(case, id=case["id"], marks=[known_bug(case["bug"])] if case.get("bug") else [])


def body_for(case):
    if "replace_body" in case:
        return case["replace_body"]
    body = booking(**({case["remove"]: REMOVE} if "remove" in case else {}))
    body.update(case.get("set", {}))
    return body


@pytest.mark.parametrize("case", list(invalid_cases()))
def test_invalid_booking_is_rejected(api, admin, case):
    response = api.create(body_for(case))
    if response.ok:
        admin.delete(response.json()["bookingid"])

    assert response.status_code == 400, f"expected 400, got {response.status_code}"


@pytest.mark.parametrize("overrides", [
    pytest.param({"totalprice": 0}, id="price-0"),
    pytest.param({"additionalneeds": REMOVE}, id="optional-field-left-out"),
    pytest.param({"firstname": "Zoë", "lastname": "Nuñez-李"}, id="unicode-names"),
    pytest.param({"totalprice": 1.5}, id="price-with-cents", marks=known_bug("BUG-004")),
])
def test_valid_variant_is_stored_as_sent(api, make_booking, overrides):
    booking_id, sent = make_booking(**overrides)

    assert api.get(booking_id).json() == sent
