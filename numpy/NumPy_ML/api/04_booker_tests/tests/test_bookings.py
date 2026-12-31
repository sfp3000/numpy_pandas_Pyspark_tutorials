import pytest

from booker_data import booking

pytestmark = pytest.mark.regression


def test_new_booking_is_stored_as_sent(api, make_booking):
    booking_id, sent = make_booking()

    assert api.get(booking_id).json() == sent


def test_put_replaces_the_whole_booking(api, admin, make_booking):
    booking_id, _ = make_booking()
    replacement = booking(firstname="Changed")

    response = admin.replace(booking_id, replacement)

    assert response.status_code == 200
    assert api.get(booking_id).json() == replacement


def test_patch_changes_only_the_fields_sent(api, admin, make_booking):
    booking_id, sent = make_booking()

    admin.update(booking_id, {"totalprice": 999})

    assert api.get(booking_id).json() == {**sent, "totalprice": 999}


def test_deleted_booking_is_gone(api, admin, make_booking):
    booking_id, _ = make_booking()

    assert admin.delete(booking_id).status_code == 201
    assert api.get(booking_id).status_code == 404


def test_deleted_booking_cannot_be_updated(admin, make_booking):
    booking_id, _ = make_booking()
    admin.delete(booking_id)

    assert admin.update(booking_id, {"totalprice": 1}).status_code in (404, 405)


@pytest.mark.parametrize("method", ["replace", "update", "delete"])
def test_changes_without_a_token_are_refused(api, make_booking, method):
    booking_id, sent = make_booking()
    args = (booking_id,) if method == "delete" else (booking_id, booking(firstname="Intruder"))

    response = getattr(api, method)(*args)

    assert response.status_code == 403
    assert api.get(booking_id).json() == sent, "a refused request still changed the booking"


def test_search_by_name_finds_the_booking(api, make_booking):
    booking_id, sent = make_booking()

    found = api.find(firstname=sent["firstname"], lastname=sent["lastname"]).json()

    assert {"bookingid": booking_id} in found
