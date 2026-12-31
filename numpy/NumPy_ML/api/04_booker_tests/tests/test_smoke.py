import pytest

pytestmark = pytest.mark.smoke


def test_service_is_up(api):
    assert api.ping().status_code == 201


def test_admin_can_log_in(admin):
    assert admin.token


def test_booking_list_answers_quickly(api):
    response = api.find()

    assert response.status_code == 200
    assert response.elapsed.total_seconds() < 5, f"list took {response.elapsed.total_seconds():.1f}s"
