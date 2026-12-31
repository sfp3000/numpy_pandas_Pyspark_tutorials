"""A test that fails on purpose to show the failure report. Skipped unless DEMO_FAILURE=1."""
import os

import pytest

pytestmark = pytest.mark.skipif(not os.environ.get("DEMO_FAILURE"), reason="set DEMO_FAILURE=1 to run")


def test_price_with_cents_round_trips(api, make_booking):
    booking_id, sent = make_booking(totalprice=19.99)

    stored = api.get(booking_id).json()

    assert stored["totalprice"] == sent["totalprice"]
