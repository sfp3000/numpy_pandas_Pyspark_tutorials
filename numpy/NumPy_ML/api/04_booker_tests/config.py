"""Where to test and with which account. Everything can be overridden with environment variables."""
import os

ENVIRONMENTS = {
    "public": "https://restful-booker.herokuapp.com",
    "local": "http://localhost:3001",   # Restful-booker can also run locally from its Docker image
}
ENV = os.environ.get("BOOKER_ENV", "public")
BASE_URL = os.environ.get("BOOKER_URL", ENVIRONMENTS[ENV])
USERNAME = os.environ.get("BOOKER_USER", "admin")
PASSWORD = os.environ.get("BOOKER_PASSWORD", "password123")   # the public demo account; real projects use a CI secret
TIMEOUT = float(os.environ.get("BOOKER_TIMEOUT", "30"))
