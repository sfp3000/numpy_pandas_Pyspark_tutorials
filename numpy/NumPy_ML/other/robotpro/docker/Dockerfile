# Test runner image. Browsers run on Selenium Grid (see docker-compose.yml),
# so the image needs only Python and the test dependencies.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /robotpro

# Dependencies first, so code changes do not invalidate this cached layer.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

ENTRYPOINT ["python", "run.py"]
CMD ["--headless", "--remote", "http://selenium-hub:4444", "--parallel", "4"]
