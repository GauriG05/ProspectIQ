FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install Python dependencies first for better layer caching.
COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install -r requirements.txt \
    && playwright install --with-deps chromium

# Copy application source, evaluation framework, tests, and config (never .env).
COPY src/ ./src/
COPY evaluation/ ./evaluation/
COPY tests/ ./tests/
COPY pytest.ini test_agent.py test_batch.py ./

RUN mkdir -p /app/output /app/logs

# API keys must be supplied at runtime via -e or --env-file.
CMD ["python", "test_batch.py"]
