# syntax=docker/dockerfile:1.6
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
 && pip install --no-cache-dir "fastapi>=0.110" "uvicorn[standard]>=0.27"

COPY summarizer ./summarizer
COPY README.md LICENSE pyproject.toml ./

EXPOSE 8000

CMD ["uvicorn", "summarizer.api:app", "--host", "0.0.0.0", "--port", "8000"]
