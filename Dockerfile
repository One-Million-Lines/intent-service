FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    API_HOST=0.0.0.0 \
    API_PORT=8000

WORKDIR /app

COPY pyproject.toml README.txt LICENSE ./
COPY intent_service ./intent_service
COPY examples ./examples
COPY scripts ./scripts

ARG EXTRAS=qdrant,openai,sqlite,postgres
RUN pip install --upgrade pip && pip install ".[${EXTRAS}]"

EXPOSE 8000

# `intent-service serve` honors API_HOST / API_PORT from the environment.
CMD ["intent-service", "serve"]
