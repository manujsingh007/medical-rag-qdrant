# One image for ingest, API and UI; docker-compose picks the command.
FROM python:3.12-slim AS base

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# dependencies first, so code changes don't reinstall everything
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY .streamlit ./.streamlit
COPY data/eval ./data/eval
RUN uv sync --frozen --no-dev

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/data/raw /cache \
    && chown -R app:app /app/data /cache
USER app

EXPOSE 8000 8501
CMD ["uvicorn", "medrag.api:app", "--host", "0.0.0.0", "--port", "8000"]
