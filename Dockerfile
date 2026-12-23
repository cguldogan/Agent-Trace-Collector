# Uses locally cached ghcr.io/astral-sh/uv:python3.12-bookworm-slim so builds
# do not stall on Docker Hub base-image pulls.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app

RUN uv pip install --system --no-cache "psycopg[binary,pool]>=3.2,<4" "Faker>=28.0"

COPY src/ /app/src/

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PORT=8430 \
    MALLOC_ARENA_MAX=2

RUN mkdir -p /app/exports

EXPOSE 8430

CMD ["python3", "-m", "src.server"]
