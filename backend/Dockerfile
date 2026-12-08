# Build context is the repository root, because the documents live outside backend/.

FROM python:3.13-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.11.7 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0
WORKDIR /app/backend
COPY backend/pyproject.toml backend/uv.lock ./
RUN uv sync --locked --no-dev

FROM python:3.13-slim
RUN groupadd --system app && useradd --system --gid app --create-home app
# A new named volume takes its ownership from this directory.
RUN mkdir -p /data/chroma && chown app:app /data/chroma
WORKDIR /app/backend
COPY --from=builder /app/backend/.venv .venv
COPY backend/app app
COPY documents /app/documents

ENV PATH="/app/backend/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    CHROMA_PATH=/data/chroma \
    DOCUMENTS_PATH=/app/documents
USER app
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
