FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NUMBA_CACHE_DIR=/tmp/numba_cache

WORKDIR /app

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY tests/ ./tests/
COPY data/ ./data/
COPY scripts/ ./scripts/
COPY docs/ ./docs/
COPY README.md SUBMISSION.md ./

# Run automated invariant, CLI, and API verification during container build
RUN pytest

# One-command end-to-end execution (< 30s container run; supports --bonds 100000)
CMD ["python", "-m", "src.benchmark", "--bonds", "20000"]

