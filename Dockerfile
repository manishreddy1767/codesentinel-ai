# CodeSentinel-AI: API + web UI in one container.
#
#   docker compose up --build            # http://localhost:8000/ui/
#   docker build --build-arg WITH_ML=1 . # also install CPU PyTorch for model scores
#
# Analyses are stored in /srv/data (a volume). Model scores additionally need
# data/checkpoints/best_codebert.pt and decision_policy.json in that volume;
# without them the API reports the model as unavailable and everything else
# works.
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /srv

# Dependencies first, so code changes do not reinstall them.
COPY backend/requirements-app.txt backend/requirements-ml.txt backend/
RUN pip install -r backend/requirements-app.txt

ARG WITH_ML=0
RUN if [ "$WITH_ML" = "1" ]; then \
        pip install torch --index-url https://download.pytorch.org/whl/cpu \
        && pip install -r backend/requirements-ml.txt ; \
    fi

COPY backend/app backend/app
COPY backend/ml backend/ml
COPY frontend frontend

# Run as an unprivileged user; only the data volume is writable.
RUN useradd --create-home --uid 10001 codesentinel \
    && mkdir -p /srv/data \
    && chown codesentinel /srv/data
USER codesentinel

ENV SERVE_FRONTEND=/srv/frontend \
    DATABASE_PATH=/srv/data/codesentinel.db \
    DEBUG=false

VOLUME ["/srv/data"]
WORKDIR /srv/backend
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
