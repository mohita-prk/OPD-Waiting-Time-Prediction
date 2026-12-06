# OPD Pulse API. Installs only the serving requirements (no training or MLflow stack).
# Base image pinned by digest (python 3.12.16, pip 25.0.1) so the build does not drift.
FROM python:3.15-slim@sha256:08a4c22c92b79ec821a7ad49768480039ee5b7accac3955228e75366e30abc8e

ENV PYTHONDONTWRITEBYTECODE=1     PYTHONUNBUFFERED=1     PIP_NO_CACHE_DIR=1     PYTHONPATH=/app/src     OMP_NUM_THREADS=1     OPENBLAS_NUM_THREADS=1

WORKDIR /app

# Trivy (results/security/trivy_api.txt) found a fixable HIGH in the pinned base image: libzstd1 CVE-2026-124851.
# Upgrade only that package, to the exact fixed version. Delete this line when the base digest above is bumped
# to an image that already contains the fix.
RUN apt-get update \
    && apt-get install -y --no-install-recommends --only-upgrade libzstd1=1.5.7+dfsg-1+deb13u1 \
    && rm -rf /var/lib/apt/lists/*

# Hash-locked install: every package, direct and transitive, is pinned to an exact version and checksum.
# Regenerate with: uv pip compile requirements/serving.txt --python-version 3.12 \
#   --python-platform x86_64-unknown-linux-gnu --generate-hashes -o requirements/serving.lock
COPY requirements/serving.lock requirements/serving.lock
RUN python -m pip install pip==25.0.1 \
    && python -m pip install --require-hashes -r requirements/serving.lock

COPY src ./src
COPY app/__init__.py ./app/__init__.py
COPY app/api ./app/api
COPY config ./config
# V4 only at runtime: config/v4/serving.yaml names results/v4/shrinkage_r.json, resolved against the project root (/app).
# A V3 image carries this one small file too, but the V3 profile never reads it.
COPY results/v4/shrinkage_r.json ./results/v4/shrinkage_r.json
# Hospital-interface lab reference data (config/lab.yaml, app/api/lab.py): the project's cleaned labelled history and the stored
# out-of-time backtest predictions. The history goes to /app/reference/processed, NOT /app/data/processed: /app/data is mounted
# over (tmpfs in docker-compose.v4.yml, emptyDir in k8s/), which would hide anything copied there. lab.reference_dirs lists both.
# If a file is missing the lab answers "not bundled" (available: false) instead of failing.
COPY data/processed ./reference/processed
COPY results/benchmarks/benchmark_predictions.csv ./results/benchmarks/benchmark_predictions.csv
# The model is data, not code. The defaults are the V3 folders, so a plain `docker build` is unchanged.
# The V4 image: docker build --build-arg MODEL_DIR=models/champion_v4 --build-arg CHALLENGER_DIR=models/challenger_v4 --build-arg OPD_PROFILE=v4 ...
ARG MODEL_DIR=models/champion
ARG CHALLENGER_DIR=models/challenger
ARG OPD_PROFILE=v3
ENV OPD_PROFILE=${OPD_PROFILE}
COPY ${MODEL_DIR} ./${MODEL_DIR}
COPY ${CHALLENGER_DIR} ./${CHALLENGER_DIR}

# /app/data: outbox and sqlite fallback. /app/state: the model pointer (OPD_ACTIVE_POINTER). /app/results/ops: rollback audit.
# The three are writable for the non-root user so the image also works with a writable root filesystem.
RUN useradd --create-home --uid 10001 opd \
    && mkdir -p /app/data /app/state /app/results/ops \
    && chown -R opd:opd /app/data /app/state /app/results/ops
USER opd

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/ready', timeout=2)"

CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
