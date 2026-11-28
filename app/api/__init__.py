"""OPD Pulse FastAPI backend (v2)."""

import os

# One prediction is a handful of rows through small tree ensembles. Letting OpenMP/BLAS spin up a
# thread per CPU makes each call several times slower (measured: 240 ms -> 53 ms in a container).
# Concurrency comes from running more workers or replicas instead.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
