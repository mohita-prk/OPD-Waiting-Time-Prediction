"""An isolated scoring session: a SECOND ServingPipeline on a private, temporary SQLite database.

It calls the same public ``ServingPipeline.predict`` (and, for a rolling run, ``feedback``) that the API uses, so a lab
number comes from the production code path. It can never touch production state: it has its own ``Store`` on a file made
with ``tempfile`` (refused if it were ever the production url), no outbox, no shadow or challenger model, and its own
simulated clock. ``close()`` deletes the file.
"""

from __future__ import annotations

import shutil
import tempfile
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from opd.data.schema import TARGET
from opd.serving.pipeline import FeedbackError, ServingPipeline
from opd.serving.store import Store

try:
    from opd.cli.loadtest import percentiles
except ImportError:             # the API image has no httpx (loadtest imports it); same numbers from numpy alone
    import numpy as np

    def percentiles(values: list[float]) -> dict[str, float]:
        array = np.array(values)
        return {"p50": float(np.percentile(array, 50)), "p95": float(np.percentile(array, 95))}

REQUEST_FIELDS = ("patients_ahead", "doctors_on_duty", "arrival_hour", "avg_consult_min", "lab_tests_pending",
                  "distance_km", "department", "wing")
INT_FIELDS = ("patients_ahead", "doctors_on_duty", "arrival_hour", "lab_tests_pending")
FEEDBACK_MARGIN_MIN = 1.0       # a rolling run lets this much more than the actual wait pass before the outcome is reported


class SimClock:
    """A settable clock: ``clock.now`` is what the pipeline sees as the current time (starts at the real now)."""

    def __init__(self, now: datetime | None = None):
        self.now = now or datetime.now(UTC)

    def __call__(self) -> datetime:
        return self.now


class LabSession:
    def __init__(self, source_pipeline: ServingPipeline):
        if source_pipeline.loaded is None:
            raise RuntimeError("the source pipeline has no model loaded")
        self.dir = Path(tempfile.mkdtemp(prefix="opd-lab-"))
        self.db_path = self.dir / "lab.db"
        self.closed = False
        self.clock = SimClock()
        self.timings_ms: list[float] = []
        self.feedback_rejected = 0
        self._counter = 0
        try:
            url = f"sqlite:///{self.db_path.as_posix()}"
            production = getattr(source_pipeline.store, "url", None)
            if production == url:            # cannot happen with a fresh temp file; the guard states the rule
                raise RuntimeError("the lab session must never use the production database")
            self.store = Store(url)
            self.pipeline = ServingPipeline(source_pipeline.cfg, self.store, source_pipeline.model_dir)
            self.pipeline.clock = self.clock
            self.pipeline.load()
            if self.pipeline.loaded is None:
                raise RuntimeError("the lab pipeline could not load the model")
        except BaseException:
            self.close()
            raise

    # ------------------------------------------------------------------------------------------------ scoring
    def request_of(self, row: pd.Series) -> dict:
        """The request dict the API would pass to ``predict`` for this row (the API's fields, the row's date as visit date)."""
        missing = [name for name in REQUEST_FIELDS if name not in row.index or pd.isna(row[name])]
        if missing:
            raise ValueError(f"cannot score a row without: {', '.join(missing)}")
        request = {name: int(row[name]) if name in INT_FIELDS else row[name] for name in REQUEST_FIELDS}
        request["avg_consult_min"] = float(row["avg_consult_min"])
        request["distance_km"] = float(row["distance_km"])
        request["department"], request["wing"] = str(row["department"]), str(row["wing"])
        request["visit_date"] = pd.Timestamp(row["date"]).date() if "date" in row.index else None
        request["site"] = self.pipeline.serving.get("default_site", "default")
        return request

    def score(self, frame: pd.DataFrame, rolling: bool = False) -> pd.DataFrame:
        """A copy of ``frame`` with ``p10``, ``p50``, ``p90``, ``estimate`` and ``request_id`` added, one ``predict`` per row.

        ``rolling=False`` (what the lab endpoints use): rows do not influence each other, so a row's prediction does not
        depend on the rows scored after it. ``rolling=True``: after each prediction the clock is advanced past the actual
        wait and ``feedback`` reports it, so later rows see the corrections learnt from earlier ones."""
        if self.closed:
            raise RuntimeError("the lab session is closed")
        actual_column = TARGET if TARGET in frame.columns else ("actual" if "actual" in frame.columns else None)
        if rolling and actual_column is None:
            raise ValueError("a rolling run needs the actual wait in the frame")
        out = frame.copy()
        shown = {"p10": [], "p50": [], "p90": [], "estimate": [], "request_id": []}
        for _, row in frame.iterrows():
            request = self.request_of(row)
            self._counter += 1
            request_id = f"lab-{self._counter:08d}"
            started = time.perf_counter()
            result = self.pipeline.predict(request, request_id)
            self.timings_ms.append((time.perf_counter() - started) * 1000.0)
            shown["p10"].append(result["range"]["low"])
            shown["p50"].append(result["median"])
            shown["p90"].append(result["range"]["high"])
            shown["estimate"].append(result["estimate"])
            shown["request_id"].append(request_id)
            if rolling:
                self._report(request_id, float(row[actual_column]))
        for name, values in shown.items():
            out[name] = values
        return out

    def _report(self, request_id: str, actual: float) -> None:
        """Report one outcome: the clock is advanced past the actual wait (the pipeline refuses an outcome longer than the
        time since the prediction), then ``feedback`` runs. A refused outcome is only counted."""
        self.clock.now = datetime.now(UTC) + timedelta(minutes=actual + FEEDBACK_MARGIN_MIN)
        try:
            self.pipeline.feedback(request_id, actual)
        except FeedbackError:
            self.feedback_rejected += 1

    def report_outcomes(self, scored: pd.DataFrame, actual_column: str = TARGET) -> None:
        """Feedback for rows ALREADY scored (``scored`` carries ``request_id``): the whole batch is predicted first and the
        outcomes are reported afterwards, so no row of the batch sees the outcome of another row of the same batch."""
        if self.closed:
            raise RuntimeError("the lab session is closed")
        for request_id, actual in zip(scored["request_id"], scored[actual_column], strict=True):
            self._report(str(request_id), float(actual))

    def latency(self) -> dict:
        """``{p50_ms, p95_ms, rows_per_s, n}`` over every ``predict`` call of this session."""
        n = len(self.timings_ms)
        if n == 0:
            return {"p50_ms": None, "p95_ms": None, "rows_per_s": None, "n": 0}
        stats = percentiles(self.timings_ms)
        total_s = sum(self.timings_ms) / 1000.0
        return {"p50_ms": round(stats["p50"], 2), "p95_ms": round(stats["p95"], 2),
                "rows_per_s": round(n / total_s, 1) if total_s > 0 else None, "n": n}

    # ------------------------------------------------------------------------------------------------ cleanup
    def close(self) -> None:
        """Delete the private database. Safe to call twice."""
        if self.closed:
            return
        self.closed = True
        store = getattr(self, "store", None)
        if store is not None:
            store.engine.dispose()
        shutil.rmtree(self.dir, ignore_errors=True)

    def __enter__(self) -> LabSession:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
