"""Train/serve parity (Rohan): the API gives the same numbers as the offline pipeline on the same rows.

Google's Rules of ML #37 ("Measure Training/Serving Skew") and the ML Test Score item Monitoring 3 ask for exactly this.
The offline reference is ``OnlineCandidate``, the pipeline that was selected and judged in the final test. The live
pipeline is ``ServingPipeline`` with a real store. Both get the same model, the same calibration set, the same rows in the
same order, and the outcome of row j arrives just before row j + 5 is predicted (the candidate's feedback delay).
"""

import numpy as np
import pandas as pd
import pytest
from helpers import linear_frame

from opd.calibration.conformal import ConformalCQR
from opd.config import load_config
from opd.registry import manifest as manifest_io
from opd.serving.candidates import OnlineCandidate
from opd.serving.pipeline import ServingPipeline
from opd.serving.store import Store

DELAY = 5
ROWS = 60


def build(cfg, deployed_model, tmp_path):
    directory = deployed_model / "champion"
    model, manifest = manifest_io.load_model_dir(directory)
    held = pd.read_csv(directory / manifest.calibration)

    candidate = OnlineCandidate(cfg, feedback_delay=DELAY, aci_gamma=float(cfg["serving"]["aci_gamma"]))
    candidate.model_ = model
    candidate.conformal_ = ConformalCQR(cfg["serving"]["alpha"], cfg["serving"]["conformal_window"]).fit(
        held["p10"], held["p90"], held["actual"])

    store = Store(f"sqlite:///{(tmp_path / 'parity.db').as_posix()}")
    pipeline = ServingPipeline(cfg, store, directory)
    pipeline.load()
    return candidate, pipeline, store


def rows():
    frame = linear_frame(n=900, seed=21, months=8).tail(ROWS).reset_index(drop=True)
    frame["wing"] = np.where(frame.index % 3 == 0, "New Wing", frame["wing"])       # make sure a second wing is learned
    return frame


@pytest.mark.parametrize("gamma", [0.0, 0.05])
def test_api_matches_the_offline_candidate(deployed_model, tmp_path, gamma):
    cfg = load_config()
    cfg["serving"]["cache_ttl_seconds"] = 0                    # no cache: every request reads the newest state
    cfg["serving"]["aci_gamma"] = gamma
    candidate, pipeline, store = build(cfg, deployed_model, tmp_path)
    frame = rows()
    actual = frame["wait_min"]

    offline = candidate.predict_with_feedback(frame.drop(columns="wait_min"), actual)

    ids, live = [], []
    for i, row in frame.iterrows():
        if i >= DELAY:                                         # the outcome of row i - DELAY has arrived
            pipeline.feedback(ids[i - DELAY], float(actual.iloc[i - DELAY]))
        request = {c: row[c] for c in ("patients_ahead", "doctors_on_duty", "arrival_hour", "avg_consult_min",
                                       "lab_tests_pending", "distance_km", "department", "wing")}
        request["visit_date"] = row["date"]
        request_id = f"parity-{i:04d}-xxxx"
        pipeline.predict(request, request_id)
        ids.append(request_id)
        stored = store.get_prediction(request_id)              # unrounded values, as logged
        live.append([stored["p10"], stored["p50"], stored["p90"], stored["estimate"]])

    live = pd.DataFrame(live, columns=["p10", "p50", "p90", "estimate"])
    difference = (live - offline.reset_index(drop=True)).abs().to_numpy().max()
    assert difference < 0.01, f"serving differs from the offline pipeline by {difference:.4f} minutes"
    if gamma:
        assert store.alpha_state(cfg["serving"]["alpha"]) != pytest.approx(cfg["serving"]["alpha"])   # alpha_t really moved
