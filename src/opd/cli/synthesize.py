"""Generate the SYNTHETIC OPD data set, check the cleaning code against it, and validate it against the real rows.

    python -m opd.cli.synthesize [--out data/synth] [--report results/synthetic]

Writes ``synthetic_clean.csv`` (ground truth), ``synthetic_raw.csv`` (seeded faults), ``fault_log.csv``, and in the
report folder ``report.json``, ``DATASHEET.md`` and a chart. Every file and chart says it is synthetic. Nothing
here is a claim about a real hospital.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.model_selection import KFold, cross_val_predict  # noqa: E402

from opd.cli.prepare import frame_sha256  # noqa: E402
from opd.config import load_config, project_root  # noqa: E402
from opd.data.cleaning import clean  # noqa: E402
from opd.data.schema import NUMERIC_FEATURES, TARGET  # noqa: E402
from opd.data.synthetic import check_cleaning, generate_clean, inject_faults, load_synth_config  # noqa: E402

COEF_KEYS = {"patients": "patients_ahead", "doctors": "doctors_on_duty", "consult": "avg_consult_min",
             "lab": "lab_tests_pending", "distance": "distance_km", "hour": "arrival_hour"}


def design(frame: pd.DataFrame) -> pd.DataFrame:
    x = frame[list(NUMERIC_FEATURES)].astype(float).copy()
    for level in ("Orthopaedics", "Paediatrics"):
        x[f"dept={level}"] = (frame["department"] == level).astype(float)
    for level in ("New Wing", "Old Wing"):
        x[f"wing={level}"] = (frame["wing"] == level).astype(float)
    return x


def month_of(frame: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(frame["date"]).dt.month


def coefficient_recovery(clean_frame: pd.DataFrame, cfg: dict) -> dict:
    """Fit least squares per regime on the synthetic rows: do we get the configured coefficients back?"""
    out = {}
    for regime in cfg["regimes"]:
        sub = clean_frame[month_of(clean_frame).isin(regime["months"])]
        x = design(sub)
        model = LinearRegression().fit(x, sub[TARGET])
        fitted = dict(zip(x.columns, model.coef_, strict=True))
        wanted = {COEF_KEYS[k]: v for k, v in regime["coef"].items() if k in COEF_KEYS}
        wanted.update({"dept=Orthopaedics": regime["coef"]["Orthopaedics"], "dept=Paediatrics": regime["coef"]["Paediatrics"],
                       "wing=New Wing": regime["coef"]["New Wing"], "wing=Old Wing": regime["coef"]["Old Wing"]})
        out[regime["name"]] = {"rows": int(len(sub)), "max_abs_error": round(max(abs(fitted[k] - v) for k, v in wanted.items()), 3),
                               "fitted_patients_slope": round(fitted["patients_ahead"], 3),
                               "configured_patients_slope": regime["coef"]["patients"]}
    return out


def marginal_fidelity(synthetic: pd.DataFrame, real: pd.DataFrame) -> dict:
    """KS distance per numeric feature between synthetic and real rows of the same regime (0 = identical)."""
    out = {}
    for name, months in (("baseline_months_1_6", range(1, 7)), ("surge_months_7_8", range(7, 9))):
        a = synthetic[month_of(synthetic).isin(months)]
        b = real[month_of(real).isin(months)]
        out[name] = {c: round(float(stats.ks_2samp(a[c].dropna(), b[c].dropna()).statistic), 3)
                     for c in (*NUMERIC_FEATURES, TARGET)}
    return out


def train_synthetic_test_real(synthetic: pd.DataFrame, real: pd.DataFrame) -> dict:
    """Utility check: a linear model trained on synthetic rows, scored on real rows, versus the real rows' own
    5-fold cross-validated error. Per regime, because the surge changes the coefficients."""
    out = {}
    for name, months in (("baseline_months_1_6", range(1, 7)), ("surge_months_7_8", range(7, 9))):
        s = synthetic[month_of(synthetic).isin(months)]
        r = real[month_of(real).isin(months)].dropna(subset=list(NUMERIC_FEATURES)).reset_index(drop=True)
        tstr = LinearRegression().fit(design(s), s[TARGET])
        tstr_mae = float(np.mean(np.abs(tstr.predict(design(r)) - r[TARGET])))
        cv = cross_val_predict(LinearRegression(), design(r), r[TARGET], cv=KFold(5, shuffle=True, random_state=0))
        out[name] = {"real_rows": int(len(r)), "train_synthetic_test_real_mae": round(tstr_mae, 2),
                     "real_5fold_cv_mae": round(float(np.mean(np.abs(cv - r[TARGET]))), 2)}
    return out


def chart_by_month(frame: pd.DataFrame, regimes: list[dict], path: Path) -> None:
    month = month_of(frame)
    table = frame.assign(month=month).pivot_table(index="month", columns="wing", values=TARGET, aggfunc="mean")
    colours = ["#257de0", "#f47230", "#00b894"]
    fig, ax = plt.subplots(figsize=(9, 5.2), facecolor="#ffffff")
    fig.subplots_adjust(top=0.8, left=0.08, right=0.86, bottom=0.12)
    for colour, wing in zip(colours, table.columns, strict=False):
        ax.plot(table.index, table[wing], color=colour, linewidth=2, marker="o", markersize=6,
                markeredgecolor="#ffffff", markeredgewidth=2)
    ends = sorted((float(table[w].iloc[-1]), w) for w in table.columns)
    placed: list[float] = []
    for value, _ in ends:
        placed.append(value if not placed else max(value, placed[-1] + 4.0))
    for (value, wing), y in zip(ends, placed, strict=True):
        ax.annotate(f"{wing} ({value:.0f})", (table.index[-1], y), xytext=(8, 0), textcoords="offset points",
                    color="#191919", fontsize=10, va="center")
    for index, regime in enumerate(regimes):
        if index % 2 == 0:                      # shade alternate regimes so the boundaries are visible
            ax.axvspan(min(regime["months"]) - 0.5, max(regime["months"]) + 0.5, color="#f2f2f2", zorder=0)
        ax.text(np.mean(regime["months"]), ax.get_ylim()[1], regime["name"], ha="center", va="top",
                fontsize=9, color="#666666")
    ax.set_xticks(table.index)
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_ylabel("Mean wait (minutes)", color="#666666", fontsize=10)
    ax.grid(axis="y", color="#e6e6e6")
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#666666", length=0)
    fig.text(0.06, 0.965, "SYNTHETIC data: mean wait per month and wing", fontsize=14, fontweight="bold",
             color="#191919", va="top")
    fig.text(0.06, 0.925, "Baseline and surge copy values measured on the real rows; recovery and new_shock are invented",
             fontsize=10, color="#666666", va="top")
    fig.savefig(path, dpi=150, facecolor="#ffffff")
    plt.close(fig)


def datasheet(report: dict, cfg: dict) -> str:
    c, fid, rec = report["cleaning_check"], report["train_synthetic_test_real"], report["coefficient_recovery"]
    faults = "\n".join(f"| {k} | {v['injected']} | {v['handled']} | {v['missed']} |"
                       for k, v in c.items() if k != "false_positives")
    regimes = "\n".join(f"| {r['name']} | months {r['months']} | patients {r['patients_ahead']} | "
                        f"{'measured on the real rows' if r['name'] in ('baseline', 'surge') else 'INVENTED assumption'} |"
                        for r in cfg["regimes"])
    return f"""# Datasheet: SYNTHETIC OPD data set

**This data is synthetic.** It was generated by `src/opd/data/synthetic.py` from `config/synth.yaml` (seed
{cfg['seed']}). It is for testing the pipeline. No result computed on it says anything about a real hospital.

## Motivation
The raw `train.csv` / `later.csv` were never in the repository, and only 1,300 labelled rows exist. A generated
data set gives (a) faults with a known answer, so the cleaning code can be checked as a diff, and (b) months that
no decision has read, so the method can be tested once without prior exposure. It does **not** replace the real rows.

## Composition
- {report['rows_clean']:,} rows, {cfg['start_date']} to one year later, {cfg['rows_per_day']} visits a day on average.
- Columns match `data/v2/labelled.csv`: record_id, date, patients_ahead, doctors_on_duty, arrival_hour,
  avg_consult_min, lab_tests_pending, distance_km, department, wing, wait_min, source (= "synthetic").
- Files: `synthetic_clean.csv` (ground truth), `synthetic_raw.csv` (same rows plus seeded faults, {report['rows_raw']:,} rows),
  `fault_log.csv` (every injected fault).

## How it was made
Features are drawn from the distributions measured on the real rows. The wait is a linear function of the inputs
plus noise, with one coefficient set per regime:

| Regime | Months | Queue length | Source of the numbers |
|---|---|---|---|
{regimes}

The structure is linear because that is what the real rows show (R2 about 0.95; the textbook queue formula did not
fit them). A queueing simulation was considered and not used for that reason.

## Validation (against the real rows)
- Coefficients: least squares on the synthetic rows recovers the configured values (largest error per regime:
  {', '.join(f"{k} {v['max_abs_error']}" for k, v in rec.items())} minutes).
- Train on synthetic, test on real (linear model, MAE in minutes): {', '.join(f"{k}: {v['train_synthetic_test_real_mae']} vs real CV {v['real_5fold_cv_mae']}" for k, v in fid.items())}.
  This shows the generator reproduces the real rows' structure. It is circular by design, because the generator
  was calibrated on those rows, and it does not validate the two invented regimes.

## Seeded faults and the cleaning code
| Fault | Injected | Handled correctly | Missed |
|---|---|---|---|
{faults}

False positives (good values changed by mistake): {json.dumps(c['false_positives'])}.

## Limits and intended use
- Use it to stress-test cleaning and the modelling pipeline and to run an untouched final test of the *method*.
- Months 9-12 are assumptions. Do not quote any number from them as real-world accuracy.
- Every file name, chart title and report that uses this data must say "synthetic".
- Regenerating with the same seed reproduces the files (hash recorded in `report.json`).
"""


def run(out_dir: Path, report_dir: Path) -> dict:
    root = project_root()
    synth_cfg, cfg = load_synth_config(root), load_config(root)
    clean_frame = generate_clean(synth_cfg)
    raw, log = inject_faults(clean_frame, synth_cfg)
    cleaned, cleaning_report = clean(raw, cfg, labelled=True, batch=True)
    real = pd.read_csv(root / cfg["paths"]["work_dir"] / "labelled.csv")

    report = {
        "synthetic": True, "seed": synth_cfg["seed"], "rows_clean": int(len(clean_frame)), "rows_raw": int(len(raw)),
        "clean_sha256": frame_sha256(clean_frame), "raw_sha256": frame_sha256(raw),
        "faults_injected": log["fault"].value_counts().to_dict(),
        "cleaning_report": cleaning_report.as_dict(),
        "cleaning_check": check_cleaning(raw, clean_frame, cleaned, log),
        "coefficient_recovery": coefficient_recovery(clean_frame, synth_cfg),
        "marginal_ks_vs_real": marginal_fidelity(clean_frame, real),
        "train_synthetic_test_real": train_synthetic_test_real(clean_frame, real),
        "roles": synth_cfg["roles"],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    clean_frame.to_csv(out_dir / "synthetic_clean.csv", index=False)
    raw.to_csv(out_dir / "synthetic_raw.csv", index=False)
    log.to_csv(out_dir / "fault_log.csv", index=False)
    (report_dir / "report.json").write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")
    (report_dir / "DATASHEET.md").write_text(datasheet(report, synth_cfg), encoding="utf-8")
    chart_by_month(clean_frame, synth_cfg["regimes"], report_dir / "synthetic_wait_by_month.png")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="data/synth")
    parser.add_argument("--report", default="results/synthetic")
    args = parser.parse_args()
    root = project_root()
    report = run(root / args.out, root / args.report)
    print(json.dumps({k: report[k] for k in ("rows_clean", "rows_raw", "faults_injected", "cleaning_check")}, indent=2))


if __name__ == "__main__":
    main()
