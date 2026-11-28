"""Exploratory data analysis: one reproducible report on what the labelled data can and cannot support.

    python -m opd.cli.eda [--out results/eda]

Writes ``eda.json`` (numbers), ``eda.md`` (readable summary) and three PNG charts. It describes the data
and must not be used to choose features or tune anything (protocol, S1). Two views are profiled:

* ``raw``       the labelled files before the v2 cleaning step (train + later, as delivered)
* ``labelled``  ``data/v2/labelled.csv``, what the pipeline trains on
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

from opd.config import load_config, project_root  # noqa: E402
from opd.data.schema import NUMERIC_FEATURES, TARGET  # noqa: E402
from opd.data.validation import longest_identical_run  # noqa: E402

PRE_SURGE_MONTHS = (1, 2, 3, 4, 5, 6)
SURGE_MONTHS = (7, 8)
HIGH_WAIT_MIN = 200
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]       # fixed order, never cycled by rank

# Is the column known at the moment a patient asks for a prediction?
LEAKAGE_TABLE = [
    ("record_id", "row identifier", False, "Not a feature; never used by the model."),
    ("date", "visit date", True, "Known at request time; used only for time splits and calendar features."),
    ("patients_ahead", "people waiting ahead", True, "Read from the queue when the patient arrives."),
    ("doctors_on_duty", "doctors on shift", True, "Known from the roster."),
    ("arrival_hour", "hour of arrival", True, "Known."),
    ("avg_consult_min", "typical consultation length", True, "Rolling average known before the visit."),
    ("lab_tests_pending", "lab backlog", True, "Read from the lab system at request time."),
    ("distance_km", "patient distance", True, "Known."),
    ("department", "department", True, "Known."),
    ("wing", "wing", True, "Known."),
    ("wait_min", "the target", False, "Only known after the visit; arrives later through /feedback."),
    ("wait_min_original", "target before typo correction", False,
     "Derived from the target; must never be a feature."),
    ("source", "which file a row came from", False, "Bookkeeping; must never be a feature."),
]


def load_views(root: Path, cfg: dict) -> dict[str, pd.DataFrame]:
    processed = root / cfg["paths"]["processed_dir"]
    raw = pd.concat([pd.read_csv(processed / name).assign(source=name)
                     for name in cfg["paths"]["labelled_files"]], ignore_index=True)
    labelled = pd.read_csv(root / cfg["paths"]["work_dir"] / "labelled.csv")
    return {"raw": raw, "labelled": labelled}


def audit(frame: pd.DataFrame) -> dict:
    numeric = [c for c in NUMERIC_FEATURES if c in frame.columns]
    medians = {c: float(frame[c].median()) for c in numeric}
    columns = [c for c in frame.columns if c != "record_id"]
    return {
        "rows": int(len(frame)),
        "dtypes": {c: str(t) for c, t in frame.dtypes.items()},
        "exact_duplicate_rows": int(frame.duplicated(subset=columns).sum()),
        "record_id_unique": bool(frame["record_id"].is_unique),
        "missing_rate": {c: round(float(frame[c].isna().mean()), 4) for c in frame.columns},
        "longest_run": {c: longest_identical_run(frame[c]) for c in numeric},
        "distinct_values": {c: int(frame[c].nunique()) for c in numeric},
        "median": medians,
        "equal_to_train_median": {c: int((frame[c] == medians[c]).sum()) for c in numeric},
        "wait_min_differs_from_original": (int((frame[TARGET] != frame["wait_min_original"]).sum())
                                           if "wait_min_original" in frame.columns else None),
    }


def _quantiles(values: pd.Series) -> dict:
    return {"n": int(len(values)), "min": float(values.min()), "p10": float(values.quantile(0.10)),
            "p50": float(values.quantile(0.50)), "p90": float(values.quantile(0.90)),
            "max": float(values.max()), "mean": round(float(values.mean()), 2),
            "skew": round(float(stats.skew(values)), 3)}


def target_profile(frame: pd.DataFrame) -> dict:
    month = pd.to_datetime(frame["date"]).dt.month
    by_month = {int(m): _quantiles(frame.loc[month == m, TARGET]) for m in sorted(month.unique())}
    wing_month = (frame.assign(month=month).pivot_table(index="wing", columns="month", values=TARGET,
                                                        aggfunc="mean").round(1))
    high = frame[frame[TARGET] > HIGH_WAIT_MIN]
    return {
        "overall": _quantiles(frame[TARGET]),
        "jan_jun": _quantiles(frame.loc[month.isin(PRE_SURGE_MONTHS), TARGET]),
        "jul_aug": _quantiles(frame.loc[month.isin(SURGE_MONTHS), TARGET]),
        "by_month": by_month,
        "mean_wait_by_wing_and_month": {
            w: {int(m): (None if pd.isna(v) else float(v)) for m, v in row.items()}
            for w, row in wing_month.iterrows()},
        "waits_above_200": {"count": int(len(high)), "record_ids": high["record_id"].tolist()},
    }


def shift_profile(frame: pd.DataFrame) -> dict:
    """How far July-August moved away from January-June, per numeric feature and for the target."""
    month = pd.to_datetime(frame["date"]).dt.month
    before, after = frame[month.isin(PRE_SURGE_MONTHS)], frame[month.isin(SURGE_MONTHS)]
    out = {}
    for column in (*NUMERIC_FEATURES, TARGET):
        a, b = before[column].dropna(), after[column].dropna()
        ks = stats.ks_2samp(a, b)
        out[column] = {"ks_statistic": round(float(ks.statistic), 4), "ks_p_value": float(ks.pvalue),
                       "wasserstein": round(float(stats.wasserstein_distance(a, b)), 4),
                       "mean_jan_jun": round(float(a.mean()), 3), "mean_jul_aug": round(float(b.mean()), 3),
                       "max_jan_jun": float(a.max()), "max_jul_aug": float(b.max())}
    return out


def build_report(views: dict[str, pd.DataFrame]) -> dict:
    report: dict = {"note": "Descriptive only. Not used to choose features or tune (protocol S1)."}
    for name, frame in views.items():
        report[name] = {**audit(frame), "target": target_profile(frame),
                        "shift_jan_jun_vs_jul_aug": shift_profile(frame)}
    report["leakage_table"] = [{"column": c, "meaning": m, "known_at_prediction_time": k, "note": n}
                               for c, m, k, n in LEAKAGE_TABLE]
    return report


# ---------------------------------------------------------------------------------------------- charts
def _style(ax, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=10, length=0)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=10)


def _titles(fig, title: str, subtitle: str) -> None:
    fig.text(0.06, 0.965, title, fontsize=14, fontweight="bold", color=INK, va="top")
    fig.text(0.06, 0.925, subtitle, fontsize=10, color=MUTED, va="top")


def chart_target_by_month(frame: pd.DataFrame, path: Path) -> None:
    month = pd.to_datetime(frame["date"]).dt.month
    table = frame.assign(month=month).pivot_table(index="month", columns="wing", values=TARGET, aggfunc="mean")
    fig, ax = plt.subplots(figsize=(9, 5.2), facecolor=SURFACE)
    fig.subplots_adjust(top=0.82, left=0.08, right=0.84, bottom=0.12)
    for colour, wing in zip(SERIES, table.columns, strict=False):
        ax.plot(table.index, table[wing], color=colour, linewidth=2, marker="o", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=2)
    # End labels: keep at least `gap` minutes apart so close lines do not print on top of each other.
    gap = 4.0
    ends = sorted(((float(table[w].iloc[-1]), w) for w in table.columns))
    placed: list[float] = []
    for value, _ in ends:
        placed.append(value if not placed else max(value, placed[-1] + gap))
    for (value, wing), y in zip(ends, placed, strict=True):
        ax.annotate(f"{wing} ({value:.0f})", (table.index[-1], y), xytext=(8, 0), textcoords="offset points",
                    color=INK, fontsize=10, va="center")
    _style(ax, "Mean wait (minutes)")
    ax.set_xticks(table.index)
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug"][: len(table.index)])
    _titles(fig, "Mean wait per month and wing", "1,300 labelled visits, Jan-Aug")
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def chart_missingness(raw: dict, path: Path) -> None:
    columns = list(raw["median"])
    equal = [raw["equal_to_train_median"][c] / raw["rows"] * 100 for c in columns]
    runs = [raw["longest_run"][c] for c in columns]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 5.2), facecolor=SURFACE)
    fig.subplots_adjust(top=0.8, left=0.18, right=0.97, bottom=0.12, wspace=0.55)
    positions = np.arange(len(columns))
    for ax, values, label in ((left, equal, "Rows equal to the column median (%)"),
                              (right, runs, "Longest run of identical values")):
        ax.barh(positions, values, color=SERIES[0], height=0.55)
        ax.set_yticks(positions)
        ax.set_yticklabels(columns, color=INK, fontsize=10)
        ax.invert_yaxis()
        ax.set_facecolor(SURFACE)
        ax.grid(axis="x", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=10, length=0)
        ax.set_xlabel(label, color=MUTED, fontsize=10)
        for y, value in zip(positions, values, strict=True):
            ax.text(value, y, f"  {value:.1f}" if isinstance(value, float) else f"  {value}",
                    va="center", color=INK, fontsize=9)
        ax.set_xlim(0, (max(values) * 1.18) or 1)
    _titles(fig, "Values equal to the column median, and runs of identical values",
            "Raw labelled data. A high share is normal for whole-number columns with few levels "
            "(doctors, hour)")
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def chart_feature_shift(frame: pd.DataFrame, path: Path) -> None:
    month = pd.to_datetime(frame["date"]).dt.month
    before, after = frame[month.isin(PRE_SURGE_MONTHS)], frame[month.isin(SURGE_MONTHS)]
    columns = list(NUMERIC_FEATURES)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), facecolor=SURFACE)
    fig.subplots_adjust(top=0.84, left=0.06, right=0.98, bottom=0.08, hspace=0.45, wspace=0.28)
    for ax, column in zip(axes.ravel(), columns, strict=False):
        edges = np.histogram_bin_edges(frame[column].dropna(), bins=20)
        ax.hist(before[column].dropna(), bins=edges, density=True, color=SERIES[0], alpha=0.85, label="Jan-Jun")
        ax.hist(after[column].dropna(), bins=edges, density=True, histtype="step", color=SERIES[1],
                linewidth=2, label="Jul-Aug")
        _style(ax, "")
        ax.set_title(column, color=INK, fontsize=10, loc="left")
        ax.set_yticks([])
    axes[0, 0].legend(frameon=False, fontsize=9, loc="upper right")
    _titles(fig, "Feature distributions before and after the July shift",
            "Jan-Jun (filled) vs Jul-Aug (outline)")
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# -------------------------------------------------------------------------------------------- markdown
def render_markdown(report: dict) -> str:
    raw, lab = report["raw"], report["labelled"]
    target, shift = raw["target"], raw["shift_jan_jun_vs_jul_aug"]
    missing = ", ".join(f"{c} {v:.1%}" for c, v in raw["missing_rate"].items() if v) or "none"
    lines = [
        "# Exploratory data analysis", "",
        "Descriptive only. Nothing here was used to choose features or tune a model.", "",
        "## What the data is", "",
        f"- Raw labelled rows: **{raw['rows']}** (`labelled.csv`: {lab['rows']}); exact duplicates: "
        f"{raw['exact_duplicate_rows']}; record ids unique: {raw['record_id_unique']}.",
        f"- Rows where the typo-corrected wait differs from the original: {raw['wait_min_differs_from_original']}.",
        f"- Missing values: {missing}.", "",
        "## Values equal to the column median, and runs of identical values", "",
        "| Column | Distinct values | Median | Rows equal to median | Share | Longest identical run |",
        "|---|---|---|---|---|---|"]
    for column, median in raw["median"].items():
        count = raw["equal_to_train_median"][column]
        lines.append(f"| {column} | {raw['distinct_values'][column]} | {median:g} | {count} | "
                     f"{count / raw['rows']:.1%} | {raw['longest_run'][column]} |")
    lines += ["", "A high share at the median is normal for whole-number columns with few levels "
              "(`doctors_on_duty`, `arrival_hour`). The anomaly is `lab_tests_pending`: a block of identical "
              "values that equals the column median is not plausible as real readings and is consistent with "
              "the earlier median imputation. It is still in the training data.", "",
              "## The target: wait in minutes", "",
              "| Period | n | min | p10 | p50 | p90 | max | mean | skew |", "|---|---|---|---|---|---|---|---|---|"]
    for label, block in (("Jan-Jun", target["jan_jun"]), ("Jul-Aug", target["jul_aug"]),
                         *((f"Month {m}", b) for m, b in target["by_month"].items())):
        lines.append(f"| {label} | {block['n']} | {block['min']:.0f} | {block['p10']:.0f} | {block['p50']:.0f} | "
                     f"{block['p90']:.0f} | {block['max']:.0f} | {block['mean']} | {block['skew']} |")
    lines += ["", f"Waits above {HIGH_WAIT_MIN} minutes: {target['waits_above_200']['count']}.", "",
              "## Shift, Jan-Jun vs Jul-Aug (two-sample KS and Wasserstein distance)", "",
              "| Variable | Mean Jan-Jun | Mean Jul-Aug | Max Jan-Jun | Max Jul-Aug | KS statistic | KS p-value | "
              "Wasserstein |", "|---|---|---|---|---|---|---|---|"]
    for column, row in shift.items():
        lines.append(f"| {column} | {row['mean_jan_jun']} | {row['mean_jul_aug']} | {row['max_jan_jun']:g} | "
                     f"{row['max_jul_aug']:g} | {row['ks_statistic']} | {row['ks_p_value']:.2g} | "
                     f"{row['wasserstein']} |")
    lines += ["", "p-values are shown for orientation only: rows within a day are not independent, so they "
              "overstate the evidence. Use the effect sizes.", "",
              "## Which columns may be used at prediction time", "",
              "| Column | Meaning | Known when the patient asks? | Note |", "|---|---|---|---|"]
    for row in report["leakage_table"]:
        known = "yes" if row["known_at_prediction_time"] else "no"
        lines.append(f"| {row['column']} | {row['meaning']} | {known} | {row['note']} |")
    lines += ["", "## Charts", "", "![Waits by month](target_by_month.png)", "",
              "![Imputation footprints](missingness.png)", "", "![Feature shift](feature_shift.png)", ""]
    return "\n".join(lines)


def run(out_dir: Path) -> dict:
    root = project_root()
    cfg = load_config(root)
    views = load_views(root, cfg)
    report = build_report(views)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eda.json").write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")
    (out_dir / "eda.md").write_text(render_markdown(report), encoding="utf-8")
    chart_target_by_month(views["raw"], out_dir / "target_by_month.png")
    chart_missingness(report["raw"], out_dir / "missingness.png")
    chart_feature_shift(views["raw"], out_dir / "feature_shift.png")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default="results/eda")
    args = parser.parse_args()
    out = Path(args.out)
    run(out if out.is_absolute() else project_root() / out)
    print(f"EDA written to {args.out}")


if __name__ == "__main__":
    main()
