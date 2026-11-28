"""Charts for the benchmark and the live replay (PNG, light surface, validated palette).

    python -m opd.cli.report [--benchmarks results/benchmarks] [--out results/charts]

Colours follow the entity, not its rank: the deployed pipeline is always blue, the old HGB
orange, the old Random Forest aqua, the intermediate hybrid yellow. Every chart has direct
labels (some of these hues are below 3:1 contrast on white) and its numbers are in the CSV/JSON
files next to it.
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

from opd.config import project_root  # noqa: E402

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
COLORS = {
    "hybrid_conformal_online": "#257de0",   # blue   (slot 1)
    "hgb": "#f47230",                       # orange (slot 2)
    "rf": "#00b894",                        # aqua   (slot 3)
    "hybrid_conformal": "#f2a600",          # yellow (slot 4)
    "hybrid": "#ee7fac",                    # magenta (slot 5): raw range, distinct from conformal
    "actual": INK,
}
NAMES = {
    "hybrid_conformal_online": "Hybrid + conformal + online",
    "hgb": "Old HGB",
    "rf": "Old Random Forest",
    "hybrid_conformal": "Hybrid + conformal",
    "hybrid": "Hybrid (raw range)",
    "actual": "Actual",
}
MARKERS = {"hybrid_conformal_online": "o", "hgb": "s", "rf": "^", "hybrid_conformal": "D", "hybrid": "v",
           "actual": "o"}


def _titles(fig, title: str, subtitle: str) -> None:
    fig.text(0.06, 0.965, title, fontsize=14, fontweight="bold", color=INK, va="top")
    fig.text(0.06, 0.925, subtitle, fontsize=10, color=MUTED, va="top")


def _axis_style(ax, ylabel: str, xlabel: str = "") -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=10, length=0)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=10)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=10)


def _style(ax, title: str, subtitle: str, ylabel: str, xlabel: str = "") -> None:
    _axis_style(ax, ylabel, xlabel)
    _titles(ax.figure, title, subtitle)


def _figure(width: float = 9.0, height: float = 5.2):
    fig, ax = plt.subplots(figsize=(width, height), facecolor=SURFACE)
    fig.subplots_adjust(left=0.09, right=0.69, top=0.80, bottom=0.14)
    return fig, ax


def _end_labels(ax, ends: list[tuple[str, float, str]], span: float) -> None:
    """Label line ends at the right, nudged apart so text never overlaps."""
    placed: list[float] = []
    for name, y, color in sorted(ends, key=lambda item: item[1]):
        target = y
        if placed and target - placed[-1] < span * 0.055:
            target = placed[-1] + span * 0.055
        placed.append(target)
        ax.annotate(name, xy=(1.0, target), xycoords=("axes fraction", "data"),
                    xytext=(10, 0), textcoords="offset points", va="center", fontsize=10,
                    color=INK, annotation_clip=False)
        ax.plot([1.0], [target], marker="s", markersize=7, color=color, clip_on=False,
                transform=ax.get_yaxis_transform())


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def chart_mae_by_window(windows: pd.DataFrame, out: Path) -> None:
    fig, ax = _figure()
    names = ["hybrid_conformal_online", "hgb", "rf"]
    ends = []
    for name in names:
        rows = windows[windows["candidate"] == name].sort_values("window")
        ax.plot(rows["window"].str[-2:].astype(int), rows["mae"], color=COLORS[name], linewidth=2,
                marker=MARKERS[name], markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
        ends.append((NAMES[name], float(rows["mae"].iloc[-1]), COLORS[name]))
    ax.set_xticks(range(4, 9), ["Apr", "May", "Jun", "Jul", "Aug"])
    ax.axvspan(6.5, 8.5, color="#f4f4f4", zorder=0)
    ax.text(7.5, ax.get_ylim()[0] + 0.15, "demand surge", ha="center", va="bottom", color=MUTED, fontsize=10)
    _end_labels(ax, ends, ax.get_ylim()[1])
    _style(ax, "The new pipeline absorbs the July surge; old models catch up by August",
           "Minutes of average absolute error (MAE), each month predicted from earlier months only",
           "MAE (minutes)")
    _save(fig, out / "mae_by_month.png")


def chart_coverage(windows: pd.DataFrame, out: Path) -> None:
    fig, ax = _figure()
    names = ["hybrid", "hybrid_conformal", "hybrid_conformal_online"]
    ends = []
    for name in names:
        rows = windows[windows["candidate"] == name].sort_values("window")
        ax.plot(rows["window"].str[-2:].astype(int), rows["coverage"] * 100, color=COLORS[name],
                linewidth=2, marker=MARKERS[name], markersize=8, markeredgecolor=SURFACE,
                markeredgewidth=2)
        ends.append((NAMES[name], float(rows["coverage"].iloc[-1] * 100), COLORS[name]))
    ax.axhline(80, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(4.05, 81, "target 80%", color=MUTED, fontsize=10)
    ax.set_ylim(40, 100)
    ax.set_xticks(range(4, 9), ["Apr", "May", "Jun", "Jul", "Aug"])
    _end_labels(ax, ends, 60)
    _style(ax, "Range coverage reaches the 80% target, except in the July surge",
           "Share of actual waits inside the predicted 10th-90th percentile range; calibration lags the first surge month",
           "Coverage (%)")
    _save(fig, out / "range_coverage.png")


def chart_extrapolation(predictions: pd.DataFrame, out: Path) -> None:
    data = predictions[predictions["window"].isin(["2026-07", "2026-08"])].copy()
    data["predicted"] = data["estimate"].where(data["estimate"].notna(), data["p50"])
    bins = np.arange(30, 130, 10)
    data["bin"] = pd.cut(data["patients_ahead"], bins=bins, right=False)
    fig, ax = _figure()
    centers = bins[:-1] + 5
    actual = data[data["candidate"] == "hgb"].groupby("bin", observed=True)["actual"].mean()
    ax.plot(centers[: len(actual)], actual.to_numpy(), color=COLORS["actual"], linewidth=2, marker="o",
            markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
    ends = [(NAMES["actual"], float(actual.iloc[-1]), INK)]
    for name in ["hybrid_conformal_online", "hgb", "rf"]:
        series = data[data["candidate"] == name].groupby("bin", observed=True)["predicted"].mean()
        ax.plot(centers[: len(series)], series.to_numpy(), color=COLORS[name], linewidth=2,
                marker=MARKERS[name], markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
        ends.append((NAMES[name], float(series.iloc[-1]), COLORS[name]))
    ax.axvline(80, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.set_xlim(30, 120)
    ax.text(79, ax.get_ylim()[1] * 0.985, "largest queue before July: 80", ha="right", va="top",
            color=MUTED, fontsize=10)
    _end_labels(ax, ends, ax.get_ylim()[1] - ax.get_ylim()[0])
    _style(ax, "Old models fall behind as queues grow; the hybrid keeps climbing",
           "Average predicted vs actual wait by patients ahead, July-August test months",
           "Wait (minutes)", "Patients ahead")
    _save(fig, out / "extrapolation.png")


def chart_new_wing(predictions: pd.DataFrame, out: Path) -> None:
    in_surge = predictions["window"].isin(["2026-07", "2026-08"])
    data = predictions[in_surge & (predictions["wing"] == "New Wing")]
    data = data.assign(predicted=data["estimate"].where(data["estimate"].notna(), data["p50"]))
    fig, ax = _figure()
    ends = []
    for name in ["hybrid_conformal_online", "hybrid_conformal", "hgb"]:
        rows = data[data["candidate"] == name].sort_values(["date", "record_id"]).reset_index(drop=True)
        rolling = (rows["predicted"] - rows["actual"]).rolling(12, min_periods=6).mean()
        ax.plot(rows.index, rolling, color=COLORS[name], linewidth=2)
        last = rolling.dropna()
        ends.append((NAMES[name], float(last.iloc[-1]), COLORS[name]))
    ax.axhline(0, color=MUTED, linewidth=1)
    _end_labels(ax, ends, ax.get_ylim()[1] - ax.get_ylim()[0])
    _style(ax, "The online correction finds the New Wing surge; static models never do",
           "Rolling average of (predicted - actual) over 12 New Wing patients, Jul-Aug; "
           "below 0 = told too short",
           "Predicted minus actual (minutes)", "New Wing patients, in order of arrival")
    _save(fig, out / "new_wing_adaptation.png")


def chart_wing_error(bench: dict, out: Path) -> None:
    fig, ax = _figure()
    wings = ["Old Wing", "New Wing", "Annexe"]
    names = ["hybrid_conformal_online", "hgb", "rf"]
    width = 0.26
    for i, name in enumerate(names):
        values = [bench["periods"][name]["drift"]["wing_mae"][w] for w in wings]
        positions = np.arange(len(wings)) + (i - 1) * (width + 0.03)
        bars = ax.bar(positions, values, width, color=COLORS[name], label=NAMES[name])
        for bar, value in zip(bars, values, strict=True):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.6, f"{value:.1f}", ha="center",
                    fontsize=9, color=INK)
    ax.set_xticks(range(len(wings)), wings)
    ax.legend(frameon=False, loc="upper left", fontsize=10, labelcolor=INK)
    _style(ax, "Error by wing during the July-August surge",
           "Mean absolute error in minutes; lower is better", "MAE (minutes)")
    _save(fig, out / "error_by_wing_surge.png")


def chart_replay(replay: pd.DataFrame, out: Path) -> None:
    """Live replay through the running API: error trace and the per-wing correction."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 7.2), facecolor=SURFACE, sharex=True)
    fig.subplots_adjust(left=0.09, right=0.78, top=0.86, bottom=0.09, hspace=0.18)
    colors = {"Old Wing": "#257de0", "New Wing": "#f47230", "Annexe": "#00b894"}
    for wing, color in colors.items():
        rows = replay[replay["wing"] == wing]
        rolling = (rows["estimate"] - rows["actual"]).rolling(12, min_periods=6).mean()
        top.plot(rows["i"], rolling, color=color, linewidth=2)
        bottom.step(rows["i"], rows["wing_correction"].ffill(), color=color, linewidth=2, where="post")
        for axis, series in ((top, rolling.dropna()), (bottom, rows["wing_correction"].ffill())):
            if len(series):
                axis.annotate(wing, xy=(1.0, float(series.iloc[-1])), xycoords=("axes fraction", "data"),
                              xytext=(10, 0), textcoords="offset points", va="center", fontsize=10,
                              color=INK, annotation_clip=False)
    top.axhline(0, color=MUTED, linewidth=1)
    _axis_style(top, "Estimate minus actual (min)")
    _axis_style(bottom, "Wing correction (min)", "Requests, in order of arrival")
    _titles(fig, "Live replay of July-August through the running API",
            "Top: rolling error of the headline estimate. Bottom: correction learned per wing.")
    _save(fig, out / "live_replay.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", default="results/benchmarks")
    parser.add_argument("--out", default="results/charts")
    args = parser.parse_args()
    root = project_root()
    bench_dir, out = root / args.benchmarks, root / args.out
    windows = pd.read_csv(bench_dir / "benchmark_windows.csv")
    predictions = pd.read_csv(bench_dir / "benchmark_predictions.csv")
    bench = json.loads((bench_dir / "benchmark.json").read_text(encoding="utf-8"))
    chart_mae_by_window(windows, out)
    chart_coverage(windows, out)
    chart_extrapolation(predictions, out)
    chart_new_wing(predictions, out)
    chart_wing_error(bench, out)
    print("charts written to", out)


if __name__ == "__main__":
    main()
