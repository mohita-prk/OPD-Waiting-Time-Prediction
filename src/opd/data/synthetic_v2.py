"""SYNTHETIC OPD data, variant 2: the same structure as ``synthetic.py`` but a realistic NOISE SHAPE.

Everything here produces SYNTHETIC data. The first generator (``synthetic.py``, seed 20261127, REGISTERED) adds symmetric
Gaussian noise with an SD of about 5 minutes. Real waits (CDC NHAMCS 2019, REAL data from US emergency departments) are
right-skewed, heavy-tailed, have a point mass near zero and differ a lot between units (intraclass correlation 0.37 on the
log scale). This module keeps the registered generator untouched, imports its structural pieces, and replaces only the
noise.

IMPORTANT LIMIT (an ASSUMPTION, not a finding). NHAMCS waits come from US emergency departments with a median of 15
minutes; the synthetic waits are 75 to 140 minutes with a linear signal. Only the dimensionless SHAPE of the real waits
can be borrowed (skew, tail, spread relative to the centre, hospital share of variance), never their scale, and applying
that shape to outpatient-like data is an assumption. The new set is NOT realistic about outpatient clinics; it only has a
more realistic noise shape under that stated assumption.

The noise model (all numbers in ``config/synth_v2.yaml``, fitted by ``fit_report`` on the REAL waits):

    W_i      = H_u(i) * E_i                       dimensionless wait ratio (real median = 1)
    H_u      = exp(sigma_hospital * b_u)          per-unit random effect, b_u ~ N(0, 1), unit = department x wing x month
    E_i      = 0 with probability zero_share, else a log-normal body spliced to a generalised-Pareto tail (median 1)
    W_i      is capped at shape_cap (the largest real wait over the real geometric mean)
    wait_i   = clip(round(signal_i + k * signal_i * (W_i - E[W])), lo, hi)

``E[W]`` (a fixed-seed simulation) makes the population noise mean zero, so the linear signal is still the conditional mean and the configured coefficients
keep their meaning. ``k`` is the scale rule: the median absolute noise over the whole set is set equal to that of the
old Gaussian generator (computed from its SDs in the same config), so the typical error stays comparable while the tail
does not.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import optimize, stats

from opd.config import project_root
from opd.data.schema import TARGET
from opd.data.synthetic import FEATURE_ORDER, _regime_of, generate_clean

HARD_WAIT_MAX = 600      # literal: the generator cap must never move with the schema's wait range
PROBS = (0.10, 0.50, 0.90, 0.99)
FAMILIES = {"lognormal": stats.lognorm, "gamma": stats.gamma, "weibull": stats.weibull_min, "loglogistic": stats.fisk}


def load_synth_v2_config(root: Path | None = None) -> dict:
    path = (root or project_root()) / "config" / "synth_v2.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- the fitted shape: LN body + GPD tail

def spliced_ppf(p: np.ndarray, sigma: float, tail_q: float, xi: float, beta: float) -> np.ndarray:
    """Quantile function of the unit-median shape: log-normal(0, sigma) up to ``tail_q``, generalised Pareto above."""
    p = np.asarray(p, dtype=float)
    u = np.exp(sigma * stats.norm.ppf(tail_q))
    body = np.exp(sigma * stats.norm.ppf(np.clip(p, 1e-12, tail_q)))
    tail = u + stats.genpareto.ppf(np.clip((p - tail_q) / (1 - tail_q), 0.0, 1 - 1e-12), xi, scale=beta)
    return np.where(p <= tail_q, body, tail)


def spliced_cdf(x: np.ndarray, sigma: float, tail_q: float, xi: float, beta: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    u = np.exp(sigma * stats.norm.ppf(tail_q))
    body = stats.norm.cdf(np.log(np.maximum(x, 1e-300)) / sigma)
    tail = tail_q + (1 - tail_q) * stats.genpareto.cdf(x - u, xi, scale=beta)
    return np.where(x <= u, body, tail)


def spliced_pdf(x: np.ndarray, sigma: float, tail_q: float, xi: float, beta: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    u = np.exp(sigma * stats.norm.ppf(tail_q))
    body = stats.lognorm.pdf(x, sigma)
    tail = (1 - tail_q) * stats.genpareto.pdf(x - u, xi, scale=beta)
    return np.where(x <= u, body, tail)


def spliced_mean(sigma: float, tail_q: float, xi: float, beta: float) -> float:
    """Exact mean of the spliced shape (finite only if xi < 1)."""
    if xi >= 1:
        raise ValueError("the spliced shape has an infinite mean when xi >= 1")
    z = stats.norm.ppf(tail_q)
    u = np.exp(sigma * z)
    return float(np.exp(sigma**2 / 2) * stats.norm.cdf(z - sigma) + (1 - tail_q) * (u + beta / (1 - xi)))


def fit_spliced(x: np.ndarray, tail_q: float = 0.90) -> dict:
    """Fit the shape to positive values: log-normal MLE for the body, GPD maximum likelihood above its ``tail_q`` quantile.

    Values are rescaled so the body has median 1; ``scale`` (= exp(mu)) is returned in the units of ``x``.
    """
    x = np.asarray(x, dtype=float)
    logs = np.log(x)
    mu, sigma = float(logs.mean()), float(logs.std())
    scale = float(np.exp(mu))
    u = scale * float(np.exp(sigma * stats.norm.ppf(tail_q)))
    excess = x[x > u] - u
    xi, _, beta = stats.genpareto.fit(excess, floc=0)
    return {"scale": scale, "sigma": sigma, "tail_q": tail_q, "xi": float(xi), "beta": float(beta) / scale,
            "n_exceed": int(len(excess))}


def _shape_params(p: dict) -> tuple[float, float, float, float]:
    return p["sigma"], p["tail_q"], p["xi"], p["beta"]


# --------------------------------------------------------------------------- tail index, ICC, Gaussian benchmark

def hill_alpha(x: np.ndarray, k: int) -> float:
    """Hill tail index alpha = 1 / mean(log(x_(i) / x_(k+1))) over the largest k values (needs x > 0, k < n)."""
    top = np.sort(np.asarray(x, dtype=float))[::-1]
    if not 0 < k < len(top):
        raise ValueError("k must be between 1 and n - 1")
    return float(1.0 / np.mean(np.log(top[:k] / top[k])))


def gpd_xi(x: np.ndarray, q: float) -> float:
    """Generalised-Pareto shape fitted by maximum likelihood to the exceedances over the q-quantile (location free)."""
    x = np.asarray(x, dtype=float)
    u = np.quantile(x, q)
    xi, _, _ = stats.genpareto.fit(x[x > u] - u, floc=0)
    return float(xi)


def anova_icc(values: np.ndarray, groups: np.ndarray) -> dict:
    """One-way random-effects ANOVA: between-group variance share (ICC1) with unbalanced groups."""
    values, groups = np.asarray(values, dtype=float), np.asarray(groups)
    labels, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    n, g = len(values), len(labels)
    if g < 2 or n <= g:
        raise ValueError("need at least two groups and more rows than groups")
    means = np.bincount(inverse, weights=values) / counts
    grand = values.mean()
    msb = float(np.sum(counts * (means - grand) ** 2) / (g - 1))
    msw = float(np.sum((values - means[inverse]) ** 2) / (n - g))
    n0 = (n - np.sum(counts**2) / n) / (g - 1)
    var_b = max((msb - msw) / n0, 0.0)
    return {"icc": float(var_b / (var_b + msw)), "var_between": float(var_b), "var_within": msw, "groups": int(g)}


def within_group_residuals(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Values minus their group mean, inflated by sqrt(n/(n-1)) so the group-mean estimation does not shrink them."""
    values, groups = np.asarray(values, dtype=float), np.asarray(groups)
    frame = pd.DataFrame({"v": values, "g": groups})
    mean = frame.groupby("g")["v"].transform("mean").to_numpy()
    size = frame.groupby("g")["v"].transform("size").to_numpy().astype(float)
    keep = size > 1
    return ((values - mean) * np.sqrt(size / np.maximum(size - 1, 1)))[keep]


def standardised_stats(x: np.ndarray, quantiles: tuple[float, ...] = (0.01, 0.10, 0.50, 0.90, 0.99, 0.999)) -> dict:
    """Dimensionless description of a sample: skew, excess kurtosis, robust-standardised quantiles, GPD tail shape.

    ``z = (x - median) / (1.4826 * MAD)`` is unchanged by moving or rescaling the data, so it can compare shapes whose
    scales differ (REAL ED minutes against SYNTHETIC outpatient minutes). A Gaussian has z-quantiles of -2.33, -1.28, 0,
    1.28, 2.33, 3.09 and GPD shape (xi) near -0.1.
    """
    x = np.asarray(x, dtype=float)
    median = float(np.median(x))
    mad = float(np.median(np.abs(x - median)) * 1.4826)
    z = (x - median) / mad
    return {"n": int(len(x)), "median": median, "mad_scaled": mad, "skew": float(stats.skew(x)), "excess_kurtosis": float(stats.kurtosis(x)),
            "z_quantiles": {f"p{q * 100:g}": float(np.quantile(z, q)) for q in quantiles},
            "gpd_xi_p90": gpd_xi(x, 0.90), "gpd_xi_p95": gpd_xi(x, 0.95),
            "ks_vs_gaussian": float(stats.kstest((x - x.mean()) / x.std(), "norm").statistic)}


def _simulate_ratio(xi: float, beta: float, sigma_e: float, sigma_b: float, tail_q: float, cap: float,
                    z: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Positive-part W = exp(sigma_b * z) * spliced(u), capped, for fixed standard-normal ``z`` and uniform ``u`` draws."""
    return np.minimum(np.exp(sigma_b * z) * spliced_ppf(u, sigma_e, tail_q, xi, beta), cap)


def calibrate_within_tail(positive: np.ndarray, sigma_e: float, sigma_b: float,
                          tail_qs: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9),
                          probs: tuple[float, ...] = (0.90, 0.95, 0.975, 0.99, 0.995, 0.999), n: int = 400_000,
                          seed: int = 0) -> dict:
    """Choose the within-unit tail (xi, beta) so that unit effect x within shape reproduces the REAL marginal quantiles.

    A tail fitted to hospital-centred residuals alone overshoots once an independent unit effect is multiplied in (real
    hospitals with large effects do not also have the heaviest within-hospital tails), so the tail is tuned on the
    quantity that matters, the marginal. Least squares on log quantiles at ``probs`` with common random numbers, for each
    splice point in ``tail_qs``; the splice point with the smallest error wins and every candidate is reported (the tail
    parameters are only weakly identified, which is itself a finding). The cap is the largest real ratio to the geometric
    mean (waits above 24 h were never recorded).
    """
    positive = np.asarray(positive, dtype=float)
    scale = float(np.exp(np.log(positive).mean()))
    cap = float(positive.max() / scale)
    real_q = np.quantile(positive / scale, probs)
    rng = np.random.default_rng(seed)
    z, u = rng.standard_normal(n), rng.uniform(0.0, 1.0, n)

    def simulated(tail_q: float, xi: float, log_beta: float) -> np.ndarray:
        sim = _simulate_ratio(xi, float(np.exp(log_beta)), sigma_e, sigma_b, tail_q, cap, z, u)
        return np.quantile(sim / np.median(sim), probs)

    candidates = []
    for tail_q in tail_qs:
        # start away from zero: Nelder-Mead takes a tiny first step along a coordinate that starts at exactly 0
        fit = optimize.minimize(lambda t, q=tail_q: float(np.sum((np.log(simulated(q, *t)) - np.log(real_q)) ** 2)),
                                np.array([0.3, np.log(2.0)]), method="Nelder-Mead")
        candidates.append({"tail_q": tail_q, "xi": float(fit.x[0]), "beta": float(np.exp(fit.x[1])),
                           "objective_sum_sq_log_error": float(fit.fun),
                           "quantile_relative_error": {f"p{p * 100:g}": float(v / r - 1)
                                                       for p, v, r in zip(probs, simulated(tail_q, *fit.x), real_q, strict=True)}})
    best = min(candidates, key=lambda c: c["objective_sum_sq_log_error"])
    return {"sigma": sigma_e, **best, "shape_cap": cap, "candidates": candidates}


# --------------------------------------------------------------------------- step 1: characterise the REAL waits

def _fit_row(name: str, dist, x: np.ndarray, params: tuple, n_free: int) -> dict:
    loglik = float(dist.logpdf(x, *params).sum()) if name != "lognormal_gpd" else float(
        np.log(np.maximum(spliced_pdf(x / params[0], *params[1:]) / params[0], 1e-300)).sum())
    cdf = (lambda v: dist.cdf(v, *params)) if name != "lognormal_gpd" else (
        lambda v: spliced_cdf(v / params[0], *params[1:]))
    ppf = (lambda p: dist.ppf(p, *params)) if name != "lognormal_gpd" else (
        lambda p: params[0] * spliced_ppf(p, *params[1:]))
    qs = {f"p{p * 100:g}": float(ppf(p)) for p in (*PROBS, 0.999)}
    emp = {f"p{p * 100:g}": float(np.quantile(x, p)) for p in (*PROBS, 0.999)}
    return {"family": name, "parameters": [float(v) for v in params], "n_free_parameters": n_free, "log_likelihood": loglik, "aic": 2 * n_free - 2 * loglik,
            "ks_distance": float(np.max(np.abs(cdf(np.sort(x)) - (np.arange(1, len(x) + 1) / len(x))))),
            "qq_relative_error": {k: qs[k] / emp[k] - 1 for k in qs}, "fitted_quantiles_min": qs}


def fit_families(x: np.ndarray, tail_q: float = 0.90) -> list[dict]:
    """Candidate families fitted by maximum likelihood to positive waits (location fixed at 0), plus LN body + GPD tail.

    ``ks_distance`` is the largest gap between the fitted and empirical CDF; ``qq_relative_error`` is fitted quantile over
    empirical quantile minus one. A family that fits badly is reported as such, not dropped.
    """
    x = np.asarray(x, dtype=float)
    rows = []
    for name, dist in FAMILIES.items():
        params = dist.fit(x, floc=0)
        rows.append(_fit_row(name, dist, x, params, len(params) - 1))
    sp = fit_spliced(x, tail_q)
    rows.append(_fit_row("lognormal_gpd", None, x, (sp["scale"], sp["sigma"], sp["tail_q"], sp["xi"], sp["beta"]), 4))
    rows[-1]["spliced_parameters"] = sp
    return rows


def _cluster_bootstrap(frame: pd.DataFrame, fn, reps: int, rng: np.random.Generator) -> np.ndarray:
    """Resample whole hospitals with replacement and apply ``fn(values, groups)``; returns the statistic per resample."""
    blocks = [g["v"].to_numpy() for _, g in frame.groupby("g")]
    out = []
    for _ in range(reps):
        pick = rng.integers(0, len(blocks), len(blocks))
        values = np.concatenate([blocks[i] for i in pick])
        groups = np.repeat(np.arange(len(pick)), [len(blocks[i]) for i in pick])
        out.append(fn(values, groups))
    return np.asarray(out)


def fit_report(wait: np.ndarray, hospital: np.ndarray, *, seed: int = 0, bootstrap_reps: int = 200,
               tail_q: float = 0.90, calibration_draws: int = 400_000) -> dict:
    """Everything step 1 asks for, from REAL waits (NHAMCS 2019, US emergency departments). Pure function of its inputs.

    Waits are whole minutes, so positive waits get a seeded uniform jitter of +-0.5 before the continuous fits (otherwise
    ties make the KS distance meaningless); the zeros are a point mass reported separately and left out of the fits.
    """
    rng = np.random.default_rng(seed)
    y, hospital = np.asarray(wait, dtype=float), np.asarray(hospital)
    positive = y >= 1
    xj = y[positive] + rng.uniform(-0.5, 0.5, int(positive.sum()))
    families = fit_families(xj, tail_q)
    scale = float(np.exp(np.log(xj).mean()))
    best_ks = min(families, key=lambda f: f["ks_distance"])["family"]
    best_aic = min(families, key=lambda f: f["aic"])["family"]

    # tail index: Hill on the positive jittered waits and GPD shape (xi), both over a grid of thresholds
    ks = [k for k in (50, 100, 200, 400, 800, 1600) if k < len(xj) // 2]
    hill = {str(k): hill_alpha(xj, k) for k in ks}
    gpd = {f"q{q}": gpd_xi(xj, q) for q in (0.80, 0.85, 0.90, 0.95, 0.975, 0.99)}
    frame = pd.DataFrame({"v": xj, "g": hospital[positive]})
    boot = _cluster_bootstrap(frame, lambda v, g: gpd_xi(v, 0.95), min(bootstrap_reps, 200), rng)

    # hospital share of variance, on log1p(all valid waits) (the figure quoted in the notes) and on log(positive waits)
    icc_all = anova_icc(np.log1p(y), hospital)
    icc_pos = anova_icc(np.log(xj), hospital[positive])
    f_all = pd.DataFrame({"v": np.log1p(y), "g": hospital})
    f_pos = pd.DataFrame({"v": np.log(xj), "g": hospital[positive]})
    icc_boot = _cluster_bootstrap(f_all, lambda v, g: anova_icc(v, g)["icc"], bootstrap_reps, rng)
    icc_pos_boot = _cluster_bootstrap(f_pos, lambda v, g: anova_icc(v, g)["icc"], bootstrap_reps, rng)

    # within-hospital residual shape on the log scale and its spliced fit (this is the shape the generator uses)
    resid = within_group_residuals(np.log(xj), hospital[positive])
    ratio = np.exp(resid)
    within = fit_spliced(ratio, tail_q)
    sigma_b = float(np.sqrt(icc_pos["var_between"]))
    calibrated = calibrate_within_tail(xj, within["sigma"], sigma_b, n=calibration_draws, seed=seed)
    within_stats = {"skew_log": float(stats.skew(resid)), "excess_kurtosis_log": float(stats.kurtosis(resid)),
                    "sd_log": float(resid.std()), "ks_vs_normal_log": float(stats.kstest(resid / resid.std(), "norm").statistic)}

    # how far the Gaussian assumption is from the real waits
    gaussian = stats.norm.fit(y)
    gauss_cdf = stats.norm.cdf(np.sort(y), *gaussian)
    empirical = (np.arange(1, len(y) + 1) / len(y))
    gauss = {"mean": float(gaussian[0]), "sd": float(gaussian[1]),
             "ks_distance": float(np.max(np.abs(gauss_cdf - empirical))),
             "share_fitted_below_zero": float(stats.norm.cdf(0, *gaussian)),
             "qq_relative_error": {f"p{p * 100:g}": float(stats.norm.ppf(p, *gaussian) / np.quantile(y, p) - 1) for p in (*PROBS, 0.999)},
             "real_skew": float(stats.skew(y)), "real_excess_kurtosis": float(stats.kurtosis(y)),
             "real_z_quantiles_vs_gaussian": standardised_stats(y)["z_quantiles"],
             "gaussian_z_quantiles": {f"p{q * 100:g}": float(stats.norm.ppf(q)) for q in (0.01, 0.10, 0.50, 0.90, 0.99, 0.999)}}

    grid = np.unique(np.concatenate([np.arange(1, 60), np.round(np.geomspace(60, y.max(), 60))]))
    survival = {"minutes": grid.tolist(), "survival": [float((y > g).mean()) for g in grid]}
    return {
        "label": "REAL (US emergency departments, NHAMCS 2019); fits describe the SHAPE of real waits only",
        "limit": ("NHAMCS waits are US ED waits with median 15 min; the synthetic waits are 75-140 min with a linear signal. "
                  "Only the dimensionless shape (CV, skew, tail index, hospital variance share) can be borrowed, never the scale; "
                  "applying it to the synthetic outpatient-like data is an ASSUMPTION."),
        "n_visits": int(len(y)), "n_hospitals": int(len(np.unique(hospital))),
        "ratio_shape": {"unit": "wait divided by the geometric mean of the positive waits (minutes)", "scale_min": scale,
                        "quantiles": {f"p{p * 100:g}": float(np.quantile(y / scale, p)) for p in (0.10, 0.50, 0.90, 0.99, 0.999)},
                        "mean": float(y.mean() / scale), "cv": float(y.std(ddof=1) / y.mean()), "max": float(y.max() / scale)},
        "summary": {"mean": float(y.mean()), "median": float(np.median(y)), "sd": float(y.std(ddof=1)),
                    "cv": float(y.std(ddof=1) / y.mean()), "skew": float(stats.skew(y)),
                    "p90": float(np.quantile(y, 0.9)), "p99": float(np.quantile(y, 0.99)), "max": float(y.max())},
        "zeros": {"n_positive_in_fits": int(positive.sum()), "share_exactly_zero": float((y == 0).mean()),
                  "share_le_1_min": float((y <= 1).mean()), "share_le_2_min": float((y <= 2).mean()),
                  "treatment": "zero waits are a point mass, excluded from the continuous fits and put back as zero_share"},
        "jitter": "positive waits jittered by uniform(-0.5, 0.5) with a fixed seed before fitting (whole-minute ties)",
        "families": families, "best_by_ks": best_ks, "best_by_aic": best_aic,
        "tail_index": {
            "method": "Hill alpha (top-k order statistics) and generalised-Pareto shape xi (MLE over a threshold), positive waits",
            "hill_alpha_by_k": hill, "gpd_xi_by_threshold_quantile": gpd,
            "gpd_xi_p95_cluster_bootstrap_ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "gpd_xi_range_over_thresholds": [min(gpd.values()), max(gpd.values())],
            "hill_alpha_range_over_k": [min(hill.values()), max(hill.values())],
            "reading": ("xi near 0 or below means no power-law tail (log-normal-like); alpha is only meaningful if it is "
                        "stable across k, and the range above shows whether it is")},
        "hospital_variance_share": {
            "log1p_all_valid_waits": {**icc_all, "ci95_cluster_bootstrap": [float(np.quantile(icc_boot, 0.025)), float(np.quantile(icc_boot, 0.975))]},
            "log_positive_waits": {**icc_pos, "ci95_cluster_bootstrap": [float(np.quantile(icc_pos_boot, 0.025)), float(np.quantile(icc_pos_boot, 0.975))]},
            "sigma_hospital_log_positive": sigma_b},
        "within_hospital_shape": {"log_residual": within_stats, "spliced_fit_of_ratio": within,
                                  "tail_calibrated_to_marginal": calibrated},
        "gaussian_assumption": gauss, "survival_curve": survival,
        "standardised_real": standardised_stats(y),
    }


def suggested_noise_block(report: dict) -> dict:
    """The ``noise:`` numbers of ``config/synth_v2.yaml`` as implied by a ``fit_report`` (rounded for the config)."""
    w = report["within_hospital_shape"]["tail_calibrated_to_marginal"]
    return {"zero_share": round(report["zeros"]["share_exactly_zero"], 4),
            "hospital_sigma_log": round(report["hospital_variance_share"]["sigma_hospital_log_positive"], 4),
            "shape_cap": round(w["shape_cap"], 1),
            "within": {"sigma": round(w["sigma"], 4), "tail_q": w["tail_q"], "xi": round(w["xi"], 4),
                       "beta": round(w["beta"], 4)}}


# --------------------------------------------------------------------------- step 2: the generator

def shape_mean(noise: dict, n: int = 2_000_000, seed: int = 0) -> float:
    """E[W] of the configured shape (zero mass, unit effect, spliced body, cap), by a fixed-seed simulation.

    Deterministic: the same draws every call. The standard error is well under 1% because the cap keeps the variance finite.
    """
    rng = np.random.default_rng(seed)
    unit = np.arange(n)
    return float(draw_shape(rng, n, unit, noise).mean())


def old_median_abs_noise(frame: pd.DataFrame, cfg: dict) -> float:
    """Median absolute noise of the OLD Gaussian generator on this frame's rows, from the SDs in the config.

    Solves mean_i(2 * Phi(m / sd_i) - 1) = 0.5 for m, where sd_i depends on the row's regime (month) and wing.
    """
    month = pd.to_datetime(frame["date"]).dt.month.to_numpy()
    sd = np.array([_regime_of(cfg, int(m))["noise_sd"][w] for m, w in zip(month, frame["wing"], strict=True)])
    lo, hi = 1e-6, float(sd.max()) * 6
    for _ in range(80):
        mid = (lo + hi) / 2
        if np.mean(2 * stats.norm.cdf(mid / sd) - 1) < 0.5:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def draw_shape(rng: np.random.Generator, n: int, unit: np.ndarray, noise: dict) -> np.ndarray:
    """The dimensionless wait ratio W for ``n`` rows whose per-unit random-effect index is ``unit`` (capped at shape_cap)."""
    w = noise["within"]
    effect = np.exp(noise["hospital_sigma_log"] * rng.standard_normal(int(unit.max()) + 1 if n else 1))
    within = spliced_ppf(rng.uniform(0.0, 1.0, n), w["sigma"], w["tail_q"], w["xi"], w["beta"])
    within = np.where(rng.uniform(0.0, 1.0, n) < noise["zero_share"], 0.0, within)
    return np.minimum(effect[unit] * within, noise["shape_cap"])


def _signal_config(cfg: dict) -> dict:
    """The old generator's config with the noise switched off and no clipping: ``generate_clean`` then returns the signal."""
    base = copy.deepcopy(cfg)
    for regime in base["regimes"]:
        regime["noise_sd"] = {wing: 0.0 for wing in regime["noise_sd"]}
    base["wait_clip_min"] = [-1e9, 1e9]
    return base


def generate_with_parts(cfg: dict | None = None, seed: int | None = None) -> tuple[pd.DataFrame, dict]:
    """The clean SYNTHETIC set plus the pieces behind its waits (signal, noise, W, scale k, uncapped waits)."""
    cfg = cfg or load_synth_v2_config()
    seed = cfg["seed"] if seed is None else seed
    noise_cfg = cfg["noise"]
    frame = generate_clean(_signal_config(cfg), seed)
    signal = frame[TARGET].to_numpy(dtype=float)               # the signal, rounded to whole minutes by the shared code
    month = pd.to_datetime(frame["date"]).dt.month.astype(str).to_numpy()
    unit_key = frame["department"].to_numpy() + "|" + frame["wing"].to_numpy() + "|" + month
    unit = pd.factorize(pd.Series(unit_key))[0]

    rng = np.random.default_rng(seed + 2)                      # +1 belongs to the fault injector
    w = draw_shape(rng, len(frame), unit, noise_cfg)
    base = np.maximum(signal, noise_cfg["signal_floor"]) * (w - shape_mean(noise_cfg))
    target = old_median_abs_noise(frame, cfg)
    k = float(target / np.median(np.abs(base)))
    noise = k * base
    lo, hi = cfg["wait_clip_min"]
    uncapped = np.round(signal + noise)
    out = frame.copy()
    out[TARGET] = np.clip(uncapped, lo, hi)
    out["source"] = "synthetic_v2"
    parts = {"signal": signal, "noise": noise, "shape_w": w, "scale_k": k, "target_median_abs_noise": target,
             "uncapped_wait": uncapped, "unit": unit, "n_units": int(unit.max()) + 1}
    return out[FEATURE_ORDER], parts


def generate_clean_v2(cfg: dict | None = None, seed: int | None = None) -> pd.DataFrame:
    """The fault-free SYNTHETIC ground truth, variant 2 (new seed, new start date, realistic noise shape)."""
    return generate_with_parts(cfg, seed)[0]


def old_generator_noise(old_cfg: dict, seed: int | None = None) -> np.ndarray:
    """Noise of the registered Gaussian generator, recovered as wait minus signal (same seed, noise switched off)."""
    seed = old_cfg["seed"] if seed is None else seed
    wait = generate_clean(old_cfg, seed)[TARGET].to_numpy(dtype=float)
    signal = generate_clean(_signal_config(old_cfg), seed)[TARGET].to_numpy(dtype=float)
    return wait - signal
