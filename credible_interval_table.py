"""Reproducible d=2 logistic-regression credible-interval table experiment."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from logistic_regression import LogisticLaplace, generate_data, psi_triple_prime


def _coefficients(b_hat, X, H_V, coordinate):
    Sigma = np.linalg.solve(H_V, np.eye(H_V.shape[0]))
    sigma = np.sqrt(Sigma[coordinate, coordinate])
    kappa = psi_triple_prime(X @ b_hat)
    X_Sigma = X @ Sigma
    u = X_Sigma[:, coordinate] / sigma
    h = np.sum(X_Sigma * X, axis=1)
    return Sigma, sigma, np.sum(kappa * u**3), np.sum(kappa * u * (h - u**2))


def _corrected_cdf(z, a, b):
    return norm.cdf(z) + norm.pdf(z) * (a * (z**2 + 2.0) + 3.0 * b) / 6.0


def _density_factor(z, a, b):
    return 1.0 - (a * z**3 + 3.0 * b * z) / 6.0


def _corrected_interval_quantiles(q_lo, q_hi, a, b):
    """Invert both levels on the principal strictly increasing CDF branch."""
    polynomial = np.trim_zeros(np.array([a, 0.0, 3.0 * b, -6.0]), trim="f")
    roots = np.roots(polynomial) if len(polynomial) > 1 else np.array([])
    roots = np.sort(roots.real[np.abs(roots.imag) < 1e-10])
    roots = roots[np.r_[True, np.diff(roots) > 1e-8]]
    boundaries = np.r_[-np.inf, roots, np.inf]

    positive_segments = []
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        if np.isneginf(left) and np.isposinf(right):
            probe = 0.0
        elif np.isneginf(left):
            probe = right - 1.0
        elif np.isposinf(right):
            probe = left + 1.0
        else:
            probe = (left + right) / 2.0
        if _density_factor(probe, a, b) > 0:
            if positive_segments and positive_segments[-1][1] == left:
                positive_segments[-1] = (positive_segments[-1][0], right)
            else:
                positive_segments.append((left, right))

    principal = [branch for branch in positive_segments if branch[0] <= 0 <= branch[1]]
    if not principal:
        raise RuntimeError("No principal positive monotone branch was found.")
    left, right = principal[0]
    cdf_left = 0.0 if np.isneginf(left) else _corrected_cdf(left, a, b)
    cdf_right = 1.0 if np.isposinf(right) else _corrected_cdf(right, a, b)
    if not (cdf_left < q_lo < q_hi < cdf_right):
        raise RuntimeError(
            "The principal positive monotone branch does not contain both desired CDF levels."
        )

    lo, hi = left, right
    if np.isneginf(lo):
        lo = -8.0
        while _corrected_cdf(lo, a, b) >= q_lo:
            lo *= 2.0
    if np.isposinf(hi):
        hi = 8.0
        while _corrected_cdf(hi, a, b) <= q_hi:
            hi *= 2.0
    return tuple(brentq(lambda z: _corrected_cdf(z, a, b) - q, lo, hi) for q in (q_lo, q_hi))


def _posterior_grid_2d(b_hat, Sigma, X, Y, n_grid):
    widths = 7.0 * np.sqrt(np.diag(Sigma))
    axis0 = np.linspace(b_hat[0] - widths[0], b_hat[0] + widths[0], n_grid)
    axis1 = np.linspace(b_hat[1] - widths[1], b_hat[1] + widths[1], n_grid)
    B0, B1 = np.meshgrid(axis0, axis1, indexing="ij")
    points = np.column_stack((B0.ravel(), B1.ravel()))
    values = np.empty(len(points))
    for start in range(0, len(points), 4096):
        stop = min(start + 4096, len(points))
        eta = points[start:stop] @ X.T
        values[start:stop] = np.logaddexp(0.0, eta).sum(axis=1) - eta @ Y
    mass = np.exp(-(values - values.min())).reshape(n_grid, n_grid)
    mass /= mass.sum()
    return (axis0, axis1), (mass.sum(axis=1), mass.sum(axis=0))


def _tail_summary(reference, coordinate, lower, upper):
    axis, marginal = reference[0][coordinate], reference[1][coordinate]
    cdf = np.cumsum(marginal)
    left = np.interp(lower, axis, cdf, left=0.0, right=1.0)
    right = 1.0 - np.interp(upper, axis, cdf, left=0.0, right=1.0)
    return left, right, 1.0 - left - right


def _summary(values):
    values = np.asarray(values, dtype=float)
    return {"median": np.median(values), "q25": np.quantile(values, 0.25), "q75": np.quantile(values, 0.75)}


def recompute_credible_interval_table(
    cache_path: Path,
    n_values=(20, 40, 80, 160),
    n_reps=50,
    grid_size=401,
    coordinate=0,
    alpha=0.05,
    seed=20260722,
):
    """Run the full simulation, write its cached summaries, and return the rows."""
    cache_path = Path(cache_path)
    rng = np.random.default_rng(seed)
    q_lo, q_hi = alpha / 2.0, 1.0 - alpha / 2.0
    table_metrics = ("la_left", "la_right", "la_mass", "skew_left", "skew_right", "skew_mass")
    diagnostic_metrics = ("abs_a_1", "abs_b_1", "abs_a_2", "abs_b_2")
    rows = []

    for n_current in n_values:
        metrics = {metric: [] for metric in table_metrics}
        diagnostics = {metric: [] for metric in diagnostic_metrics}
        failures = []
        for replicate in range(n_reps):
            X, Y = generate_data(n_current, 2, np.array([1.0, 0.0]), rng=rng, scale=1.0)
            try:
                fitted = LogisticLaplace(Sigma0_inv=None).fit(X, Y, compute_ebar3=False)
                coefficients = [_coefficients(fitted.b_hat, X, fitted.H_V, j) for j in range(2)]
                Sigma, sigma, a, b = coefficients[coordinate]
                la_interval = tuple(fitted.b_hat[coordinate] + sigma * norm.ppf(q) for q in (q_lo, q_hi))
                skew_z = _corrected_interval_quantiles(q_lo, q_hi, a, b)
                skew_interval = tuple(fitted.b_hat[coordinate] + sigma * z for z in skew_z)
                reference = _posterior_grid_2d(fitted.b_hat, Sigma, X, Y, grid_size)
            except (np.linalg.LinAlgError, RuntimeError, ValueError) as error:
                failures.append(f"replicate {replicate + 1}: {error}")
                continue

            for prefix, interval in (("la", la_interval), ("skew", skew_interval)):
                left, right, mass = _tail_summary(reference, coordinate, *interval)
                metrics[f"{prefix}_left"].append(left)
                metrics[f"{prefix}_right"].append(right)
                metrics[f"{prefix}_mass"].append(mass)
            diagnostics["abs_a_1"].append(abs(coefficients[0][2]))
            diagnostics["abs_b_1"].append(abs(coefficients[0][3]))
            diagnostics["abs_a_2"].append(abs(coefficients[1][2]))
            diagnostics["abs_b_2"].append(abs(coefficients[1][3]))

        if not metrics["la_left"]:
            raise RuntimeError(f"No usable corrected intervals for n={n_current}.")
        row = {"n": n_current, "n_used": len(metrics["la_left"]), "n_requested": n_reps}
        for metric in table_metrics:
            row.update({f"{metric}_{statistic}": value for statistic, value in _summary(metrics[metric]).items()})
        for metric in diagnostic_metrics:
            row.update({f"{metric}_{statistic}": value for statistic, value in _summary(diagnostics[metric]).items()})
        rows.append(row)
        print(f"n={n_current}: used {row['n_used']}/{n_reps}; failures={len(failures)}")

    with cache_path.open("w", newline="") as cache_file:
        writer = csv.DictWriter(cache_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Cached table data: {cache_path}")
    return rows


def load_credible_interval_table(cache_path: Path):
    with Path(cache_path).open(newline="") as cache_file:
        return list(csv.DictReader(cache_file))
