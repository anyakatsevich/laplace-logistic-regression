# Cached Array Provenance

This file documents the cached arrays used by
`public_logreg_reproduction.ipynb` to regenerate the paper figures. The notebook is
cached-by-default: leave the `RECOMPUTE_*` flags as `False` to load these
arrays, or set a flag to `True` to overwrite the corresponding file using the
parameters below.

## Figure 1b: Mean Approximation Error

Files:
- `data/la_err_mean.txt`
- `data/skew_err_mean.txt`

Generation cell:
- `RECOMPUTE_FIGURE1B_ARRAYS`

Parameters:
- `d = 2`
- `beta = (1, 0)`
- `n_range = np.arange(100, 1001, 100)`
- `n_reps = 10`
- data RNG seed `1`
- feature scale `2.0`
- posterior mean quadrature `grid_range = 8.0`
- posterior mean quadrature `n_grid = 500`

## Figure 2a: Posterior Probability Curves

Files:
- `data/pi_probs.txt`
- `data/skew_probs.txt`
- `data/meanprob_pi.txt`
- `data/meanprob_skewla.txt`

Generation cell:
- `RECOMPUTE_FIGURE2A_ARRAYS`

Parameters:
- `d = 2`
- `beta = (1, 0)`
- `n_left = [20, 30, 40, 60, 80, 100, 150, 200]`
- `n_reps = 10`
- data/MC RNG seed `3`
- feature scale `1.0`
- true probability quadrature `grid_range = 5.0`
- true probability quadrature `n_grid = 200`
- skew-LA probability `n_mc = 250_000`

## Figure 2b: Probability Approximation Error

Files:
- `data/la_err_prob.txt`
- `data/skew_err_prob.txt`

Generation cell:
- `RECOMPUTE_FIGURE2B_ARRAYS`

Parameters:
- `d = 2`
- `beta = (1, 0)`
- `n_right = np.arange(100, 1001, 100)`
- `n_reps = 20`
- data/MC RNG seed `22`
- feature scale `1.0`
- true probability quadrature `grid_range = 5.0`
- true probability quadrature `n_grid = 200`
- skew-LA probability `n_mc = 1_000_000`

## Figure 3a: Standardized Marginal CDFs

File:

- `data/standardized_marginal_cdf_q095.npz`

Generation cell:

- `RECOMPUTE_FIGURE3A_ARRAYS`

Parameters:

- `d = 2`, `n = 20`, coordinate `j = 1`, `beta = (1, 0)`
- quantile level `q = 0.95`
- data RNG seed `20260750`
- feature scale `1.0`
- posterior quadrature `grid_sd = 7.0`, `n_grid = 401`

The cache contains the standardized CDF grid, reference CDF values, analytic
skew coefficients, and the three displayed quantile markers.

The coefficients use the Section 3.2 convention
`a_j = sum_i kappa_i u_ij^3` and `b_j = sum_i kappa_i u_ij h_i`, so the
standardized corrected CDF is
`Phi(z) + phi(z) [a_j (z^2 - 1) + 3 b_j] / 6`.

## Figure 3b: Marginal-Quantile Error Rates

File:

- `data/marginal_quantile_q095_j1_rates.npz`

Generation cell:

- `RECOMPUTE_FIGURE3B_ARRAYS`

Parameters:

- `d = 2`, coordinate `j = 1`, `beta = (1, 0)`
- quantile level `q = 0.95`
- `n = [50, 75, 100, 150, 225, 325, 475, 700]`
- `n_reps = 30`
- data RNG seed `20260810`
- feature scale `1.0`
- posterior quadrature `grid_sd = 7.0`, `n_grid = 401`
- fits use `compute_ebar3 = False`
- accepted fits require a MAP gradient infinity norm at most `1e-5`

The cache contains the median errors, interquartile bands, usable-replicate
counts, and maximum accepted MAP-gradient norm at each sample size. It does not
cache or render the sandbox's per-sample-size results table.

## Figure 4: Dimension Scaling

Files:
- `data/ltv_blue.txt`
- `data/ltv_red.txt`
- `data/norm_blue.txt`
- `data/norm_red.txt`

Generation cell:
- `RECOMPUTE_FIGURE4_ARRAYS`

Parameters:
- `d_vals = np.arange(5, 81, 5)`
- `n_reps = 20`
- data/MC RNG seed `7`
- feature scale `1.0`
- blue curve: `n = 2 d^2`
- red curve: `n = d^{2.5}`
- fits use `compute_ebar3 = False`
- `L_TV` MC samples:
  - `20_000` for `d < 25`
  - `10_000` for `25 <= d < 50`
  - `5_000` for `d >= 50`
