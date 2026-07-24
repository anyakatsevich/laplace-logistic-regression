# Cached Array Provenance

This file documents the cached `.txt` arrays used by
`public_logreg_reproduction.ipynb` to regenerate the paper figures.  The notebook is
cached-by-default: leave the `REGENERATE_*` flags as `False` to load these
arrays, or set a flag to `True` to overwrite the corresponding files using the
parameters below.

## Figure 1b: Mean Approximation Error

Files:
- `data/la_err_mean.txt`
- `data/skew_err_mean.txt`

Generation cell:
- `REGENERATE_FIGURE1B_ARRAYS`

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
- `REGENERATE_FIGURE2A_ARRAYS`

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
- `REGENERATE_FIGURE2B_ARRAYS`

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

## Figure 3: Dimension Scaling

Files:
- `data/ltv_blue.txt`
- `data/ltv_red.txt`
- `data/norm_blue.txt`
- `data/norm_red.txt`

Generation cell:
- `REGENERATE_FIGURE3_ARRAYS`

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

## Coordinate Credible-Interval Table

File:
- `data/credible_interval_table_data.csv`

Generation cell:
- `RECOMPUTE_TABLE`

Implementation:
- `credible_interval_table.py`

Parameters:
- `d = 2`
- `beta = (1, 0)`
- `n_values = (20, 40, 80, 160)`
- `n_reps = 50`
- data RNG seed `20260722`
- feature scale `1.0`
- nominal interval level `95%`
- reported coordinate `b_1`
- posterior quadrature `grid_size = 401`

The CSV caches medians and interquartile ranges for the posterior left-tail,
right-tail, and central-mass probabilities of the ordinary-LA and skew-LA
intervals. It also records usable-replicate counts and coordinate skewness
diagnostics. All 50 replicates at each displayed value of `n` admitted both
skew-LA quantiles on the principal strictly increasing branch of the corrected
CDF.
