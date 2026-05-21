"""
Logistic regression model from Section 5 of:
  "The Laplace Approximation Accuracy in High Dimensions:
   A Refined Analysis and New Skew Adjustment" (Katsevich, AOS 2404-035R2)

Section 5 studies a posterior for logistic regression with Gaussian design
and a flat or Gaussian prior on the coefficient vector b in R^d.

Model (Section 5.1):
  X_i  i.i.d. ~ N(0, I_d),   i = 1, ..., n
  Y_i | X_i   ~ Bernoulli(sigma(b^T X_i)),  b in R^d unknown
  sigma(t) = 1 / (1 + exp(-t))
  psi(t)   = log(1 + exp(t))   [antiderivative of sigma]

Negative log-posterior (eq. 5.2):
  V(b) = - sum_i [ Y_i * X_i^T b - psi(X_i^T b) ] + (1/2) b^T Sigma0_inv b

Laplace approximation (LA):
  gamma_hat = N(b_hat, H_V^{-1}),   b_hat = argmin V(b)

Hessian at mode (eq. 5.3):
  H_V = sum_i psi''(b_hat^T X_i) X_i X_i^T + Sigma0_inv
  where psi''(t) = sigma(t)(1 - sigma(t))

Skew correction function (eq. 5.4):
  S(b) = -(1/6) sum_i psi'''(b_hat^T X_i) (b^T X_i - b_hat^T X_i)^3
  where psi'''(t) = sigma(t)(1 - sigma(t))(1 - 2*sigma(t))

Mean skew correction (eq. 5.5):
  delta_b_hat = -(1/2) sum_i psi'''(b_hat^T X_i) (X_i^T H_V^{-1} X_i) H_V^{-1} X_i

Skew-corrected LA mean:
  b_hat_S = b_hat + delta_b_hat    [eq. 1.7]

Numerics (Section 5.3): flat prior (Sigma0_inv = 0), beta = e_1 = (1, 0, ..., 0).
"""

import warnings
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit  # expit(t) = sigma(t) = 1/(1+exp(-t))

# NumPy 2.0 + macOS Accelerate BLAS can raise spurious matmul overflow/divide
# warnings during L-BFGS-B iterations; results are numerically correct.
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*matmul.*")


# ---------------------------------------------------------------------------
# Core scalar functions
# ---------------------------------------------------------------------------

def sigma(t):
    """Sigmoid / logistic function sigma(t) = 1 / (1 + exp(-t))."""
    return expit(t)


def psi(t):
    """Log-sum-exp  psi(t) = log(1 + exp(t)).  Numerically stable."""
    return np.log1p(np.exp(-np.abs(t))) + np.maximum(t, 0)


def psi_double_prime(t):
    """psi''(t) = sigma(t)(1 - sigma(t))."""
    s = expit(t)
    return s * (1.0 - s)


def psi_triple_prime(t):
    """psi'''(t) = sigma(t)(1 - sigma(t))(1 - 2*sigma(t))."""
    s = expit(t)
    return s * (1.0 - s) * (1.0 - 2.0 * s)


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------

def generate_data(n, d, beta, rng=None, scale=1.0):
    """
    Generate logistic regression data with Gaussian design.

    Parameters
    ----------
    n     : int   -- sample size
    d     : int   -- dimension
    beta  : array -- true coefficient vector, shape (d,)
    rng   : np.random.Generator or None
    scale : float -- standard deviation of each feature;
                     rows of X are i.i.d. N(0, scale^2 * I_d).  Default: 1.0.

    Returns
    -------
    X : (n, d) design matrix, rows i.i.d. N(0, scale^2 * I_d)
    Y : (n,)   binary labels, Y_i | X_i ~ Bernoulli(sigma(beta^T X_i))
    """
    if rng is None:
        rng = np.random.default_rng()
    X = rng.standard_normal((n, d)) * scale
    probs = sigma(X @ beta)
    Y = rng.binomial(1, probs).astype(float)
    return X, Y


# ---------------------------------------------------------------------------
# Negative log-posterior V(b) and its gradient
# ---------------------------------------------------------------------------

def neg_log_posterior(b, X, Y, Sigma0_inv=None):
    """
    V(b) = -log pi(b | data)  (up to an additive constant).

    V(b) = -sum_i [Y_i X_i^T b - psi(X_i^T b)] + (1/2) b^T Sigma0_inv b

    Parameters
    ----------
    b          : (d,)   coefficient vector
    X          : (n, d) design matrix
    Y          : (n,)   binary labels
    Sigma0_inv : (d, d) or None -- prior precision; None => flat prior

    Returns
    -------
    scalar value of V(b)
    """
    with np.errstate(over="ignore", invalid="ignore"):
        eta = X @ b                       # (n,)
        nll = -np.sum(Y * eta - psi(eta)) # negative log-likelihood
    if Sigma0_inv is not None:
        nll += 0.5 * b @ Sigma0_inv @ b
    return nll


def grad_neg_log_posterior(b, X, Y, Sigma0_inv=None):
    """
    Gradient of V(b) with respect to b.

    grad V(b) = -X^T (Y - sigma(X b)) + Sigma0_inv b

    Parameters
    ----------
    b          : (d,)
    X          : (n, d)
    Y          : (n,)
    Sigma0_inv : (d, d) or None

    Returns
    -------
    grad : (d,) gradient vector
    """
    with np.errstate(over="ignore", invalid="ignore"):
        eta = X @ b
        residual = sigma(eta) - Y         # (n,)  = sigma(Xb) - Y
    grad = X.T @ residual
    if Sigma0_inv is not None:
        grad += Sigma0_inv @ b
    return grad


# ---------------------------------------------------------------------------
# MAP estimate (mode of posterior)
# ---------------------------------------------------------------------------

def compute_map(X, Y, Sigma0_inv=None, b_init=None, tol=1e-10):
    """
    Compute b_hat = argmin V(b) via L-BFGS-B.

    Parameters
    ----------
    X          : (n, d)
    Y          : (n,)
    Sigma0_inv : (d, d) or None
    b_init     : (d,) or None -- initial guess; defaults to zeros
    tol        : float -- convergence tolerance

    Returns
    -------
    b_hat : (d,) MAP estimate
    """
    d = X.shape[1]
    if b_init is None:
        b_init = np.zeros(d)

    result = minimize(
        fun=neg_log_posterior,
        x0=b_init,
        jac=grad_neg_log_posterior,
        args=(X, Y, Sigma0_inv),
        method="L-BFGS-B",
        options={"gtol": tol, "ftol": tol * 1e-3, "maxiter": 5000},
    )
    if not result.success:
        import warnings
        warnings.warn(f"MAP optimization may not have converged: {result.message}")
    return result.x


# ---------------------------------------------------------------------------
# Laplace approximation quantities  (Lemma 5.1)
# ---------------------------------------------------------------------------

def compute_hessian(b_hat, X, Sigma0_inv=None):
    """
    H_V = nabla^2 V(b_hat)  (eq. 5.3)
        = sum_i psi''(b_hat^T X_i) X_i X_i^T  +  Sigma0_inv

    Parameters
    ----------
    b_hat      : (d,)
    X          : (n, d)
    Sigma0_inv : (d, d) or None

    Returns
    -------
    H_V : (d, d) Hessian matrix
    """
    eta = X @ b_hat                    # (n,)
    w = psi_double_prime(eta)          # (n,)  weights psi''(b_hat^T X_i)
    H_V = (X * w[:, None]).T @ X       # sum_i w_i X_i X_i^T
    if Sigma0_inv is not None:
        H_V += Sigma0_inv
    return H_V


def compute_skew_correction_function(b, b_hat, X, H_V_inv=None):
    """
    S(b) = -(1/6) sum_i psi'''(b_hat^T X_i) (b^T X_i - b_hat^T X_i)^3  (eq. 5.4)

    Parameters
    ----------
    b       : (d,) or (m, d) -- evaluation point(s)
    b_hat   : (d,)            -- MAP estimate
    X       : (n, d)
    H_V_inv : unused here (kept for API consistency)

    Returns
    -------
    S_val : scalar or (m,) array
    """
    eta_hat = X @ b_hat                # (n,)
    w = psi_triple_prime(eta_hat)      # (n,)  weights psi'''(b_hat^T X_i)

    b = np.atleast_2d(b)               # (m, d)
    # (b - b_hat)^T X_i  for each sample i and evaluation b
    diff = (b - b_hat[None, :]) @ X.T   # (m, n)
    cubic = diff ** 3                   # (m, n)
    S_val = -np.sum(w[None, :] * cubic, axis=1) / 6.0  # (m,)
    return S_val.squeeze()


def compute_mean_skew_correction(b_hat, X, H_V, Sigma0_inv=None):
    """
    delta_b_hat = -(1/2) sum_i psi'''(b_hat^T X_i) (X_i^T H_V^{-1} X_i) H_V^{-1} X_i
                  (eq. 5.5)

    This is the leading-order correction to b_hat as an approximation to
    the posterior mean: b_bar ≈ b_hat + delta_b_hat.

    Parameters
    ----------
    b_hat      : (d,)
    X          : (n, d)
    H_V        : (d, d) Hessian at b_hat
    Sigma0_inv : unused (kept for API consistency)

    Returns
    -------
    delta_b_hat : (d,) mean skew correction vector
    """
    eta_hat = X @ b_hat                    # (n,)
    w = psi_triple_prime(eta_hat)          # (n,)  weights psi'''(b_hat^T X_i)

    H_V_inv = np.linalg.solve(H_V, np.eye(H_V.shape[0]))
    H_inv_X = X @ H_V_inv.T          # (n, d)  =  X_i^T H_V^{-1}
    leverage = np.sum(X * H_inv_X, axis=1)  # (n,)  =  X_i^T H_V^{-1} X_i

    # -(1/2) sum_i w_i * leverage_i * (H_V^{-1} X_i)
    delta = -0.5 * np.sum(
        w[:, None] * leverage[:, None] * H_inv_X, axis=0
    )  # (d,)
    return delta


def compute_epsilon_bar3(b_hat, X, H_V):
    """
    Compute ebar_3 (Definition 2.11, eq. 2.5), the key quantity bounding
    leading-order terms.  For the logistic regression model the explicit
    formula is given at the bottom of p. 21:

      ebar_3^2 = max(
          sum_{l,m} a_l a_m (X_l^T H_V^{-1} X_m)^3,
          sum_{l,m} a_l a_m (X_l^T H_V^{-1} X_m)(X_l^T H_V^{-1} X_l)(X_m^T H_V^{-1} X_m)
      )
    where a_l = psi'''(X_l^T b_hat).

    Parameters
    ----------
    b_hat : (d,)
    X     : (n, d)
    H_V   : (d, d)

    Returns
    -------
    ebar_3 : scalar
    """
    eta_hat = X @ b_hat
    a = psi_triple_prime(eta_hat)   # (n,)  = a_l = psi'''(X_l^T b_hat)

    H_V_inv = np.linalg.solve(H_V, np.eye(H_V.shape[0]))
    H_inv_X = X @ H_V_inv.T        # (n, d)
    leverage = np.sum(X * H_inv_X, axis=1)   # (n,)  X_i^T H_V^{-1} X_i

    # G_{lm} = X_l^T H_V^{-1} X_m
    G = H_inv_X @ X.T              # (n, n)  but symmetrized below
    # Use A = outer(a, a)
    A = np.outer(a, a)             # (n, n)

    term1 = np.sum(A * G ** 3)
    term2 = np.sum(A * G * np.outer(leverage, leverage))

    ebar3_sq = max(term1, term2)
    return np.sqrt(max(ebar3_sq, 0.0))


# ---------------------------------------------------------------------------
# Leading-order TV term L_TV
# ---------------------------------------------------------------------------

def compute_ltv(b_hat, X, H_V, num_samples=100_000, rng=None, batch_size=500):
    """
    Monte Carlo estimate of the leading-order TV correction term:

        L_TV = (1/12) E_Z[ |sum_i psi'''(b_hat^T X_i) (H_V^{-1/2} X_i · Z)^3| ]

    where Z ~ N(0, I_d).  Any factor A with A A^T = H_V^{-1}
    gives the same distribution as the symmetric square root, so we use a
    Cholesky factor of H_V^{-1}.  Computation is batched over samples to
    control memory.

    Parameters
    ----------
    b_hat       : (d,)
    X           : (n, d)
    H_V         : (d, d)
    num_samples : int   -- number of Monte Carlo draws
    rng         : np.random.Generator or None
    batch_size  : int   -- samples per batch (controls peak memory)

    Returns
    -------
    ltv : scalar
    """
    if rng is None:
        rng = np.random.default_rng()
    d = H_V.shape[0]
    s3 = psi_triple_prime(X @ b_hat)

    H_V_inv = np.linalg.solve(H_V, np.eye(d))
    L = np.linalg.cholesky(H_V_inv)
    X_tilde = X @ L

    total = 0.0
    n_done = 0
    while n_done < num_samples:
        bs = min(batch_size, num_samples - n_done)
        Z = rng.standard_normal((d, bs))
        XtZ = X_tilde @ Z
        np.power(XtZ, 3, out=XtZ)
        total += np.abs(s3 @ XtZ).sum()
        n_done += bs
    return total / num_samples / 12.0


# ---------------------------------------------------------------------------
# Skew-corrected LA importance-weighted estimator
# ---------------------------------------------------------------------------

def laplace_samples(b_hat, H_V, num_samples, rng=None):
    """
    Draw i.i.d. samples from the Laplace approximation
    gamma_hat = N(b_hat, H_V^{-1}).

    Parameters
    ----------
    b_hat      : (d,)
    H_V        : (d, d)
    num_samples: int
    rng        : np.random.Generator or None

    Returns
    -------
    samples : (num_samples, d)
    """
    if rng is None:
        rng = np.random.default_rng()
    H_V_inv = np.linalg.solve(H_V, np.eye(H_V.shape[0]))
    L = np.linalg.cholesky(H_V_inv)
    Z = rng.standard_normal((num_samples, b_hat.shape[0]))
    return b_hat[None, :] + Z @ L.T


def skew_la_expectation(g_func, b_hat, X, H_V, num_samples=100_000, rng=None):
    """
    Approximate  int g d gamma_hat_S  using Monte Carlo:
      (1/N) sum_i g(X_i)(1 + S(X_i)),   X_i ~ gamma_hat

    Parameters
    ----------
    g_func     : callable  (m, d) -> (m,)
    b_hat      : (d,)
    X          : (n, d) data design matrix
    H_V        : (d, d)
    num_samples: int
    rng        : np.random.Generator or None

    Returns
    -------
    estimate : scalar Monte Carlo estimate of int g d gamma_hat_S
    """
    samples = laplace_samples(b_hat, H_V, num_samples, rng)
    g_vals = g_func(samples)
    S_vals = compute_skew_correction_function(samples, b_hat, X)
    weights = 1.0 + S_vals
    return np.mean(g_vals * weights)


def skew_la_expectation_split(g_func, la_expectation, b_hat, X, H_V,
                              num_samples=100_000, rng=None):
    """
    Low-variance estimate of  int g d gamma_hat_S  by splitting:

        int g d gamma_hat_S  =  E_{gamma_hat}[g]  +  E_{gamma_hat}[g * S]

    The first term is supplied as `la_expectation` (exact or cheap to compute),
    and only the small correction E[g * S] is estimated via Monte Carlo.
    This eliminates the dominant Var(g) / num_samples noise present in
    skew_la_expectation, since S is a small mean-zero quantity.

    Parameters
    ----------
    g_func         : callable  (m, d) -> (m,)
    la_expectation : float  -- exact value of  int g d gamma_hat
    b_hat          : (d,)
    X              : (n, d) data design matrix
    H_V            : (d, d)
    num_samples    : int
    rng            : np.random.Generator or None

    Returns
    -------
    estimate : scalar  =  la_expectation + MC estimate of E_{gamma_hat}[g * S]
    """
    samples = laplace_samples(b_hat, H_V, num_samples, rng)
    g_vals = g_func(samples)
    S_vals = compute_skew_correction_function(samples, b_hat, X)
    return la_expectation + np.mean(g_vals * S_vals)


# ---------------------------------------------------------------------------
# Convenience wrapper: full LA and skew-LA fitting
# ---------------------------------------------------------------------------

class LogisticLaplace:
    """
    Fit a Laplace (and skew-corrected Laplace) approximation to a logistic
    regression posterior.

    Parameters
    ----------
    Sigma0_inv : (d, d) or None -- prior precision matrix.
                 None => flat (improper) prior.
    """

    def __init__(self, Sigma0_inv=None):
        self.Sigma0_inv = Sigma0_inv
        self.b_hat = None
        self.H_V = None
        self.H_V_inv = None
        self.delta_b = None
        self.b_hat_S = None
        self.ebar3 = None

    def fit(self, X, Y, b_init=None, compute_ebar3=True):
        """
        Fit the model to data (X, Y).

        Sets attributes: b_hat, H_V, H_V_inv, delta_b, b_hat_S, ebar3.

        Parameters
        ----------
        X, Y          : data
        b_init        : optional initial guess for the MAP optimization
        compute_ebar3 : bool
            If False, skip compute_epsilon_bar3.  This is important for
            large-n experiments because ebar_3 forms an n x n matrix.
        """
        self.X_ = X
        self.Y_ = Y

        # 1. MAP estimate
        self.b_hat = compute_map(X, Y, self.Sigma0_inv, b_init)

        # 2. Hessian at MAP
        self.H_V = compute_hessian(self.b_hat, X, self.Sigma0_inv)
        self.H_V_inv = np.linalg.solve(self.H_V, np.eye(self.H_V.shape[0]))

        # 3. Mean skew correction delta_b_hat  (eq. 5.5)
        self.delta_b = compute_mean_skew_correction(self.b_hat, X, self.H_V)

        # 4. Skew-corrected LA mean  (eq. 1.7)
        self.b_hat_S = self.b_hat + self.delta_b

        # 5. ebar_3  (Definition 2.11)
        self.ebar3 = (
            compute_epsilon_bar3(self.b_hat, X, self.H_V)
            if compute_ebar3
            else None
        )

        return self

    def skew_correction(self, b):
        """Evaluate S(b) at one or more points b."""
        return compute_skew_correction_function(b, self.b_hat, self.X_)

    def sample_laplace(self, num_samples, rng=None):
        """Draw samples from the standard LA gamma_hat."""
        return laplace_samples(self.b_hat, self.H_V, num_samples, rng)

    def mahalanobis_norm(self, v):
        """||v||_{H_V} = sqrt(v^T H_V v)."""
        return np.sqrt(v @ self.H_V @ v)

    def epsilon(self, n):
        """Fundamental error parameter epsilon = d / sqrt(n)."""
        d = len(self.b_hat)
        return d / np.sqrt(n)


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    rng = np.random.default_rng(42)

    d, n = 5, 500
    beta = np.zeros(d)
    beta[0] = 1.0   # ground truth = e_1 as in Section 5.3

    X, Y = generate_data(n, d, beta, rng)

    model = LogisticLaplace(Sigma0_inv=None)   # flat prior
    model.fit(X, Y)

    eps = model.epsilon(n)
    print(f"d={d}, n={n}, epsilon=d/sqrt(n)={eps:.4f}")
    print(f"b_hat (MAP):          {model.b_hat}")
    print(f"delta_b (skew corr.): {model.delta_b}")
    print(f"b_hat_S (skew mean):  {model.b_hat_S}")
    print(f"ebar_3:               {model.ebar3:.6f}")
    print(f"||delta_b||_{{H_V}}:    {model.mahalanobis_norm(model.delta_b):.6f}")
    print(f"Predicted O(eps):     {eps:.6f}")
