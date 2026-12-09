#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Spline approximators on a fixed abscissa grid.

Three fitting criteria are provided:

  SplineMinimax  -- minimax (Chebyshev) fit: minimizes max|A·w - y|
                    via linear programming.
  SplineLS       -- least-squares fit: minimizes sum (A·w - y)^2
                    via normal equations / lstsq.
  SplineMAPE     -- MAPE-like fit: minimizes sum |(A·w - y) / y|^2
                    (weighted least squares with weight 1/y^2),
                    with a guard for y == 0.

Basis splines are built exactly like MySplineLSI from my_spline.py:
n nodes -> n+2 basic splines (two edge splines have nonzero second
derivative at the boundary nodes, zero values at all nodes).

All internal computations use np.float64.
"""
import numpy as np
from bisect import bisect_right
from scipy.optimize import linprog


def _tridiag_solve_in(A, B, C, F):
    """Solve tridiag(A,C,B) x = F in-place (Thomas algorithm)."""
    n = len(C)
    if n < 2 or F.shape[0] != n or len(A) != n - 1 or len(B) != n - 1:
        raise ValueError
    d = C[0]
    C[0] = -B[0] / d
    F[0] = F[0] / d
    for i in range(1, n - 1):
        d = A[i - 1] * C[i - 1] + C[i]
        C[i] = -B[i] / d
        F[i] = (F[i] - A[i - 1] * F[i - 1]) / d
    F[n - 1] = (F[n - 1] - A[n - 2] * F[n - 2]) / (A[n - 2] * C[n - 2] + C[n - 1])
    for i in range(n - 2, -1, -1):
        F[i] = F[i + 1] * C[i] + F[i]
    return F


# ===========================================================================
# Base class: basis construction, evaluation, generic predict
# ===========================================================================
class _SplineBase(object):
    """
    Common machinery for all spline approximators.

    Subclasses must implement fit(x_query, y_query) and set self.weights
    (n+2 basis weights) and self.max_err (any scalar diagnostics).
    """

    def __init__(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 1 or x.size < 2:
            raise ValueError("x must be 1-D with at least 2 points")
        if np.any(np.diff(x) <= 0):
            raise ValueError("x must be strictly increasing")
        self.x = x
        self.weights = None
        self.max_err = None
        self._build_basis()

    # ------------------------------------------------------------------
    # Basis construction (same for all criteria)
    # ------------------------------------------------------------------
    def _build_basis(self):
        """Build coefficients a,b,c,d of n+2 basic splines (as MySplineLSI)."""
        x = self.x
        n = len(x)
        y = np.zeros((n, n + 2), dtype=np.float64)
        y[:, 1:n + 1] = np.eye(n, dtype=np.float64)

        self.a = y[:-1]                      # (n-1, n+2)
        self.xn = x[:-1]                     # left node of each interval
        h = x[1:] - x[:-1]                   # (n-1,)

        self.b = (y[1:] - y[:-1]) / h[:, None]

        self.c = np.zeros((n, n + 2), dtype=np.float64)
        self.c[1:-1] = 3.0 * (self.b[1:] - self.b[:-1])
        self.c[0, 0] = 1.0
        self.c[1, 0] -= h[0]
        self.c[-1, -1] = 1.0
        self.c[-2, -1] -= h[-1]

        tmp = 2.0 * (h[1:] + h[:-1])
        _tridiag_solve_in(h[1:-1].copy(), h[1:-1].copy(), tmp.copy(),
                          self.c[1:-1])
        self.b -= h[:, None] * (self.c[1:] + 2.0 * self.c[:-1]) / 3.0
        self.d = (self.c[1:] - self.c[:-1]) / h[:, None] / 3.0
        self.c = self.c[:-1]                 # (n-1, n+2)

    # ------------------------------------------------------------------
    # Evaluation of all basis splines at query points
    # ------------------------------------------------------------------
    def _eval_basis(self, X):
        """Evaluate all n+2 basis splines at query points X -> (len(X), n+2)."""
        X = np.asarray(X, dtype=np.float64)
        nq = len(X)
        nb = self.a.shape[1]
        Y = np.zeros((nq, nb), dtype=np.float64)
        for i in range(nq):
            j = bisect_right(self.xn, X[i]) - 1
            if j < 0:
                j = 0
            elif j >= len(self.xn):
                j = len(self.xn) - 1
            dx = X[i] - self.xn[j]
            Y[i] = (self.a[j]
                    + dx * (self.b[j]
                    + dx * (self.c[j]
                    + dx * self.d[j])))
        return Y

    # ------------------------------------------------------------------
    # Input validation shared by all fitters
    # ------------------------------------------------------------------
    def _validate_query(self, x_query, y_query):
        x_query = np.asarray(x_query, dtype=np.float64)
        y_query = np.asarray(y_query, dtype=np.float64)
        if x_query.shape != y_query.shape:
            raise ValueError("x_query and y_query must have the same shape")
        if x_query.ndim != 1:
            raise ValueError("x_query must be 1-D")
        if np.any(np.diff(x_query) <= 0):
            raise ValueError("x_query must be strictly increasing")
        if (x_query.shape == self.x.shape
                and np.allclose(x_query, self.x, rtol=0.0, atol=0.0)):
            raise ValueError(
                "x_query coincides with the spline node grid: this is "
                "interpolation, not a minimax/LS/MAPE fit. Use "
                "M_QUERY >= 4*NODES_PER_UNIT."
            )
        return x_query, y_query

    # ------------------------------------------------------------------
    # Fold weights into per-interval coefficients for fast predict
    # ------------------------------------------------------------------
    def _fold_weights(self):
        self.a_fit = self.a.dot(self.weights)
        self.b_fit = self.b.dot(self.weights)
        self.c_fit = self.c.dot(self.weights)
        self.d_fit = self.d.dot(self.weights)

    # ------------------------------------------------------------------
    # Fast prediction (4 MAC per point)
    # ------------------------------------------------------------------
    def predict(self, X):
        """Evaluate the fitted spline at X (fast, 4 MAC per point)."""
        if self.weights is None:
            raise RuntimeError("call fit() before predict()")
        X = np.asarray(X, dtype=np.float64)
        y = np.zeros(X.shape, dtype=np.float64)
        for i in range(len(X)):
            j = bisect_right(self.xn, X[i]) - 1
            if j < 0:
                j = 0
            elif j >= len(self.xn):
                j = len(self.xn) - 1
            dx = X[i] - self.xn[j]
            y[i] = (self.a_fit[j]
                    + dx * (self.b_fit[j]
                    + dx * (self.c_fit[j]
                    + dx * self.d_fit[j])))
        return y


# ===========================================================================
# Minimax (Chebyshev) approximator
# ===========================================================================
class SplineMinimax(_SplineBase):
    """
    Minimax cubic-spline approximator on a fixed abscissa grid x.

    Minimizes max_i |A_i·w - y_i| via linear programming:
        minimize t  s.t.  -t <= A·w - y <= t,  t >= 0.

    Usage:
        ap = SplineMinimax(x_grid)
        ap.fit(x_query, y_query)
        y_hat = ap.predict(x_query2)

    After fit:
        ap.weights  : (n+2,) basis weights
        ap.max_err  : the LP optimum t (the minimax residual bound)
    """

    def fit(self, x_query, y_query):
        x_query, y_query = self._validate_query(x_query, y_query)

        A = self._eval_basis(x_query)          # (m, n+2)
        m, nb = A.shape

        # LP: minimize t  s.t.  -t <= A·w - y <= t
        c = np.zeros(nb + 1, dtype=np.float64)
        c[-1] = 1.0

        A1 = np.hstack([A, -np.ones((m, 1), dtype=np.float64)])
        b1 = y_query
        A2 = np.hstack([-A, -np.ones((m, 1), dtype=np.float64)])
        b2 = -y_query

        Aub = np.vstack([A1, A2])              # (2m, nb+1)
        bub = np.concatenate([b1, b2])         # (2m,)

        bounds = [(None, None)] * nb + [(0.0, None)]

        res = linprog(c, A_ub=Aub, b_ub=bub, bounds=bounds, method='highs')
        if not res.success:
            raise RuntimeError(f"minimax LP failed: {res.message}")

        self.weights = res.x[:nb].astype(np.float64)
        self.max_err = float(res.x[-1])
        self._fold_weights()
        return self


# ===========================================================================
# Least-squares (LS) approximator
# ===========================================================================
class SplineLS(_SplineBase):
    """
    Least-squares cubic-spline approximator.

    Minimizes sum_i (A_i·w - y_i)^2 via np.linalg.lstsq (SVD-based,
    handles rank deficiency gracefully).

    After fit:
        ap.weights  : (n+2,) basis weights
        ap.max_err  : max_i |A_i·w - y_i| on the query grid (diagnostic,
                      NOT the minimax optimum -- LS does not control max)
    """

    def fit(self, x_query, y_query):
        x_query, y_query = self._validate_query(x_query, y_query)

        A = self._eval_basis(x_query)          # (m, n+2)
        # lstsq solves min ||A·w - y||_2
        self.weights, residuals, rank, sv = np.linalg.lstsq(
            A, y_query, rcond=None)
        self.weights = np.asarray(self.weights, dtype=np.float64)
        # Diagnostic: max abs residual on the query grid
        r = A.dot(self.weights) - y_query
        self.max_err = float(np.max(np.abs(r)))
        self._fold_weights()
        return self


# ===========================================================================
# MAPE-like approximator
# ===========================================================================
class SplineMAPE(_SplineBase):
    """
    MAPE-like cubic-spline approximator.

    Minimizes sum_i ((A_i·w - y_i) / y_i)^2, i.e. weighted least squares
    with weights 1/y_i^2. This directly minimizes the squared relative
    error, which is what MAPE measures (without the |·| and 100/N factors
    that do not affect the argmin).

    Zero handling: points with |y_i| < eps are excluded from the fit
    (weight set to 0). If all points are excluded, a ValueError is raised.
    This is the standard convention for MAPE-like criteria: relative
    error is undefined at y = 0, so those points carry no information
    about the relative fit.

    After fit:
        ap.weights  : (n+2,) basis weights
        ap.max_err  : max_i |(A_i·w - y_i)/y_i| over the included points
                      (diagnostic; MAPE-type residual, dimensionless)
        ap.n_used   : number of query points actually used in the fit
    """

    def __init__(self, x, eps=1e-12):
        super().__init__(x)
        self.eps = float(eps)
        self.n_used = None

    def fit(self, x_query, y_query):
        x_query, y_query = self._validate_query(x_query, y_query)

        # Exclude points where the relative error is undefined
        mask = np.abs(y_query) >= self.eps
        n_used = int(np.count_nonzero(mask))
        if n_used == 0:
            raise ValueError(
                "all y_query values are below eps; MAPE is undefined")

        A = self._eval_basis(x_query)          # (m, n+2)
        A_used = A[mask]
        y_used = y_query[mask]
        w_y = 1.0 / y_used                     # 1/y weights
        # Weighted LS: min ||w_y * (A·w - y)||^2
        A_w = A_used * w_y[:, None]
        y_w = y_used * w_y                     # = ones(y_used.shape)
        self.weights, residuals, rank, sv = np.linalg.lstsq(
            A_w, y_w, rcond=None)
        self.weights = np.asarray(self.weights, dtype=np.float64)

        # Diagnostic: max relative error on the included points
        rel = (A_used.dot(self.weights) - y_used) / y_used
        self.max_err = float(np.max(np.abs(rel)))
        self.n_used = n_used
        self._fold_weights()
        return self

# ===========================================================================
# Weighted least-squares cubic-spline approximator.
# ===========================================================================
class SplineWLS(_SplineBase):
    """
    Weighted least-squares cubic-spline approximator.

    Minimizes sum_i (weight_i * (A_i·w - y_i))^2.
    Default weights: weight_i = |y_i| (proportional to the target value),
    which prioritizes points that contribute most to the filter response.
    """
    def __init__(self, x, weight_mode='abs_y'):
        super().__init__(x)
        self.weight_mode = weight_mode

    def fit(self, x_query, y_query):
        x_query, y_query = self._validate_query(x_query, y_query)
        A = self._eval_basis(x_query)
        if self.weight_mode == 'abs_y':
            w_i = np.abs(y_query)
        elif self.weight_mode == 'y2':
            w_i = y_query ** 2
        elif self.weight_mode == 'none':
            w_i = np.ones_like(y_query)
        else:
            raise ValueError(f"unknown weight_mode: {self.weight_mode}")
        # Guard against all-zero weights
        if np.max(w_i) == 0:
            raise ValueError("all weights are zero")
        # Normalize to avoid scale issues
        w_i = w_i / np.max(w_i)
        A_w = A * w_i[:, None]
        y_w = y_query * w_i
        self.weights, _, _, _ = np.linalg.lstsq(A_w, y_w, rcond=None)
        self.weights = np.asarray(self.weights, dtype=np.float64)
        r = A.dot(self.weights) - y_query
        self.max_err = float(np.max(np.abs(r)))
        self._fold_weights()
        return self

# ===========================================================================
# Convenience aliases (short names for interactive use)
# ===========================================================================
SplineMinimax.__name__ = "SplineMinimax"
SplineLS.__name__ = "SplineLS"
SplineMAPE.__name__ = "SplineMAPE"
SplineWLS.__name__ = "SplineWLS"


# ===========================================================================
# Self-test / demo
# ===========================================================================
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    # Target: a smooth test function with a few oscillations
    def f(x):
        return np.sinc(x) * np.exp(-0.1 * x)

    N = 20
    x_nodes = np.linspace(0.0, float(N), 4 * N + 1)   # 4 nodes per unit
    x_query = np.linspace(0.0, float(N), 32 * N + 1)  # 8x denser
    y_query = f(x_query)
    x_dense = np.linspace(0.0, float(N), 4001)
    y_dense = f(x_dense)

    results = {}
    for name, Cls in (("minimax", SplineMinimax),
                      ("LS", SplineLS),
                      ("MAPE", SplineMAPE),
                      ("WLS", SplineWLS)):
        ap = Cls(x_nodes).fit(x_query, y_query)
        y_hat = ap.predict(x_dense)
        err = y_hat - y_dense
        max_abs = float(np.max(np.abs(err)))
        results[name] = (ap, y_hat, max_abs)
        print(f"{name:8s}  fit max_err = {ap.max_err:.6e}   "
              f"dense max|err| = {max_abs:.6e}")

    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    ax = axes[0]
    ax.plot(x_dense, y_dense, 'k-', lw=1.2, label='f(x)')
    for name, (_, y_hat, _) in results.items():
        ax.plot(x_dense, y_hat, '--', lw=1.0, label=name)
    ax.set_ylabel('f(x)')
    ax.set_title('Spline approximators: minimax vs LS vs MAPE')
    ax.grid(True)
    ax.legend()

    ax = axes[1]
    for name, (_, y_hat, _) in results.items():
        ax.plot(x_dense, y_hat - y_dense, lw=1.0, label=name)
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlabel('x')
    ax.set_ylabel('error')
    ax.grid(True)
    ax.legend()

    plt.tight_layout()
    #plt.savefig('spline_approx_demo.png', dpi=150, bbox_inches='tight')
    plt.show()
