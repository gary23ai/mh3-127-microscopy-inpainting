"""Feature-based variance model + per-(dataset, kind) conformal scale.

var / c0 = a*s2n + sum_j b_j*vn*phi_j(d) + sum_j g_j*phi_j(d) + h*gn         (all coefficients >= 0, NNLS)
where s2n = noise/c0, vn = local variance/c0, gn = |grad mean|^2/c0, phi_j(d) = 1-exp(-d/L_j).
Fitted per mask kind on internal re-masking residuals; then a scalar kappa per (dataset, kind) is chosen to
minimise the calibration error of z = e / (kappa*std) at the 50/80/90/95 % levels.
"""
import numpy as np
from scipy.optimize import nnls
from scipy.stats import norm

LS = (1.0, 3.0, 10.0, 30.0, 100.0)
LEVELS = np.array([0.5, 0.8, 0.9, 0.95])
QZ = norm.ppf(0.5 + LEVELS / 2)


def design(d, vn, s2n, gn):
    phi = [1 - np.exp(-d / L) for L in LS]
    cols = [np.full_like(d, s2n)] + [vn * p for p in phi] + list(phi) + [gn]
    return np.stack(cols, 1)


def fit_var(recs, sub=4000, seed=0):
    rng = np.random.default_rng(seed)
    Xs, ys = [], []
    for r in recs:
        n = len(r["e"])
        idx = rng.choice(n, min(sub, n), replace=False)
        X = design(r["d"][idx], r["vloc"][idx] / r["c0"], r["s2"] / r["c0"], r["g2"][idx] / r["c0"])
        Xs.append(X); ys.append(r["e"][idx] ** 2 / r["c0"])
    X = np.concatenate(Xs); y = np.concatenate(ys)
    # robustify: clip extreme squared residuals
    y = np.minimum(y, np.quantile(y, 0.999))
    coef, _ = nnls(X, y)
    return coef


def predict_std(coef, d, vloc, s2, c0, g2):
    shp = np.shape(d)
    X = design(np.ravel(d), np.ravel(vloc) / c0, s2 / c0, np.ravel(g2) / c0)
    v = X @ coef
    return np.sqrt(np.maximum(v, 1e-8) * c0).reshape(shp)


def calib_err(z):
    a = np.abs(z)
    return float(np.mean([abs(np.mean(a <= q) - p) for q, p in zip(QZ, LEVELS)]))


def fit_kappa(zs, grid=np.exp(np.linspace(np.log(0.3), np.log(4), 80))):
    """zs: list of per-image standardized residual arrays. Mean per-image calib error."""
    best = min(grid, key=lambda k: np.mean([calib_err(z / k) for z in zs]))
    return float(best)
