"""Mean predictors for masked images. Each returns a full 2D mean image (visible pixels untouched)."""
import numpy as np
from numpy.fft import rfft2, irfft2
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.interpolate import interp1d


def nn_fill(x, mask):
    _, ind = distance_transform_edt(mask, return_indices=True)
    return np.where(mask, 0, x)[tuple(ind)]


def biharmonic(x, mask):
    from skimage.restoration import inpaint_biharmonic
    lo, hi = np.nanmin(x), np.nanmax(x)
    s = (hi - lo) or 1.0
    y = inpaint_biharmonic(np.where(mask, 0, (x - lo) / s), mask)
    return y * s + lo


def column_interp(x, mask, kind="linear"):
    """For scan-line loss: interpolate each column along y between visible pixels."""
    out = x.copy()
    H, W = x.shape
    yy = np.arange(H)
    for j in range(W):
        v = ~mask[:, j]
        if v.sum() < 2:
            continue
        f = interp1d(yy[v], x[v, j], kind=kind if v.sum() > 3 else "linear",
                     bounds_error=False, fill_value=(x[v, j][0], x[v, j][-1]))
        out[mask[:, j], j] = f(yy[mask[:, j]])
    return out


# ---------------------------------------------------------------- stationary GP (kriging) via FFT + CG
def empirical_cov(x, mask, pad=2, taper=0.5, min_pairs=500):
    """Masked unbiased autocovariance on a (pad*H, pad*W) torus, tapered and projected to PSD.
    Returns spectrum S (rfft2 of covariance) on the padded grid and the mean."""
    H, W = x.shape
    w = (~mask).astype(float)
    mu = float(np.nanmean(x[~mask]))
    x0 = np.where(mask, 0.0, x - mu)
    P = (pad * H, pad * W)
    A = irfft2(np.abs(rfft2(x0, P)) ** 2, P)
    N = irfft2(np.abs(rfft2(w, P)) ** 2, P)
    c = np.where(N > min_pairs, A / np.maximum(N, 1), 0.0)
    # taper (separable, triangular-cosine) over lag, lags wrap on torus
    ly = np.minimum(np.arange(P[0]), P[0] - np.arange(P[0]))
    lx = np.minimum(np.arange(P[1]), P[1] - np.arange(P[1]))
    Ly, Lx = taper * H, taper * W
    ty = np.where(ly < Ly, 0.5 * (1 + np.cos(np.pi * ly / Ly)), 0)
    tx = np.where(lx < Lx, 0.5 * (1 + np.cos(np.pi * lx / Lx)), 0)
    c = c * ty[:, None] * tx[None, :]
    S = rfft2(c)
    S = np.maximum(S.real, 0)
    return S, mu, P


def gp_krige(x, mask, pad=2, taper=0.5, nugget=1e-3, iters=400, tol=1e-6, S=None, return_info=False):
    """Kriging mean with an empirical stationary covariance, solved with conjugate gradients.
    The covariance's lag-0 spike acts as the noise nugget, so the prediction is the expected *noisy* value."""
    H, W = x.shape
    if S is None:
        S, mu, P = empirical_cov(x, mask, pad, taper)
    else:
        S, mu, P = S
    obs = ~mask
    c0 = irfft2(S, P)[0, 0]
    lam = nugget * c0

    def K(v):  # v on observed pixels (as full HxW array with zeros elsewhere)
        return irfft2(rfft2(v, P) * S, P)[:H, :W]

    b = np.where(obs, x - mu, 0.0)
    a = np.zeros_like(b)
    r = b.copy(); p = r.copy(); rs = (r * r).sum(); bn = rs
    it = 0
    for it in range(iters):
        Ap = np.where(obs, K(p) + lam * p, 0.0)
        alpha = rs / (p * Ap).sum()
        a += alpha * p
        r -= alpha * Ap
        rs_new = (r * r).sum()
        if rs_new < tol ** 2 * bn:
            break
        p = r + (rs_new / rs) * p
        rs = rs_new
    pred = mu + K(a)
    out = np.where(mask, pred, x)
    if return_info:
        return out, dict(iters=it, res=float(np.sqrt(rs_new / bn)))
    return out


def noise_from_cov(S, P):
    c = irfft2(S, P)
    c0 = c[0, 0]
    c1 = 0.5 * (c[1, 0] + c[0, 1]); c2 = 0.5 * (c[2, 0] + c[0, 2])
    sig0 = max(2 * c1 - c2, c1, 0)  # signal variance extrapolated to lag 0
    return max(c0 - sig0, 0.0), c0


def gp_whiten(x, mask, pad=2, taper=0.5, noise_floor=1e-3, iters=300, tol=1e-5, cov=None, noise=None,
              return_info=False):
    """GP posterior mean of the latent signal, whitened formulation:
       (I + C^1/2 P C^1/2 / s2) u = C^1/2 P y / s2,  f = C^1/2 u.
    C = empirical stationary covariance minus the white-noise nugget s2 (estimated at lag 0)."""
    H, W = x.shape
    S, mu, P = cov if cov is not None else empirical_cov(x, mask, pad, taper)
    s2, c0 = noise_from_cov(S, P)
    if noise is not None:
        s2 = noise
    s2 = max(s2, noise_floor * c0)
    Ssig = np.maximum(S - s2, 0)
    R = np.sqrt(Ssig)
    obs = np.zeros(P, bool); obs[:H, :W] = ~mask
    y = np.zeros(P); y[:H, :W] = np.where(mask, 0, x - mu)

    def Ch(v):
        return irfft2(rfft2(v) * R, P)

    def A(u):
        return u + Ch(np.where(obs, Ch(u), 0)) / s2

    b = Ch(y) / s2
    u = np.zeros(P); r = b.copy(); p = r.copy(); rs = (r * r).sum(); bn = rs
    for it in range(iters):
        Ap = A(p)
        al = rs / (p * Ap).sum()
        u += al * p; r -= al * Ap
        rn = (r * r).sum()
        if rn < tol ** 2 * bn:
            break
        p = r + rn / rs * p; rs = rn
    f = Ch(u)[:H, :W] + mu
    out = np.where(mask, f, x)
    if return_info:
        return out, dict(iters=it, res=float(np.sqrt(rn / bn)), s2=s2, c0=c0)
    return out
