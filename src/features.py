"""Per-pixel features used by the uncertainty model."""
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from inpaint import empirical_cov, noise_from_cov


def local_var(x, mask, sigma=6):
    """Normalised-convolution local variance of visible pixels (Gaussian window)."""
    w = (~mask).astype(float)
    x0 = np.where(mask, 0, x)
    sw = gaussian_filter(w, sigma, mode="reflect") + 1e-6
    m1 = gaussian_filter(x0, sigma, mode="reflect") / sw
    m2 = gaussian_filter(x0 ** 2, sigma, mode="reflect") / sw
    v = np.maximum(m2 - m1 ** 2, 0)
    # inside big holes: fall back to wider window
    sw2 = gaussian_filter(w, 4 * sigma, mode="reflect") + 1e-6
    m1b = gaussian_filter(x0, 4 * sigma, mode="reflect") / sw2
    m2b = gaussian_filter(x0 ** 2, 4 * sigma, mode="reflect") / sw2
    vb = np.maximum(m2b - m1b ** 2, 0)
    a = np.clip(sw / 0.2, 0, 1)
    return a * v + (1 - a) * vb


def features(x, mask, mean, cov=None):
    """Return dict of scalar & per-pixel features. x has zeros at mask."""
    S, mu, P = cov if cov is not None else empirical_cov(x, mask)
    s2, c0 = noise_from_cov(S, P)
    d = distance_transform_edt(mask)
    vloc = local_var(x, mask)
    # gradient magnitude of the predicted mean (edges are where fills go wrong)
    gy, gx = np.gradient(gaussian_filter(mean, 1.0))
    g2 = gx ** 2 + gy ** 2
    return dict(s2=s2, c0=c0, d=d, vloc=vloc, g2=g2)
