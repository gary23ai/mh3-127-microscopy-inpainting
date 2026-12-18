"""Local re-implementation of the 9 server metrics (missing pixels only, normalised by data range)."""
import numpy as np
from scipy.stats import norm
from skimage.metrics import structural_similarity

LEVELS = [0.5, 0.8, 0.9, 0.95]


def score_image(truth, mean, std, ev, rng_val=None, full_truth=None):
    """truth/mean/std: 2D arrays; ev: bool mask of evaluated pixels. Returns dict of metrics."""
    t, m, s = truth[ev], mean[ev], np.maximum(std[ev], 1e-12)
    R = rng_val if rng_val is not None else float(np.ptp(t))
    R = max(R, 1e-12)
    e = m - t
    out = dict(nrmse=np.sqrt(np.mean(e ** 2)) / R, nmae=np.mean(abs(e)) / R)
    out["psnr"] = 20 * np.log10(1.0 / max(out["nrmse"], 1e-12))
    out["pearson"] = float(np.corrcoef(m, t)[0, 1]) if m.std() > 0 and t.std() > 0 else 0.0
    z = e / s
    crps = s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
    out["crps"] = np.mean(crps) / R
    cov = {p: np.mean(abs(z) <= norm.ppf(0.5 + p / 2)) for p in LEVELS}
    out["calib_error"] = np.mean([abs(cov[p] - p) for p in LEVELS])
    out["coverage_90"] = cov[0.9]
    out["unc_err_corr"] = float(np.corrcoef(s, abs(e))[0, 1]) if s.std() > 0 else 0.0
    if full_truth is not None:
        tt = full_truth
        mm = np.where(ev, mean, tt)
        _, smap = structural_similarity(tt, mm, data_range=R, full=True)
        out["ssim"] = float(smap[ev].mean())
    return out


def aggregate(rows):
    """rows: list of (kind, metric dict). mean per kind, then mean over kinds."""
    kinds = sorted({k for k, _ in rows})
    per = {k: {m: float(np.mean([r[m] for kk, r in rows if kk == k])) for m in rows[0][1]} for k in kinds}
    overall = {m: float(np.mean([per[k][m] for k in kinds])) for m in rows[0][1]}
    return per, overall
