"""v4: rehearsal-learned expert BLEND + disagreement-aware std, with a held-out ablation.

Per image: rehearsal mask E (seed A) -> fit
   v3-style : argmin-MAE expert, kappa                     (control)
   v4       : simplex weights w (NNLS, sum 1) over experts, std^2 = kappa^2 (base^2 + beta * D^2),
              D^2 = sum_c w_c (m_c - mean)^2 (expert disagreement); beta by CRPS on E, kappa by calib on E.
Held-out (split-conformal): the pixels of the single rehearsal E are split into PERMANENTLY DISJOINT
32-column blocks; even blocks = calibration (all fitting above), odd blocks = evaluation only.
Fixed seed per image = crc32(id). Cache dir is versioned (VERSION) so stale results cannot be reused.
Runs on Colab with a process pool (never on the laptop).
usage: python blend.py run [nproc]   -> results/blend/<id>.json, results/blend/<id>_mean.npy/_std.npy
       python blend.py summary        -> results/blend_ablation.json
"""
import limits  # noqa: F401
import sys, json, time, os, zlib
import numpy as np
from scipy.optimize import nnls
from scipy.stats import norm
from common import DATASETS, RESULTS, load, KINDS
import inpaint as I
from features import features
from validate import donor_masks
from selfcal import extra_mask, all_candidates
import uncertainty as U

VERSION = "v4_blocksplit32_seedcrc32"
OUT = RESULTS / f"blend_{VERSION}"
BLOCK = 32
BETAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
KGRID = np.exp(np.linspace(np.log(0.05), np.log(10), 160))
QZ = norm.ppf(0.5 + np.array([0.5, 0.8, 0.9, 0.95]) / 2)


def crps(e, s):
    z = e / s
    return np.mean(s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi)))


def calib(z):
    a = np.abs(z)
    return float(np.mean([abs(np.mean(a <= q) - p) for q, p in zip(QZ, [0.5, 0.8, 0.9, 0.95])]))


def simplex_w(P, y):
    # NNLS with a soft sum-to-one row
    lam = 10.0 * np.sqrt(len(y)) * (np.std(y) + 1e-12)
    A = np.vstack([P, lam * np.ones(P.shape[1])]); b = np.append(y, lam)
    w, _ = nnls(A, b)
    return w / max(w.sum(), 1e-12)


def rehearse(x, M, kind, E, coef):
    M2 = M | E
    x2 = np.where(M2, 0, x)
    cand, cov = all_candidates(x2, M2, kind)
    names = sorted(cand)
    ft = features(x2, M2, cand["gp1.0"], cov)
    base = U.predict_std(coef, ft["d"][E], ft["vloc"][E], ft["s2"], ft["c0"], ft["g2"][E])
    P = np.stack([cand[c][E] for c in names], 1)
    cols = np.nonzero(E)[1]
    return names, P, base, x[E], (cols // BLOCK) % 2 == 0


def fit_params(names, P, base, y):
    mae = np.mean(np.abs(P - y[:, None]), 0)
    b = int(np.argmin(mae))
    k3 = U.fit_kappa([(P[:, b] - y) / base], grid=KGRID)
    w = simplex_w(P, y)
    m = P @ w
    D2 = (w[None] * (P - m[:, None]) ** 2).sum(1)
    best = None
    for beta in BETAS:
        s0 = np.sqrt(base ** 2 + beta * D2)
        k = U.fit_kappa([(m - y) / s0], grid=KGRID)
        c = crps(m - y, k * s0)
        if best is None or c < best[0]:
            best = (c, beta, k)
    return dict(best=names[b], kappa3=k3, w=dict(zip(names, w.tolist())), beta=best[1], kappa4=best[2])


def evaluate(par, names, P, base, y, R):
    b = names.index(par["best"])
    e3 = P[:, b] - y; s3 = par["kappa3"] * base
    w = np.array([par["w"][c] for c in names]); m = P @ w
    D2 = (w[None] * (P - m[:, None]) ** 2).sum(1)
    s4 = par["kappa4"] * np.sqrt(base ** 2 + par["beta"] * D2)
    e4 = m - y
    out = {}
    for tag, e, s in (("v3", e3, s3), ("v4", e4, s4)):
        z = e / s
        out[tag] = dict(nmae=float(np.mean(abs(e)) / R), crps=float(crps(e, s) / R), calib=calib(z),
                        cov90=float(np.mean(abs(z) <= 1.645)), corr=float(np.corrcoef(s, abs(e))[0, 1]) if s.std() > 0 else 0.0)
    return out


def job(args):
    ds, sid, x, M, kind, coef, donors = args
    f = OUT / f"{sid}.json"
    if f.exists():
        return json.load(open(f))
    coef = np.array(coef)
    seed = zlib.crc32(sid.encode())
    E = extra_mask(kind, M, np.random.default_rng(seed), donors)
    names, P, base, y, cal = rehearse(x, M, kind, E, coef)
    par = fit_params(names, P[cal], base[cal], y[cal])
    P, base, y = P[~cal], base[~cal], y[~cal]
    ev = evaluate(par, names, P, base, y, float(np.ptp(x[~M])))
    # final prediction with v4 params on the real mask
    x0 = np.where(M, 0, x)
    cand, cov = all_candidates(x0, M, kind)
    ft = features(x0, M, cand["gp1.0"], cov)
    w = par["w"]
    mean = sum(w[c] * cand[c] for c in w)
    D2 = sum(w[c] * (cand[c] - mean) ** 2 for c in w)
    base = U.predict_std(coef, ft["d"], ft["vloc"], ft["s2"], ft["c0"], ft["g2"])
    std = par["kappa4"] * np.sqrt(base ** 2 + par["beta"] * D2)
    np.save(OUT / f"{sid}_mean.npy", np.where(M, mean, x).astype("f4"))
    np.save(OUT / f"{sid}_std.npy", std.astype("f4"))
    rec = dict(id=sid, ds=ds, kind=kind, params=par, heldout=ev)
    json.dump(rec, open(f, "w"), indent=1)
    return rec


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    model = json.load(open(RESULTS / "model.json"))
    if sys.argv[1] == "run":
        from multiprocessing import Pool
        nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 8
        donors = donor_masks()
        jobs = []
        for ds in DATASETS:
            data, man = load(ds)
            for s, d in sorted(data.items()):
                k = man[s]["mask_kind"]
                jobs.append((ds, s, d["masked"], d["mask"], k, model["coefs"][k], donors))
        t0 = time.time()
        with Pool(nproc) as p:
            for r in p.imap_unordered(job, jobs):
                h = r["heldout"]
                print(r["id"], r["kind"], "v3 calib %.3f crps %.4f | v4 calib %.3f crps %.4f beta=%s" % (
                    h["v3"]["calib"], h["v3"]["crps"], h["v4"]["calib"], h["v4"]["crps"], r["params"]["beta"]),
                    f"{time.time()-t0:.0f}s", flush=True)
    elif sys.argv[1] == "summary":
        import glob
        recs = [json.load(open(f)) for f in glob.glob(str(OUT / "*.json"))]
        summ = {}
        for v in ("v3", "v4"):
            for key in ("nmae", "crps", "calib", "cov90", "corr"):
                per_ds = {}
                for ds in DATASETS:
                    per_kind = [np.mean([r["heldout"][v][key] for r in recs if r["ds"] == ds and r["kind"] == k])
                                for k in KINDS if any(r["ds"] == ds and r["kind"] == k for r in recs)]
                    per_ds[ds] = float(np.mean(per_kind))
                per_ds["mean"] = float(np.mean(list(per_ds.values())))
                summ.setdefault(v, {})[key] = per_ds
        # paired bootstrap over images for the v4 - v3 difference in CRPS and calib
        rng = np.random.default_rng(0)
        d = {key: np.array([r["heldout"]["v4"][key] - r["heldout"]["v3"][key] for r in recs]) for key in ("crps", "calib", "nmae")}
        boot = {key: np.percentile([rng.choice(v, len(v)).mean() for _ in range(2000)], [2.5, 97.5]).tolist() for key, v in d.items()}
        summ["paired_diff_v4_minus_v3"] = {key: dict(mean=float(v.mean()), ci95=boot[key]) for key, v in d.items()}
        summ["n_images"] = len(recs)
        json.dump(summ, open(RESULTS / "blend_ablation.json", "w"), indent=1)
        print(json.dumps(summ, indent=1))
