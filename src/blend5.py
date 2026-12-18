"""v5: v4 blend + (a) multi-depth cutoff rehearsal, (b) std growth with distance and hole size (lake-size
feature), (c) Student-t-matched 90 % scale as an alternative to the calibration-error kappa,
(d) optional 5th expert hook (EXTRA_EXPERT="module:function", function(x_with_zeros, mask) -> (mean, std)).

All parameters are fitted per image on the EVEN 32-column blocks of the rehearsal mask(s), evaluated on the ODD
blocks (disjoint). Control = v4 rule re-fitted on the same pixels. Rehearsal arrays are cached in
results/blend5_cache/ so new experts / std models can be re-fitted without recomputing GP fills.
"""
import limits  # noqa: F401
import sys, json, time, os, zlib, importlib
import numpy as np
from scipy.ndimage import distance_transform_edt, label, maximum
from scipy.stats import norm, t as student_t
from common import DATASETS, RESULTS, load, KINDS
from features import features
from validate import donor_masks
from selfcal import extra_mask, all_candidates
from blend import simplex_w, crps, calib, KGRID, BETAS, BLOCK
import uncertainty as U

TAG = os.environ.get("EXTRA_EXPERT", "")
SEED_OFFSET = int(os.environ.get("SEED_OFFSET", "0"))
VERSION = "v5_multidepth_holesize_t" + (f"_seed{SEED_OFFSET}" if SEED_OFFSET else "") + ("_x" + TAG.replace(":", "-").replace(".", "-") if TAG else "")
OUT = RESULTS / f"blend_{VERSION}"
CACHE = RESULTS / ("blend5_cache" + (f"_seed{SEED_OFFSET}" if SEED_OFFSET else ""))
GAMMAS = (0.0, 0.1, 0.25, 0.5)
DELTAS = (0.0, 0.1, 0.25, 0.5)


def extra_expert():
    if not TAG:
        return None
    mod, fn = TAG.split(":")
    return getattr(importlib.import_module(mod), fn)


def hole_radius(M):
    """per missing pixel: max distance-to-data inside its connected hole (lake-size feature)."""
    d = distance_transform_edt(M)
    lab, n = label(M)
    if n == 0:
        return np.zeros_like(d), d
    mx = np.asarray(maximum(d, lab, index=np.arange(1, n + 1)))
    r = np.zeros_like(d); r[M] = mx[lab[M] - 1]
    return r, d


def experts(x2, M2, kind, X):
    cand, cov = all_candidates(x2, M2, kind)
    if X is not None:
        m, s = X(x2, M2)
        cand["neural"] = np.where(M2, m, x2)
    return cand, cov


def rehearsal_arrays(x, M, kind, E, coef, X):
    M2 = M | E
    x2 = np.where(M2, 0, x)
    cand, cov = experts(x2, M2, kind, X)
    names = sorted(cand)
    ft = features(x2, M2, cand["gp1.0"], cov)
    base = U.predict_std(coef, ft["d"][E], ft["vloc"][E], ft["s2"], ft["c0"], ft["g2"][E])
    r, d = hole_radius(M2)
    P = np.stack([cand[c][E] for c in names], 1)
    cols = np.nonzero(E)[1]
    return dict(names=names, P=P, base=base, y=x[E], cal=(cols // BLOCK) % 2 == 0, d=d[E], r=r[E])


def rehearsals(x, M, kind, coef, donors, X, seed):
    E = extra_mask(kind, M, np.random.default_rng(seed), donors)
    out = [rehearsal_arrays(x, M, kind, E, coef, X)]
    if kind == "cutoff":  # second, shallower stop (0.6 x depth): multi-depth rehearsal
        last = np.where(~M.all(1))[0].max(); n = int(M.all(1).sum()); n2 = int(0.6 * n)
        E2 = np.zeros_like(M); E2[last + 1 - n2:last + 1] = True
        out.append(rehearsal_arrays(x, M, kind, E2 & ~M, coef, X))
    keys = ["P", "base", "y", "cal", "d", "r"]
    return {"names": out[0]["names"], **{k: np.concatenate([o[k] for o in out]) for k in keys}}


def std_shape(base, D2, d, r, beta, gam, dlt):
    return np.sqrt(base ** 2 + beta * D2) * (1 + gam * np.log1p(d)) * (1 + dlt * np.log1p(r))


def fit5(R):
    c = R["cal"]; P, y = R["P"][c], R["y"][c]
    w = simplex_w(P, y); m = P @ w
    D2 = (w[None] * (P - m[:, None]) ** 2).sum(1)
    best = None
    for beta in BETAS:
        for gam in GAMMAS:
            for dlt in DELTAS:
                s0 = std_shape(R["base"][c], D2, R["d"][c], R["r"][c], beta, gam, dlt)
                z = (m - y) / s0
                k = U.fit_kappa([z], grid=KGRID)
                cr = crps(m - y, k * s0)
                if best is None or cr < best[0]:
                    best = (cr, beta, gam, dlt, k, z)
    _, beta, gam, dlt, k, z = best
    # Student-t alternative: fit nu, scale on z; choose Gaussian kappa matching the t 90 % interval
    try:
        nu, loc, sc = student_t.fit(z, floc=0)
        kt = sc * student_t.ppf(0.95, nu) / norm.ppf(0.95)
    except Exception:
        nu, kt = np.inf, k
    use_t = calib(z / kt) + abs(np.mean(abs(z / kt) <= 1.645) - 0.9) < calib(z / k) + abs(np.mean(abs(z / k) <= 1.645) - 0.9)
    return dict(w=dict(zip(R["names"], w.tolist())), beta=beta, gamma=gam, delta=dlt, kappa=float(kt if use_t else k),
                kappa_calib=float(k), kappa_t=float(kt), nu=float(nu), use_t=bool(use_t))


def fit4(R):  # control: v4 rule on the same rehearsal pixels
    c = R["cal"]; P, y = R["P"][c], R["y"][c]
    w = simplex_w(P, y); m = P @ w
    D2 = (w[None] * (P - m[:, None]) ** 2).sum(1)
    best = None
    for beta in BETAS:
        s0 = np.sqrt(R["base"][c] ** 2 + beta * D2)
        k = U.fit_kappa([(m - y) / s0], grid=KGRID)
        cr = crps(m - y, k * s0)
        if best is None or cr < best[0]:
            best = (cr, beta, k)
    return dict(w=dict(zip(R["names"], w.tolist())), beta=best[1], gamma=0.0, delta=0.0, kappa=best[2])


def apply(par, names, P, base, d, r):
    w = np.array([par["w"].get(c, 0.0) for c in names]); m = P @ w
    D2 = (w[None] * (P - m[:, None]) ** 2).sum(1)
    return m, par["kappa"] * std_shape(base, D2, d, r, par["beta"], par["gamma"], par["delta"])


def ev(m, s, y, R_):
    e = m - y; z = e / s
    return dict(nmae=float(np.mean(abs(e)) / R_), crps=float(crps(e, s) / R_), calib=calib(z),
                cov90=float(np.mean(abs(z) <= 1.645)), corr=float(np.corrcoef(s, abs(e))[0, 1]) if s.std() > 0 else 0.0)


def job(args):
    ds, sid, x, M, kind, coef, donors = args
    f = OUT / f"{sid}.json"
    if f.exists():
        return json.load(open(f))
    X = extra_expert()
    coef = np.array(coef)
    seed = zlib.crc32(sid.encode()) + SEED_OFFSET
    cf = CACHE / f"{sid}_{'x' if X else 'base'}.npz"
    if cf.exists():
        z = np.load(cf); R = {k: z[k] for k in z.files}; R["names"] = list(R["names"])
    else:
        R = rehearsals(x, M, kind, coef, donors, X, seed)
        np.savez_compressed(cf, **{k: np.asarray(v) for k, v in R.items()})
    p5, p4 = fit5(R), fit4(R)
    o = ~R["cal"]; Rng = float(np.ptp(x[~M]))
    held = {}
    for tag, p in (("v4", p4), ("v5", p5)):
        m, s = apply(p, R["names"], R["P"][o], R["base"][o], R["d"][o], R["r"][o])
        held[tag] = ev(m, s, R["y"][o], Rng)
        if kind == "cutoff":  # coverage beyond the trust horizon (d > 20 rows)
            far = R["d"][o] > 20
            held[tag]["cov90_far"] = float(np.mean(abs((m - R["y"][o])[far] / s[far]) <= 1.645)) if far.any() else None
    # final prediction with v5 params
    x0 = np.where(M, 0, x)
    cand, cov = experts(x0, M, kind, X)
    ft = features(x0, M, cand["gp1.0"], cov)
    base = U.predict_std(coef, ft["d"], ft["vloc"], ft["s2"], ft["c0"], ft["g2"])
    r, d = hole_radius(M)
    names = R["names"]
    Pf = np.stack([cand[c].ravel() for c in names], 1)
    mf, sf = apply(p5, names, Pf, base.ravel(), d.ravel(), r.ravel())
    np.save(OUT / f"{sid}_mean.npy", np.where(M, mf.reshape(M.shape), x).astype("f4"))
    np.save(OUT / f"{sid}_std.npy", sf.reshape(M.shape).astype("f4"))
    rec = dict(id=sid, ds=ds, kind=kind, v5=p5, v4=p4, heldout=held)
    json.dump(rec, open(f, "w"), indent=1)
    return rec


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True)
    model = json.load(open(RESULTS / "model.json"))
    if sys.argv[1] == "run":
        from multiprocessing import Pool
        donors = donor_masks()
        jobs = []
        for ds in DATASETS:
            data, man = load(ds)
            for s, d in sorted(data.items()):
                k = man[s]["mask_kind"]
                jobs.append((ds, s, d["masked"], d["mask"], k, model["coefs"][k], donors))
        t0 = time.time()
        with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 8) as p:
            for r in p.imap_unordered(job, jobs):
                h = r["heldout"]
                print(r["id"], r["kind"], "v4 cal %.3f cov %.3f | v5 cal %.3f cov %.3f crps %.4f/%.4f" % (
                    h["v4"]["calib"], h["v4"]["cov90"], h["v5"]["calib"], h["v5"]["cov90"], h["v4"]["crps"], h["v5"]["crps"]),
                    "far" if r["kind"] == "cutoff" else "", h["v4"].get("cov90_far"), h["v5"].get("cov90_far"),
                    f"{time.time()-t0:.0f}s", flush=True)
    elif sys.argv[1] == "summary":
        import glob
        recs = [json.load(open(f)) for f in glob.glob(str(OUT / "*.json"))]
        summ = {"n_images": len(recs), "version": VERSION}
        for v in ("v4", "v5"):
            summ[v] = {}
            for key in ("nmae", "crps", "calib", "cov90", "corr"):
                pk = {k: float(np.mean([r["heldout"][v][key] for r in recs if r["kind"] == k])) for k in KINDS}
                summ[v][key] = dict(per_kind=pk, mean_over_kinds=float(np.mean(list(pk.values()))))
            far = [r["heldout"][v]["cov90_far"] for r in recs if r["kind"] == "cutoff" and r["heldout"][v].get("cov90_far") is not None]
            summ[v]["cutoff_cov90_far"] = float(np.mean(far))
        rng = np.random.default_rng(0)
        for key in ("crps", "calib", "nmae"):
            dlt = np.array([r["heldout"]["v5"][key] - r["heldout"]["v4"][key] for r in recs])
            summ.setdefault("paired_diff_v5_minus_v4", {})[key] = dict(
                mean=float(dlt.mean()), ci95=np.percentile([rng.choice(dlt, len(dlt)).mean() for _ in range(2000)], [2.5, 97.5]).tolist())
        for kk in ("lakes", "cutoff"):
            dl = np.array([abs(r["heldout"]["v5"]["cov90"] - 0.9) - abs(r["heldout"]["v4"]["cov90"] - 0.9) for r in recs if r["kind"] == kk])
            summ.setdefault("cov90_gap_diff_v5_minus_v4", {})[kk] = float(dl.mean())
        summ["use_t_fraction"] = float(np.mean([r["v5"]["use_t"] for r in recs]))
        json.dump(summ, open(RESULTS / f"ablation_{VERSION}.json", "w"), indent=1)
        print(json.dumps(summ, indent=1))
