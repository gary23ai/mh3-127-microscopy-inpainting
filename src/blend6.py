"""v6 = v5 std model fitted on POOLED rehearsal seeds (0,1,2; even 32-col blocks), evaluated on an INDEPENDENT
rehearsal seed (1000; odd blocks only -> pixels disjoint from every fitting pixel). Arms on the same evaluation pixels:
  v4      (seed 0 fit, v4 rule)         v5      (seed 0 fit, v5 rule)         v6      (seeds 0-2 pooled, v5 rule)
Cutoff rehearsal is geometry-deterministic, so extra seeds add nothing there (pooled = seed 0 for cutoff).
"""
import limits  # noqa: F401
import sys, json, time, os, zlib
import numpy as np
from common import DATASETS, RESULTS, load, KINDS
from features import features
from validate import donor_masks
import uncertainty as U
from blend5 import rehearsals, fit5, fit4, apply, ev, experts, hole_radius

VERSION = "v6_pooled3_eval1000"
OUT = RESULTS / f"blend_{VERSION}"
CACHE = RESULTS / "blend6_cache"
FIT_SEEDS = (0, 1, 2)
EVAL_SEED = 1000
KEYS = ["P", "base", "y", "cal", "d", "r"]


def get(x, M, kind, coef, donors, sid, off):
    f = CACHE / f"{sid}_s{off}.npz"
    if f.exists():
        z = np.load(f); R = {k: z[k] for k in z.files}; R["names"] = list(R["names"]); return R
    R = rehearsals(x, M, kind, coef, donors, None, zlib.crc32(sid.encode()) + off)
    np.savez_compressed(f, **{k: np.asarray(v) for k, v in R.items()})
    return R


def sub(R, m):
    return {"names": R["names"], **{k: R[k][m] for k in KEYS}}


def cat(Rs):
    return {"names": Rs[0]["names"], **{k: np.concatenate([r[k] for r in Rs]) for k in KEYS}}


def job(args):
    ds, sid, x, M, kind, coef, donors = args
    f = OUT / f"{sid}.json"
    if f.exists():
        return json.load(open(f))
    coef = np.array(coef)
    seeds = FIT_SEEDS if kind != "cutoff" else (0,)
    Rf = [get(x, M, kind, coef, donors, sid, s) for s in seeds]
    Re = get(x, M, kind, coef, donors, sid, EVAL_SEED) if kind != "cutoff" else Rf[0]
    p4, p5 = fit4(Rf[0]), fit5(Rf[0])
    pooled = cat([sub(r, r["cal"]) for r in Rf]); pooled["cal"] = np.ones(len(pooled["y"]), bool)
    p6 = fit5(pooled)
    o = ~Re["cal"]; Rng = float(np.ptp(x[~M]))
    held = {}
    for tag, p in (("v4", p4), ("v5", p5), ("v6", p6)):
        m, s = apply(p, Re["names"], Re["P"][o], Re["base"][o], Re["d"][o], Re["r"][o])
        held[tag] = ev(m, s, Re["y"][o], Rng)
    # final v6 prediction (saved as float32 arrays)
    x0 = np.where(M, 0, x)
    cand, cov = experts(x0, M, kind, None)
    ft = features(x0, M, cand["gp1.0"], cov)
    base = U.predict_std(coef, ft["d"], ft["vloc"], ft["s2"], ft["c0"], ft["g2"])
    r, d = hole_radius(M)
    Pf = np.stack([cand[c].ravel() for c in Re["names"]], 1)
    mf, sf = apply(p6, Re["names"], Pf, base.ravel(), d.ravel(), r.ravel())
    np.save(OUT / f"{sid}_mean.npy", np.where(M, mf.reshape(M.shape), x).astype("f4"))
    np.save(OUT / f"{sid}_std.npy", sf.reshape(M.shape).astype("f4"))
    rec = dict(id=sid, ds=ds, kind=kind, v4=p4, v5=p5, v6=p6, heldout=held, eval_independent=kind != "cutoff")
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
                print(r["id"], r["kind"], " ".join(f"{t}: cal {h[t]['calib']:.3f} cov {h[t]['cov90']:.3f}" for t in h), f"{time.time()-t0:.0f}s", flush=True)
    elif sys.argv[1] == "summary":
        import glob
        recs = [json.load(open(f)) for f in glob.glob(str(OUT / "*.json"))]
        rng = np.random.default_rng(0)
        summ = {"n_images": len(recs), "note": "evaluation on seed-1000 odd blocks; cutoff images use seed-0 odd blocks (deterministic geometry)"}
        for v in ("v4", "v5", "v6"):
            summ[v] = {key: float(np.mean([np.mean([r["heldout"][v][key] for r in recs if r["kind"] == k]) for k in KINDS]))
                       for key in ("nmae", "crps", "calib", "cov90", "corr")}
        for a, b in (("v5", "v4"), ("v6", "v4"), ("v6", "v5")):
            for key in ("calib", "crps"):
                dl = np.array([r["heldout"][a][key] - r["heldout"][b][key] for r in recs])
                summ[f"{a}-{b}_{key}"] = dict(mean=float(dl.mean()), ci95=np.percentile([rng.choice(dl, len(dl)).mean() for _ in range(2000)], [2.5, 97.5]).tolist())
        json.dump(summ, open(RESULTS / f"ablation_{VERSION}.json", "w"), indent=1)
        print(json.dumps(summ, indent=1))
    elif sys.argv[1] == "figure":
        import glob
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        recs = [json.load(open(f)) for f in glob.glob(str(OUT / "*.json"))]
        summ = json.load(open(RESULTS / f"ablation_{VERSION}.json"))
        per = {v: {k: float(np.mean([r["heldout"][v]["calib"] for r in recs if r["kind"] == k])) for k in KINDS} for v in ("v4", "v5", "v6")}
        summ["per_kind_calib"] = per
        json.dump(summ, open(RESULTS / f"ablation_{VERSION}.json", "w"), indent=1)
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw=dict(width_ratios=[2.2, 1]))
        w = 0.27; xk = np.arange(len(KINDS))
        for i, (v, c) in enumerate((("v4", "#9aa5b1"), ("v5", "#4c78a8"), ("v6", "#e45756"))):
            ax[0].bar(xk + (i - 1) * w, [per[v][k] for k in KINDS], w, label=v, color=c)
        ax[0].set_xticks(xk); ax[0].set_xticklabels(KINDS, rotation=20); ax[0].set_ylabel("held-out calibration error")
        ax[0].legend(frameon=False); ax[0].set_title("independent rehearsal seed 1000, odd 32-col blocks (122 images)")
        labs = ["v5 - v4", "v6 - v4", "v6 - v5"]
        for j, key in enumerate(("v5-v4_calib", "v6-v4_calib", "v6-v5_calib")):
            m = summ[key]["mean"]; lo, hi = summ[key]["ci95"]
            ax[1].errorbar(m, j, xerr=[[m - lo], [hi - m]], fmt="o", color="k", capsize=4)
        ax[1].axvline(0, color="grey", lw=0.8); ax[1].set_yticks(range(3)); ax[1].set_yticklabels(labs)
        ax[1].set_xlabel("paired diff in calibration error (95% CI)"); ax[1].invert_yaxis()
        fig.tight_layout(); fig.savefig(RESULTS / "figures" / "heldout_v4_v5_v6.png", dpi=150)
        print(json.dumps(per, indent=1))
    elif sys.argv[1] == "check":
        n = bad = 0
        for ds in DATASETS:
            data, _ = load(ds)
            for s, d in data.items():
                m = np.load(OUT / f"{s}_mean.npy"); sd = np.load(OUT / f"{s}_std.npy"); n += 1
                bad += int(m.shape != d["mask"].shape or not np.isfinite(m).all() or not (np.isfinite(sd).all() and (sd[d["mask"]] > 0).all()))
        print(f"v6 predictions: {n} images, {bad} invalid")
