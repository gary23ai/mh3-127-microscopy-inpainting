"""Run candidate mean predictors + features on the transplant validation set; cache to results/cache/."""
import limits  # noqa: F401  (threads=2, low priority)
import sys, os, time
import numpy as np
from common import DATASETS, RESULTS
from validate import make_tasks, donor_masks
import inpaint as I
from features import features

CACHE = RESULTS / "cache"
NOISE_SCALES = (0.5, 1.0)


def candidates(x0, mask):
    cov = I.empirical_cov(x0, mask)
    s2, c0 = I.noise_from_cov(*cov[::2]) if False else I.noise_from_cov(cov[0], cov[2])
    out = {"biharm": I.biharmonic(x0, mask)}
    for a in NOISE_SCALES:
        out[f"gp{a}"] = I.gp_whiten(x0, mask, cov=cov, noise=max(a * s2, 1e-3 * c0))
    return out, cov


def run_task(args):
    ds, i, t = args
    if (CACHE / f"{ds}_{i:03d}.npz").exists():
        return ds, i, "cached"
    x0 = np.where(t["mask"], 0, t["x"])
    cand, cov = candidates(x0, t["mask"])
    f = features(x0, t["mask"], cand["gp1.0"], cov)
    ev = t["ev"]
    rec = dict(ds=ds, kind=t["kind"], host=t["host"], truth=t["truth"][ev].astype("f4"),
               R=float(np.nanmax(t["truth"]) - np.nanmin(t["truth"])), s2=f["s2"], c0=f["c0"],
               d=f["d"][ev].astype("f4"), vloc=f["vloc"][ev].astype("f4"), g2=f["g2"][ev].astype("f4"),
               evidx=np.flatnonzero(ev).astype("i4"))
    for k, v in cand.items():
        rec["m_" + k] = v[ev].astype("f4")
        rec["full_" + k] = v.astype("f4")
    rec["truth_full"] = np.nan_to_num(t["truth"]).astype("f4")
    rec["ev_full"] = ev
    np.savez_compressed(CACHE / f"{ds}_{i:03d}.npz", **{k: np.asarray(v) for k, v in rec.items()})
    return ds, i, t["kind"]


if __name__ == "__main__":
    # usage: python build_val.py <dataset|all> [hosts=2] [per_kind=1]   (serial; full run = remote job)
    CACHE.mkdir(parents=True, exist_ok=True)
    dsets = DATASETS if sys.argv[1] == "all" else sys.argv[1].split(",")
    hosts = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    per_kind = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    masks = donor_masks()
    t0 = time.time()
    for ds in dsets:
        for i, t in enumerate(make_tasks(ds, max_hosts=hosts, per_kind=per_kind, all_masks=masks)):
            if t["ev"].sum() >= 50:
                print(run_task((ds, i, t)), f"{time.time()-t0:.0f}s", flush=True)
    print("done", time.time() - t0)
