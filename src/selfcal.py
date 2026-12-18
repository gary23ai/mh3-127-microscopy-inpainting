"""v2: per-image self-supervised model selection + conformal std scale.

For every test image we hide an extra set E of OBSERVED pixels drawn with the same mask geometry
(extra skipped rows / dropped pixels / transplanted streaks, holes, lakes / an earlier scan stop),
re-run every candidate prior, and use the residuals on E (truth known) to
  1. pick the mean predictor for this image (argmin MAE on E), and
  2. set the std scale kappa_img = argmin calibration error of e/(kappa*std) on E.
No ground truth is used; the server only sees the final prediction.

usage: python selfcal.py run [dataset|all]      -> results/selfcal/<id>.json (+ cache of candidates)
"""
import limits  # noqa: F401
import sys, json, time, os, zlib
import numpy as np
from common import DATASETS, RESULTS, load
import inpaint as I
from features import features
from build_val import candidates
from validate import donor_masks
import uncertainty as U

TCACHE = RESULTS / "cache_test"
OUT = RESULTS / os.environ.get("SELFCAL_DIR", "selfcal")


def colpersist(x0, mask, L=40.0):
    """Cutoff prior: continue the mean of the last 8 visible rows of each column, relaxing (length L)
    to the column mean of all visible rows. Encodes vertical persistence of features across scan lines."""
    out = x0.copy()
    H, W = x0.shape
    vis_rows = np.where(~mask.all(1))[0]
    last = vis_rows.max()
    top = x0[max(0, last - 7):last + 1]
    tm = np.where(mask[max(0, last - 7):last + 1], np.nan, top)
    near = np.nanmean(tm, 0)
    far = np.nanmean(np.where(mask, np.nan, x0), 0)
    near = np.where(np.isfinite(near), near, far)
    for i in range(last + 1, H):
        a = np.exp(-(i - last) / L)
        out[i] = np.where(mask[i], a * near + (1 - a) * far, x0[i])
    # any other masked pixel (shouldn't exist in cutoff): nearest fill
    rest = mask.copy(); rest[last + 1:] = False
    if rest.any():
        out = np.where(rest, I.nn_fill(out, rest), out)
    return out


def all_candidates(x0, mask, kind):
    cand, cov = candidates(x0, mask)
    cand["nn"] = I.nn_fill(x0, mask)
    if kind == "cutoff":
        cand["colpersist"] = colpersist(x0, mask)
    return cand, cov


def extra_mask(kind, M, rng, donors):
    H, W = M.shape
    vis = ~M
    if kind == "scan_lines":
        rows = np.where(~M.all(1))[0]
        pick = rng.choice(rows, max(8, len(rows) // 8), replace=False)
        E = np.zeros_like(M); E[pick] = True
    elif kind == "dropped_pixels":
        E = rng.random(M.shape) < 0.08
    elif kind == "cutoff":
        last = np.where(~M.all(1))[0].max()
        n = int(M.all(1).sum())  # rehearse the SAME depth as the real gap (v3; v2 used 0.3*visible rows)
        E = np.zeros_like(M); E[last + 1 - n:last + 1] = True
    else:  # transplant a same-kind donor mask, randomly rolled
        D = donors[kind][rng.integers(len(donors[kind]))]
        E = np.roll(D, (rng.integers(H), rng.integers(W)), (0, 1))
    return E & vis


def run_img(ds, sid, x, M, kind, coefs, donors):
    f = OUT / f"{sid}.json"
    if f.exists():
        return json.load(open(f))
    rng = np.random.default_rng(zlib.crc32(sid.encode()))  # fixed seed (v2/v3 runs used a salted hash; not bit-reproducible)
    x0 = np.where(M, 0, x)
    E = extra_mask(kind, M, rng, donors)
    M2 = M | E
    x2 = np.where(M2, 0, x)
    cand2, cov2 = all_candidates(x2, M2, kind)
    mae = {c: float(np.mean(abs(v[E] - x[E]))) for c, v in cand2.items()}
    best = min(mae, key=mae.get)
    ft = features(x2, M2, cand2["gp1.0"], cov2)
    sd2 = U.predict_std(np.array(coefs[kind]), ft["d"][E], ft["vloc"][E], ft["s2"], ft["c0"], ft["g2"][E])
    z = (cand2[best][E] - x[E]) / sd2
    kap = U.fit_kappa([z], grid=np.exp(np.linspace(np.log(0.05), np.log(10), 160)))
    rec = dict(id=sid, ds=ds, kind=kind, n_extra=int(E.sum()), mae=mae, best=best, kappa=kap,
               R=float(np.ptp(x[~M])))
    # final-mask candidates that the cache does not have
    if best in ("nn", "colpersist"):
        cand, _ = all_candidates(x0, M, kind) if best == "colpersist" else ({"nn": I.nn_fill(x0, M)}, None)
        np.save(OUT / f"{sid}_{best}.npy", cand[best].astype("f4"))
    json.dump(rec, open(f, "w"), indent=1)
    return rec


def make_preds(ds, model, shrink=0.0):
    data, man = load(ds)
    preds = {}
    for s, d in data.items():
        k = man[s]["mask_kind"]
        rec = json.load(open(OUT / f"{s}.json"))
        z = np.load(TCACHE / f"{s}.npz")
        c = rec["best"]
        m = np.load(OUT / f"{s}_{c}.npy") if c in ("nn", "colpersist") else z["m_" + c]
        mean = np.where(d["mask"], m, d["masked"])
        sd = U.predict_std(np.array(model["coefs"][k]), z["d"], z["vloc"], float(z["s2"]), float(z["c0"]), z["g2"])
        kap = np.exp((1 - shrink) * np.log(rec["kappa"]) + shrink * np.log(model["kappa"][f"{ds}/{k}"]))
        preds[s] = {"mean": mean.astype("f4"), "std": (kap * sd).astype("f4")}
    return preds


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    model = json.load(open(RESULTS / "model.json"))
    if sys.argv[1] == "run":
        donors = donor_masks()
        dsets = DATASETS if len(sys.argv) < 3 or sys.argv[2] == "all" else sys.argv[2].split(",")
        t0 = time.time()
        for ds in dsets:
            data, man = load(ds)
            for s, d in sorted(data.items()):
                r = run_img(ds, s, d["masked"], d["mask"], man[s]["mask_kind"], model["coefs"], donors)
                print(s, r["kind"], r["best"], f"kappa={r['kappa']:.2f}", {k: round(v / r["R"], 4) for k, v in r["mae"].items()},
                      f"{time.time()-t0:.0f}s", flush=True)
