"""Select mean predictor per (dataset, kind) and fit the uncertainty model on the validation cache.
Writes results/model.json and results/validation_*.csv (leave-one-host-out for kappa)."""
import json, glob, csv
import numpy as np
from common import RESULTS, DATASETS, KINDS
from metrics import score_image
import uncertainty as U

CACHE = RESULTS / "cache"
CANDS = ["biharm", "gp0.5", "gp1.0"]


def load_cache():
    recs = []
    for f in sorted(glob.glob(str(CACHE / "*.npz"))):
        z = np.load(f, allow_pickle=False)
        recs.append({k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files})
    return recs


def main():
    recs = load_cache()
    print(len(recs), "validation tasks")
    # 1. method selection by mean NMAE (per dataset, kind)
    choice, table = {}, []
    for ds in DATASETS:
        for k in KINDS:
            rr = [r for r in recs if r["ds"] == ds and r["kind"] == k]
            if not rr:
                continue
            sc = {c: np.mean([np.mean(abs(r["m_" + c] - r["truth"])) / r["R"] for r in rr]) for c in CANDS}
            choice[f"{ds}/{k}"] = min(sc, key=sc.get)
            table.append([ds, k, len(rr)] + [f"{sc[c]:.5f}" for c in CANDS] + [choice[f"{ds}/{k}"]])
    with open(RESULTS / "validation_method_nmae.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["dataset", "kind", "n"] + CANDS + ["chosen"]); w.writerows(table)
    for r in recs:
        c = choice[f"{r['ds']}/{r['kind']}"]
        r["m"] = r["m_" + c]; r["e"] = r["m"] - r["truth"]
    # 2. variance model per kind (pooled over datasets)
    coefs = {k: U.fit_var([r for r in recs if r["kind"] == k]).tolist() for k in KINDS}
    for r in recs:
        r["sd"] = U.predict_std(np.array(coefs[r["kind"]]), r["d"], r["vloc"], r["s2"], r["c0"], r["g2"])
        r["z"] = r["e"] / r["sd"]
    # 3. kappa per (ds, kind) ; LOO over hosts for honest validation numbers
    kappa = {}
    rows = []
    for ds in DATASETS:
        for k in KINDS:
            rr = [r for r in recs if r["ds"] == ds and r["kind"] == k]
            if not rr:
                continue
            kappa[f"{ds}/{k}"] = U.fit_kappa([r["z"] for r in rr])
            for i, r in enumerate(rr):
                # leave-one-host-out: method choice AND kappa are made without image i
                oth = [q for j, q in enumerate(rr) if j != i] or [r]
                sc = {c: np.mean([np.mean(abs(q["m_" + c] - q["truth"])) / q["R"] for q in oth]) for c in CANDS}
                cl = min(sc, key=sc.get)
                kl = U.fit_kappa([(q["m_" + cl] - q["truth"]) / q["sd"] for q in oth])
                sd = kl * r["sd"]
                full_mean = r["full_" + cl]
                ev = r["ev_full"].astype(bool)
                truth_full = np.where(ev, 0, r["truth_full"])
                truth_full[ev] = r["truth"]
                mean_full = full_mean.copy()
                std_full = np.ones_like(mean_full); std_full[ev] = sd
                m = score_image(truth_full, mean_full, std_full, ev, rng_val=r["R"], full_truth=truth_full)
                rows.append((ds, k, m))
    model = dict(choice=choice, coefs=coefs, kappa=kappa, LS=U.LS)
    with open(RESULTS / "model.json", "w") as f:
        json.dump(model, f, indent=1)
    # report
    from metrics import aggregate
    out = []
    for ds in DATASETS:
        per, ov = aggregate([(k, m) for d, k, m in rows if d == ds])
        for k, m in list(per.items()) + [("OVERALL", ov)]:
            out.append([ds, k] + [f"{m[x]:.4f}" for x in METRICS])
    with open(RESULTS / "validation_local_metrics.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["dataset", "kind"] + METRICS); w.writerows(out)
    for o in out:
        if o[1] == "OVERALL" or True:
            print(" ".join(f"{v:>10s}" for v in o))
    print(json.dumps(choice, indent=0))


METRICS = ["nrmse", "nmae", "psnr", "ssim", "pearson", "crps", "calib_error", "coverage_90", "unc_err_corr"]
if __name__ == "__main__":
    main()
