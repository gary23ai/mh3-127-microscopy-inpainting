"""Internal validation: transplant REAL masks of each kind onto host images with small masks.

Host = image whose own mask is small (blobs / lakes / random_lines, 2-8 % missing). For a donor mask D of
kind k, the input mask is host_mask | D and we score only pixels in D & ~host_mask (truth known).
"""
import numpy as np
from common import load, KINDS

HOST_KINDS = ("blobs", "lakes", "random_lines")


def make_tasks(dataset, max_hosts=6, per_kind=1, seed=0, all_masks=None):
    rng = np.random.default_rng(seed)
    data, man = load(dataset)
    hosts = [s for s in sorted(data) if man[s]["mask_kind"] in HOST_KINDS]
    rng.shuffle(hosts)
    hosts = hosts[:max_hosts]
    if all_masks is None:
        all_masks = donor_masks()
    tasks = []
    for h in hosts:
        x = data[h]["masked"]; hm = data[h]["mask"]
        for k in KINDS:
            pool = [D for D in all_masks[k] if not np.array_equal(D, hm)]
            for j in rng.choice(len(pool), per_kind, replace=False):
                D = pool[j]
                M = hm | D
                ev = D & ~hm
                tasks.append(dict(host=h, kind=k, x=np.where(M, np.nan, x), mask=M, ev=ev,
                                  truth=np.where(hm, np.nan, x), host_mask=hm))
    return tasks


def donor_masks():
    from common import DATASETS
    out = {k: [] for k in KINDS}
    for ds in DATASETS:
        data, man = load(ds)
        for s in sorted(data):
            out[man[s]["mask_kind"]].append(data[s]["mask"])
    return out
