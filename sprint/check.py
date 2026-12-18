"""Paired coverage audit across three repeat masks. Equal geometry weights."""
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = (82453, 92977, 120779)
GEOMETRY = ("scan_lines", "random_lines", "dropped_pixels")
TAGS = {"R4": "ridge4", "L4": "linear4", "N": "mlp"}


def expert(geometry, decisions):
    """Choose by mask type without accessing any evaluation losses."""
    return TAGS[decisions[geometry]]


def check():
    policies = json.loads((HERE / "decisions.json").read_bytes())
    assert policies["claude"] == policies["codex"]
    with (HERE / "coverage.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    index = {(int(r["image"]), int(r["seed"])): r for r in rows}
    assert len(index) == len(rows) == 108
    scores = np.empty((36, 3, 2))
    strata = []
    for i in range(36):
        group = [index[i, seed] for seed in SEEDS]
        keys = {(r["geometry"], r["modality"]) for r in group}
        assert len(keys) == 1
        geometry, dataset = keys.pop()
        strata.append((geometry, dataset))
        tag = expert(geometry, policies["claude"])
        scores[i] = [[float(r["mlp"]), float(r[tag])] for r in group]
    rng = np.random.default_rng(51512)
    boot = np.zeros(10000)
    mean = np.zeros((3, 2))
    diff = (scores[:, :, 1] - scores[:, :, 0]).mean(axis=1)
    for geometry in GEOMETRY:
        n = sum(k == geometry for k, _ in strata)
        assert n > 0
        for dataset in ["topography", "stem"]:
            take = [i for i, key in enumerate(strata) if key == (geometry, dataset)]
            assert take
            mean += scores[take].sum(0) / (3*n)
            # The three draws of an image stay together.
            samples = rng.choice(take, (10000, len(take)))
            boot += diff[samples].sum(1) / (3*n)
    print("MLP and selected experts")
    print("Initial pair", mean[:2].mean(0), "fresh draw", mean[2])
    print("All draws", mean.mean(0), "paired interval", np.quantile(boot, [0.025, 0.975]))
    np.testing.assert_allclose(mean.mean(0), [0.029089, 0.029378], atol=5e-7)
    np.testing.assert_allclose(mean[2], [0.027955, 0.030545], atol=5e-7)


if __name__ == "__main__":
    check()

