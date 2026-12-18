"""Shared paths and data loading for challenge 1.27."""
import os, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_DEFAULT = "/content/data/1.27" if os.path.isdir("/content") else r"data/1.27"
DATA_DIR = Path(os.environ.get("DATA_127", _DEFAULT))
RESULTS = ROOT / "results"
DATASETS = ["afm_height", "pfm_amplitude", "topography", "kpfm", "stem"]
KINDS = ["scan_lines", "random_lines", "lakes", "blobs", "dropped_pixels", "cutoff"]


def load(dataset):
    """Load masked npz (no pickle) + manifest -> {id: {masked, mask}}, {id: manifest}."""
    with np.load(DATA_DIR / f"{dataset}.npz", allow_pickle=False) as z:
        data = {}
        for key in z.files:
            sid, field = key.rsplit("__", 1)
            data.setdefault(sid, {})[field] = z[key]
    with open(DATA_DIR / f"{dataset}_manifest.json") as f:
        man = {e["id"]: e for e in json.load(f)}
    for d in data.values():
        d["mask"] = d["mask"].astype(bool)
    return data, man
