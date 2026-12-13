"""Fit the vector-codebook codecs on the fitting images (train 150-999) -> data/vq/*.npz

A codec is a linear transform, a split of its leading coefficients into groups, and one shared 256-entry
k-means codebook per group. A cached image is then one byte per group per embedding position.

Settings were chosen on the tuning images only (scripts/18_tune_vq.py, 18b_tune_rates.py):
  transform  decoder-aware basis from correction-click sensitivity, lambda 0.3
  layout     per byte budget, below
Controls: the same layout in the plain PCA basis, and in the basis built from first-click sensitivity.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omc import pq as pqm

ROOT = Path(__file__).resolve().parents[1]
LAM = 0.3
LAYOUTS = {  # bytes per position -> coefficients per group
    2: [6, 26],
    4: [3, 5, 8, 16],
    6: [2, 3, 5, 8, 14, 32],
    8: [2, 2, 2, 4, 6, 8, 16, 24],
    12: [1, 1, 2, 2, 2, 4, 4, 6, 8, 10, 12, 12],
    16: [1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 6, 6, 8, 10, 10],
}
L12 = [2, 2, 2, 4, 6, 8, 8, 8, 12, 12, 16, 16]  # nested layout for the tile-mixed variant (6 or 12 groups per tile)
SPECS = {f"vq_sens_{m}": ("corr", LAM, g) for m, g in LAYOUTS.items()}
SPECS.update({"vq_pca_8": ("pca", 0.0, LAYOUTS[8]), "vq_first_8": ("first", LAM, LAYOUTS[8]), "vq_sens_nested": ("corr", LAM, L12)})


def main():
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    emb = np.load(ROOT / "data" / "emb_train.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    train = []
    for i in rng.choice(np.arange(150, emb.shape[0]), 600, replace=False):
        x = emb[i].astype(np.float32).reshape(256, -1).T
        train.append(x[rng.choice(4096, 2000, replace=False)])
    train = torch.from_numpy(np.concatenate(train)).to(dev)
    (ROOT / "data" / "vq").mkdir(exist_ok=True)
    tfs = {}
    for name, (src, lam, groups) in SPECS.items():
        t0 = time.time()
        if (src, lam) not in tfs:
            tfs[(src, lam)] = pqm.make_transform(ROOT, src, lam, dev)
        t = tfs[(src, lam)]
        q = pqm.PQ(t, groups)
        coef = (train - t.mean) @ t.basis[:, : q.k]
        q.fit(coef, iters=30)
        rec = torch.cat([cb[pqm.assign(coef[:, a:b], cb)] for (a, b), cb in zip(zip(q.bounds[:-1], q.bounds[1:]), q.codebooks)], 1)
        x_hat = rec @ t.dec[:, : q.k].T + t.mean
        rel = float(((x_hat - train) ** 2).mean() / train.var())
        q.save(ROOT / "data" / "vq" / f"{name}.npz", src, lam)
        print(f"{name:16s} {len(groups):2d} bytes/position  k={q.k:3d}  relative MSE {rel:.3f}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
