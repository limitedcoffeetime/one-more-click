"""Fit the shared PCA basis (channel space) and coefficient codebooks on the fitting images."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omc import codec

ROOT = Path(__file__).resolve().parents[1]
emb = np.load(ROOT / "data" / "emb_train.npy", mmap_mode="r")
rng = np.random.default_rng(0)
xs = []
for i in rng.choice(np.arange(150, emb.shape[0]), 300, replace=False):
    x = emb[i].astype(np.float32).reshape(256, -1).T
    xs.append(x[rng.choice(4096, 1500, replace=False)])
x = np.concatenate(xs)
mean = x.mean(0)
cov = np.cov((x - mean).T)
w, v = np.linalg.eigh(cov)
order = np.argsort(-w)
w, v = w[order], v[:, order]
coef = (x - mean) @ v
z = (coef / coef.std(0, keepdims=True)).ravel()
z = rng.choice(z, 5_000_000, replace=False)
cbs = {str(b): codec.lloyd_max(z, b) for b in (1, 2, 3, 4, 5, 6, 8)}
np.savez(ROOT / "data" / "pca.npz", mean=mean, basis=v, eig=w, **{"cb" + k: c for k, c in cbs.items()})
cum = np.cumsum(w) / w.sum()
print("variance explained at k=8,16,32,64,128:", np.round(cum[[7, 15, 31, 63, 127]], 3))
