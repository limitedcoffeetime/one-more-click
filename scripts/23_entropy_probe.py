"""Tuning/fitting images: can the stored VQ indices be packed losslessly? Entropy estimates and real lzma/zlib sizes."""
import lzma, sys, zlib
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omc import pq as pqm
ROOT = Path(__file__).resolve().parents[1]
dev = "mps" if torch.backends.mps.is_available() else "cpu"
emb = np.load(ROOT / "data" / "emb_train.npy", mmap_mode="r")
q = pqm.load_codecs(ROOT, dev)["vq_sens_8"]
def idx_of(i):
    return q.encode(torch.from_numpy(emb[i].astype(np.float32)).to(dev)).cpu().numpy().astype(np.uint8).reshape(64, 64, 8)
fit = [idx_of(i) for i in range(150, 550)]
tune = [idx_of(i) for i in range(0, 150)]
G = 8
# static models from fitting images: zero-order, and conditional on the left / upper neighbor
h0 = np.zeros((G, 256)); hl = np.zeros((G, 256, 256)); hu = np.zeros((G, 256, 256))
for x in fit:
    for g in range(G):
        h0[g] += np.bincount(x[..., g].ravel(), minlength=256)
        np.add.at(hl[g], (x[:, :-1, g].ravel(), x[:, 1:, g].ravel()), 1)
        np.add.at(hu[g], (x[:-1, :, g].ravel(), x[1:, :, g].ravel()), 1)
p0 = (h0 + 0.5) / (h0 + 0.5).sum(1, keepdims=True)
pl = (hl + 0.05) / (hl + 0.05).sum(2, keepdims=True)
pu = (hu + 0.05) / (hu + 0.05).sum(2, keepdims=True)
b0 = np.zeros(G); bl = np.zeros(G); bm = np.zeros(G); n = 0
lz, zl = [], []
for x in tune:
    for g in range(G):
        v = x[..., g]
        b0[g] += -np.log2(p0[g][v]).sum()
        c = -np.log2(p0[g][v]); c[:, 1:] = -np.log2(pl[g][v[:, :-1], v[:, 1:]])
        bl[g] += c.sum()
        # mixture of left and up contexts (average of the two predictive distributions)
        m = p0[g][v].copy()
        m[1:, 1:] = 0.5 * pl[g][v[1:, :-1], v[1:, 1:]] + 0.5 * pu[g][v[:-1, 1:], v[1:, 1:]]
        m[0, 1:] = pl[g][v[0, :-1], v[0, 1:]]; m[1:, 0] = pu[g][v[:-1, 0], v[1:, 0]]
        bm[g] += -np.log2(m).sum()
    n += 4096
    planes = np.ascontiguousarray(x.transpose(2, 0, 1)).tobytes()
    lz.append(len(lzma.compress(planes, preset=9))); zl.append(len(zlib.compress(planes, 9)))
print("bits per index, by group (8 = no saving)")
print("zero-order ", np.round(b0 / n, 2), "total bytes", round(b0.sum() / len(tune) / 8))
print("left ctx   ", np.round(bl / n, 2), "total bytes", round(bl.sum() / len(tune) / 8))
print("left+up mix", np.round(bm / n, 2), "total bytes", round(bm.sum() / len(tune) / 8))
print("raw 32768 | lzma", round(np.mean(lz)), "| zlib", round(np.mean(zl)))
