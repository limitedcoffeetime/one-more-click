"""Tuning images: is spatial redundancy being wasted? Store PCA coefficient maps at reduced resolution."""
import sys, time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omc import clicks, codec, data
from omc.model import Sam
ROOT = Path(__file__).resolve().parents[1]
sam = Sam(); dev = sam.device
recs = data.load_split("train")
emb = np.load(ROOT / "data" / "emb_train.npy", mmap_mode="r")
pca = codec.load_pca(ROOT / "data" / "pca.npz", dev)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100

def q(c, bits):
    """c (k,h,w): per-component std normalization + Lloyd-Max."""
    std = c.flatten(1).std(1).clamp(min=1e-4).half().float()[:, None, None]
    return pca.cb.centers[bits][torch.bucketize(c / std, pca.cb.mids[bits])] * std

def recon(coef):  # (k,64,64) -> (256,64,64)
    k = coef.shape[0]
    return ((coef.reshape(k, -1).T @ pca.dec[:, :k].T) + pca.mean).T.reshape(256, 64, 64)

def down_up(c, f, bits, mode="bilinear"):
    lo = F.avg_pool2d(c[None], f)[0]
    lo = q(lo, bits)
    return F.interpolate(lo[None], scale_factor=f, mode=mode, align_corners=False)[0]

def variant(e, spec):
    """spec: list of (k_start, k_end, factor, bits)"""
    kmax = max(s[1] for s in spec)
    c = ((e.reshape(256, -1).T - pca.mean) @ pca.basis[:, :kmax]).T.reshape(kmax, 64, 64)
    out = torch.zeros_like(c)
    for a, b, f, bits in spec:
        out[a:b] = q(c[a:b], bits) if f == 1 else down_up(c[a:b], f, bits)
    return recon(out)

def nbytes(spec):
    return sum((b - a) * (64 // f) ** 2 * bits / 8 + 2 * (b - a) for a, b, f, bits in spec)

specs = {
    "k32 full 2b": [(0, 32, 1, 2)],
    "k64 full 2b": [(0, 64, 1, 2)],
    "k64 /2 2b": [(0, 64, 2, 2)],
    "k128 /2 2b": [(0, 128, 2, 2)],
    "k64 /2 4b": [(0, 64, 2, 4)],
    "k256 /2 1b": [(0, 256, 2, 1)],
    "k256 /4 2b": [(0, 256, 4, 2)],
    "k128 /4 4b": [(0, 128, 4, 4)],
    "k16 full + 16-96 /2": [(0, 16, 1, 2), (16, 96, 2, 2)],
    "k8 full + 8-128 /2": [(0, 8, 1, 2), (8, 128, 2, 2)],
    "k256 /2 2b": [(0, 256, 2, 2)],
    "k128 /2 4b": [(0, 128, 2, 4)],
}
names = ["fp16"] + list(specs)
ious = []; mse = []
t0 = time.time()
for i in range(N):
    r = recs[i]
    e = torch.from_numpy(emb[i].astype(np.float32)).to(dev)
    batch = torch.stack([e] + [variant(e, s) for s in specs.values()])
    mse.append((((batch - e) ** 2).mean((1, 2, 3)) / e.var()).cpu().numpy())
    for o in r["objects"]:
        ious.append(clicks.run_clicks(sam, batch, data.object_mask(r, o)))
ious = np.stack(ious); mse = np.mean(mse, 0); noc = clicks.noc(ious)
print(len(ious), "objects", f"{time.time()-t0:.0f}s")
for j, n in enumerate(names):
    b = 2097152 if n == "fp16" else nbytes(specs[n])
    print(f"{n:22s} {b/1024:7.1f} KB  relMSE {mse[j]:.3f}  NoC@85 {noc[:, j].mean():.3f}  mIoU {np.round(ious[:, j].mean(0), 3)}")
