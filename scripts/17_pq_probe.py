"""Tuning images: does product quantization beat 2-bit scalar codes at the same 32 KB?"""
import sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omc import clicks, codec, data
from omc.pq import PQ
from omc.model import Sam
ROOT = Path(__file__).resolve().parents[1]
sam = Sam(); dev = sam.device
recs = data.load_split("train")
emb = np.load(ROOT / "data" / "emb_train.npy", mmap_mode="r")
sens = np.load(ROOT / "data" / "sens.npz")
tfs = {"pca": codec.load_pca(ROOT / "data" / "pca.npz", dev),
       "sens": codec.sensitivity_transform(ROOT / "data" / "pca.npz", sens["corr"], 0.3, dev)}
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
GROUPS = {
    "8x4": [4] * 8,
    "8x8": [8] * 8,
    "2,2,4,4,8,12,16,16": [2, 2, 4, 4, 8, 12, 16, 16],
    "1,1,2,4,8,16,32,64": [1, 1, 2, 4, 8, 16, 32, 64],
    "2,2,2,4,6,8,16,24": [2, 2, 2, 4, 6, 8, 16, 24],
    "4,4,8,8,16,24,32,32": [4, 4, 8, 8, 16, 24, 32, 32],
}
# training vectors from the fitting images
rng = np.random.default_rng(0)
train = []
for i in rng.choice(np.arange(150, emb.shape[0]), 300, replace=False):
    x = emb[i].astype(np.float32).reshape(256, -1).T
    train.append(x[rng.choice(4096, 1500, replace=False)])
train = torch.from_numpy(np.concatenate(train)).to(dev)
pqs = {}
t0 = time.time()
for tn, t in tfs.items():
    for gn, g in GROUPS.items():
        pq = PQ(t, g)
        pq.fit((train - t.mean) @ t.basis[:, : pq.k], iters=20)
        pqs[f"{tn} pq {gn}"] = pq
print(f"fitted {len(pqs)} PQ codecs in {time.time()-t0:.0f}s")
names = ["fp16", "pca k32 2b", "pca k64 2b"] + list(pqs)
ious, mse = [], []
t0 = time.time()
for i in range(N):
    r = recs[i]
    e = torch.from_numpy(emb[i].astype(np.float32)).to(dev)
    batch = torch.stack([e, tfs["pca"].qdq(e, 32, 2), tfs["pca"].qdq(e, 64, 2)] + [p.qdq(e) for p in pqs.values()])
    mse.append((((batch - e) ** 2).mean((1, 2, 3)) / e.var()).cpu().numpy())
    for o in r["objects"]:
        ious.append(clicks.run_clicks(sam, batch, data.object_mask(r, o)))
ious = np.stack(ious); mse = np.mean(mse, 0); noc = clicks.noc(ious)
print(len(ious), "objects", f"{time.time()-t0:.0f}s")
for j, n in enumerate(names):
    print(f"{n:30s} relMSE {mse[j]:.3f}  NoC@85 {noc[:, j].mean():.3f}  mIoU {np.round(ious[:, j].mean(0), 3)}")
