"""Tuning images: pick the group layout for the other byte budgets of the rate sweep (decoder-aware VQ)."""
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
t = codec.sensitivity_transform(ROOT / "data" / "pca.npz", np.load(ROOT / "data" / "sens.npz")["corr"], 0.3, dev)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
CAND = {
    2: [[4, 12], [6, 26], [3, 13]],
    4: [[2, 4, 8, 18], [3, 5, 8, 16], [2, 6, 12, 28]],
    6: [[2, 2, 4, 8, 16, 32], [2, 3, 5, 8, 14, 32], [2, 2, 4, 6, 8, 10]],
    12: [[1, 1, 2, 2, 2, 4, 4, 6, 8, 10, 12, 12], [2, 2, 2, 2, 4, 4, 6, 8, 10, 12, 20, 24], [1, 1, 1, 2, 2, 3, 4, 6, 8, 12, 24, 32]],
    16: [[1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 6, 6, 8, 10, 10], [1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 6, 6, 8, 12, 20, 24],
         [1, 1, 2, 2, 2, 2, 4, 4, 4, 6, 8, 8, 12, 16, 24, 32]],
}
rng = np.random.default_rng(0)
train = []
for i in rng.choice(np.arange(150, emb.shape[0]), 400, replace=False):
    x = emb[i].astype(np.float32).reshape(256, -1).T
    train.append(x[rng.choice(4096, 2000, replace=False)])
train = torch.from_numpy(np.concatenate(train)).to(dev)
pqs = {}
t0 = time.time()
for m, cands in CAND.items():
    for g in cands:
        pq = PQ(t, g)
        pqs[f"{m:2d}B {','.join(map(str, g))}"] = pq.fit((train - t.mean) @ t.basis[:, : pq.k], iters=20)
print(f"fitted {len(pqs)} in {time.time()-t0:.0f}s", flush=True)
names = ["fp16"] + list(pqs)
ious = []
for i in range(N):
    r = recs[i]
    e = torch.from_numpy(emb[i].astype(np.float32)).to(dev)
    batch = torch.stack([e] + [p.qdq(e) for p in pqs.values()])
    for o in r["objects"]:
        ious.append(clicks.run_clicks(sam, batch, data.object_mask(r, o)))
ious = np.stack(ious); noc = clicks.noc(ious)
print(len(ious), "objects", f"{time.time()-t0:.0f}s")
for j, n in enumerate(names):
    print(f"{n:48s} NoC@85 {noc[:, j].mean():.3f}  mIoU {np.round(ious[:, j].mean(0), 3)}")
