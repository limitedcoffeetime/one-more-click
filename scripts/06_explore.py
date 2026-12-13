"""Where does compression start to cost clicks? Sweep aggressive settings on tuning images."""
import sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omc import clicks, codec, data
from omc.model import Sam
ROOT = Path(__file__).resolve().parents[1]
sam = Sam(); dev = sam.device
recs = data.load_split("train")
emb = np.load(ROOT / "data" / "emb_train.npy", mmap_mode="r")
cb = codec.Codebooks.load(ROOT / "data" / "codebooks.npz", dev)
z = np.load(ROOT / "data" / "pca.npz")
pca = codec.PCA(z["mean"], z["basis"], {int(k[2:]): z[k] for k in z.files if k.startswith("cb")}, dev)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
rng = np.random.default_rng(0)
pcas = [(128, 1), (64, 2), (32, 4), (64, 1), (32, 2), (16, 4), (16, 2), (8, 4), (8, 2), (4, 4)]
names = ["fp16", "u2", "u1", "zero", "t0/2 rand50", "t0/1 rand50", "t1/2 rand50"] + [f"pca k{k} b{b}" for k, b in pcas]
bytes_ = [codec.FP16_BYTES, codec.uniform_bytes(2), codec.uniform_bytes(1), 1024, 0, 0, 0] + [codec.pca_bytes(k, b) for k, b in pcas]
out = []; mse = []
t0 = time.time()
for i in range(N):
    r = recs[i]
    e = torch.from_numpy(emb[i].astype(np.float32)).to(dev)
    m, s = codec.channel_stats(e)
    q2, q1, q0 = codec.qdq(e, cb, 2), codec.qdq(e, cb, 1), m.expand_as(e)
    f = torch.from_numpy(rng.random(64) < 0.5).to(dev)
    batch = [e, q2, q1, q0, codec.mix(q0, q2, f), codec.mix(q0, q1, f), codec.mix(q1, q2, f)] + [pca.qdq(e, k, b) for k, b in pcas]
    batch = torch.stack(batch)
    mse.append(((batch - e) ** 2).mean((1, 2, 3)).cpu().numpy() / float(e.var()))
    for o in r["objects"]:
        out.append(clicks.run_clicks(sam, batch, data.object_mask(r, o)))
out = np.stack(out); mse = np.mean(mse, 0)
print(len(out), "objects", f"{time.time()-t0:.0f}s")
for j, n in enumerate(names):
    nc = clicks.noc(out[:, j])
    print(f"{n:14s} {100*bytes_[j]/codec.FP16_BYTES:6.2f}%  relMSE {mse[j]:.3f}  mIoU/click {np.round(out[:, j].mean(0), 3)}  NoC@85 {nc.mean():.3f}  fail {np.mean(nc>5):.3f}")
