"""Is there headroom for tile allocation on top of the PCA codec? Geometric oracle vs uniform at equal bytes."""
import sys, time
from pathlib import Path
import numpy as np, torch, cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omc import clicks, codec, data
from omc.model import Sam
ROOT = Path(__file__).resolve().parents[1]
sam = Sam(); dev = sam.device
recs = data.load_split("train")
emb = np.load(ROOT / "data" / "emb_train.npy", mmap_mode="r")
z = np.load(ROOT / "data" / "pca.npz")
pca = codec.PCA(z["mean"], z["basis"], {int(k[2:]): z[k] for k in z.files if k.startswith("cb")}, dev)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
rng = np.random.default_rng(0)
B = 2
setups = [(32, 16, 64), (32, 8, 64), (16, 8, 32), (64, 32, 128)]  # (uniform k, lo k, hi k)
def top(score, n):
    f = np.zeros(64, bool); f[np.argsort(-score, kind="stable")[:n]] = True; return f
names = ["fp16"]
for ku, kl, kh in setups:
    names += [f"uni k{ku}"] + [f"mix {kl}/{kh} {r}" for r in ("oracle-geo", "valid-center", "rand-valid", "random")]
out = []
t0 = time.time()
for i in range(N):
    r = recs[i]; hw = (r["height"], r["width"])
    e = torch.from_numpy(emb[i].astype(np.float32)).to(dev)
    pos = codec.position_features(hw)
    q = {k: pca.qdq(e, k, B) for k in (8, 16, 32, 64, 128)}
    for o in r["objects"]:
        gt = data.object_mask(r, o)
        s = 64 / max(hw)
        g = np.zeros((64, 64), np.float32)
        small = cv2.resize(gt.astype(np.float32), (max(1, round(hw[1] * s)), max(1, round(hw[0] * s))), interpolation=cv2.INTER_AREA)
        g[: small.shape[0], : small.shape[1]] = small
        cover = g.reshape(8, 8, 8, 8).transpose(0, 2, 1, 3).reshape(64, 64).mean(1)
        ys, xs = np.nonzero(g > 0)
        cy, cx = (ys.mean() / 8, xs.mean() / 8) if len(ys) else (4, 4)
        rr, cc = np.divmod(np.arange(64), 8)
        dist = np.hypot(rr + 0.5 - cy, cc + 0.5 - cx)
        geo = cover * 1000 - dist
        prior = pos[:, 0] * 10 - pos[:, 3]
        batch = [e]
        for ku, kl, kh in setups:
            n = int((ku - kl) / (kh - kl) * 64)
            flags = [top(geo, n), top(prior, n), top(pos[:, 0] * 10 + rng.random(64), n), top(rng.random(64), n)]
            batch += [q[ku]] + [codec.mix(q[kl], q[kh], torch.from_numpy(f).to(dev)) for f in flags]
        out.append(clicks.run_clicks(sam, torch.stack(batch), gt))
out = np.stack(out)
print(len(out), "objects", f"{time.time()-t0:.0f}s")
for j, n in enumerate(names):
    nc = clicks.noc(out[:, j])
    print(f"{n:26s} mIoU/click {np.round(out[:, j].mean(0), 3)}  NoC@85 {nc.mean():.3f}  fail {np.mean(nc>5):.3f}")
