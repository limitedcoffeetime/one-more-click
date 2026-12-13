"""Tuning images (train 0-149): choose the vector-codebook codec settings.

Compares, at the primary 32 KB budget: transform (PCA vs decoder-aware, by sensitivity source and lambda),
group layout, and whether the tile ranking still helps on top of vector codebooks.
"""
import sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omc import clicks, codec, data, rank
from omc.pq import PQ
from omc.model import Sam
import importlib
geo_oracle = importlib.import_module("08_eval").geo_oracle if False else None
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
geo_oracle = importlib.import_module("08_eval").geo_oracle

sam = Sam(); dev = sam.device
recs = data.load_split("train")
emb = np.load(ROOT / "data" / "emb_train.npy", mmap_mode="r")
sens = np.load(ROOT / "data" / "sens.npz")
cb = codec.Codebooks.load(ROOT / "data" / "codebooks.npz", dev)
pca = codec.load_pca(ROOT / "data" / "pca.npz", dev)
rk = rank.Rankers(ROOT / "data" / "rankers.npz")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 150
L8 = [2, 2, 2, 4, 6, 8, 16, 24]
L12 = [2, 2, 2, 4, 6, 8, 8, 8, 12, 12, 16, 16]
tfs = {"pca": pca}
for src, lam in (("corr", 0.03), ("corr", 0.3), ("corr", 3.0), ("first", 0.3)):
    tfs[f"{src}{lam:g}"] = codec.sensitivity_transform(ROOT / "data" / "pca.npz", sens[src], lam, dev)
specs = {f"vq {t} L8": (t, L8) for t in tfs}
specs.update({"vq corr0.3 2,2,2,2,4,4,8,8": ("corr0.3", [2, 2, 2, 2, 4, 4, 8, 8]),
              "vq corr0.3 2,2,2,4,8,14,32,64": ("corr0.3", [2, 2, 2, 4, 8, 14, 32, 64]),
              "vq corr0.3 1,2,2,3,4,8,12,32": ("corr0.3", [1, 2, 2, 3, 4, 8, 12, 32]),
              "L12": ("corr0.3", L12)})
rng = np.random.default_rng(0)
train = []
for i in rng.choice(np.arange(150, emb.shape[0]), 400, replace=False):
    x = emb[i].astype(np.float32).reshape(256, -1).T
    train.append(x[rng.choice(4096, 2000, replace=False)])
train = torch.from_numpy(np.concatenate(train)).to(dev)
pqs = {}
t0 = time.time()
for n, (t, g) in specs.items():
    pq = PQ(tfs[t], g)
    pqs[n] = pq.fit((train - pq.t.mean) @ pq.t.basis[:, : pq.k], iters=25)
print(f"fitted {len(pqs)} codecs in {time.time()-t0:.0f}s", flush=True)
p12 = pqs.pop("L12")
N_HI = {(6, 12): 21, (4, 12): 31}  # 64*(lo*(64-n)+hi*n) + 8 flag bytes <= 32,768


def per_pos(flags, lo, hi):
    return torch.where(codec.tile_mask(torch.from_numpy(flags).to(dev)).reshape(-1), hi, lo)


names, ious, img = None, [], []
mix_rng = np.random.default_rng(1)
t0 = time.time()
for i in range(N):
    r = recs[i]; hw = (r["height"], r["width"])
    e = torch.from_numpy(emb[i].astype(np.float32)).to(dev)
    feats, sems = codec.tile_features(e, cb, hw), codec.sem_features(e, pca)
    score = rk.score("pca_corr_stats", feats, sems)
    n_hi_s = codec.pca_max_hi(codec.pca_bytes(32, 2), 16, 64, 2)
    cfg = {"fp16": e, "pca_u32 scalar": pca.qdq(e, 32, 2),
           "mix_ours@32 scalar": codec.mix(pca.qdq(e, 16, 2), pca.qdq(e, 64, 2), torch.from_numpy(rank.top_flags(score, n_hi_s)).to(dev))}
    for n, pq in pqs.items():
        cfg[n] = pq.qdq(e)
    idx12 = p12.encode(e)
    cfg["L12 uniform 8"] = p12.decode(idx12, torch.full((4096,), 8, device=dev))
    cfg["L12 6/12 ours"] = p12.decode(idx12, per_pos(rank.top_flags(score, 21), 6, 12))
    cfg["L12 6/12 random"] = p12.decode(idx12, per_pos(rank.top_flags(mix_rng.random(64), 21), 6, 12))
    cfg["L12 4/12 ours"] = p12.decode(idx12, per_pos(rank.top_flags(score, 31), 4, 12))
    for o in r["objects"]:
        gt = data.object_mask(r, o)
        geo = geo_oracle(gt)
        c2 = dict(cfg)
        c2["L12 6/12 oracle"] = p12.decode(idx12, per_pos(rank.top_flags(geo, 21), 6, 12))
        c2["L12 4/12 oracle"] = p12.decode(idx12, per_pos(rank.top_flags(geo, 31), 4, 12))
        names = names or list(c2)
        ious.append(clicks.run_clicks(sam, torch.stack([c2[n] for n in names]), gt))
        img.append(i)
    if i % 30 == 29:
        print(i + 1, f"{time.time()-t0:.0f}s", flush=True)
ious = np.stack(ious); noc = clicks.noc(ious)
np.savez(ROOT / "results" / "tune_vq.npz", names=np.array(names), ious=ious, img=np.array(img))
print(len(ious), "objects")
ref = noc[:, names.index("vq corr0.3 L8")]
for j, n in enumerate(names):
    d = noc[:, j] - ref
    print(f"{n:34s} NoC@85 {noc[:, j].mean():.3f}  vs corr0.3 L8 {d.mean():+.3f} (se {d.std() / np.sqrt(len(d)):.3f})  mIoU {np.round(ious[:, j].mean(0), 3)}")
