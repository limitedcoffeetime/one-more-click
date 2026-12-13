"""Tuning images: clicks for several filters of one codec, all simulated in the same batch.
usage: 30_tune_click_filter.py CODEC TAG [TAG ...]   (TAG 'restorer' is the feature-only filter of script 26)
"""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omc import clicks, data, pq as pqm, restorer
from omc.model import Sam
ROOT = Path(__file__).resolve().parents[1]
name, tags = sys.argv[1], sys.argv[2:]
sam = Sam(); dev = sam.device
q = pqm.load_codecs(ROOT, dev)[name]
nets = [restorer.load(ROOT / "data" / "vq" / f"{name}.{t}.pt", dev) for t in tags]
recs = data.load_split("train")
emb = np.load(ROOT / "data" / "emb_train.npy", mmap_mode="r")
ious = []
with torch.no_grad():
    for i in range(150):
        e = torch.from_numpy(emb[i].astype(np.float32)).to(dev)
        xq = q.qdq(e)
        b = torch.stack([e, xq] + [n(xq[None])[0] for n in nets])
        for o in recs[i]["objects"]:
            ious.append(clicks.run_clicks(sam, b, data.object_mask(recs[i], o)))
noc = clicks.noc(np.stack(ious))
cols = ["fp16", "no filter"] + tags
for j, n in enumerate(cols):
    d = noc[:, j] - noc[:, 0]
    print(f"{name} {n:22s} NoC@85 {noc[:, j].mean():.3f}  vs fp16 {d.mean():+.3f} (se {d.std()/np.sqrt(len(d)):.3f})")
for j in range(3, len(cols)):
    d = noc[:, 2] - noc[:, j]
    print(f"  {cols[j]} saves {d.mean():+.3f} (se {d.std()/np.sqrt(len(d)):.3f}) over {cols[2]}")
