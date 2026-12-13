"""Tuning images only: pick the sensitivity source and the regulariser lam for the decoder-aware basis."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omc import clicks, codec, data
from omc.model import Sam

ROOT = Path(__file__).resolve().parents[1]
LAMS = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
K = int(sys.argv[1]) if len(sys.argv) > 1 else 32


def main():
    sam = Sam()
    dev = sam.device
    recs = data.load_split("train")
    emb = np.load(ROOT / "data" / "emb_train.npy", mmap_mode="r")
    sens = np.load(ROOT / "data" / "sens.npz")
    pca = codec.load_pca(ROOT / "data" / "pca.npz", dev)
    tf = {"pca": pca}
    for src in ("corr", "first"):
        for lam in LAMS:
            tf[f"{src}_lam{lam:g}"] = codec.sensitivity_transform(ROOT / "data" / "pca.npz", sens[src], lam, dev)
    names = ["fp16"] + list(tf)
    ious, mse = [], []
    t0 = time.time()
    for i in range(150):
        r = recs[i]
        e = torch.from_numpy(emb[i].astype(np.float32)).to(dev)
        batch = torch.stack([e] + [t.qdq(e, K, 2) for t in tf.values()])
        mse.append((((batch - e) ** 2).mean((1, 2, 3)) / e.var()).cpu().numpy())
        for o in r["objects"]:
            ious.append(clicks.run_clicks(sam, batch, data.object_mask(r, o)))
    ious, mse = np.stack(ious), np.mean(mse, 0)
    noc = clicks.noc(ious)
    out = {}
    print(f"k={K}, {len(ious)} objects, {time.time() - t0:.0f}s")
    for j, n in enumerate(names):
        out[n] = dict(noc=float(noc[:, j].mean()), rel_mse=float(mse[j]), miou=[float(x) for x in ious[:, j].mean(0)])
        print(f"{n:16s} relMSE {mse[j]:.3f}  NoC@85 {noc[:, j].mean():.3f}  mIoU {np.round(ious[:, j].mean(0), 3)}")
    json.dump(out, open(ROOT / "results" / f"tune_basis_k{K}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
