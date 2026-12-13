"""Real stored bytes per image after lossless packing, on the evaluation images. usage: 25_coded_bytes.py [SPLIT ...]

Packing is lossless, so the clicks of every cache are the ones already measured; only the byte counts change.
Writes results/coded_bytes.json: mean / p95 / max bytes per image for each codec and split.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omc import codec, pq as pqm
from omc.entropy import ContextModel

ROOT = Path(__file__).resolve().parents[1]


def main():
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    splits = sys.argv[1:] or ["val2", "val"]
    codecs = {n: q for n, q in pqm.load_codecs(ROOT, dev).items() if (ROOT / "data" / "vq" / f"{n}.ctx.npz").exists()}
    models = {n: ContextModel.load(ROOT / "data" / "vq" / f"{n}.ctx.npz") for n in codecs}
    pca = codec.load_pca(ROOT / "data" / "pca.npz", dev)
    pm = ContextModel.load(ROOT / "data" / "pca.ctx.npz")
    path = ROOT / "results" / "coded_bytes.json"
    out = json.load(open(path)) if path.exists() else {}
    for split in splits:
        emb = np.load(ROOT / "data" / f"emb_{split}.npy", mmap_mode="r")
        sizes = {n: [] for n in list(codecs) + [f"pca_u{k}" for k in (8, 16, 24, 32, 48, 64)]}
        t0 = time.time()
        for i in range(emb.shape[0]):
            e = torch.from_numpy(emb[i].astype(np.float32)).to(dev)
            for n, q in codecs.items():
                idx = q.encode(e).cpu().numpy().astype(np.uint8).reshape(64, 64, len(q.groups))
                blob = models[n].encode(idx)
                if i % 25 == 0:
                    assert (models[n].decode(blob) == idx).all(), "round trip failed"
                sizes[n].append(len(blob))
            sidx = pca.indices(e, 64, 2).cpu().numpy().astype(np.uint8).reshape(64, 64, 64)
            for k in (8, 16, 24, 32, 48, 64):
                sizes[f"pca_u{k}"].append(2 * k + len(pm.first(k).encode(sidx[..., :k])))  # + per-image coefficient scales
            if i % 100 == 99:
                print(split, i + 1, f"{time.time() - t0:.0f}s", flush=True)
        out[split] = {n: dict(mean=float(np.mean(v)), p95=float(np.percentile(v, 95)), max=int(np.max(v)), n=len(v)) for n, v in sizes.items()}
        for n, v in out[split].items():
            print(f"{split:6s} {n:12s} mean {v['mean']:8.0f} B  p95 {v['p95']:8.0f}  max {v['max']:6d}  ({2097152 / v['mean']:.0f}x smaller than FP16)", flush=True)
        json.dump(out, open(path, "w"), indent=1)
    out["shared_model_bytes"] = {n: m.shared_bytes for n, m in models.items()}
    out["shared_model_bytes"]["pca"] = pm.shared_bytes
    json.dump(out, open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
