"""Which tiles does the learned ranking keep at the high setting? Shown on held-out images."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omc import codec, data, rank

ROOT = Path(__file__).resolve().parents[1]
IDS = [int(x) for x in sys.argv[1:]] or [11, 20, 37, 41]


def main():
    recs = data.load_split("val")
    emb = np.load(ROOT / "data" / "emb_val.npy", mmap_mode="r")
    cb = codec.Codebooks.load(ROOT / "data" / "codebooks.npz")
    pca = codec.load_pca(ROOT / "data" / "pca.npz")
    rk = rank.Rankers(ROOT / "data" / "rankers.npz")
    fs = json.load(open(ROOT / "results" / "tuning.json"))["featset"]
    n_hi = codec.pca_max_hi(codec.pca_bytes(32, 2), 16, 64, 2)
    cols = len(IDS)  # one strip
    fig, axes = plt.subplots(1, cols, figsize=(5 * cols, 3.7))
    for ax, i in zip(axes.ravel(), IDS):
        r = recs[i]
        img = data.load_image(r).astype(np.float32) / 255
        h, w = img.shape[:2]
        e = torch.from_numpy(emb[i].astype(np.float32))
        sc = rk.score(f"pca_corr_{fs}", codec.tile_features(e, cb, (h, w)), codec.sem_features(e, pca))
        flags = rank.top_flags(sc, n_hi).reshape(8, 8)
        t = max(h, w) / 8  # tile side in image pixels
        dim = np.full((h, w, 1), 0.28, dtype=np.float32)
        for gy in range(8):
            for gx in range(8):
                if flags[gy, gx]:
                    dim[int(gy * t): int((gy + 1) * t), int(gx * t): int((gx + 1) * t)] = 1.0
        ax.imshow(img * dim + (1 - dim) * 0.1)
        for o in r["objects"]:
            ax.contour(data.object_mask(r, o), levels=[0.5], colors=["#f2a600"], linewidths=2.2)
        for g in range(1, 8):
            if g * t < w:
                ax.axvline(g * t, color="white", lw=0.5, alpha=0.5)
            if g * t < h:
                ax.axhline(g * t, color="white", lw=0.5, alpha=0.5)
        ax.set_xlim(0, w); ax.set_ylim(h, 0)
        ax.set_aspect("auto")
        ax.axis("off")
    fig.subplots_adjust(wspace=0.03, hspace=0.03, left=0, right=1, top=1, bottom=0)
    fig.savefig(ROOT / "figures" / "tiles.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("ok")


if __name__ == "__main__":
    main()
