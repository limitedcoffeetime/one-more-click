"""Generate tile labels and encode-time tile features for a range of training images.

Two label kinds share the same full-precision trajectories:
  kind 0 'pca' : PCA codec, tile promoted from K_LO to K_HI coefficients (2 bits each); main experiment
  kind 1 'raw' : proposal codec, tile promoted from 2 to 4 bits per raw value; pre-registered 20% test
Rows: kind, image, object, call k, tile, error_lo, error_hi.

usage: 03_labels.py START END OUT
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omc import clicks, codec, data, labels
from omc.model import Sam

ROOT = Path(__file__).resolve().parents[1]
K_LO, K_HI, PCA_BITS = 16, 64, 2
T_PCA, T_RAW = 20, 8
FIRST_REPEATS = 3  # the first-click call is replayed under 3 backgrounds so both targets get equal rows


def main():
    start, end, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    sam = Sam()
    dev = sam.device
    recs = data.load_split("train")
    emb = np.load(ROOT / "data" / "emb_train.npy", mmap_mode="r")
    cb = codec.Codebooks.load(ROOT / "data" / "codebooks.npz", dev)
    pca = codec.load_pca(ROOT / "data" / "pca.npz", dev)
    rng = np.random.default_rng(1234 + start)
    rows, feats, sems = [], {}, {}
    t0 = time.time()
    n_rep = 0
    for i in range(start, min(end, len(recs))):
        r = recs[i]
        e = torch.from_numpy(emb[i].astype(np.float32)).to(dev)
        hw = (r["height"], r["width"])
        feats[i] = codec.tile_features(e, cb, hw)
        sems[i] = codec.sem_features(e, pca)
        q2, q4 = codec.qdq(e, cb, 2), codec.qdq(e, cb, 4)
        p_lo, p_hi = pca.qdq(e, K_LO, PCA_BITS), pca.qdq(e, K_HI, PCA_BITS)
        valid = torch.from_numpy(clicks.valid_lowres(hw)).to(dev)
        for oi, o in enumerate(r["objects"]):
            gt = data.object_mask(r, o)
            calls = labels.record_trajectory(sam, e, gt)
            for call in calls:
                reps = FIRST_REPEATS if call["k"] == 0 else 1
                for _ in range(reps):
                    bg = rng.random(64) < 1 / 3
                    tiles = np.sort(rng.choice(64, T_PCA, replace=False))
                    lo, hi = labels.tile_gains(sam, p_lo, p_hi, call, valid, tiles, bg)
                    n_rep += 2 * len(tiles)
                    rows += [(0, i, oi, call["k"], t, a, b) for t, a, b in zip(tiles, lo, hi)]
                bg = rng.random(64) < 0.5
                tiles = np.sort(rng.choice(64, T_RAW, replace=False))
                lo, hi = labels.tile_gains(sam, q2, q4, call, valid, tiles, bg)
                n_rep += 2 * len(tiles)
                rows += [(1, i, oi, call["k"], t, a, b) for t, a, b in zip(tiles, lo, hi)]
        if (i - start) % 25 == 24:
            el = time.time() - t0
            print(f"{i + 1 - start}/{end - start} images, {n_rep} replays, {el:.0f}s, {n_rep / el:.0f} replays/s", flush=True)
    idx = np.array(sorted(feats))
    np.savez(out, rows=np.array(rows, dtype=np.float64), feat_idx=idx,
             feats=np.stack([feats[i] for i in idx]), sems=np.stack([sems[i] for i in idx]))
    print("done", len(rows), "rows", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
