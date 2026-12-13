"""Sample the COCO splits with a fixed seed, download only those images, and cache FP16 embeddings."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omc import data
from omc.model import Sam

ROOT = Path(__file__).resolve().parents[1]


def main():
    # val2 is the next 500 images of the same seeded permutation as val: a second held-out set that no
    # experiment touched before the vector-codebook codec was frozen (scripts/19_eval_vq.py).
    splits = {"train": ("train", 1000, 0), "val": ("val", 500, 0), "val2": ("val", 1000, 500),
              "val3": ("val", 1500, 1000),  # third held-out set, for the clean-up filter (scripts/27_eval_filter.py)
              "val4": ("val", 2000, 1500)}  # fourth held-out set, for the click-trained filter (scripts/31_eval_click_filter.py)
    sam = None
    for name, (coco_split, n, skip) in splits.items():
        path = ROOT / "data" / f"{name}.json"
        if not path.exists():
            recs = data.build_split(coco_split, n)[skip:]
            json.dump(recs, open(path, "w"))
        recs = data.load_split(name)
        print(name, len(recs), "images", sum(len(r["objects"]) for r in recs), "objects", flush=True)
        data.download_images(recs)
        emb_path = ROOT / "data" / f"emb_{name}.npy"
        if emb_path.exists():
            continue
        sam = sam or Sam()
        out = np.lib.format.open_memmap(emb_path, mode="w+", dtype=np.float16, shape=(len(recs), 256, 64, 64))
        t0 = time.time()
        bs = 16
        for i in range(0, len(recs), bs):
            x = torch.cat([sam.preprocess(data.load_image(r)) for r in recs[i : i + bs]])
            out[i : i + bs] = sam.encode(x).float().cpu().numpy().astype(np.float16)
        out.flush()
        print(f"encoded {name} in {time.time() - t0:.1f}s on {sam.device}", flush=True)


if __name__ == "__main__":
    main()
