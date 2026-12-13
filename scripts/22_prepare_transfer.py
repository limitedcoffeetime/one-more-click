"""Transfer sets from the interactive-segmentation literature: GrabCut (50), Berkeley (100), DAVIS (345).

Expects the three archives linked from the SimpleClick README unpacked under data/transfer/x_<name>/.
Writes data/<name>.json in the same record format as the COCO splits and caches FP16 embeddings.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omc import data
from omc.model import Sam

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "data" / "transfer"
SETS = {"grabcut": (T / "x_GrabCut" / "GrabCut", "data_GT", "boundary_GT", True),
        "berkeley": (T / "x_Berkeley" / "Berkeley", "images", "masks", False),
        "davis": (T / "x_DAVIS" / "DAVIS345", "img", "gt", False)}


def main():
    sam = None
    for name, (root, img_dir, mask_dir, band) in SETS.items():
        imgs = {p.stem: p for p in (root / img_dir).iterdir() if p.suffix.lower() in (".jpg", ".bmp", ".png")}
        recs = []
        for m in sorted((root / mask_dir).iterdir()):
            if m.suffix.lower() not in (".png", ".bmp"):
                continue
            ip = imgs[m.stem.split("#")[0]]
            w, h = Image.open(ip).size
            obj = {"mask_path": str(m.relative_to(ROOT)), "boundary_band": band}
            rec = {"image_id": m.stem, "image_path": str(ip.relative_to(ROOT)), "height": h, "width": w, "objects": [obj]}
            obj["area"] = int(data.object_mask(rec, obj).sum())
            if obj["area"] > 0:
                recs.append(rec)
        json.dump(recs, open(ROOT / "data" / f"{name}.json", "w"))
        print(name, len(recs), "objects", flush=True)
        sam = sam or Sam()
        out = np.lib.format.open_memmap(ROOT / "data" / f"emb_{name}.npy", mode="w+", dtype=np.float16, shape=(len(recs), 256, 64, 64))
        for i in range(0, len(recs), 16):
            x = torch.cat([sam.preprocess(data.load_image(r)) for r in recs[i : i + 16]])
            out[i : i + 16] = sam.encode(x).float().cpu().numpy().astype(np.float16)
        out.flush()


if __name__ == "__main__":
    main()
