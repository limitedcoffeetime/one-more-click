"""One-shot test of the clean-up filter on val3, a third held-out set of 500 COCO val images.

The filters (data/vq/<codec>.restorer.pt) were trained on the fitting images and checked on the tuning images
only (scripts/26_restorer_probe.py). Tests fixed before the run, for the 8- and 4-byte codecs:
  filter vs no filter at identical stored bytes, and FP16 vs filter (what the compression still costs).
usage: 27_eval_filter.py [SPLIT] -> results/<split>_filter.npz, results/summary_filter.json
"""
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from omc import clicks, codec, data, pq as pqm
from omc.model import Sam
from omc.restorer import Restorer

an = importlib.import_module("09_analyze")
ROOT = Path(__file__).resolve().parents[1]


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "val3"
    sam = Sam()
    dev = sam.device
    recs = data.load_split(split)
    emb = np.load(ROOT / "data" / f"emb_{split}.npy", mmap_mode="r")
    pca = codec.load_pca(ROOT / "data" / "pca.npz", dev)
    vq = pqm.load_codecs(ROOT, dev)
    nets = {}
    for n in ("vq_sens_8", "vq_sens_4"):
        nets[n] = Restorer().to(dev).eval()
        nets[n].load_state_dict(torch.load(ROOT / "data" / "vq" / f"{n}.restorer.pt", map_location=dev))
    names = ["fp16", "pca_u32", "pca_u16", "vq_sens_8", "vq_sens_8_filter", "vq_sens_4", "vq_sens_4_filter"]
    ious, img = [], []
    t0 = time.time()
    with torch.no_grad():
        for i, r in enumerate(recs):
            e = torch.from_numpy(emb[i].astype(np.float32)).to(dev)
            cfg = {"fp16": e, "pca_u32": pca.qdq(e, 32, 2), "pca_u16": pca.qdq(e, 16, 2)}
            for n, net in nets.items():
                cfg[n] = vq[n].qdq(e)
                cfg[n + "_filter"] = net(cfg[n][None])[0]
            batch = torch.stack([cfg[n] for n in names])
            for o in r["objects"]:
                ious.append(clicks.run_clicks(sam, batch, data.object_mask(r, o), ignore=data.object_ignore(r, o)))
                img.append(i)
            if i % 100 == 99:
                print(i + 1, f"{time.time() - t0:.0f}s", flush=True)
    ious, img = np.stack(ious), np.array(img)
    np.savez(ROOT / "results" / f"{split}_filter.npz", names=np.array(names), ious=ious, img=img)
    noc = clicks.noc(ious)
    col = {n: j for j, n in enumerate(names)}
    res = dict(split=split, n_objects=int(len(noc)), n_images=int(len(np.unique(img))),
               table={n: dict(noc=float(noc[:, j].mean()), fail=float((noc[:, j] > 5).mean()),
                              success=[float((noc[:, j] <= k).mean()) for k in range(1, 6)]) for j, n in enumerate(names)}, tests={})
    for n in names:
        print(f"{n:20s} NoC@85 {res['table'][n]['noc']:.3f}")
    for name, m, c in (("filter_vs_none_8", "vq_sens_8_filter", "vq_sens_8"), ("fp16_vs_filter_8", "fp16", "vq_sens_8_filter"),
                       ("fp16_vs_none_8", "fp16", "vq_sens_8"), ("filter_vs_none_4", "vq_sens_4_filter", "vq_sens_4"),
                       ("fp16_vs_filter_4", "fp16", "vq_sens_4_filter"), ("fp16_vs_none_4", "fp16", "vq_sens_4"),
                       ("filter_8_vs_scalar", "vq_sens_8_filter", "pca_u32")):
        d, lo, hi = an.boot(noc[:, col[c]], noc[:, col[m]], img)
        res["tests"][name] = dict(method=m, control=c, clicks_saved=d, ci95=[lo, hi])
        print(f"{name:22s} {c} - {m} = {d:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
    res["filter_params"] = int(sum(p.numel() for p in nets["vq_sens_8"].parameters()))
    json.dump(res, open(ROOT / "results" / ("summary_filter.json" if split == "val3" else f"summary_filter_{split}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
