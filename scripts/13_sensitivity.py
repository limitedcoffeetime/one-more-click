"""Which channel directions of the embedding does the mask decoder react to?

For every recorded full-precision decoder call we take the gradient of a randomly probed, region-weighted
sum of mask probabilities with respect to the embedding. Averaging the outer products of those gradients over
positions, probes, objects and images gives a 256x256 Gauss-Newton sensitivity matrix: v' G v is how much the
masks move when every position of the embedding is perturbed along channel direction v.

The region weights mirror the tile label: half the weight inside the clicked error region, half outside.
G_first uses first-click calls, G_corr uses correction calls (clicks 2-4).

usage: 13_sensitivity.py START END OUT
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omc import clicks, data, labels
from omc.model import Sam

ROOT = Path(__file__).resolve().parents[1]
PROBES = 2


def call_grad(sam, e, call, valid):
    """Gradients (PROBES,256,64,64) of probed mask probabilities with respect to the embedding."""
    dev = e.device
    x = e[None].repeat(PROBES, 1, 1, 1).clone().requires_grad_(True)
    c = torch.from_numpy(call["coords"]).to(dev)[None].expand(PROBES, -1, -1)
    l = torch.from_numpy(call["labels"]).to(dev)[None].expand(PROBES, -1)
    m = None
    if call["mask_in"] is not None:
        m = torch.from_numpy(call["mask_in"].astype(np.float32)).to(dev)[None].expand(PROBES, -1, -1, -1)
    with torch.enable_grad():
        masks, _ = Sam.decode.__wrapped__(sam, x, c, l, m)
        p = torch.sigmoid(masks[:, call["idx"]])
        region = torch.from_numpy(call["region"]).to(dev) & valid
        outside = valid & ~region
        w = 0.5 * region / region.sum().clamp(min=1) + 0.5 * outside / outside.sum().clamp(min=1)
        probe = torch.randn_like(p) * w.sqrt()
        (g,) = torch.autograd.grad((p * probe).sum(), x)
    return g


def main():
    start, end, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    torch.manual_seed(start)
    sam = Sam()
    dev = sam.device
    recs = data.load_split("train")
    emb = np.load(ROOT / "data" / "emb_train.npy", mmap_mode="r")
    G = {"first": torch.zeros(256, 256, dtype=torch.float64), "corr": torch.zeros(256, 256, dtype=torch.float64)}
    n = {"first": 0, "corr": 0}
    t0 = time.time()
    for i in range(start, min(end, len(recs))):
        r = recs[i]
        e = torch.from_numpy(emb[i].astype(np.float32)).to(dev)
        valid = torch.from_numpy(clicks.valid_lowres((r["height"], r["width"]))).to(dev)
        for o in r["objects"]:
            for call in labels.record_trajectory(sam, e, data.object_mask(r, o)):
                g = call_grad(sam, e, call, valid).reshape(PROBES, 256, -1)
                key = "first" if call["k"] == 0 else "corr"
                G[key] += torch.einsum("pcs,pds->cd", g, g).cpu().double() / PROBES
                n[key] += 1
        if (i - start) % 50 == 49:
            print(f"{i + 1 - start}/{end - start} images {n} {time.time() - t0:.0f}s", flush=True)
    np.savez(out, first=(G["first"] / max(n["first"], 1)).numpy(), corr=(G["corr"] / max(n["corr"], 1)).numpy(),
             n_first=n["first"], n_corr=n["corr"])
    print("done", n, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
