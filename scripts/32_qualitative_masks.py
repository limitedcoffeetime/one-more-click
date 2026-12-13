"""Poster figure: masks after the first click from the FP16 cache, scalar PCA and our 7 KB cache.

Examples are picked from the fourth held-out set as objects where FP16 and our cache succeed on the first click
and scalar PCA does not; they illustrate the average result, they are not the evidence for it.
usage: 32_qualitative_masks.py [N_ROWS] -> figures/masks.png, figures/masks.pdf
"""
import sys
from pathlib import Path
import cv2, numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omc import clicks, codec, data, pq as pqm, restorer
from omc.model import Sam, to_prompt_coords
ROOT = Path(__file__).resolve().parents[1]
rows = int(sys.argv[1]) if len(sys.argv) > 1 else 1
skip = int(sys.argv[2]) if len(sys.argv) > 2 else 0
sam = Sam(); dev = sam.device
recs = data.load_split("val4")
emb = np.load(ROOT / "data" / "emb_val4.npy", mmap_mode="r")
pca = codec.load_pca(ROOT / "data" / "pca.npz", dev)
q = pqm.load_codecs(ROOT, dev)["vq_sens_4"]
net = restorer.load(ROOT / "data" / "vq" / "vq_sens_4.feat_big.pt", dev)
found = []
with torch.no_grad():
    for i, r in enumerate(recs):
        e = torch.from_numpy(emb[i].astype(np.float32)).to(dev)
        batch = torch.stack([e, pca.qdq(e, 32, 2), net(q.qdq(e)[None])[0]])
        for o in r["objects"]:
            gt = data.object_mask(r, o)
            if gt.mean() < 0.04 or r["width"] < r["height"]:
                continue
            x, y = clicks.deepest_point(gt)
            c = torch.from_numpy(to_prompt_coords(np.array([[[x, y]]] * 3, np.float32), gt.shape)).to(dev)
            l = torch.ones((3, 1), dtype=torch.int32, device=dev)
            low, _, _ = sam.step(batch, c, l, None)
            m = (sam.upsample(low, gt.shape)[:, 0] > 0).cpu().numpy()
            iou = [(mm & gt).sum() / max((mm | gt).sum(), 1) for mm in m]
            if iou[0] >= 0.9 and iou[2] >= 0.88 and iou[1] <= 0.6:
                found.append((iou[2] - iou[1], i, gt, (x, y), m, iou))
found.sort(key=lambda f: -f[0])
print(len(found), "candidates", [(f[1], [round(float(v), 2) for v in f[5]]) for f in found[:8]])
pick = found[skip:skip + rows]
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 12})
grid = rows == 1 and len(sys.argv) <= 3  # the poster figure: one example as a 2 x 2 grid
if grid:
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 7.75))
    axes = axes.reshape(1, 4)
else:
    fig, axes = plt.subplots(rows, 4, figsize=(13.2, 3.3 * rows), squeeze=False)
labels = ["One click on the object", "Full cache, 2 MB", "PCA baseline, 17 KB", "Ours, 6.7 KB"]
BLUE = np.array((0.145, 0.490, 0.878))
for ax_row, (_, i, gt, (x, y), m, iou) in zip(axes, pick):
    img = data.load_image(recs[i]).astype(np.float32) / 255
    for j, ax in enumerate(ax_row):
        show = img.copy()
        if j > 0:
            mk = m[j - 1]
            show = show * 0.35
            show[mk] = 0.5 * BLUE + 0.5 * img[mk]
            for cnt in cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
                ax.plot(cnt[:, 0, 0], cnt[:, 0, 1], color="white", lw=1.3, ls=(0, (3, 2)))
        ax.imshow(show)
        ax.plot(x, y, "o", color="#19c37d", ms=13 if j == 0 else 9, mec="white", mew=2)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ok = j == 0 or iou[j - 1] >= 0.85
        sub = "green dot = the click" if j == 0 else ("mask matches the object" if ok else "mask is wrong: click again")
        ax.set_title(labels[j], fontsize=17, loc="left", color="#191919", pad=27, fontweight="bold")
        ax.text(0, 1.03, sub, transform=ax.transAxes, fontsize=15, color="#191919" if ok else "#c0392b", va="bottom")
if grid:
    fig.subplots_adjust(wspace=0.04, hspace=0.27, left=0.003, right=0.997, top=0.905, bottom=0.005)
else:
    fig.subplots_adjust(wspace=0.04, hspace=0.3, left=0.003, right=0.997, top=0.78 if rows == 1 else 0.93, bottom=0.01)
out = sys.argv[3] if len(sys.argv) > 3 else "masks"
fig.savefig(ROOT / "figures" / f"{out}.png", dpi=110 if rows > 1 else 220)
if rows == 1:
    fig.savefig(ROOT / "figures" / f"{out}.pdf")
