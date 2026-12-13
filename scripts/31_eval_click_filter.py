"""One-shot test of the click-trained clean-up filters on val4, a fourth held-out set of 500 COCO val images.

Filters were trained on the fitting images and compared on the tuning images only
(scripts/29_train_click_filter.py, scripts/30_tune_click_filter.py). Tests fixed before the run, per codec rate:
  larger filter (1.4M weights, feature error only) vs the 0.2M filter at identical stored bytes,
  FP16 vs larger filter (what the compression still costs),
  decoder-supervised vs feature-only training of the larger filter,
  correction-trained vs first-click-trained filter, per rate and pooled (the proposal's hypothesis as a training signal).
usage: 31_eval_click_filter.py [SPLIT] -> results/<split>_click_filter.npz, results/summary_click_filter.json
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
from omc import clicks, codec, data, pq as pqm, restorer
from omc.model import Sam

an = importlib.import_module("09_analyze")
ROOT = Path(__file__).resolve().parents[1]
# codec -> filter tags evaluated; 'feat_big' is the one reported (chosen on the tuning images)
_VARIANTS = ["restorer", "feat_big", "all_big", "first", "corr", "first_big", "corr_big"]
FILTERS = {"vq_sens_8": ["restorer", "feat_big"], "vq_sens_4": _VARIANTS, "vq_sens_2": _VARIANTS}
REPORTED = {"vq_sens_8": "restorer", "vq_sens_4": "feat_big", "vq_sens_2": "feat_big"}  # chosen on the tuning images


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "val4"
    sam = Sam()
    dev = sam.device
    recs = data.load_split(split)
    emb = np.load(ROOT / "data" / f"emb_{split}.npy", mmap_mode="r")
    pca = codec.load_pca(ROOT / "data" / "pca.npz", dev)
    vq = pqm.load_codecs(ROOT, dev)
    nets = {(c, t): restorer.load(ROOT / "data" / "vq" / f"{c}.{t}.pt", dev) for c, tags in FILTERS.items() for t in tags}
    names = ["fp16", "pca_u32"] + [n for c, tags in FILTERS.items() for n in [c] + [f"{c}+{t}" for t in tags]]
    ious, img = [], []
    t0 = time.time()
    with torch.no_grad():
        for i, r in enumerate(recs):
            e = torch.from_numpy(emb[i].astype(np.float32)).to(dev)
            cfg = {"fp16": e, "pca_u32": pca.qdq(e, 32, 2)}
            for c, tags in FILTERS.items():
                cfg[c] = vq[c].qdq(e)
                for t in tags:
                    cfg[f"{c}+{t}"] = nets[(c, t)](cfg[c][None])[0]
            batch = torch.stack([cfg[n] for n in names])
            for o in r["objects"]:
                ious.append(clicks.run_clicks(sam, batch, data.object_mask(r, o), ignore=data.object_ignore(r, o)))
                img.append(i)
            if i % 100 == 99:
                print(i + 1, f"{time.time() - t0:.0f}s", flush=True)
    ious, img = np.stack(ious), np.array(img)
    np.savez(ROOT / "results" / f"{split}_click_filter.npz", names=np.array(names), ious=ious, img=img)
    noc = clicks.noc(ious)
    col = {n: j for j, n in enumerate(names)}
    res = dict(split=split, n_objects=int(len(noc)), n_images=int(len(np.unique(img))), filters=FILTERS,
               table={n: dict(noc=float(noc[:, j].mean()), fail=float((noc[:, j] > 5).mean()),
                              success=[float((noc[:, j] <= k).mean()) for k in range(1, 6)]) for j, n in enumerate(names)}, tests={})
    for n in names:
        print(f"{n:28s} NoC@85 {res['table'][n]['noc']:.3f}")
    tests = []
    for c, tags in FILTERS.items():
        big = f"{c}+feat_big"
        tests += [(f"big_vs_small:{c}", big, f"{c}+restorer"), (f"fp16_vs_big:{c}", "fp16", big),
                  (f"fp16_vs_small:{c}", "fp16", f"{c}+restorer"), (f"fp16_vs_none:{c}", "fp16", c),
                  (f"big_vs_none:{c}", big, c), (f"big_vs_scalar:{c}", big, "pca_u32")]
        if "all_big" in tags:  # does supervising through the decoder beat the feature error alone?
            tests.append((f"decoder_vs_feat:{c}", f"{c}+all_big", big))
        for sfx in ("", "_big"):
            if "corr" + sfx in tags and "first" + sfx in tags:
                tests.append((f"corr_vs_first{sfx}:{c}", f"{c}+corr{sfx}", f"{c}+first{sfx}"))
    for name, m, c in tests:
        if m not in col or c not in col or m == c:
            continue
        d, lo, hi = an.boot(noc[:, col[c]], noc[:, col[m]], img)
        res["tests"][name] = dict(method=m, control=c, clicks_saved=d, ci95=[lo, hi])
        print(f"{name:28s} {c} - {m} = {d:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
    pairs = [(c, sfx) for c, tags in FILTERS.items() for sfx in ("", "_big") if "corr" + sfx in tags and "first" + sfx in tags]
    if pairs:  # the hypothesis test pooled over rates and filter sizes: per-object mean over the pairs
        first = np.mean([noc[:, col[f"{c}+first{sfx}"]] for c, sfx in pairs], 0)
        corr = np.mean([noc[:, col[f"{c}+corr{sfx}"]] for c, sfx in pairs], 0)
        d, lo, hi = an.boot(first, corr, img)
        res["tests"]["corr_vs_first:pooled"] = dict(method="corr", control="first", pairs=pairs, clicks_saved=d, ci95=[lo, hi])
        print(f"{'corr_vs_first:pooled':28s} first - corr = {d:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
    res["reported"] = REPORTED
    for c, t in res["reported"].items():
        d, lo, hi = an.boot(noc[:, col[f"{c}+{t}"]], noc[:, col["fp16"]], img)
        res["tests"][f"cost:{c}"] = dict(method="fp16", control=f"{c}+{t}", clicks_saved=d, ci95=[lo, hi])
        print(f"{'cost:' + c:28s} {c}+{t} - fp16 = {d:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
    res["filter_params"] = {f"{c}+{t}": int(sum(p.numel() for p in n.parameters())) for (c, t), n in nets.items()}
    json.dump(res, open(ROOT / "results" / ("summary_click_filter.json" if split == "val4" else f"summary_click_filter_{split}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
