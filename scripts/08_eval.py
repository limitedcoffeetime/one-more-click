"""Click evaluation of every cache variant on a range of images.

usage: 08_eval.py SPLIT START END OUT [--tune] [--jitter SEED] [--primary-only]

Arms
  raw : the proposal's codec. Uniform 1/2/3/4-bit scalar quantization and 2/4-bit tile mixes at 20% of FP16.
  pca : shared PCA basis, 2-bit coefficients. Uniform k, and tile mixes of k=16 / k=64 at matched bytes.
Tile mixes differ only in the ranking that decides which tiles get the high setting.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omc import clicks, codec, data, labels, rank
from omc.model import Sam

ROOT = Path(__file__).resolve().parents[1]
K_LO, K_HI, BITS = 16, 64, 2
BUDGET_KU = (20, 24, 32, 40, 48)  # byte ceilings expressed as "uniform PCA with this many 2-bit coefficients"
PRIMARY_KU = 32
RAW_CEIL = 0.20


def geo_oracle(gt: np.ndarray) -> np.ndarray:
    """Ranking with access to the target object: tiles by object coverage, then distance to its centroid."""
    h, w = gt.shape
    s = 64 / max(h, w)
    g = np.zeros((64, 64), np.float32)
    small = cv2.resize(gt.astype(np.float32), (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    g[: small.shape[0], : small.shape[1]] = small
    cover = g.reshape(8, 8, 8, 8).transpose(0, 2, 1, 3).reshape(64, 64).mean(1)
    ys, xs = np.nonzero(g > 0)
    cy, cx = (ys.mean() / 8, xs.mean() / 8) if len(ys) else (4, 4)
    rr, cc = np.divmod(np.arange(64), 8)
    return cover * 1000 - np.hypot(rr + 0.5 - cy, cc + 0.5 - cx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split"); ap.add_argument("start", type=int); ap.add_argument("end", type=int); ap.add_argument("out")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--jitter", type=int, default=None)
    ap.add_argument("--primary-only", action="store_true")
    a = ap.parse_args()

    sam = Sam()
    dev = sam.device
    recs = data.load_split(a.split)
    emb = np.load(ROOT / "data" / f"emb_{a.split}.npy", mmap_mode="r")
    cb = codec.Codebooks.load(ROOT / "data" / "codebooks.npz", dev)
    pca = codec.load_pca(ROOT / "data" / "pca.npz", dev)
    rk = rank.Rankers(ROOT / "data" / "rankers.npz")
    extra = {}
    if a.tune:
        learned = {f"{t}_{fs}": f"{t}_{fs}" for t in ("corr", "first") for fs in rank.FEATSETS}
    else:
        fs = json.load(open(ROOT / "results" / "tuning.json"))["featset"]
        learned = {"ours": f"corr_{fs}", "first": f"first_{fs}"}
        # feature-set ablations, primary budget only
        extra = {f"ours_{f}": f"corr_{f}" for f in rank.FEATSETS if f != fs}
    budgets = (PRIMARY_KU,) if (a.primary_only or a.tune) else BUDGET_KU
    rng = np.random.default_rng(0 if a.jitter is None else a.jitter)
    click_rng = None if a.jitter is None else np.random.default_rng(1000 + a.jitter)
    n_raw = codec.max_hi_tiles(RAW_CEIL * codec.FP16_BYTES)

    names, nbytes, resp_names = None, None, None
    ious, resp, obj_img, obj_area = [], [], [], []
    t0 = time.time()
    for i in range(a.start, min(a.end, len(recs))):
        r = recs[i]
        hw = (r["height"], r["width"])
        e = torch.from_numpy(emb[i].astype(np.float32)).to(dev)
        feats, sems = codec.tile_features(e, cb, hw), codec.sem_features(e, pca)
        pos = feats[:, rank.N_STATS:]
        cfg, nb = {"fp16": e}, {"fp16": codec.FP16_BYTES}

        def add(name, tensor, b):
            cfg[name], nb[name] = tensor, b

        # ---- raw arm (proposal codec)
        if not a.primary_only:
            q = {b: codec.qdq(e, cb, b) for b in (1, 2, 3, 4)}
            for b in (1, 2, 3, 4):
                add(f"raw_u{b}", q[b], codec.uniform_bytes(b))
            raw_scores = {n: rk.score("raw_" + m, feats, sems) for n, m in learned.items()}
            raw_scores["recon"] = codec.recon_gain_rank(e, cb)
            raw_scores["random"] = rng.random(64)
            for n, sc in raw_scores.items():
                f = torch.from_numpy(rank.top_flags(sc, n_raw)).to(dev)
                add(f"rawmix_{n}", codec.mix(q[2], q[4], f), codec.mixed_bytes(n_raw))
        # ---- pca arm
        p_lo, p_hi = pca.qdq(e, K_LO, BITS), pca.qdq(e, K_HI, BITS)
        scores = {n: rk.score("pca_" + m, feats, sems) for n, m in learned.items()}
        scores["recon"] = codec._tiles((e - p_lo) ** 2 - (e - p_hi) ** 2).mean((1, 2, 3)).cpu().numpy()
        scores["prior"] = pos[:, 0] * 10 - pos[:, 3]
        scores["random"] = rng.random(64)
        scores.update({n: rk.score("pca_" + m, feats, sems) for n, m in extra.items()})
        uni_k = sorted(set(budgets) | ({8, 16, 64, 128} if len(budgets) > 1 else set()))
        for ku in uni_k:
            add(f"pca_u{ku}", pca.qdq(e, ku, BITS), codec.pca_bytes(ku, BITS))
        add(f"pca4_u{PRIMARY_KU // 2}", pca.qdq(e, PRIMARY_KU // 2, 4), codec.pca_bytes(PRIMARY_KU // 2, 4))
        for ku in budgets:
            n_hi = codec.pca_max_hi(codec.pca_bytes(ku, BITS), K_LO, K_HI, BITS)
            for n, sc in scores.items():
                if (n in ("prior", "random") or n in extra) and ku != PRIMARY_KU:
                    continue
                f = torch.from_numpy(rank.top_flags(sc, n_hi)).to(dev)
                add(f"mix_{n}@{ku}", codec.mix(p_lo, p_hi, f), codec.pca_mixed_bytes(n_hi, K_LO, K_HI, BITS))
        valid = torch.from_numpy(clicks.valid_lowres(hw)).to(dev)
        for o in r["objects"]:
            gt = data.object_mask(r, o)
            c2, nb2 = dict(cfg), dict(nb)
            geo = geo_oracle(gt)
            for ku in budgets:
                n_hi = codec.pca_max_hi(codec.pca_bytes(ku, BITS), K_LO, K_HI, BITS)
                f = torch.from_numpy(rank.top_flags(geo, n_hi)).to(dev)
                c2[f"mix_oracle@{ku}"] = codec.mix(p_lo, p_hi, f)
                nb2[f"mix_oracle@{ku}"] = codec.pca_mixed_bytes(n_hi, K_LO, K_HI, BITS)
            if names is None:
                names, nbytes = list(c2), [nb2[n] for n in c2]
                resp_names = [n for n in names if n.endswith(f"@{PRIMARY_KU}") or n == f"pca_u{PRIMARY_KU}" or n.startswith("raw")]
            batch = torch.stack([c2[n] for n in names])
            iou, calls = clicks.run_clicks(sam, batch, gt, rng=click_rng, record=True)
            ious.append(iou)
            # identical-history replay: response error of each cache on the full-precision trajectory
            rr = np.full((len(resp_names), clicks.N_CLICKS), np.nan, dtype=np.float32)
            if a.jitter is None:
                sub = torch.stack([c2[n] for n in resp_names])
                for call in calls:
                    rr[:, call["k"]] = labels.replay_error(sam, sub, call, valid).cpu().numpy()
            resp.append(rr)
            obj_img.append(i)
            obj_area.append(o["area"])
        if (i - a.start) % 20 == 19:
            el = time.time() - t0
            print(f"{i + 1 - a.start}/{a.end - a.start} images {len(ious)} objects {el:.0f}s", flush=True)
    np.savez(a.out, names=np.array(names), bytes=np.array(nbytes), ious=np.stack(ious), resp=np.stack(resp),
             resp_names=np.array(resp_names), obj_img=np.array(obj_img), obj_area=np.array(obj_area))
    print("done", len(ious), "objects", len(names), "configs", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
