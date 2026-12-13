"""Click evaluation of the vector-codebook cache.   usage: 19_eval_vq.py SPLIT START END OUT

Run once on val2, a second held-out set of 500 COCO val images that no earlier experiment touched. Every
setting was frozen on the tuning images first (scripts/14_fit_vq.py). Tests fixed before the run:
  primary    vq_sens_8 vs pca_u32          same bytes; does the new codec beat the uniform scalar baseline
             vq_sens_8 vs mix_ours@32      ... and the tile-ranking method on the poster
  secondary  vq_sens_8 vs vq_pca_8         does the decoder-aware basis matter once codebooks are vector
             vq_sens_8 vs vq_first_8       does it matter that sensitivity came from correction clicks
             nested_ours vs nested_uniform does tile ranking still help on top
             fp16 vs vq_sens_8             what 64x compression still costs
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib

from omc import clicks, codec, data, pq as pqm, rank
from omc.model import Sam

geo_oracle = importlib.import_module("08_eval").geo_oracle
ROOT = Path(__file__).resolve().parents[1]
K_LO, K_HI, BITS, P = 16, 64, 2, 32
NEST_LO, NEST_HI, NEST_N = 6, 12, 21  # groups per position in low / high tiles, number of high tiles


def nested_bytes(n_hi):
    return codec.FLAG_BYTES + codec.TILE * codec.TILE * (NEST_LO * (codec.N_TILES - n_hi) + NEST_HI * n_hi)


def main():
    split, start, end, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    sam = Sam()
    dev = sam.device
    recs = data.load_split(split)
    emb = np.load(ROOT / "data" / f"emb_{split}.npy", mmap_mode="r")
    cb = codec.Codebooks.load(ROOT / "data" / "codebooks.npz", dev)
    pca = codec.load_pca(ROOT / "data" / "pca.npz", dev)
    rk = rank.Rankers(ROOT / "data" / "rankers.npz")
    vq = pqm.load_codecs(ROOT, dev)
    nest = vq.pop("vq_sens_nested")
    sens_t = vq["vq_sens_8"].t
    n_hi = codec.pca_max_hi(codec.pca_bytes(P, BITS), K_LO, K_HI, BITS)
    assert nested_bytes(NEST_N) <= 8 * 4096
    rng = np.random.default_rng(0)

    def per_pos(flags):
        return torch.where(codec.tile_mask(torch.from_numpy(flags).to(dev)).reshape(-1), NEST_HI, NEST_LO)

    names, nbytes = None, None
    ious, obj_img, obj_area = [], [], []
    t0 = time.time()
    for i in range(start, min(end, len(recs))):
        r = recs[i]
        hw = (r["height"], r["width"])
        e = torch.from_numpy(emb[i].astype(np.float32)).to(dev)
        feats, sems = codec.tile_features(e, cb, hw), codec.sem_features(e, pca)
        cfg, nb = {"fp16": e}, {"fp16": codec.FP16_BYTES}

        def add(name, tensor, b):
            cfg[name], nb[name] = tensor, b

        for k in (8, 16, 24, 32, 48, 64):
            add(f"pca_u{k}", pca.qdq(e, k, BITS), codec.pca_bytes(k, BITS))
        p_lo, p_hi = pca.qdq(e, K_LO, BITS), cfg["pca_u64"]
        for n, m in (("ours", "pca_corr_stats"), ("first", "pca_first_stats")):
            f = torch.from_numpy(rank.top_flags(rk.score(m, feats, sems), n_hi)).to(dev)
            add(f"mix_{n}@{P}", codec.mix(p_lo, p_hi, f), codec.pca_mixed_bytes(n_hi, K_LO, K_HI, BITS))
        add("sens_u32", sens_t.qdq(e, P, BITS), codec.pca_bytes(P, BITS))  # decoder-aware basis, scalar codes
        for n, q in vq.items():
            add(n, q.qdq(e), len(q.groups) * 4096)
        idx = nest.encode(e)
        score = rk.score("pca_corr_stats", feats, sems)
        add("nested_uniform", nest.decode(idx, torch.full((4096,), 8, device=dev)), 8 * 4096)
        add("nested_ours", nest.decode(idx, per_pos(rank.top_flags(score, NEST_N))), nested_bytes(NEST_N))
        add("nested_random", nest.decode(idx, per_pos(rank.top_flags(rng.random(64), NEST_N))), nested_bytes(NEST_N))
        for o in r["objects"]:
            gt = data.object_mask(r, o)
            geo = geo_oracle(gt)
            c2, nb2 = dict(cfg), dict(nb)
            c2[f"mix_oracle@{P}"] = codec.mix(p_lo, p_hi, torch.from_numpy(rank.top_flags(geo, n_hi)).to(dev))
            nb2[f"mix_oracle@{P}"] = codec.pca_mixed_bytes(n_hi, K_LO, K_HI, BITS)
            c2["nested_oracle"] = nest.decode(idx, per_pos(rank.top_flags(geo, NEST_N)))
            nb2["nested_oracle"] = nested_bytes(NEST_N)
            if names is None:
                names, nbytes = list(c2), [nb2[n] for n in c2]
            ious.append(clicks.run_clicks(sam, torch.stack([c2[n] for n in names]), gt, ignore=data.object_ignore(r, o)))
            obj_img.append(i)
            obj_area.append(o["area"])  # (transfer sets: mask area in pixels)
        if (i - start) % 50 == 49:
            print(f"{i + 1 - start}/{end - start} images {len(ious)} objects {time.time() - t0:.0f}s", flush=True)
    np.savez(out, names=np.array(names), bytes=np.array(nbytes), ious=np.stack(ious), obj_img=np.array(obj_img),
             obj_area=np.array(obj_area), resp=np.zeros((len(ious), 0, clicks.N_CLICKS), np.float32), resp_names=np.array([]))
    print("done", len(ious), "objects", len(names), "configs", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
