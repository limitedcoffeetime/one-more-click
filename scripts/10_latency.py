"""Laptop-side cost: reopen a compressed cache vs load FP16 vs re-run the encoder, plus per-click latency.
CPU only, fixed thread count. usage: 10_latency.py [THREADS]"""
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omc import clicks, codec, data, rank
from omc.model import Sam, to_prompt_coords

ROOT = Path(__file__).resolve().parents[1]
THREADS = int(sys.argv[1]) if len(sys.argv) > 1 else 4
torch.set_num_threads(THREADS)
N = 100


def stats(x):
    x = np.array(x) * 1000
    return dict(median_ms=float(np.median(x)), p95_ms=float(np.percentile(x, 95)), mean_ms=float(x.mean()))


def main():
    sam = Sam("cpu")
    recs = data.load_split("val")[:N]
    emb = np.load(ROOT / "data" / "emb_val.npy", mmap_mode="r")
    cb = codec.Codebooks.load(ROOT / "data" / "codebooks.npz")
    pca = codec.load_pca(ROOT / "data" / "pca.npz")
    rk = rank.Rankers(ROOT / "data" / "rankers.npz")
    fs = json.load(open(ROOT / "results" / "tuning.json"))["featset"]
    tmp = ROOT / "data" / "latency_tmp"
    tmp.mkdir(exist_ok=True)
    n_hi = codec.pca_max_hi(codec.pca_bytes(32, 2), 16, 64, 2)
    t = {k: [] for k in ("encode_jpeg", "write_fp16", "write_ours", "load_fp16", "reopen_ours", "click")}
    sizes = {"fp16": [], "ours": [], "jpeg": []}
    sam.encode(sam.preprocess(data.load_image(recs[0])))  # warm up
    for i, r in enumerate(recs):
        # encoder from the original JPEG (decode + resize + encoder)
        t0 = time.perf_counter()
        e = sam.encode(sam.preprocess(data.load_image(r)))[0]
        t["encode_jpeg"].append(time.perf_counter() - t0)
        sizes["jpeg"].append((data.COCO / "images" / r["file_name"]).stat().st_size)
        e_np = e.numpy()
        # cache writing
        t0 = time.perf_counter()
        np.save(tmp / f"{i}.npy", e_np.astype(np.float16))
        t["write_fp16"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        feats, sems = codec.tile_features(e, cb, (r["height"], r["width"])), codec.sem_features(e, pca)
        flags = rank.top_flags(rk.score(f"pca_corr_{fs}", feats, sems), n_hi)
        blob = codec.encode_pca_packed(e_np, flags, pca)
        (tmp / f"{i}.omc").write_bytes(blob)
        t["write_ours"].append(time.perf_counter() - t0)
        sizes["fp16"].append((tmp / f"{i}.npy").stat().st_size)
        sizes["ours"].append(len(blob))
    for rep in range(3):
        for i in range(N):
            t0 = time.perf_counter()
            x = torch.from_numpy(np.load(tmp / f"{i}.npy").astype(np.float32))
            t["load_fp16"].append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            y = codec.decode_pca_packed((tmp / f"{i}.omc").read_bytes(), pca)
            t["reopen_ours"].append(time.perf_counter() - t0)
    # per-click latency on a reopened cache (prompt encoder + mask decoder + upsample), 5 clicks per object
    for i, r in enumerate(recs[:40]):
        y = codec.decode_pca_packed((tmp / f"{i}.omc").read_bytes(), pca)[None]
        gt = data.object_mask(r, r["objects"][0])
        hw = gt.shape
        pts, labs, mask_in = [clicks.deepest_point(gt)], [1], None
        for k in range(5):
            t0 = time.perf_counter()
            c = torch.from_numpy(to_prompt_coords(np.array(pts, dtype=np.float32)[None], hw))
            low, _, _ = sam.step(y, c, torch.tensor([labs], dtype=torch.int32), mask_in)
            pred = (sam.upsample(low, hw)[0, 0] > 0).numpy()
            t["click"].append(time.perf_counter() - t0)
            nc = clicks.next_click(pred, gt)
            if nc is None:
                break
            pts.append(nc[:2]); labs.append(nc[2]); mask_in = low
    out = dict(threads=THREADS, device="cpu", n_images=N, timings={k: stats(v) for k, v in t.items()},
               bytes={k: float(np.mean(v)) for k, v in sizes.items()},
               peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
               shared_bytes=dict(pca_basis_fp16=256 * 64 * 2 + 256 * 2, codebook=4 * 4, ranker=int(rk.m[f"pca_corr_{fs}"]["w"].size * 3 * 4)))
    out["shared_bytes"]["amortized_per_image_over_100"] = sum(out["shared_bytes"].values()) / 100
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    json.dump(out, open(ROOT / "results" / "latency.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
