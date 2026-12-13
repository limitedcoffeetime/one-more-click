"""CPU cost of the vector-codebook cache: write, reopen, shared side information, peak memory per mode.

usage: 21_latency_vq.py [THREADS]            timings -> results/latency_vq.json
       21_latency_vq.py --rss MODE           print peak resident memory of one mode (run in a fresh process)
MODE: encoder (model + image -> embedding), fp16 (decoder + FP16 cache), packed (decoder + packed VQ cache)
"""
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omc import clicks, data, pq as pqm
from omc.entropy import ContextModel
from omc.model import Sam, to_prompt_coords
from omc.restorer import Restorer, load as load_filter

ROOT = Path(__file__).resolve().parents[1]
N = 100
NAME = "vq_sens_8"


def stats(x):
    x = np.array(x) * 1000
    return dict(median_ms=float(np.median(x)), p95_ms=float(np.percentile(x, 95)), mean_ms=float(x.mean()))


def one_click(sam, emb, rec):
    gt = data.object_mask(rec, rec["objects"][0])
    c = torch.from_numpy(to_prompt_coords(np.array([clicks.deepest_point(gt)], dtype=np.float32)[None], gt.shape))
    low, _, _ = sam.step(emb[None], c, torch.tensor([[1]], dtype=torch.int32), None)
    return sam.upsample(low, gt.shape)


def rss_mode(mode):
    """Peak resident memory when serving clicks on 20 images in the given mode."""
    torch.set_num_threads(4)
    sam = Sam("cpu")
    recs = data.load_split("val2")[:20]
    emb = np.load(ROOT / "data" / "emb_val2.npy", mmap_mode="r")
    if mode == "packed":
        q = pqm.load_codecs(ROOT, "cpu")[NAME]
        m = ContextModel.load(ROOT / "data" / "vq" / f"{NAME}.ctx.npz")
        net = Restorer().eval()
        net.load_state_dict(torch.load(ROOT / "data" / "vq" / f"{NAME}.restorer.pt", map_location="cpu"))
        blobs = [m.encode(q.encode(torch.from_numpy(emb[i].astype(np.float32))).numpy().astype(np.uint8).reshape(64, 64, -1)) for i in range(20)]
    for i, r in enumerate(recs):
        if mode == "encoder":
            e = sam.encode(sam.preprocess(data.load_image(r)))[0]
        elif mode == "fp16":
            e = torch.from_numpy(emb[i].astype(np.float32))
        else:
            e = q.decode(torch.from_numpy(m.decode(blobs[i]).reshape(4096, -1).astype(np.int64)))
            with torch.inference_mode():
                e = net(e[None])[0]
        one_click(sam, e, r)
    print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)


def main():
    threads = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    torch.set_num_threads(threads)
    emb = np.load(ROOT / "data" / "emb_val2.npy", mmap_mode="r")
    q = pqm.load_codecs(ROOT, "cpu")[NAME]
    m = ContextModel.load(ROOT / "data" / "vq" / f"{NAME}.ctx.npz")
    tmp = ROOT / "data" / "latency_tmp"
    tmp.mkdir(exist_ok=True)
    net = Restorer().eval()
    net.load_state_dict(torch.load(ROOT / "data" / "vq" / f"{NAME}.restorer.pt", map_location="cpu"))
    big = load_filter(ROOT / "data" / "vq" / "vq_sens_4.feat_big.pt", "cpu")  # the larger filter of the 4- and 2-byte settings
    t = {k: [] for k in ("write_vq", "reopen_vq", "write_packed", "reopen_packed", "filter", "filter_big")}
    err, sizes = [], []
    for i in range(N):
        e = torch.from_numpy(emb[i].astype(np.float32))
        t0 = time.perf_counter()
        blob = q.to_bytes(e)
        (tmp / f"{i}.vq").write_bytes(blob)
        t["write_vq"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        packed = m.encode(q.encode(e).numpy().astype(np.uint8).reshape(64, 64, -1))
        (tmp / f"{i}.vqz").write_bytes(packed)
        t["write_packed"].append(time.perf_counter() - t0)
        sizes.append(len(packed))
        err.append(float((q.from_bytes(blob) - q.qdq(e)).abs().max()))
    for rep in range(3):
        for i in range(N):
            t0 = time.perf_counter()
            y = q.from_bytes((tmp / f"{i}.vq").read_bytes())
            t["reopen_vq"].append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            z = q.decode(torch.from_numpy(m.decode((tmp / f"{i}.vqz").read_bytes()).reshape(4096, -1).astype(np.int64)))
            t["reopen_packed"].append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            with torch.inference_mode():
                net(z[None])
            t["filter"].append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            with torch.inference_mode():
                big(z[None])
            t["filter_big"].append(time.perf_counter() - t0)
            if rep == 0:
                err.append(float((z - y).abs().max()))
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    rss = {mode: float(subprocess.run([sys.executable, __file__, "--rss", mode], capture_output=True, text=True).stdout.strip().split("\n")[-1])
           for mode in ("encoder", "fp16", "packed")}
    shared = dict(codebooks_fp16=int(sum(c.numel() for c in q.codebooks) * 2), transform_fp16=int(2 * 256 * q.k * 2 + 256 * 2),
                  context_model=int(m.shared_bytes), filter_fp16=int(sum(p.numel() for p in net.parameters()) * 2))
    total = sum(shared.values())  # the main setting; the larger filter replaces the small one at 4 and 2 bytes
    shared["filter_big_fp16"] = int(sum(p.numel() for p in big.parameters()) * 2)
    out = dict(threads=threads, device="cpu", n_images=N, codec=NAME, timings={k: stats(v) for k, v in t.items()},
               bytes_per_image=q.bytes_per_position * 4096, packed_bytes_per_image=float(np.mean(sizes)),
               packed_vs_simulated_max_abs_diff=max(err), shared_bytes=shared, shared_total=total, peak_rss_mb=rss)
    json.dump(out, open(ROOT / "results" / "latency_vq.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--rss":
        rss_mode(sys.argv[2])
    else:
        main()
