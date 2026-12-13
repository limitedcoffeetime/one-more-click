"""50-image pilot: do extra clicks help at full precision, how fast is a decoder replay, and how much
does plain uniform quantization hurt? Also fits the shared Lloyd-Max codebooks."""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omc import clicks, codec, data
from omc.model import Sam

ROOT = Path(__file__).resolve().parents[1]


def main():
    sam = Sam()
    dev = sam.device
    recs = data.load_split("train")
    emb = np.load(ROOT / "data" / "emb_train.npy", mmap_mode="r")

    # shared codebooks from normalized training values (images 150.. are the fitting set)
    cb_path = ROOT / "data" / "codebooks.npz"
    if not cb_path.exists():
        rng = np.random.default_rng(0)
        vals = []
        for i in rng.choice(np.arange(150, len(recs)), 200, replace=False):
            e = torch.from_numpy(emb[i].astype(np.float32))
            m, s = codec.channel_stats(e)
            z = ((e - m) / s).numpy().ravel()
            vals.append(rng.choice(z, 50_000, replace=False))
        vals = np.concatenate(vals)
        codec.Codebooks({b: codec.lloyd_max(vals, b) for b in (1, 2, 3, 4, 5, 6, 8)}).save(cb_path)
        print("codebook kurtosis-ish: |z|>3 frac", float((np.abs(vals) > 3).mean()))
    cb = codec.Codebooks.load(cb_path, dev)
    for b in (2, 3, 4):
        print(b, "bit centers", np.round(cb.np[b], 2))

    # packed codec round trip == simulation
    e = torch.from_numpy(emb[0].astype(np.float32))
    flags = np.zeros(64, dtype=bool)
    flags[np.random.default_rng(1).choice(64, 38, replace=False)] = True
    blob = codec.encode_packed(e.numpy(), flags, cb)
    dec = codec.decode_packed(blob, cb)
    cbc = cb.to("cpu")
    sim = codec.mix(codec.qdq(e, cbc, 2), codec.qdq(e, cbc, 4), torch.from_numpy(flags)).numpy()
    print("packed bytes", len(blob), "expected", codec.mixed_bytes(38), "FP16", codec.FP16_BYTES,
          "ratio", len(blob) / codec.FP16_BYTES, "max |packed-sim|", float(np.abs(dec - sim).max()))

    # click trajectories: FP16 and uniform 2/3/4 bit on the first 50 images
    names = ["fp16", "u4", "u3", "u2"]
    all_iou = []
    t0 = time.time()
    for i in range(50):
        r = recs[i]
        e = torch.from_numpy(emb[i].astype(np.float32)).to(dev)
        batch = torch.stack([e, codec.qdq(e, cb, 4), codec.qdq(e, cb, 3), codec.qdq(e, cb, 2)])
        for o in r["objects"]:
            all_iou.append(clicks.run_clicks(sam, batch, data.object_mask(r, o)))
    all_iou = np.stack(all_iou)  # (objects, methods, clicks)
    print(f"{len(all_iou)} objects, {time.time() - t0:.1f}s for trajectories")
    for j, n in enumerate(names):
        print(f"{n:5s} mIoU per click {np.round(all_iou[:, j].mean(0), 3)}  NoC@85 {clicks.noc(all_iou[:, j]).mean():.3f}"
              f"  success {np.round((clicks.noc(all_iou[:, j]) <= 5).mean(), 3)}")

    # decoder replay throughput
    for device in (dev, "cpu"):
        s = sam if device == dev else Sam("cpu")
        for bs in (1, 32, 128):
            x = torch.randn(bs, 256, 64, 64, device=device)
            c = torch.rand(bs, 3, 2, device=device) * 1000
            l = torch.ones(bs, 3, dtype=torch.int32, device=device)
            m = torch.randn(bs, 1, 256, 256, device=device)
            s.decode(x, c, l, m)[0].sum().item()
            t = time.time()
            n = 5 if bs > 1 else 20
            for _ in range(n):
                s.decode(x, c, l, m)[0].sum().item()
            dt = (time.time() - t) / n
            print(f"decoder {device} batch {bs}: {dt * 1000:.1f} ms/batch, {bs / dt:.0f} calls/s")


if __name__ == "__main__":
    main()
