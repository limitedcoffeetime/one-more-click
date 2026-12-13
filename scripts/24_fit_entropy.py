"""Fit the lossless context model for each VQ codec on the fitting images -> data/vq/<name>.ctx.npz

Tables from train 150-799, neighbor exponents from train 800-899. Prints the coded size on the tuning images
(train 0-149): the model's ideal code length and the real range-coder output, with a round-trip check.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omc import codec, pq as pqm
from omc.entropy import ContextModel

ROOT = Path(__file__).resolve().parents[1]


def main():
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    emb = np.load(ROOT / "data" / "emb_train.npy", mmap_mode="r")
    codecs = pqm.load_codecs(ROOT, dev)
    names = sys.argv[1:] or [n for n in codecs if n.startswith("vq_sens_") and n != "vq_sens_nested"]

    def indices(q, rng_):
        return np.stack([q.encode(torch.from_numpy(emb[i].astype(np.float32)).to(dev)).cpu().numpy().astype(np.uint8)
                         .reshape(64, 64, len(q.groups)) for i in rng_])

    if not sys.argv[1:]:  # the scalar PCA baseline gets the same treatment: one 4-level symbol per coefficient
        pca = codec.load_pca(ROOT / "data" / "pca.npz", dev)

        def sidx(rng_):
            return np.stack([pca.indices(torch.from_numpy(emb[i].astype(np.float32)).to(dev), 64, 2).cpu().numpy().astype(np.uint8)
                             .reshape(64, 64, 64) for i in rng_])

        m = ContextModel.fit(sidx(range(150, 800)), sidx(range(800, 900)), device=dev)
        m.save(ROOT / "data" / "pca.ctx.npz")
        tune = sidx(range(0, 40))
        for k in (8, 32, 64):
            mk = m.first(k)
            real = []
            for x in tune:
                blob = mk.encode(x[..., :k])
                assert (mk.decode(blob) == x[..., :k]).all()
                real.append(len(blob))
            print(f"pca_u{k:<3d} 2-bit  raw {k * 1024:6d} B  range coder {np.mean(real):7.0f} B ({100 * np.mean(real) / (k * 1024):.0f}% of raw)", flush=True)

    for name in names:
        q = codecs[name]
        t0 = time.time()
        m = ContextModel.fit(indices(q, range(150, 800)), indices(q, range(800, 900)), device=dev)
        m.save(ROOT / "data" / "vq" / f"{name}.ctx.npz")
        tune = indices(q, range(0, 150))
        ideal = m.bits(tune[:40]) / 8 / 40
        real = []
        for x in tune[:40]:
            blob = m.encode(x)
            assert (m.decode(blob) == x).all(), "round trip failed"
            real.append(len(blob))
        raw = len(q.groups) * 4096
        print(f"{name:12s} raw {raw:6d} B  ideal {ideal:7.0f} B  range coder {np.mean(real):7.0f} B ({100 * np.mean(real) / raw:.0f}% of raw)"
              f"  shared model {m.shared_bytes / 1024:.0f} KB  weights[0] {np.round(m.weights[0], 2)}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
