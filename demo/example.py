"""Minimal use of the codec: encode an image once, write a cache of about 16 KB, reopen it, and segment with one click.

usage: uv run python demo/example.py [image.jpg]        needs ./setup.sh to have run once
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from omc import pq, restorer  # noqa: E402
from omc.entropy import ContextModel  # noqa: E402
from omc.model import Sam, to_prompt_coords  # noqa: E402

torch.set_num_threads(4)
sam = Sam("cpu")                                                              # frozen EfficientViT-SAM-L0
codec = pq.load_codecs(ROOT, "cpu")["vq_sens_8"]                              # decoder-aware basis + 8 codebooks
packer = ContextModel.load(ROOT / "data" / "vq" / "vq_sens_8.ctx.npz")        # lossless context model
cleanup = restorer.load(ROOT / "data" / "vq" / "vq_sens_8.restorer.pt", "cpu")  # clean-up filter

path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "demo" / "examples" / "000000519611.jpg"
rgb = np.asarray(Image.open(path).convert("RGB"))
h, w = rgb.shape[:2]

with torch.inference_mode():
    # Store, once per image: run the encoder, keep 8 codebook indices per grid position, pack them losslessly.
    emb = sam.encode(sam.preprocess(rgb))[0].float()                          # 256 x 64 x 64; 2 MB as 16-bit floats
    indices = codec.encode(emb).cpu().numpy().astype(np.uint8).reshape(64, 64, 8)
    blob = packer.encode(indices)
    cache = ROOT / "data" / "example.cache"
    cache.write_bytes(blob)
    print(f"{path.name}: FP16 embedding {emb.numel() * 2 / 1024:.0f} KB -> cache {len(blob) / 1024:.1f} KB "
          f"({emb.numel() * 2 / len(blob):.0f}x smaller)")

    # Reopen: unpack, look up the codebooks, apply the clean-up filter. The encoder is not needed.
    t0 = time.perf_counter()
    idx = torch.from_numpy(packer.decode(cache.read_bytes()).reshape(-1, 8).astype(np.int64))
    emb_hat = cleanup(codec.decode(idx)[None])[0]
    print(f"reopened in {1000 * (time.perf_counter() - t0):.0f} ms")

    # One click in the middle of the image, on the uncompressed embedding and on the reopened cache.
    xy = torch.from_numpy(to_prompt_coords(np.array([[[w / 2, h / 2]]] * 2, dtype=np.float32), (h, w)))
    label = torch.ones((2, 1), dtype=torch.int32)
    low, _, _ = sam.step(torch.stack([emb.half().float(), emb_hat]), xy, label)
    full, ours = (sam.upsample(low, (h, w))[:, 0] > 0).numpy()
    print(f"one click at the image center: the two masks overlap by {100 * (full & ours).sum() / max((full | ours).sum(), 1):.0f}% IoU")
