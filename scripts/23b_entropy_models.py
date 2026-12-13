"""Tuning images: table-free entropy models for the VQ indices.

P(index | neighbors) is proportional to prior(index) * exp(-|codeword - mu|^2 / (2 s^2)), where mu is the mean of
the already-decoded neighboring codewords in the same group. The codebook is its own entropy model: the only
extra shared parameters are a prior per group and one scale per group and context.
Schemes are restricted to ones a decoder can run a whole row at a time.
"""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omc import pq as pqm
ROOT = Path(__file__).resolve().parents[1]
dev = "mps" if torch.backends.mps.is_available() else "cpu"
emb = np.load(ROOT / "data" / "emb_train.npy", mmap_mode="r")
name = sys.argv[1] if len(sys.argv) > 1 else "vq_sens_8"
q = pqm.load_codecs(ROOT, dev)[name]
G = len(q.groups)
def idx_of(i):
    return q.encode(torch.from_numpy(emb[i].astype(np.float32)).to(dev)).reshape(64, 64, G)
fit = torch.stack([idx_of(i) for i in range(150, 350)])
tune = torch.stack([idx_of(i) for i in range(0, 150)])
prior = [torch.log((torch.bincount(fit[..., g].reshape(-1), minlength=256).float() + 0.5) / (fit[..., g].numel() + 128)) for g in range(G)]

def shift(c, dy, dx):
    """Codeword map shifted so position (y,x) holds the value at (y+dy, x+dx); mask says where that exists."""
    n, h, w, d = c.shape
    out = torch.zeros_like(c); m = torch.zeros(n, h, w, device=c.device)
    ys = slice(max(0, -dy), h - max(0, dy)); yt = slice(max(0, dy), h + min(0, dy))
    xs = slice(max(0, -dx), w - max(0, dx)); xt = slice(max(0, dx), w + min(0, dx))
    out[:, ys, xs] = c[:, yt, xt]; m[:, ys, xs] = 1
    return out, m

def bits(x, g, rows, nbrs, s):
    """Total bits for the given rows of group g, context = mean of neighbor codewords at the offsets in nbrs."""
    cb = q.codebooks[g]
    c = cb[x[..., g]]
    acc = torch.zeros_like(c); cnt = torch.zeros(c.shape[:3], device=c.device)
    for dy, dx in nbrs:
        v, m = shift(c, dy, dx); acc += v * m[..., None]; cnt += m
    mu = acc / cnt.clamp(min=1)[..., None]
    mu, cnt, tgt = mu[:, rows], cnt[:, rows], x[:, rows][..., g]
    d2 = (mu ** 2).sum(-1, keepdim=True) - 2 * mu @ cb.T + (cb ** 2).sum(-1)
    logit = prior[g] - d2 / (2 * s * s) * (cnt > 0)[..., None]
    return float(torch.nn.functional.cross_entropy(logit.reshape(-1, 256), tgt.reshape(-1), reduction="sum") / np.log(2))

ALL = list(range(64)); EVEN = list(range(0, 64, 2)); ODD = list(range(1, 64, 2))
SCHEMES = {
    "prior only": [(ALL, [])],
    "row by row: up": [(ALL, [(-1, 0)])],
    "row by row: up-left, up, up-right": [(ALL, [(-1, -1), (-1, 0), (-1, 1)])],
    "two passes: even rows from 2 up; odd rows from up and down": [(EVEN, [(-2, 0)]), (ODD, [(-1, 0), (1, 0)])],
    "two passes, 3+3 neighbors": [(EVEN, [(-2, -1), (-2, 0), (-2, 1)]), (ODD, [(-1, -1), (-1, 0), (-1, 1), (1, -1), (1, 0), (1, 1)])],
    "(reference, not row-parallel) left, up-left, up, up-right": [(ALL, [(0, -1), (-1, -1), (-1, 0), (-1, 1)])],
}
GRID = [0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0]
scale_ref = [float(q.codebooks[g].std()) * np.sqrt(q.groups[g]) for g in range(G)]
for sname, passes in SCHEMES.items():
    total, per_g = 0.0, np.zeros(G)
    for rows, nbrs in passes:
        for g in range(G):
            if not nbrs:
                b = bits(tune, g, rows, nbrs, 1.0)
            else:
                best = min(GRID, key=lambda k: bits(fit, g, rows, nbrs, k * scale_ref[g]))
                b = bits(tune, g, rows, nbrs, best * scale_ref[g])
            per_g[g] += b; total += b
    print(f"{sname:62s} {total / len(tune) / 8:8.0f} bytes   bits/index by group {np.round(per_g / (len(tune) * 4096), 2)}", flush=True)
print("raw", G * 4096)
