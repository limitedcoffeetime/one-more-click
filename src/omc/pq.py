"""Product quantization of transform coefficients.

The first sum(groups) coefficients of a linear transform (PCA or the decoder-aware one) are split into
consecutive groups; each group is replaced by the index of its nearest codeword in a shared 256-entry
codebook, so every spatial position costs one byte per group. Scalar 2-bit codes waste rate at this budget;
vector codebooks spend it where the coefficient distribution actually is.
"""
from __future__ import annotations

import numpy as np
import torch

C, HW = 256, 64


def kmeans(x: torch.Tensor, k: int = 256, iters: int = 30, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    cen = x[torch.randperm(len(x), generator=g)[:k].to(x.device)].clone()
    for _ in range(iters):
        idx = assign(x, cen)
        new = torch.zeros_like(cen).index_add_(0, idx, x)
        cnt = torch.bincount(idx, minlength=k).float()[:, None]
        dead = cnt[:, 0] == 0
        cen = torch.where(dead[:, None], cen, new / cnt.clamp(min=1))
        if dead.any():  # re-seed empty codewords on random points
            cen[dead] = x[torch.randint(len(x), (int(dead.sum()),), generator=g).to(x.device)]
    return cen


def assign(x: torch.Tensor, cen: torch.Tensor) -> torch.Tensor:
    d = (cen**2).sum(1)[None] - 2 * x @ cen.T
    return d.argmin(1)


class PQ:
    def __init__(self, transform, groups, codebooks=None):
        self.t = transform
        self.groups = list(groups)
        self.bounds = np.concatenate([[0], np.cumsum(self.groups)]).astype(int)
        self.k = int(self.bounds[-1])
        self.codebooks = codebooks

    def coefs(self, emb: torch.Tensor) -> torch.Tensor:
        """(256,64,64) -> (4096, k) transform coefficients."""
        return (emb.reshape(C, -1).T - self.t.mean) @ self.t.basis[:, : self.k]

    def fit(self, coef: torch.Tensor, iters: int = 30):
        self.codebooks = [kmeans(coef[:, a:b], iters=iters, seed=i) for i, (a, b) in enumerate(zip(self.bounds[:-1], self.bounds[1:]))]
        return self

    def encode(self, emb: torch.Tensor) -> torch.Tensor:
        c = self.coefs(emb)
        return torch.stack([assign(c[:, a:b], cb) for (a, b), cb in zip(zip(self.bounds[:-1], self.bounds[1:]), self.codebooks)], 1)

    def decode(self, idx: torch.Tensor, n_groups=None) -> torch.Tensor:
        """idx (4096, G) -> (256,64,64). n_groups (4096,) optionally limits how many groups each position uses."""
        parts = [cb[idx[:, g]] for g, cb in enumerate(self.codebooks)]
        if n_groups is not None:
            parts = [p * (n_groups > g)[:, None] for g, p in enumerate(parts)]
        c = torch.cat(parts, 1)
        return ((c @ self.t.dec[:, : self.k].T) + self.t.mean).T.reshape(C, HW, HW)

    def qdq(self, emb: torch.Tensor, n_groups=None) -> torch.Tensor:
        return self.decode(self.encode(emb), n_groups)

    @property
    def bytes_per_position(self) -> int:
        return len(self.groups)

    def to_bytes(self, emb: torch.Tensor) -> bytes:
        """The stored cache: one byte per group per position, nothing else."""
        return self.encode(emb).to(torch.uint8).cpu().numpy().tobytes()

    def from_bytes(self, blob: bytes) -> torch.Tensor:
        idx = torch.from_numpy(np.frombuffer(blob, np.uint8).reshape(HW * HW, len(self.groups)).astype(np.int64))
        return self.decode(idx.to(self.codebooks[0].device))

    def save(self, path, source: str, lam: float):
        np.savez(path, groups=np.array(self.groups), source=source, lam=lam,
                 **{f"cb{i}": c.cpu().numpy() for i, c in enumerate(self.codebooks)})


def make_transform(root, source: str, lam: float, device="cpu"):
    """source 'pca' = plain PCA basis; 'corr' / 'first' = decoder-aware basis from that sensitivity matrix."""
    from . import codec

    if source == "pca":
        return codec.load_pca(root / "data" / "pca.npz", device)
    return codec.sensitivity_transform(root / "data" / "pca.npz", np.load(root / "data" / "sens.npz")[source], lam, device)


def load_codecs(root, device="cpu") -> dict:
    """Every frozen codec written by scripts/14_fit_vq.py, by name."""
    out, tfs = {}, {}
    for p in sorted((root / "data" / "vq").glob("*.npz")):
        if p.name.endswith(".ctx.npz"):  # entropy-model files live next to the codecs
            continue
        z = np.load(p)
        key = (str(z["source"]), float(z["lam"]))
        if key not in tfs:
            tfs[key] = make_transform(root, *key, device)
        g = [int(x) for x in z["groups"]]
        out[p.stem] = PQ(tfs[key], g, [torch.from_numpy(z[f"cb{i}"]).to(device) for i in range(len(g))])
    return out
