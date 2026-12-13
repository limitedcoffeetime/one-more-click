"""Compressed embedding cache.

Per image we store per-channel mean/std in FP16 (1,024 bytes), an 8-byte tile flag mask, and packed
scalar-quantized values. Each of the 8x8 tiles (8x8 positions x 256 channels) is stored at 2 or 4 bits
per value using shared Lloyd-Max codebooks fitted on normalized training embeddings.
"""
from __future__ import annotations

import numpy as np
import torch

C, HW, GRID, TILE = 256, 64, 8, 8
N_TILES = GRID * GRID
VALUES = C * HW * HW
FP16_BYTES = VALUES * 2
STATS_BYTES = C * 2 * 2
FLAG_BYTES = N_TILES // 8
TILE_VALUES = C * TILE * TILE


# ------------------------------------------------------------------ shared codebooks
def lloyd_max(x: np.ndarray, bits: int, iters: int = 60) -> np.ndarray:
    k = 2**bits
    x = np.sort(x.astype(np.float64))
    centers = np.quantile(x, (np.arange(k) + 0.5) / k)
    csum = np.concatenate([[0.0], np.cumsum(x)])
    for _ in range(iters):
        edges = np.searchsorted(x, (centers[1:] + centers[:-1]) / 2)
        lo = np.concatenate([[0], edges])
        hi = np.concatenate([edges, [len(x)]])
        cnt = np.maximum(hi - lo, 1)
        new = (csum[hi] - csum[lo]) / cnt
        new = np.where(hi > lo, new, centers)
        if np.abs(new - centers).max() < 1e-7:
            break
        centers = new
    return centers.astype(np.float32)


class Codebooks:
    def __init__(self, centers: dict[int, np.ndarray], device="cpu"):
        self.np = {int(b): np.asarray(c, dtype=np.float32) for b, c in centers.items()}
        self.centers = {b: torch.from_numpy(c).to(device) for b, c in self.np.items()}
        self.mids = {b: (c[1:] + c[:-1]) / 2 for b, c in self.centers.items()}

    def to(self, device):
        return Codebooks(self.np, device)

    def save(self, path):
        np.savez(path, **{str(b): c for b, c in self.np.items()})

    @staticmethod
    def load(path, device="cpu"):
        z = np.load(path)
        return Codebooks({int(k): z[k] for k in z.files}, device)


def channel_stats(emb: torch.Tensor):
    """emb (...,256,64,64) float32 -> FP16-rounded per-channel mean and std, as float32 (...,256,1,1)."""
    mean = emb.mean((-2, -1), keepdim=True).half().float()
    std = emb.std((-2, -1), keepdim=True, unbiased=False).clamp(min=1e-4).half().float()
    return mean, std


def quant_idx(z: torch.Tensor, cb: Codebooks, bits: int) -> torch.Tensor:
    return torch.bucketize(z, cb.mids[bits])


def qdq(emb: torch.Tensor, cb: Codebooks, bits: int) -> torch.Tensor:
    """Quantize-dequantize a whole embedding at one bit width (simulation of the packed codec)."""
    mean, std = channel_stats(emb)
    z = (emb - mean) / std
    return cb.centers[bits][quant_idx(z, cb, bits)] * std + mean


def tile_mask(flags: torch.Tensor) -> torch.Tensor:
    """flags (...,64) bool -> (...,1,64,64) bool mask selecting the flagged tiles."""
    g = flags.reshape(*flags.shape[:-1], 1, GRID, GRID)
    return g.repeat_interleave(TILE, -2).repeat_interleave(TILE, -1)


def mix(q_lo: torch.Tensor, q_hi: torch.Tensor, flags: torch.Tensor) -> torch.Tensor:
    return torch.where(tile_mask(flags), q_hi, q_lo)


# ------------------------------------------------------------------ byte accounting
def mixed_bytes(n_hi: int, lo: int = 2, hi: int = 4) -> int:
    return STATS_BYTES + FLAG_BYTES + (TILE_VALUES * (lo * (N_TILES - n_hi) + hi * n_hi)) // 8


def uniform_bytes(bits: int) -> int:
    return STATS_BYTES + VALUES * bits // 8


def max_hi_tiles(budget_bytes: float, lo: int = 2, hi: int = 4) -> int:
    n = int((budget_bytes - mixed_bytes(0, lo, hi)) // (TILE_VALUES * (hi - lo) // 8))
    return max(0, min(N_TILES, n))


def pca_bytes(k: int, bits: int) -> int:
    return k * 2 + k * HW * HW * bits // 8


def pca_mixed_bytes(n_hi: int, k_lo: int, k_hi: int, bits: int = 2) -> int:
    """Tile-mixed PCA cache: per-image coefficient scales, tile flags, k_lo or k_hi coefficients per position."""
    return k_hi * 2 + FLAG_BYTES + TILE * TILE * bits * (k_lo * (N_TILES - n_hi) + k_hi * n_hi) // 8


def pca_max_hi(budget_bytes: float, k_lo: int, k_hi: int, bits: int = 2) -> int:
    n = int((budget_bytes - pca_mixed_bytes(0, k_lo, k_hi, bits)) // (TILE * TILE * bits * (k_hi - k_lo) // 8))
    return max(0, min(N_TILES, n))


# ------------------------------------------------------------------ real packed codec (numpy)
def _pack(idx: np.ndarray, bits: int) -> bytes:
    idx = idx.astype(np.uint8).ravel()
    per = 8 // bits
    idx = idx.reshape(-1, per)
    out = np.zeros(len(idx), dtype=np.uint8)
    for j in range(per):
        out |= idx[:, j] << (bits * j)
    return out.tobytes()


def _unpack(buf: np.ndarray, bits: int) -> np.ndarray:
    per = 8 // bits
    mask = (1 << bits) - 1
    out = np.empty((len(buf), per), dtype=np.uint8)
    for j in range(per):
        out[:, j] = (buf >> (bits * j)) & mask
    return out.ravel()


def encode_packed(emb: np.ndarray, flags: np.ndarray, cb: Codebooks, lo: int = 2, hi: int = 4) -> bytes:
    """emb (256,64,64) float, flags (64,) bool -> packed bytes."""
    et = torch.from_numpy(emb.astype(np.float32))
    m, sd = channel_stats(et)
    z = ((et - m) / sd).numpy()
    mean, std = m.numpy().ravel().astype(np.float16), sd.numpy().ravel().astype(np.float16)
    tiles = z.reshape(C, GRID, TILE, GRID, TILE).transpose(1, 3, 0, 2, 4).reshape(N_TILES, TILE_VALUES)
    parts = [mean.tobytes(), std.tobytes(), np.packbits(flags.astype(np.uint8)).tobytes()]
    for bits, sel in ((lo, ~flags), (hi, flags)):
        if sel.any():
            mids = (cb.np[bits][1:] + cb.np[bits][:-1]) / 2
            parts.append(_pack(np.searchsorted(mids, tiles[sel]), bits))
    return b"".join(parts)


def decode_packed(blob: bytes, cb: Codebooks, lo: int = 2, hi: int = 4) -> np.ndarray:
    buf = np.frombuffer(blob, dtype=np.uint8)
    mean = np.frombuffer(blob, dtype=np.float16, count=C, offset=0).astype(np.float32)
    std = np.frombuffer(blob, dtype=np.float16, count=C, offset=2 * C).astype(np.float32)
    off = STATS_BYTES
    flags = np.unpackbits(buf[off : off + FLAG_BYTES]).astype(bool)
    off += FLAG_BYTES
    tiles = np.empty((N_TILES, TILE_VALUES), dtype=np.float32)
    for bits, sel in ((lo, ~flags), (hi, flags)):
        n = int(sel.sum())
        if n:
            nb = n * TILE_VALUES * bits // 8
            tiles[sel] = cb.np[bits][_unpack(buf[off : off + nb], bits)].reshape(n, TILE_VALUES)
            off += nb
    z = tiles.reshape(GRID, GRID, C, TILE, TILE).transpose(2, 0, 3, 1, 4).reshape(C, HW, HW)
    return z * std[:, None, None] + mean[:, None, None]


# ------------------------------------------------------------------ PCA baseline
class PCA:
    def __init__(self, mean: np.ndarray, basis: np.ndarray, centers: dict[int, np.ndarray], device="cpu"):
        self.mean = torch.from_numpy(mean.astype(np.float32)).to(device)
        self.basis = torch.from_numpy(basis.astype(np.float32)).to(device)  # (256, 256) columns sorted by variance
        self.cb = Codebooks(centers, device)
        self.scale = torch.ones(C, device=device)
        self.dec = self.basis  # decode matrix; equals the (orthonormal) encode basis for plain PCA

    def qdq(self, emb: torch.Tensor, k: int, bits: int) -> torch.Tensor:
        x = emb.reshape(C, -1).T - self.mean  # (4096, 256)
        coef = x @ self.basis[:, :k]
        std = coef.std(0, keepdim=True).clamp(min=1e-4).half().float()
        z = coef / std
        zq = self.cb.centers[bits][torch.bucketize(z, self.cb.mids[bits])] * std
        return ((zq @ self.dec[:, :k].T) + self.mean).T.reshape(C, HW, HW)


    def indices(self, emb: torch.Tensor, k: int, bits: int) -> torch.Tensor:
        """(4096, k) quantizer level of every coefficient, as stored by qdq (the per-image std is side information)."""
        coef = (emb.reshape(C, -1).T - self.mean) @ self.basis[:, :k]
        std = coef.std(0, keepdim=True).clamp(min=1e-4).half().float()
        return torch.bucketize(coef / std, self.cb.mids[bits])

    def coefs(self, emb: torch.Tensor, k: int) -> torch.Tensor:
        """(256,64,64) -> (k,64,64) PCA coefficients scaled by the shared per-component std."""
        x = emb.reshape(C, -1).T - self.mean
        return ((x @ self.basis[:, :k]) / self.scale[:k]).T.reshape(k, HW, HW)


SEM_K = 32
SEM_NAMES = [f"pc{i}_mean" for i in range(SEM_K)] + [f"pc{i}_std" for i in range(SEM_K)]


def sem_features(emb: torch.Tensor, pca: "PCA") -> np.ndarray:
    """Per-tile mean and spread of the top PCA coefficients: a cheap summary of what the tile contains. (64, 64)"""
    c = pca.coefs(emb, SEM_K)
    t = c.reshape(SEM_K, GRID, TILE, GRID, TILE).permute(1, 3, 0, 2, 4).reshape(N_TILES, SEM_K, -1)
    return torch.cat([t.mean(-1), t.std(-1)], 1).cpu().numpy().astype(np.float32)


# ------------------------------------------------------------------ tile features (encode-time only)
FEATURE_NAMES = [
    "var_within", "energy", "mean_dev", "grad_x", "grad_y", "raw_var", "res2", "res4", "res_gain",
    "raw_res2", "raw_res_gain", "rel_var", "rel_res_gain", "rel_grad",
]
POS_NAMES = ["valid_frac", "row", "col", "dist_center"]


def _tiles(x: torch.Tensor) -> torch.Tensor:
    """(256,64,64) -> (64 tiles, 256, 8, 8)"""
    return x.reshape(C, GRID, TILE, GRID, TILE).permute(1, 3, 0, 2, 4).reshape(N_TILES, C, TILE, TILE)


def tile_features(emb: torch.Tensor, cb: Codebooks, hw: tuple[int, int]) -> np.ndarray:
    """Per-tile statistics available when the image is first encoded. Returns (64, n_features)."""
    mean, std = channel_stats(emb)
    z = (emb - mean) / std
    zt = _tiles(z)
    et = _tiles(emb)
    z2 = cb.centers[2][quant_idx(z, cb, 2)]
    z4 = cb.centers[4][quant_idx(z, cb, 4)]
    r2 = _tiles((z - z2) ** 2)
    r4 = _tiles((z - z4) ** 2)
    s2 = (std**2).reshape(1, C, 1, 1)
    f = {}
    f["var_within"] = zt.var((2, 3)).mean(1)
    f["energy"] = (zt**2).mean((1, 2, 3))
    f["mean_dev"] = zt.mean((2, 3)).abs().mean(1)
    f["grad_x"] = (zt[..., 1:] - zt[..., :-1]).abs().mean((1, 2, 3))
    f["grad_y"] = (zt[..., 1:, :] - zt[..., :-1, :]).abs().mean((1, 2, 3))
    f["raw_var"] = et.var((2, 3)).mean(1)
    f["res2"] = r2.mean((1, 2, 3))
    f["res4"] = r4.mean((1, 2, 3))
    f["res_gain"] = f["res2"] - f["res4"]
    f["raw_res2"] = (r2 * s2).mean((1, 2, 3))
    f["raw_res_gain"] = ((r2 - r4) * s2).mean((1, 2, 3))
    f["rel_var"] = f["var_within"] / f["var_within"].mean()
    f["rel_res_gain"] = f["raw_res_gain"] / f["raw_res_gain"].mean()
    g = f["grad_x"] + f["grad_y"]
    f["rel_grad"] = g / g.mean()
    stats = torch.stack([f[n] for n in FEATURE_NAMES], 1).cpu().numpy()
    return np.concatenate([stats, position_features(hw)], 1).astype(np.float32)


def position_features(hw: tuple[int, int]) -> np.ndarray:
    h, w = hw
    s = HW / max(h, w)
    vh, vw = h * s, w * s  # valid extent in embedding cells
    edges = np.arange(GRID + 1) * TILE
    fr = np.clip(np.minimum(edges[1:], vh) - edges[:-1], 0, TILE) / TILE
    fc = np.clip(np.minimum(edges[1:], vw) - edges[:-1], 0, TILE) / TILE
    valid = np.outer(fr, fc).ravel()
    rows, cols = np.divmod(np.arange(N_TILES), GRID)
    cy, cx = (rows + 0.5) * TILE / max(vh, 1e-6), (cols + 0.5) * TILE / max(vw, 1e-6)
    dist = np.sqrt((cy - 0.5) ** 2 + (cx - 0.5) ** 2)
    return np.stack([valid, cy, cx, dist], 1)


def recon_gain_rank(emb: torch.Tensor, cb: Codebooks) -> np.ndarray:
    """Reconstruction-error control: per-tile drop in raw MSE when promoted from 2 to 4 bits. (64,)"""
    d2 = (emb - qdq(emb, cb, 2)) ** 2
    d4 = (emb - qdq(emb, cb, 4)) ** 2
    return _tiles(d2 - d4).mean((1, 2, 3)).cpu().numpy()


def load_pca(path, device="cpu") -> PCA:
    z = np.load(path)
    p = PCA(z["mean"], z["basis"], {int(k[2:]): z[k] for k in z.files if k.startswith("cb")}, device)
    p.scale = torch.from_numpy(np.sqrt(np.maximum(z["eig"], 1e-12)).astype(np.float32)).to(device)
    return p


# ------------------------------------------------------------------ real packed PCA tile-mixed codec
def encode_pca_packed(emb: np.ndarray, flags: np.ndarray, pca: PCA, k_lo: int = 16, k_hi: int = 64, bits: int = 2) -> bytes:
    """emb (256,64,64), flags (64,) bool -> bytes: FP16 coefficient scales, tile flags, packed 2-bit coefficients."""
    x = torch.from_numpy(emb.astype(np.float32)).reshape(C, -1).T - pca.mean
    coef = x @ pca.basis[:, :k_hi]
    std = coef.std(0, keepdim=True).clamp(min=1e-4).half()
    idx = torch.bucketize(coef / std.float(), pca.cb.mids[bits]).numpy().astype(np.uint8)
    idx = idx.reshape(GRID, TILE, GRID, TILE, k_hi).transpose(0, 2, 1, 3, 4).reshape(N_TILES, TILE * TILE, k_hi)
    return b"".join([std.numpy().tobytes(), np.packbits(flags.astype(np.uint8)).tobytes(),
                     _pack(idx[~flags][:, :, :k_lo], bits), _pack(idx[flags], bits)])


def decode_pca_packed(blob: bytes, pca: PCA, k_lo: int = 16, k_hi: int = 64, bits: int = 2) -> torch.Tensor:
    buf = np.frombuffer(blob, dtype=np.uint8)
    std = torch.from_numpy(np.frombuffer(blob, dtype=np.float16, count=k_hi).astype(np.float32))
    off = 2 * k_hi
    flags = np.unpackbits(buf[off : off + FLAG_BYTES]).astype(bool)
    off += FLAG_BYTES
    n_hi = int(flags.sum())
    n_lo = N_TILES - n_hi
    cen = pca.cb.np[bits]
    z = np.zeros((N_TILES, TILE * TILE, k_hi), dtype=np.float32)
    nb = n_lo * TILE * TILE * k_lo * bits // 8
    if n_lo:
        z[~flags, :, :k_lo] = cen[_unpack(buf[off : off + nb], bits)].reshape(n_lo, TILE * TILE, k_lo)
    off += nb
    if n_hi:
        z[flags] = cen[_unpack(buf[off:], bits)].reshape(n_hi, TILE * TILE, k_hi)
    z = z.reshape(GRID, GRID, TILE, TILE, k_hi).transpose(0, 2, 1, 3, 4).reshape(HW * HW, k_hi)
    coef = torch.from_numpy(z) * std
    return ((coef @ pca.dec[:, :k_hi].T) + pca.mean).T.reshape(C, HW, HW)


# ------------------------------------------------------------------ decoder-aware transform
def sensitivity_transform(pca_path, sens: np.ndarray, lam: float, device="cpu") -> PCA:
    """Linear transform that keeps the channel directions the mask decoder reacts to.

    PCA minimizes reconstruction error ||x - x_hat||^2. Here the error is weighted by the decoder's
    sensitivity matrix G (from scripts/13_sensitivity.py): (x - x_hat)' A (x - x_hat), with
    A = G / mean_eig(G) + lam * I. The optimal rank-k code is PCA in the A^(1/2)-whitened space.
    lam -> infinity recovers ordinary PCA. Returns an object with the same interface as PCA.
    """
    z = np.load(pca_path)
    mean, v, w = z["mean"].astype(np.float64), z["basis"].astype(np.float64), np.maximum(z["eig"].astype(np.float64), 0)
    cov = (v * w) @ v.T
    g = sens.astype(np.float64)
    a = g / (np.trace(g) / len(g)) + lam * np.eye(len(g))
    ea, ua = np.linalg.eigh(a)
    a_half = (ua * np.sqrt(ea)) @ ua.T
    a_ihalf = (ua / np.sqrt(ea)) @ ua.T
    em, um = np.linalg.eigh(a_half @ cov @ a_half)
    order = np.argsort(-em)
    um, em = um[:, order], em[order]
    t = PCA(mean, a_half @ um, {int(k[2:]): z[k] for k in z.files if k.startswith("cb")}, device)
    t.dec = torch.from_numpy((a_ihalf @ um).astype(np.float32)).to(device)
    t.scale = torch.from_numpy(np.sqrt(np.maximum(em, 1e-12)).astype(np.float32)).to(device)
    return t
