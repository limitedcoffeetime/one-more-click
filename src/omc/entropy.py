"""Lossless packing of VQ index maps with a shared, static context model and a range coder.

Neighbouring embedding positions often pick the same or a related codeword. For each group the model keeps
P(index | index of a neighbor) as a 256x256 table, fitted once on the fitting images. The probability of an
index is the group's prior times the table rows selected by its left, upper and upper-left neighbors, each
divided by the prior and raised to a fixed exponent (a product of experts), renormalized. Positions are coded along anti-diagonals so the decoder always has those neighbors and can
decode a whole diagonal in one vectorized call. Decoding reproduces the indices exactly, so clicks are unchanged.
"""
from __future__ import annotations

import numpy as np

HW = 64
NBRS = ((0, -1), (-1, 0), (-1, -1))  # left, up, up-left
_DIAG = [np.array([(y, d - y) for y in range(max(0, d - HW + 1), min(HW, d + 1))]) for d in range(2 * HW - 1)]


def _quant(t: np.ndarray) -> np.ndarray:
    """Tables are stored as 8-bit log2-probabilities (0..-16 bits in steps of 1/16)."""
    return np.clip(np.round(-np.log2(np.maximum(t, 1e-9)) * 16), 0, 255).astype(np.uint8)


def _dequant(q: np.ndarray) -> np.ndarray:
    t = np.exp2(-q.astype(np.float32) / 16)
    return t / t.sum(-1, keepdims=True)


class ContextModel:
    def __init__(self, prior_q: np.ndarray, table_q: np.ndarray, weights: np.ndarray):
        self.prior_q, self.table_q = prior_q, table_q          # (G,256) uint8, (G,256,256) uint8
        self.weights = weights.astype(np.float32)              # (G, len(NBRS)) exponents of the neighbor terms
        self.lprior = np.log(_dequant(prior_q))
        self.lratio = np.log(_dequant(table_q)) - self.lprior[:, None, :]   # log P(v|u) - log P(v)
        self.G, self.A = prior_q.shape

    # ---- fitting
    @staticmethod
    def fit(idx: np.ndarray, idx_w: np.ndarray, kappa: float = 4.0, device="cpu") -> "ContextModel":
        """idx (N,64,64,G) for the tables, idx_w (M,64,64,G) for the neighbor exponents (grid search)."""
        import itertools

        import torch

        G = idx.shape[-1]
        A = int(idx.max()) + 1 if idx.max() < 16 else 256  # 256 codewords, or the levels of a scalar quantizer
        prior = np.zeros((G, A)); table = np.zeros((G, A, A))
        for g in range(G):
            x = idx[..., g]
            prior[g] = np.bincount(x.ravel(), minlength=A) + 0.5
            for a, b in ((x[:, :, :-1], x[:, :, 1:]), (x[:, :-1], x[:, 1:])):  # one table for both directions
                np.add.at(table[g], (a.ravel(), b.ravel()), 1)
            prior[g] /= prior[g].sum()
            table[g] = (table[g] + kappa * prior[g]) / (table[g].sum(1, keepdims=True) + kappa)
        m = ContextModel(_quant(prior), _quant(table), np.zeros((G, len(NBRS))))
        lp, lr = torch.from_numpy(m.lprior).to(device), torch.from_numpy(m.lratio).to(device)
        grid = list(itertools.product((0.7, 0.85, 1.0), (0.7, 0.85, 1.0), (-0.3, -0.15, 0.0)))
        for g in range(G):
            x = torch.from_numpy(idx_w[..., g].astype(np.int64)).to(device)
            tgt, nb = x[:, 1:, 1:].reshape(-1), (x[:, 1:, :-1], x[:, :-1, 1:], x[:, :-1, :-1])
            terms = [lr[g][n].reshape(-1, A) for n in nb]

            def cost(w):
                logit = lp[g] + sum(wi * t for wi, t in zip(w, terms))
                return float(torch.nn.functional.cross_entropy(logit, tgt))

            m.weights[g] = min(grid, key=cost)
        return m

    def bits(self, idx: np.ndarray) -> float:
        """Ideal code length in bits of index maps (N,64,64,G) under the model."""
        total = 0.0
        for x in idx:
            g64 = x.astype(np.int64)
            for pos in _DIAG:
                p = self._probs(g64, pos)
                total += -np.log2(p[np.arange(len(p)), g64[pos[:, 0], pos[:, 1]].reshape(-1)]).sum()
        return float(total)

    # ---- probabilities for one anti-diagonal, all groups: rows ordered (position, group)
    def _probs(self, grid: np.ndarray, pos: np.ndarray) -> np.ndarray:
        n = len(pos)
        logit = np.broadcast_to(self.lprior[None], (n, self.G, self.A)).copy()
        gi = np.arange(self.G)[None]
        for j, (dy, dx) in enumerate(NBRS):
            y, x = pos[:, 0] + dy, pos[:, 1] + dx
            ok = (y >= 0) & (x >= 0)
            if ok.any():
                logit[ok] += self.weights[None, :, j, None] * self.lratio[gi, grid[y[ok], x[ok]]]
        logit -= logit.max(-1, keepdims=True)
        p = np.exp(logit)
        return (p / p.sum(-1, keepdims=True)).reshape(n * self.G, self.A).astype(np.float32)

    def encode(self, idx: np.ndarray) -> bytes:
        """idx (64,64,G) uint8 -> bytes."""
        import constriction

        enc = constriction.stream.queue.RangeEncoder()
        fam = constriction.stream.model.Categorical(perfect=False)
        grid = idx.astype(np.int64)
        for pos in _DIAG:
            enc.encode(grid[pos[:, 0], pos[:, 1]].reshape(-1).astype(np.int32), fam, self._probs(grid, pos))
        return enc.get_compressed().astype("<u4").tobytes()

    def decode(self, blob: bytes) -> np.ndarray:
        import constriction

        dec = constriction.stream.queue.RangeDecoder(np.frombuffer(blob, "<u4").copy())
        fam = constriction.stream.model.Categorical(perfect=False)
        grid = np.zeros((HW, HW, self.G), np.int64)
        for pos in _DIAG:
            grid[pos[:, 0], pos[:, 1]] = dec.decode(fam, self._probs(grid, pos)).reshape(len(pos), self.G)
        return grid.astype(np.uint8)

    def first(self, k: int) -> "ContextModel":
        """Model for the first k groups only (scalar codes: one group per coefficient)."""
        return ContextModel(self.prior_q[:k], self.table_q[:k], self.weights[:k])

    # ---- storage
    @property
    def shared_bytes(self) -> int:
        return self.prior_q.size + self.table_q.size + self.weights.size * 2

    def save(self, path):
        np.savez_compressed(path, prior_q=self.prior_q, table_q=self.table_q, weights=self.weights)

    @staticmethod
    def load(path) -> "ContextModel":
        z = np.load(path)
        return ContextModel(z["prior_q"], z["table_q"], z["weights"])
