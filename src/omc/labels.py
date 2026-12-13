"""Tile labels: how much does promoting one tile from 2 to 4 bits restore the decoder's response?

For each recorded full-precision decoder call we replay the call (same prompts, same incoming mask
logits) on compressed embeddings that differ only in one tile's precision, and compare the resulting
mask probabilities with the full-precision ones. The error is the mean absolute probability difference
inside the clicked error region and outside it, weighted equally.
"""
from __future__ import annotations

import numpy as np
import torch

from . import clicks, codec
from .model import Sam


@torch.inference_mode()
def replay_error(sam: Sam, embs: torch.Tensor, call: dict, valid: torch.Tensor) -> torch.Tensor:
    """Response error of each embedding in embs (B,...) for one recorded call. Returns (B,)."""
    b = embs.shape[0]
    dev = embs.device
    c = torch.from_numpy(call["coords"]).to(dev)[None].expand(b, -1, -1)
    l = torch.from_numpy(call["labels"]).to(dev)[None].expand(b, -1)
    m = None
    if call["mask_in"] is not None:
        m = torch.from_numpy(call["mask_in"].astype(np.float32)).to(dev)[None].expand(b, -1, -1, -1)
    masks, _ = sam.decode(embs, c, l, m)
    p = torch.sigmoid(masks[:, call["idx"]])
    ref = torch.sigmoid(torch.from_numpy(call["out"].astype(np.float32)).to(dev))[0]
    err = (p - ref).abs()
    region = torch.from_numpy(call["region"]).to(dev) & valid
    outside = valid & ~region
    e_in = (err * region).sum((1, 2)) / region.sum().clamp(min=1)
    e_out = (err * outside).sum((1, 2)) / outside.sum().clamp(min=1)
    return 0.5 * e_in + 0.5 * e_out


@torch.inference_mode()
def tile_gains(sam: Sam, q_lo: torch.Tensor, q_hi: torch.Tensor, call: dict, valid: torch.Tensor,
               tiles: np.ndarray, bg: np.ndarray, chunk: int = 64):
    """For each tile in `tiles`: error with the tile at low bits and at high bits, others fixed at `bg`."""
    t = len(tiles)
    flags = np.repeat(bg[None], 2 * t, 0)
    flags[np.arange(t), tiles] = False
    flags[t + np.arange(t), tiles] = True
    out = []
    for s in range(0, 2 * t, chunk):
        f = torch.from_numpy(flags[s : s + chunk]).to(q_lo.device)
        out.append(replay_error(sam, codec.mix(q_lo, q_hi, f), call, valid))
    e = torch.cat(out).cpu().numpy()
    return e[:t], e[t:]


def record_trajectory(sam: Sam, emb: torch.Tensor, gt: np.ndarray, n_calls: int = 4):
    """Full-precision trajectory: first click plus up to n_calls - 1 corrections."""
    _, calls = clicks.run_clicks(sam, emb[None], gt, n_clicks=n_calls, record=True)
    return calls
