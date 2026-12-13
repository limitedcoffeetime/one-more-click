"""Deterministic click simulator.

First click: deepest interior point of the ground-truth object (identical for every method).
Later clicks: deepest interior point of the largest remaining error component of *that method's*
current mask; positive if the component is missed object, negative if it is wrongly included.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from .model import LOWRES, PROMPT_SIZE, Sam, scaled_hw, to_prompt_coords

N_CLICKS = 5
_POOL = ThreadPoolExecutor(8)  # OpenCV releases the GIL, so per-method click search runs in parallel
IOU_TARGET = 0.85


def deepest_point(mask: np.ndarray, rng: np.random.Generator | None = None) -> tuple[int, int]:
    """(x, y) of the point farthest from the mask boundary. With rng: random point at >= half that depth."""
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = np.pad(mask[y0:y1, x0:x1].astype(np.uint8), 1)
    dt = cv2.distanceTransform(crop, cv2.DIST_L2, 5)[1:-1, 1:-1]
    if rng is None:
        y, x = np.unravel_index(dt.argmax(), dt.shape)
    else:
        cy, cx = np.nonzero(dt >= 0.5 * dt.max())
        j = rng.integers(len(cy))
        y, x = cy[j], cx[j]
    return int(x + x0), int(y + y0)


def next_click(pred: np.ndarray, gt: np.ndarray, rng=None):
    """Returns (x, y, label, component_mask) or None when the mask is already exact."""
    best = None
    for label, err in ((1, gt & ~pred), (0, pred & ~gt)):
        n, cc, stats, _ = cv2.connectedComponentsWithStats(err.astype(np.uint8), connectivity=8)
        if n > 1:
            k = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
            area = int(stats[k, cv2.CC_STAT_AREA])
            if best is None or area > best[0]:
                best = (area, label, cc == k)
    if best is None:
        return None
    x, y = deepest_point(best[2], rng)
    return x, y, best[1], best[2]


def to_lowres(mask: np.ndarray) -> np.ndarray:
    """Original-resolution bool mask -> 256x256 bool mask in the decoder's low-res frame."""
    h, w = mask.shape
    ih, iw = scaled_hw(h, w, LOWRES)
    small = cv2.resize(mask.astype(np.float32), (iw, ih), interpolation=cv2.INTER_AREA)
    out = np.zeros((LOWRES, LOWRES), dtype=bool)
    out[:ih, :iw] = small > 0.25
    if not out.any():
        out[:ih, :iw] = small >= small.max() - 1e-9
    return out


def valid_lowres(hw: tuple[int, int]) -> np.ndarray:
    ih, iw = scaled_hw(*hw, LOWRES)
    out = np.zeros((LOWRES, LOWRES), dtype=bool)
    out[:ih, :iw] = True
    return out


@torch.inference_mode()
def run_clicks(sam: Sam, embs: torch.Tensor, gt: np.ndarray, n_clicks: int = N_CLICKS, rng=None, record: bool = False,
               ignore: np.ndarray | None = None):
    """Simulate n_clicks on B embeddings of the same image and object.

    Returns ious (B, n_clicks). With record=True also returns, for batch element 0, the list of decoder
    calls: dict(coords, labels, mask_in, out, region) in decoder coordinates, for label generation.
    """
    b = embs.shape[0]
    hw = gt.shape
    dev = embs.device
    gt_t = torch.from_numpy(gt).to(dev)
    gt_area = gt_t.sum()
    keep_t = None if ignore is None else torch.from_numpy(~ignore).to(dev)
    coords = np.zeros((b, n_clicks, 2), dtype=np.float32)
    labels = np.full((b, n_clicks), -1, dtype=np.int32)
    fx, fy = deepest_point(gt, rng)
    coords[:, 0] = (fx, fy)
    labels[:, 0] = 1
    ious = np.zeros((b, n_clicks), dtype=np.float32)
    mask_in = None
    calls = []
    region = gt
    for k in range(n_clicks):
        c = torch.from_numpy(to_prompt_coords(coords[:, : k + 1], hw)).to(dev)
        l = torch.from_numpy(labels[:, : k + 1]).to(dev)
        low, _, idx = sam.step(embs, c, l, mask_in)
        pred_t = sam.upsample(low, hw)[:, 0] > 0
        if keep_t is not None:
            pred_t = pred_t & keep_t
        inter = (pred_t & gt_t).sum((1, 2)).float()
        union = pred_t.sum((1, 2)).float() + gt_area - inter
        ious[:, k] = (inter / union.clamp(min=1)).cpu().numpy()
        if record and region is not None:
            calls.append(
                dict(coords=c[0].cpu().numpy(), labels=l[0].cpu().numpy(),
                     mask_in=None if mask_in is None else mask_in[0].cpu().numpy().astype(np.float16),
                     out=low[0].cpu().numpy().astype(np.float16), region=to_lowres(region), k=k, idx=int(idx[0]))
            )
        if k + 1 < n_clicks:
            pred = pred_t.cpu().numpy()
            if rng is None and b > 4:
                found = list(_POOL.map(lambda m: next_click(m, gt), pred))
            else:
                found = [next_click(pred[i], gt, rng) for i in range(b)]
            for i, nc in enumerate(found):
                if nc is not None:
                    coords[i, k + 1] = nc[:2]
                    labels[i, k + 1] = nc[2]
                    if i == 0:
                        region = nc[3]
                elif i == 0:
                    region = None
        mask_in = low
    if record:
        return ious, calls
    return ious


def noc(ious: np.ndarray, target: float = IOU_TARGET) -> np.ndarray:
    """Clicks needed to reach the target IoU; n_clicks + 1 when never reached."""
    hit = ious >= target
    first = hit.argmax(-1) + 1
    return np.where(hit.any(-1), first, ious.shape[-1] + 1)
