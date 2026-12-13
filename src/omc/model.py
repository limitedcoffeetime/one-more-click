"""Frozen EfficientViT-SAM-L0 wrapper with a decoder that is batched over image embeddings.

The stock SAM decoder assumes one embedding and many prompts. Here every batch element has its
own (possibly compressed) embedding, its own click history and its own incoming mask logits.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party" / "efficientvit"))

CKPT = ROOT / "data" / "ckpt" / "efficientvit_sam_l0.pt"
ENC_SIZE = 512      # encoder input side
PROMPT_SIZE = 1024  # coordinate frame of the prompt encoder
LOWRES = 256        # decoder mask side
EMB_C, EMB_HW = 256, 64

_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def scaled_hw(h: int, w: int, long_side: int) -> tuple[int, int]:
    s = long_side / max(h, w)
    return int(h * s + 0.5), int(w * s + 0.5)


class Sam:
    def __init__(self, device: str | None = None):
        name = "efficientvit.models.nn.triton_rms_norm"
        if name not in sys.modules:  # needs triton, a Linux-only GPU compiler that SAM never uses
            import types

            fake = types.ModuleType(name)
            fake.TritonRMSNorm2dFunc = None
            fake.__all__ = ["TritonRMSNorm2dFunc"]
            sys.modules[name] = fake
        from efficientvit.sam_model_zoo import create_efficientvit_sam_model

        self.device = device or pick_device()
        self.model = create_efficientvit_sam_model("efficientvit-sam-l0", True, str(CKPT)).eval().to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.pe = self.model.prompt_encoder
        self.md = self.model.mask_decoder
        self.dense_pe = self.pe.get_dense_pe()

    # ---------------------------------------------------------------- encoder
    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """HxWx3 uint8 RGB -> 1x3x512x512 float tensor (resize long side, normalize, pad corner)."""
        from PIL import Image

        h, w = image.shape[:2]
        nh, nw = scaled_hw(h, w, ENC_SIZE)
        if (nh, nw) != (h, w):
            image = np.asarray(Image.fromarray(image).resize((nw, nh), Image.BILINEAR))
        x = (image.astype(np.float32) - _MEAN) / _STD
        out = np.zeros((3, ENC_SIZE, ENC_SIZE), dtype=np.float32)
        out[:, :nh, :nw] = x.transpose(2, 0, 1)
        return torch.from_numpy(out)[None]

    @torch.inference_mode()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return self.model.image_encoder(images.to(self.device))

    # ---------------------------------------------------------------- decoder
    @torch.inference_mode()
    def decode(self, emb, coords, labels, mask_in=None):
        """emb Bx256x64x64, coords BxNx2 (1024 frame, xy), labels BxN in {1,0,-1}, mask_in Bx1x256x256 logits.

        Returns low-res logits Bx4x256x256 (index 0 = single-mask token) and predicted IoU Bx4.
        """
        b = emb.shape[0]
        sparse, dense = self.pe(points=(coords, labels), boxes=None, masks=mask_in)
        if dense.shape[0] != b:
            dense = dense.expand(b, -1, -1, -1)
        md = self.md
        out_tok = torch.cat([md.iou_token.weight, md.mask_tokens.weight], 0)[None].expand(b, -1, -1)
        tokens = torch.cat((out_tok, sparse), 1)
        src = emb + dense
        pos = self.dense_pe.expand(b, -1, -1, -1)
        hs, src = md.transformer(src, pos, tokens)
        iou_tok = hs[:, 0, :]
        mask_tok = hs[:, 1 : 1 + md.num_mask_tokens, :]
        src = src.transpose(1, 2).reshape(b, EMB_C, EMB_HW, EMB_HW)
        up = md.output_upscaling(src)
        hyper = torch.stack([md.output_hypernetworks_mlps[i](mask_tok[:, i, :]) for i in range(md.num_mask_tokens)], 1)
        bb, c, h, w = up.shape
        masks = (hyper @ up.reshape(bb, c, h * w)).reshape(bb, -1, h, w)
        return masks, md.iou_prediction_head(iou_tok)

    @torch.inference_mode()
    def step(self, emb, coords, labels, mask_in=None):
        """One interaction step. First click (mask_in None): best of 3 by predicted IoU. Later: single mask."""
        masks, iou = self.decode(emb, coords, labels, mask_in)
        if mask_in is None:
            idx = iou[:, 1:].argmax(1) + 1
        else:
            idx = torch.zeros(emb.shape[0], dtype=torch.long, device=emb.device)
        ar = torch.arange(emb.shape[0], device=emb.device)
        return masks[ar, idx][:, None], iou[ar, idx], idx

    @torch.inference_mode()
    def upsample(self, low_res: torch.Tensor, orig_hw: tuple[int, int]) -> torch.Tensor:
        """Bx1x256x256 logits -> Bx1xHxW logits at original resolution (official two-step resize)."""
        ih, iw = scaled_hw(*orig_hw, PROMPT_SIZE)
        m = F.interpolate(low_res, (PROMPT_SIZE, PROMPT_SIZE), mode="bilinear", align_corners=False)
        m = m[..., :ih, :iw]
        return F.interpolate(m, orig_hw, mode="bilinear", align_corners=False)


def to_prompt_coords(xy: np.ndarray, orig_hw: tuple[int, int]) -> np.ndarray:
    """Original-pixel xy -> 1024 prompt frame."""
    h, w = orig_hw
    ih, iw = scaled_hw(h, w, PROMPT_SIZE)
    out = np.asarray(xy, dtype=np.float32).copy()
    out[..., 0] *= iw / w
    out[..., 1] *= ih / h
    return out
