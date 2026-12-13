"""COCO sampling: fixed-seed image and object selection, image download, mask decoding."""
from __future__ import annotations

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
COCO = ROOT / "data" / "coco"
SEED = 0
MIN_AREA = 1024  # px at original resolution; smaller objects cannot be clicked reliably
MAX_OBJ = 2


def _eligible(ann) -> bool:
    return ann.get("iscrowd", 0) == 0 and ann["area"] >= MIN_AREA and isinstance(ann["segmentation"], list)


def build_split(split: str, n_images: int, seed: int = SEED) -> list[dict]:
    """Pick n_images with at least one eligible object and up to MAX_OBJ objects each, deterministically."""
    src = json.load(open(COCO / "annotations" / f"instances_{split}2017.json"))
    by_img: dict[int, list] = {}
    for a in src["annotations"]:
        if _eligible(a):
            by_img.setdefault(a["image_id"], []).append(a)
    info = {im["id"]: im for im in src["images"]}
    rng = np.random.default_rng(seed)
    ids = sorted(by_img)
    ids = [ids[i] for i in rng.permutation(len(ids))[:n_images]]
    out = []
    for iid in ids:
        anns = sorted(by_img[iid], key=lambda a: a["id"])
        pick = rng.permutation(len(anns))[:MAX_OBJ]
        im = info[iid]
        out.append(
            {
                "image_id": iid,
                "file_name": im["file_name"],
                "height": im["height"],
                "width": im["width"],
                "split": split,
                "objects": [
                    {"ann_id": anns[i]["id"], "segmentation": anns[i]["segmentation"], "area": anns[i]["area"],
                     "category_id": anns[i]["category_id"]}
                    for i in sorted(pick)
                ],
            }
        )
    return out


def download_images(records: list[dict], workers: int = 16) -> None:
    def get(r):
        dst = COCO / "images" / r["file_name"]
        if dst.exists() and dst.stat().st_size > 0:
            return
        url = f"http://images.cocodataset.org/{r['split']}2017/{r['file_name']}"
        for attempt in range(4):
            try:
                urllib.request.urlretrieve(url, dst)
                return
            except Exception:
                if attempt == 3:
                    raise

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(get, records))


def load_image(rec: dict) -> np.ndarray:
    from PIL import Image

    path = ROOT / rec["image_path"] if "image_path" in rec else COCO / "images" / rec["file_name"]
    return np.asarray(Image.open(path).convert("RGB"))


def _mask_file(obj: dict) -> np.ndarray:
    import cv2

    m = cv2.imread(str(ROOT / obj["mask_path"]), cv2.IMREAD_UNCHANGED)
    return m.max(-1) if m.ndim == 3 else m


def object_mask(rec: dict, obj: dict) -> np.ndarray:
    if "mask_path" in obj:  # transfer sets: GrabCut marks an uncertain boundary band with 128
        m = _mask_file(obj)
        return m > 128 if obj.get("boundary_band") else m > 0
    from pycocotools import mask as mu

    rles = mu.frPyObjects(obj["segmentation"], rec["height"], rec["width"])
    return mu.decode(mu.merge(rles)).astype(bool)


def object_ignore(rec: dict, obj: dict):
    """Pixels excluded from scoring (GrabCut's boundary band), or None."""
    if obj.get("boundary_band"):
        return _mask_file(obj) == 128
    return None


def load_split(name: str) -> list[dict]:
    return json.load(open(ROOT / "data" / f"{name}.json"))
