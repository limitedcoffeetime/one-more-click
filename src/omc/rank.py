"""Tile rankers. Every score uses only information available when the image is first encoded."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import codec

N_STATS = len(codec.FEATURE_NAMES)
FEATSETS = ("stats", "full", "sem")


def design(feats: np.ndarray, sems: np.ndarray, featset: str) -> np.ndarray:
    """stats: embedding statistics (raw + log).  full: + tile position / padding fraction.  sem: + PCA summary."""
    stats = feats[..., :N_STATS]
    x = [stats, np.log(np.abs(stats) + 1e-6)]
    if featset in ("full", "sem"):
        x.append(feats[..., N_STATS:])
    if featset == "sem":
        x.append(sems)
    return np.concatenate(x, -1)


class Rankers:
    def __init__(self, path: Path):
        z = np.load(path)
        self.m = {}
        for key in z.files:
            name, part = key.split("__")
            self.m.setdefault(name, {})[part] = z[key]

    def score(self, name: str, feats: np.ndarray, sems: np.ndarray) -> np.ndarray:
        m = self.m[name]
        featset = name.split("_")[-1]
        x = (design(feats, sems, featset) - m["mu"]) / m["sd"]
        return x @ m["w"] + m["b"]


def top_flags(score: np.ndarray, n: int) -> np.ndarray:
    f = np.zeros(codec.N_TILES, dtype=bool)
    if n > 0:
        f[np.argsort(-score, kind="stable")[:n]] = True
    return f
