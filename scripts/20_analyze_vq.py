"""Summarise the vector-codebook evaluation -> results/summary_vq.json

Primary numbers come from val2 (fresh held-out images). The same tests on the original val images are stored
under "replication". Differences are control minus method, so positive means clicks saved.
"""
import importlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
an = importlib.import_module("09_analyze")
ROOT = Path(__file__).resolve().parents[1]
TESTS = [  # name, method, control
    ("vq_vs_uniform_scalar", "vq_sens_8", "pca_u32"),
    ("vq_vs_tile_ranking", "vq_sens_8", "mix_ours@32"),
    ("vq_vs_scalar_oracle", "vq_sens_8", "mix_oracle@32"),
    ("vq_vs_sens_scalar", "vq_sens_8", "sens_u32"),
    ("decoder_aware_vs_pca_vq", "vq_sens_8", "vq_pca_8"),
    ("corrections_vs_first_vq", "vq_sens_8", "vq_first_8"),
    ("decoder_aware_vs_pca_scalar", "sens_u32", "pca_u32"),
    ("vector_vs_scalar_pca", "vq_pca_8", "pca_u32"),
    ("ranking_on_vq", "nested_ours", "nested_uniform"),
    ("oracle_on_vq", "nested_oracle", "nested_uniform"),
    ("ranking_vs_random_on_vq", "nested_ours", "nested_random"),
    ("ranked_vq_vs_vq", "nested_ours", "vq_sens_8"),
    ("fp16_vs_vq", "fp16", "vq_sens_8"),
    ("fp16_vs_ranked_vq", "fp16", "nested_ours"),
    ("fp16_vs_vq16kb", "fp16", "vq_sens_4"),
    ("vq16kb_vs_scalar32kb", "vq_sens_4", "pca_u32"),
    ("vq16kb_vs_tile_ranking32kb", "vq_sens_4", "mix_ours@32"),
    ("tile_ranking_vs_uniform_scalar", "mix_ours@32", "pca_u32"),
    ("tile_ranking_vs_first_scalar", "mix_ours@32", "mix_first@32"),
]


def summarise(path):
    d = an.load([path])
    rows, noc = an.table(d)
    col = {n: j for j, n in enumerate(d["names"])}
    res = dict(n_objects=int(len(noc)), n_images=int(len(np.unique(d["img"]))), table=rows, tests={})
    print(f"\n{path}: {len(noc)} objects, {res['n_images']} images")
    for n, r in rows.items():
        print(f"{n:18s} {r['bytes']:8d} B {r['pct_fp16']:7.3f}%  NoC@85 {r['noc']:.3f}  fail {r['fail']:.3f}  mIoU {np.round(r['miou'], 3)}")
    for name, m, c in TESTS:
        diff, lo, hi = an.boot(noc[:, col[c]], noc[:, col[m]], d["img"])
        res["tests"][name] = dict(method=m, control=c, clicks_saved=diff, ci95=[lo, hi])
        print(f"{name:32s} {c} - {m} = {diff:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
    # bytes at which the scalar PCA curve would match the new codec's clicks (log-linear interpolation)
    uni = sorted((rows[n]["bytes"], rows[n]["noc"]) for n in rows if n.startswith("pca_u"))
    vq = sorted((rows[n]["bytes"], rows[n]["noc"]) for n in rows if n.startswith("vq_sens_"))

    def bytes_for(curve, target):
        b, v = np.log([c[0] for c in curve]), np.array([c[1] for c in curve])
        if target < v.min() or target > v.max():
            return None
        return float(np.exp(np.interp(-target, -v, b)))

    res["equal_clicks"] = dict(
        scalar_bytes_matching_vq8=bytes_for(uni, rows["vq_sens_8"]["noc"]),
        vq_bytes_matching_scalar32=bytes_for(vq, rows["pca_u32"]["noc"]),
        vq_bytes_matching_tile_ranking32=bytes_for(vq, rows["mix_ours@32"]["noc"]))
    print("equal clicks:", res["equal_clicks"])
    return res


def main():
    res = summarise(ROOT / "results" / "val2_vq.npz")
    rep = ROOT / "results" / "val_vq.npz"
    if rep.exists():
        r = summarise(rep)
        res["replication"] = dict(n_objects=r["n_objects"], n_images=r["n_images"], table=r["table"], tests=r["tests"])
        # both held-out COCO sets together, for the small effects
        a, b = an.load([ROOT / "results" / "val2_vq.npz"]), an.load([rep])
        noc = np.concatenate([an.clicks.noc(a["ious"]), an.clicks.noc(b["ious"])])
        img = np.concatenate([a["img"], b["img"] + 10**6])
        col = {n: j for j, n in enumerate(a["names"])}
        res["pooled"] = dict(n_objects=int(len(noc)), tests={})
        for name, m, c in TESTS:
            diff, lo, hi = an.boot(noc[:, col[c]], noc[:, col[m]], img)
            res["pooled"]["tests"][name] = dict(method=m, control=c, clicks_saved=diff, ci95=[lo, hi])
        print("pooled corrections_vs_first_vq", res["pooled"]["tests"]["corrections_vs_first_vq"])
    res["transfer"] = {}
    for name in ("grabcut", "berkeley", "davis"):
        p = ROOT / "results" / f"{name}_vq.npz"
        if p.exists():
            r = summarise(p)
            res["transfer"][name] = dict(n_objects=r["n_objects"], table=r["table"], tests=r["tests"])
    cb = ROOT / "results" / "coded_bytes.json"
    if cb.exists():  # real bytes after lossless packing (clicks are unchanged by it)
        res["packed"] = json.load(open(cb))
    json.dump(res, open(ROOT / "results" / "summary_vq.json", "w"), indent=1)


if __name__ == "__main__":
    main()
