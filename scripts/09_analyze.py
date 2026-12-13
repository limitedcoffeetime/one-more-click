"""Summarise click evaluations.

--tune : pick the ranker feature set and the strongest control on the tuning images -> results/tuning.json
default: held-out table, paired image-level bootstrap at the primary budget     -> results/summary.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omc import clicks, codec, rank

ROOT = Path(__file__).resolve().parents[1]
P = 32  # primary budget (uniform-PCA-k32 bytes)


def load(paths):
    zs = [np.load(p) for p in paths]
    off, imgs = 0, []
    for z in zs:  # keep image ids unique across files
        imgs.append(z["obj_img"] + off)
        off += 100000
    return dict(names=list(zs[0]["names"]), bytes=zs[0]["bytes"], ious=np.concatenate([z["ious"] for z in zs]),
                resp=np.concatenate([z["resp"] for z in zs]), resp_names=list(zs[0]["resp_names"]),
                img=np.concatenate(imgs))


def boot(noc_a, noc_b, img, n=10000, seed=0):
    """Paired bootstrap over whole images of mean(noc_a - noc_b). Returns mean, lo, hi."""
    rng = np.random.default_rng(seed)
    ids, inv = np.unique(img, return_inverse=True)
    d_sum = np.bincount(inv, weights=noc_a - noc_b)
    cnt = np.bincount(inv)
    draws = rng.integers(0, len(ids), (n, len(ids)))
    stat = d_sum[draws].sum(1) / cnt[draws].sum(1)
    return float((noc_a - noc_b).mean()), float(np.percentile(stat, 2.5)), float(np.percentile(stat, 97.5))


def table(d):
    noc = clicks.noc(d["ious"])
    rows = {}
    for j, n in enumerate(d["names"]):
        rows[n] = dict(bytes=int(d["bytes"][j]), pct_fp16=round(100 * d["bytes"][j] / codec.FP16_BYTES, 3),
                       noc=float(noc[:, j].mean()), fail=float((noc[:, j] > 5).mean()),
                       miou=[float(x) for x in d["ious"][:, j].mean(0)],
                       success=[float((noc[:, j] <= k).mean()) for k in range(1, 6)])
    return rows, noc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    d = load(a.files)
    rows, noc = table(d)
    col = {n: j for j, n in enumerate(d["names"])}
    print(f"{len(noc)} objects, {len(np.unique(d['img']))} images")
    for n, r in rows.items():
        print(f"{n:22s} {r['pct_fp16']:7.3f}%  NoC@85 {r['noc']:.3f}  fail {r['fail']:.3f}  mIoU {np.round(r['miou'], 3)}")
    if a.tune:
        fs = min(rank.FEATSETS, key=lambda f: (round(rows[f"mix_corr_{f}@{P}"]["noc"], 4), rank.FEATSETS.index(f)))
        controls = [f"pca_u{P}", f"pca4_u{P // 2}", f"mix_recon@{P}", f"mix_first_{fs}@{P}", f"mix_prior@{P}"]
        strongest = min(controls, key=lambda n: rows[n]["noc"])
        raw_controls = ["raw_u3", "rawmix_recon", f"rawmix_first_{fs}"]
        raw_strongest = min(raw_controls, key=lambda n: rows[n]["noc"])
        out = dict(featset=fs, strongest_control=strongest.replace(f"first_{fs}", "first"),
                   raw_strongest_control=raw_strongest.replace(f"first_{fs}", "first"),
                   tuning_noc={n: rows[n]["noc"] for n in rows})
        json.dump(out, open(ROOT / "results" / "tuning.json", "w"), indent=1)
        print("featset:", fs, "| strongest control:", out["strongest_control"], "| raw arm:", out["raw_strongest_control"])
        return
    tune = json.load(open(ROOT / "results" / "tuning.json"))
    res = dict(n_objects=int(len(noc)), n_images=int(len(np.unique(d["img"]))), table=rows, tuning=tune, tests={})

    def test(name, ours, ctrl):
        m, lo, hi = boot(noc[:, col[ctrl]], noc[:, col[ours]], d["img"])
        res["tests"][name] = dict(ours=ours, control=ctrl, clicks_saved=m, ci95=[lo, hi])
        print(f"{name}: {ctrl} - {ours} = {m:+.3f} clicks  95% CI [{lo:+.3f}, {hi:+.3f}]")

    if f"mix_ours@{P}" in col:
        test("primary_vs_strongest_control", f"mix_ours@{P}", tune["strongest_control"])
        for c in (f"pca_u{P}", f"mix_recon@{P}", f"mix_first@{P}", f"mix_prior@{P}", f"mix_random@{P}"):
            test(f"ours_vs_{c}", f"mix_ours@{P}", c)
        test("oracle_vs_uniform", f"mix_oracle@{P}", f"pca_u{P}")
        test("oracle_vs_ours", f"mix_oracle@{P}", f"mix_ours@{P}")
        if f"mix_ours_stats@{P}" in col:
            test("ours_vs_ours_stats", f"mix_ours@{P}", f"mix_ours_stats@{P}")
    if "rawmix_ours" in col:
        test("prereg_20pct_vs_strongest_control", "rawmix_ours", tune["raw_strongest_control"])
        test("prereg_headroom_fp16_vs_raw_u2", "fp16", "raw_u2")
        test("fp16_vs_ours_primary", "fp16", f"mix_ours@{P}")
        for ku in (20, 24, 32, 40, 48):
            test(f"budget{ku}_ours_vs_uniform", f"mix_ours@{ku}", f"pca_u{ku}")
            test(f"budget{ku}_oracle_vs_uniform", f"mix_oracle@{ku}", f"pca_u{ku}")
    # identical-history response error (mean over objects and correction calls 2-5)
    r = d["resp"]
    res["response_error"] = {n: dict(first=float(np.nanmean(r[:, j, 0])), corrections=float(np.nanmean(r[:, j, 1:])))
                             for j, n in enumerate(d["resp_names"])}
    for n, v in res["response_error"].items():
        print(f"resp {n:22s} first {v['first']:.4f}  corrections {v['corrections']:.4f}")
    json.dump(res, open(a.out or ROOT / "results" / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
