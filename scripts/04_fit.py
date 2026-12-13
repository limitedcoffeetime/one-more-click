"""Fit ridge rankers from tile labels.

Names: {codec}_{target}_{featset}
  codec   pca (main experiment) | raw (proposal's 2/4-bit codec)
  target  corr  = error reduction on correction calls (clicks 2-4)  -> our method
          first = error reduction on the first-click call           -> first-mask control
  featset stats | full | sem   (see omc.rank.design)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omc import rank

ROOT = Path(__file__).resolve().parents[1]


def main():
    rows, feats, sems = [], {}, {}
    for p in sorted((ROOT / "data").glob("labels_*.npz")):
        z = np.load(p)
        rows.append(z["rows"])
        for i, f, s in zip(z["feat_idx"], z["feats"], z["sems"]):
            feats[int(i)], sems[int(i)] = f, s
    rows = np.concatenate(rows)
    kind, img, k, tile = (rows[:, j].astype(int) for j in (0, 1, 3, 4))
    gain = rows[:, 5] - rows[:, 6]
    F = np.stack([feats[i][t] for i, t in zip(img, tile)])
    S = np.stack([sems[i][t] for i, t in zip(img, tile)])
    print(len(rows), "rows from", len(set(img)), "images")
    models, report = {}, {}
    for ci, cname in enumerate(("pca", "raw")):
        for target, tsel in (("first", k == 0), ("corr", k >= 1)):
            sel = (kind == ci) & tsel
            y = gain[sel]
            print(f"{cname}_{target}: n {sel.sum()}  err lo {rows[sel, 5].mean():.4f} hi {rows[sel, 6].mean():.4f}"
                  f"  mean gain {y.mean():.5f}  frac>0 {(y > 0).mean():.3f}")
            for featset in rank.FEATSETS:
                x = rank.design(F[sel], S[sel], featset)
                mu, sd = x.mean(0), x.std(0) + 1e-9
                xs = (x - mu) / sd
                best = None
                for alpha in (10.0, 100.0, 1000.0, 10000.0, 100000.0):
                    r2, rho = [], []
                    for tr, te in GroupKFold(5).split(xs, y, img[sel]):
                        m = Ridge(alpha=alpha).fit(xs[tr], y[tr])
                        pr = m.predict(xs[te])
                        r2.append(1 - ((pr - y[te]) ** 2).sum() / ((y[te] - y[tr].mean()) ** 2).sum())
                        # ranking quality where it is used: per image, do high-scored tiles carry the gain?
                        rho.append(spearmanr(pr, y[te]).statistic)
                    if best is None or np.mean(r2) > best[0]:
                        best = (float(np.mean(r2)), alpha, float(np.mean(rho)))
                m = Ridge(alpha=best[1]).fit(xs, y)
                name = f"{cname}_{target}_{featset}"
                models[name] = dict(mu=mu, sd=sd, w=m.coef_, b=np.array(m.intercept_))
                report[name] = dict(cv_r2=best[0], alpha=best[1], cv_spearman=best[2], n=int(sel.sum()))
                print(f"   {name}: alpha {best[1]:g}  CV R2 {best[0]:.4f}  spearman {best[2]:.4f}")
    np.savez(ROOT / "data" / "rankers.npz", **{f"{n}__{p}": v for n, d in models.items() for p, v in d.items()})
    json.dump(report, open(ROOT / "results" / "fit_report.json", "w"), indent=1)


if __name__ == "__main__":
    main()
