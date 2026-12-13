"""Poster figures from results/summary.json, results/summary_vq.json and results/latency.json."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, GRAY = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#9a9a9a")
plt.rcParams.update({
    "font.family": "Helvetica Neue", "font.size": 13, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 15, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 220, "pdf.fonttype": 42,
})
S = json.load(open(ROOT / "results" / "summary.json"))
T = S["table"]
P = 32
VQ_PATH = ROOT / "results" / "summary_vq.json"
V = json.load(open(VQ_PATH)) if VQ_PATH.exists() else None


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def fig_rate(band=True, name="rate_clicks", figsize=(7.2, 4.9)):
    """Clicks to 85% IoU against stored bytes on the original 500 val images."""
    fig, ax = plt.subplots(figsize=figsize)
    fp = T["fp16"]["noc"]
    FP = T["fp16"]["bytes"]
    if band:
        ax.axvspan(18.2, 22, color=YELLOW, alpha=0.2, lw=0)
        ax.text(20, 3.5, "proposed\n20% budget", ha="center", va="bottom", color=MUTED, fontsize=11.5, linespacing=1.1)
    ax.axhline(fp, color=GRAY, lw=1.5, ls=(0, (4, 3)))
    ax.text(3.4, fp - 0.04, f"FP16 cache, {fp:.2f} clicks", color=MUTED, va="top", fontsize=12)
    raw = [f"raw_u{b}" for b in (1, 2, 3, 4)]
    ax.plot([T[n]["pct_fp16"] for n in raw], [T[n]["noc"] for n in raw], "-o", color=GRAY, lw=2, ms=8, label="Scalar quantization, 1-4 bits")
    for n, b in zip(raw, (1, 2, 3, 4)):
        ax.annotate(f"{b}-bit", (T[n]["pct_fp16"], T[n]["noc"]), textcoords="offset points", xytext=({3: -8, 4: 10}.get(b, 0), 9),
                    ha="center", color=MUTED, fontsize=11)
    R, PK = V["replication"]["table"], V["packed"]["val"]
    for prefix, color, label, lw in (("pca_u", ORANGE, "PCA, 2-bit scalar codes", 2), ("vq_sens_", BLUE, "Decoder-aware vector codebooks", 2.6)):
        ns = sorted([n for n in R if n.startswith(prefix) and n in PK], key=lambda n: R[n]["bytes"])
        if band:  # sizes before lossless packing; left out of the LaTeX poster figure
            ax.plot([R[n]["pct_fp16"] for n in ns], [R[n]["noc"] for n in ns], color=color, lw=1.3, ls=(0, (1, 2)), alpha=0.8)
        ax.plot([100 * PK[n]["mean"] / FP for n in ns], [R[n]["noc"] for n in ns], "-o", color=color, lw=lw, ms=8, label=label)
    o = R["vq_sens_8"]
    x = 100 * PK["vq_sens_8"]["mean"] / FP
    ax.annotate(f"{FP / PK['vq_sens_8']['mean']:.0f}× smaller", (x, o["noc"]), textcoords="offset points", xytext=(-8, -30), ha="right",
                color=INK, fontsize=12, arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
    if band:
        ax.text(2.45, 3.33, "dotted: before\nlossless packing", color=MUTED, fontsize=10.5, ha="left", va="bottom", linespacing=1.1)
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.2, 0.4, 0.8, 1.6, 3.1, 6.3, 12.5, 25])
    ax.set_xticklabels(["0.1%", "0.2%", "0.4%", "0.8%", "1.6%", "3.1%", "6.3%", "12.5%", "25%"])
    ax.minorticks_off()
    ax.set_ylim(2.9, 5.05)
    ax.set_xlabel("Stored bytes per image, as a share of the FP16 embedding (log scale)")
    ax.set_ylabel("Clicks to reach 85% IoU (lower is better)")
    ax.legend(loc="upper right", fontsize=11.5, bbox_to_anchor=(0.9, 1.01), handlelength=1.6)
    save(fig, name)


def fig_rate_plain():
    """The same figure for the LaTeX poster, without the proposal's budget band."""
    fig_rate(band=False, name="rate_clicks_plain", figsize=(7.6, 4.6))


def dots(order, table, name, xlim, figsize, bold=()):
    """Dot plot of clicks per cache (the axis does not start at zero)."""
    order = [o for o in order if o[0] in table]
    fig, ax = plt.subplots(figsize=figsize)
    fp = table["fp16"]["noc"]
    ax.axvline(fp, color=GRAY, lw=1.5, ls=(0, (4, 3)))
    ax.text(fp + 0.015, -0.72, f"FP16 cache {fp:.2f}", color=MUTED, va="center", fontsize=12)
    for i, (n, label, color) in enumerate(order):
        v = table[n]["noc"]
        ax.plot([fp, v], [i, i], color=GRID, lw=3, solid_capstyle="round", zorder=1)
        ax.plot(v, i, "o", color=color, ms=11, zorder=2)
        ax.text(v + 0.04, i, f"{v:.2f}", va="center", color=INK, fontsize=12, fontweight="bold" if n in bold else "normal")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([l for _, l, _ in order], color=INK, fontsize=12)
    for lab, (n, _, _) in zip(ax.get_yticklabels(), order):
        lab.set_fontweight("bold" if n in bold else "normal")
    ax.set_ylim(len(order) - 0.5, -1.1)
    ax.set_xlim(*xlim)
    ax.set_xlabel("Clicks to reach 85% IoU (lower is better)")
    ax.grid(axis="y", visible=False)
    save(fig, name)


def fig_bars():
    """Original val images: every tile ranking at identical bytes (scalar PCA cache)."""
    dots([(f"mix_random@{P}", "Random tiles", GRAY), (f"pca_u{P}", "Uniform (no ranking)", ORANGE),
          (f"mix_prior@{P}", "Center / padding prior", GRAY), (f"mix_recon@{P}", "Reconstruction error", GRAY),
          (f"mix_first@{P}", "First-mask regressor", GRAY), (f"mix_ours@{P}", "Correction regressor", AQUA),
          (f"mix_oracle@{P}", "Knows the object", GRAY)], T, "primary_bars", (3.0, 4.2), (5.9, 3.5), bold=(f"mix_ours@{P}",))


def fig_vq_bars():
    """Fresh val images: what each ingredient of the codec buys at 32 KB."""
    dots([("pca_u32", "PCA, 2-bit scalar codes", ORANGE), ("mix_ours@32", "PCA scalar + learned tile ranking", AQUA),
          ("mix_oracle@32", "PCA scalar + object-aware tiles", GRAY), ("sens_u32", "Decoder-aware basis, scalar codes", GRAY),
          ("vq_pca_8", "PCA, vector codebooks", GRAY), ("vq_sens_8", "Decoder-aware vector codebooks", BLUE),
          ("vq_first_8", "… sensitivity from first clicks", GRAY), ("nested_ours", "… + learned tile ranking", GRAY)],
         V["table"], "vq_bars", (2.9, 4.05), (6.6, 3.9), bold=("vq_sens_8",))


def fig_success(tiles=True, name="success_per_click"):
    """Fresh val images: share of objects finished after each click."""
    t = V["table"]
    fig, ax = plt.subplots(figsize=(4.7, 3.5) if tiles else (4.7, 3.15))
    for n, label, color, ls in (("fp16", "FP16", GRAY, (0, (4, 3))), ("vq_sens_8", "Ours" if not tiles else "Decoder-aware VQ", BLUE, "-"),
                                ("mix_ours@32", "PCA + tile ranking", AQUA, "-"), ("pca_u32", "PCA, scalar", ORANGE, "-")):
        if n.startswith("mix") and not tiles:
            continue
        ax.plot(range(1, 6), [100 * x for x in t[n]["success"]], marker="o", color=color, lw=2, ms=8, ls=ls, label=label)
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("Clicks")
    ax.set_ylabel("Objects that reached 85% IoU (%)")
    ax.legend(loc="lower right", fontsize=11 if tiles else 12.5)
    save(fig, name)


def fig_success_plain():
    """The same figure for the LaTeX poster: three curves, larger type."""
    fig_success(tiles=False, name="success_plain")


def fig_latency():
    L = json.load(open(ROOT / "results" / "latency.json"))
    t = L["timings"]
    items = [("Re-run encoder\non the JPEG", t["encode_jpeg"]["median_ms"], GRAY), ("Load FP16\ncache", t["load_fp16"]["median_ms"], ORANGE),
             ("Reopen our\ncache", t["reopen_ours"]["median_ms"], BLUE)]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.barh(range(len(items)), [v for _, v, _ in items], color=[c for _, _, c in items], height=0.55)
    for i, (_, v, _) in enumerate(items):
        ax.text(v, i, f"  {v:.1f} ms", va="center", color=INK, fontsize=14)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels([l for l, _, _ in items], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, max(v for _, v, _ in items) * 1.25)
    ax.set_xlabel(f"Median time to have the embedding ready (ms, CPU, {L['threads']} threads)")
    ax.grid(axis="y", visible=False)
    save(fig, "latency")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    for f in (fig_rate, fig_rate_plain, fig_bars, fig_vq_bars, fig_success, fig_success_plain, fig_latency):
        try:
            f()
            print("ok", f.__name__)
        except Exception as ex:  # a missing input should not block the other figures
            print("skip", f.__name__, repr(ex))
