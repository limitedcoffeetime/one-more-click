"""Build report/report.tex and report/report.pdf (NeurIPS 2026 style) with tectonic.

Every number in the report is read from results/*.json, so the text cannot drift from the experiments.
usage: uv run python report/build_report.py
"""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
R = ROOT / "results"
S = json.load(open(R / "summary.json"))
L = json.load(open(R / "latency.json"))
V = json.load(open(R / "summary_vq.json"))
LV = json.load(open(R / "latency_vq.json"))
F = json.load(open(R / "summary_filter.json"))
C = json.load(open(R / "summary_click_filter.json"))
T, X = S["table"], S["tests"]
VT, VX = V["table"], V["tests"]
FT, FX, CT, CX = F["table"], F["tests"], C["table"], C["tests"]
TR, POOL = V["transfer"], V["pooled"]["tests"]
REP = V["replication"]
PK, PK1 = V["packed"]["val2"], V["packed"]["val"]
FP16 = T["fp16"]["bytes"]
t, tv = L["timings"], LV["timings"]
LAYOUTS = {2: [6, 26], 4: [3, 5, 8, 16], 6: [2, 3, 5, 8, 14, 32], 8: [2, 2, 2, 4, 6, 8, 16, 24],
           12: [1, 1, 2, 2, 2, 4, 4, 6, 8, 10, 12, 12], 16: [1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 6, 6, 8, 10, 10]}


def ci(test, flip=False):
    d, (lo, hi) = test["clicks_saved"], test["ci95"]
    if flip:
        d, lo, hi = -d, -hi, -lo
    return f"${d:+.2f}$ {{\\small$[{lo:+.2f},\\,{hi:+.2f}]$}}"


def cit(test, flip=False):
    """Same, for running text: +0.64 [+0.55, +0.74]."""
    d, (lo, hi) = test["clicks_saved"], test["ci95"]
    if flip:
        d, lo, hi = -d, -hi, -lo
    return f"${d:+.2f}$~$[{lo:+.2f},\\,{hi:+.2f}]$"


def num(x):
    return f"${x:+.2f}$"


def kb(name, pk=PK):
    v = pk[name]["mean"] / 1024
    return f"{v:.0f}" if v >= 10 else f"{v:.1f}"


def ratio(name):
    return f"{FP16 / PK[name]['mean']:.0f}"


# ---------------------------------------------------------------- tables
# basis x quantizer at equal bytes (second held-out set, no filter)
grid_rows = ""
for label, n, test, flip in (
        ("FP16 (uncompressed)", "fp16", "fp16_vs_vq", True),
        ("PCA + scalar codes (baseline)", "pca_u32", "vq_vs_uniform_scalar", False),
        ("Decoder-aware + scalar codes", "sens_u32", "vq_vs_sens_scalar", False),
        ("PCA + vector codebooks", "vq_pca_8", "decoder_aware_vs_pca_vq", False),
        ("\\textbf{Decoder-aware + vector codebooks (ours)}", "vq_sens_8", None, False)):
    size = "2,048" if n == "fp16" else kb(n) if n in PK else "--"
    grid_rows += f"{label} & {size} & {VT[n]['noc']:.2f} & {100 * VT[n]['success'][0]:.0f} & {ci(VX[test], flip) if test else '--'} \\\\\n"

filt_rows = f"FP16 (uncompressed) & 2,048 & 1$\\times$ & & {CT['fp16']['noc']:.2f} & -- \\\\\n\\midrule\n"
for c in ("vq_sens_8", "vq_sens_4", "vq_sens_2"):
    w = "0.2M" if C["reported"][c] == "restorer" else "1.4M"
    filt_rows += (f"Ours, {len(LAYOUTS[int(c[-1])])} bytes/position, {w} filter & {kb(c)} & {ratio(c)}$\\times$ & {CT[c]['noc']:.2f} & "
                  f"\\textbf{{{CT[c + '+' + C['reported'][c]]['noc']:.2f}}} & {ci(CX['cost:' + c])} \\\\\n")
filt_rows += (f"\\midrule\nPCA, 2-bit scalar codes & {kb('pca_u32')} & {FP16 / PK['pca_u32']['mean']:.0f}$\\times$ & {CT['pca_u32']['noc']:.2f} & & "
              f"{num(CT['pca_u32']['noc'] - CT['fp16']['noc'])} \\\\\n")

tr_rows = ""
for name, label in (("grabcut", "GrabCut"), ("berkeley", "Berkeley"), ("davis", "DAVIS")):
    t_ = TR[name]["table"]
    tr_rows += (f"{label} & {TR[name]['n_objects']} & {t_['fp16']['noc']:.2f} & {t_['pca_u32']['noc']:.2f} & \\textbf{{{t_['vq_sens_8']['noc']:.2f}}} & "
                f"{ci(TR[name]['tests']['vq_vs_uniform_scalar'])} & {ci(TR[name]['tests']['fp16_vs_vq'])} \\\\\n")

abl = [("Vector codebooks instead of 2-bit scalar codes (PCA basis)", "2nd", ci(VX["vector_vs_scalar_pca"])),
       ("Decoder-aware basis instead of PCA (vector codebooks)", "2nd", ci(VX["decoder_aware_vs_pca_vq"])),
       (f"Clean-up filter at {kb('vq_sens_8')} KiB (0.2M weights)", "3rd", ci(FX["filter_vs_none_8"])),
       (f"Clean-up filter at {kb('vq_sens_4')} KiB (1.4M weights)", "4th", ci(CX["big_vs_none:vq_sens_4"])),
       (f"Clean-up filter at {kb('vq_sens_2')} KiB (1.4M weights)", "4th", ci(CX["big_vs_none:vq_sens_2"])),
       (f"1.4M-weight filter instead of 0.2M at {kb('vq_sens_4')} KiB", "4th", ci(CX["big_vs_small:vq_sens_4"])),
       ("MID", "", ""),
       ("Region allocation on top of the codec (learned tile ranking)", "2nd", ci(VX["ranked_vq_vs_vq"])),
       ("Sensitivity from correction clicks instead of first clicks", "1st+2nd", ci(POOL["corrections_vs_first_vq"])),
       ("Filter supervised on corrections instead of first clicks", "4th", ci(CX["corr_vs_first:pooled"])),
       (f"Filter trained through the mask decoder at {kb('vq_sens_4')} KiB", "4th", ci(CX["decoder_vs_feat:vq_sens_4"]))]
abl_rows = "".join("\\midrule\n" if a == "MID" else f"{a} & {s} & {b} \\\\\n" for a, s, b in abl)

reopen = tv["reopen_packed"]["median_ms"] + tv["filter"]["median_ms"]
shared = LV["shared_total"] / 2**20
cost_rows = (f"Stored per image & 2,048 KiB & {L['bytes']['jpeg'] / 1024:.0f} KiB (JPEG) & \\textbf{{{kb('vq_sens_8')} KiB}} \\\\\n"
             f"Time until the embedding is ready & {t['load_fp16']['median_ms']:.1f} ms & {t['encode_jpeg']['median_ms']:.0f} ms & \\textbf{{{reopen:.0f} ms}} \\\\\n"
             f"Peak memory & {LV['peak_rss_mb']['fp16']:.0f} MiB & {LV['peak_rss_mb']['encoder']:.0f} MiB & \\textbf{{{LV['peak_rss_mb']['packed']:.0f} MiB}} \\\\\n"
             f"Time per click & {t['click']['median_ms']:.0f} ms & {t['click']['median_ms']:.0f} ms & {t['click']['median_ms']:.0f} ms \\\\\n")

# rate tables for the appendix: both codecs, both COCO sets
rate_rows = ""
for m in (2, 4, 6, 8, 12, 16):
    n = f"vq_sens_{m}"
    rate_rows += (f"Ours & {m} bytes, {sum(LAYOUTS[m])} coefficients & {PK[n]['mean'] / 1024:.1f} & {FP16 / PK[n]['mean']:.0f}$\\times$ & "
                  f"{REP['table'][n]['noc']:.2f} & {VT[n]['noc']:.2f} \\\\\n")
rate_rows += "\\midrule\n"
for k in (8, 16, 24, 32, 48, 64):
    n = f"pca_u{k}"
    rate_rows += (f"PCA, scalar & {k // 4} bytes, {k} coefficients & {PK[n]['mean'] / 1024:.1f} & {FP16 / PK[n]['mean']:.0f}$\\times$ & "
                  f"{REP['table'][n]['noc']:.2f} & {VT[n]['noc']:.2f} \\\\\n")
rate_rows += "\\midrule\n"
for b in (1, 2, 3, 4):
    n = f"raw_u{b}"
    rate_rows += (f"Scalar, all 256 channels & {b}-bit codes & {T[n]['bytes'] / 1024:.0f} & {FP16 / T[n]['bytes']:.0f}$\\times$ & {T[n]['noc']:.2f} & \\\\\n")

layout_rows = "".join(f"{m} & {sum(g)} & {', '.join(map(str, g))} & {PK[f'vq_sens_{m}']['mean'] / 1024:.1f} \\\\\n" for m, g in LAYOUTS.items())

rep_rows = ""
for label, key in (("Ours against the PCA baseline", "vq_vs_uniform_scalar"), ("Vector codebooks, not scalar codes", "vector_vs_scalar_pca"),
                   ("Decoder-aware basis, not PCA", "decoder_aware_vs_pca_vq"), ("FP16 against ours", "fp16_vs_vq"),
                   ("Sensitivity from corrections", "corrections_vs_first_vq"), ("Region allocation on the codec", "ranked_vq_vs_vq")):
    rep_rows += f"{label} & {ci(REP['tests'][key])} & {ci(VX[key])} & {ci(POOL[key])} \\\\\n"

sr = lambda tab, n, k: f"{100 * tab[n]['success'][k]:.0f}"
D = dict(
    GRID_ROWS=grid_rows, FILT_ROWS=filt_rows, TR_ROWS=tr_rows, ABL_ROWS=abl_rows, COST_ROWS=cost_rows, RATE_ROWS=rate_rows,
    LAYOUT_ROWS=layout_rows, REP_ROWS=rep_rows,
    JPEGX=f"{FP16 / L['bytes']['jpeg']:.0f}", JPEGKB=f"{L['bytes']['jpeg'] / 1024:.0f}",
    KB8=kb("vq_sens_8"), KB4=kb("vq_sens_4"), KB2=kb("vq_sens_2"), PCAKB=kb("pca_u32"),
    R8=ratio("vq_sens_8"), R4=ratio("vq_sens_4"), R2=ratio("vq_sens_2"),
    C8=num(CX["cost:vq_sens_8"]["clicks_saved"]), C4=num(CX["cost:vq_sens_4"]["clicks_saved"]), C2=num(CX["cost:vq_sens_2"]["clicks_saved"]),
    C8CI=cit(CX["cost:vq_sens_8"]), C4CI=cit(CX["cost:vq_sens_4"]), C2CI=cit(CX["cost:vq_sens_2"]),
    C8V3=cit(FX["fp16_vs_filter_8"]), C4V3=cit(FX["fp16_vs_filter_4"]),
    PCACOST=num(CT["pca_u32"]["noc"] - CT["fp16"]["noc"]),
    FP4=f"{CT['fp16']['noc']:.2f}", O8F=f"{CT['vq_sens_8+restorer']['noc']:.2f}", O4F=f"{CT['vq_sens_4+feat_big']['noc']:.2f}",
    O2F=f"{CT['vq_sens_2+feat_big']['noc']:.2f}", O4N=f"{CT['vq_sens_4']['noc']:.2f}", PCA4=f"{CT['pca_u32']['noc']:.2f}",
    PCT8=f"{100 * CX['cost:vq_sens_8']['clicks_saved'] / CT['fp16']['noc']:.0f}", PCT4=f"{100 * CX['cost:vq_sens_4']['clicks_saved'] / CT['fp16']['noc']:.0f}",
    V2SCALAR=cit(CX["big_vs_scalar:vq_sens_2"]), XBYTES=f"{PK['pca_u32']['mean'] / PK['vq_sens_2']['mean']:.0f}",
    VS_SCALAR=f"{VX['vq_vs_uniform_scalar']['clicks_saved']:.2f}", VS_SCALAR_CI=cit(VX["vq_vs_uniform_scalar"]),
    COST_NOFILT=cit(VX["fp16_vs_vq"]), OURS2=f"{VT['vq_sens_8']['noc']:.2f}", PCA2=f"{VT['pca_u32']['noc']:.2f}", FP2=f"{VT['fp16']['noc']:.2f}",
    VEC=cit(VX["vector_vs_scalar_pca"]), BASIS=cit(VX["decoder_aware_vs_pca_vq"]), BASIS_SCALAR=cit(VX["decoder_aware_vs_pca_scalar"]),
    BASIS_POOL=cit(POOL["decoder_aware_vs_pca_vq"]), VEC_POOL=cit(POOL["vector_vs_scalar_pca"]), SCALAR_POOL=cit(POOL["vq_vs_uniform_scalar"]),
    S1_FP=sr(VT, "fp16", 0), S1_OURS=sr(VT, "vq_sens_8", 0), S1_PCA=sr(VT, "pca_u32", 0),
    S5_FP=sr(VT, "fp16", 4), S5_OURS=sr(VT, "vq_sens_8", 4), S5_PCA=sr(VT, "pca_u32", 4),
    F8=cit(FX["filter_vs_none_8"]), F4=cit(CX["big_vs_none:vq_sens_4"]), F2=cit(CX["big_vs_none:vq_sens_2"]),
    BIG4=cit(CX["big_vs_small:vq_sens_4"]), BIG2=cit(CX["big_vs_small:vq_sens_2"]), BIG8=cit(CX["big_vs_small:vq_sens_8"]),
    DEC4=cit(CX["decoder_vs_feat:vq_sens_4"]), DEC2=cit(CX["decoder_vs_feat:vq_sens_2"]), CORRFILT=cit(CX["corr_vs_first:pooled"]),
    TMIN=f"{min(TR[n]['tests']['vq_vs_uniform_scalar']['clicks_saved'] for n in TR):.2f}",
    TMAX=f"{max(TR[n]['tests']['vq_vs_uniform_scalar']['clicks_saved'] for n in TR):.2f}",
    DAVIS_COST=cit(TR["davis"]["tests"]["fp16_vs_vq"]),
    # region allocation and the corrective-click signal
    TILE_UNI=cit(VX["tile_ranking_vs_uniform_scalar"]), TILE_FIRST=cit(VX["tile_ranking_vs_first_scalar"]),
    TILE_UNI_POOL=cit(POOL["tile_ranking_vs_uniform_scalar"]), TILE_FIRST_POOL=cit(POOL["tile_ranking_vs_first_scalar"]),
    TILE2=f"{VT['mix_ours@32']['noc']:.2f}", RANK_VQ=cit(VX["ranked_vq_vs_vq"]), RANK_NEST=cit(VX["ranking_on_vq"]), ORACLE_NEST=cit(VX["oracle_on_vq"]),
    VQ_TILE=cit(VX["vq_vs_tile_ranking"]), CORRSENS=cit(POOL["corrections_vs_first_vq"]), CORRSENS2=cit(VX["corrections_vs_first_vq"]),
    CORRSENS1=cit(REP["tests"]["corrections_vs_first_vq"]),
    V1_O2=f"{REP['table']['vq_sens_2']['noc']:.2f}", V1_PCA8=f"{REP['table']['pca_u32']['noc']:.2f}",
    RAW2=f"{T['raw_u2']['noc']:.2f}", RAW1=f"{T['raw_u1']['noc']:.2f}", RAW4=f"{T['raw_u4']['noc']:.2f}", FP1=f"{T['fp16']['noc']:.2f}",
    HEADROOM=cit(X["prereg_headroom_fp16_vs_raw_u2"]), RAWRANK=cit(X["prereg_20pct_vs_strongest_control"]),
    # cost
    REOPEN=f"{reopen:.0f}", ENC=f"{t['encode_jpeg']['median_ms']:.0f}", UNPACK=f"{tv['reopen_packed']['median_ms']:.0f}",
    FILT_MS=f"{tv['filter']['median_ms']:.0f}", FILT_BIG_MS=f"{tv['filter_big']['median_ms']:.0f}", REOPEN_RAW=f"{tv['reopen_vq']['median_ms']:.1f}",
    WRITE_MS=f"{tv['write_packed']['median_ms']:.0f}", CLICK_MS=f"{t['click']['median_ms']:.0f}", SHARED=f"{shared:.1f}",
    SH_CB=f"{LV['shared_bytes']['codebooks_fp16'] / 1024:.0f}", SH_TF=f"{LV['shared_bytes']['transform_fp16'] / 1024:.0f}",
    SH_CTX=f"{LV['shared_bytes']['context_model'] / 1024:.0f}", SH_F=f"{LV['shared_bytes']['filter_fp16'] / 1024:.0f}",
    SH_FBIG=f"{LV['shared_bytes']['filter_big_fp16'] / 2**20:.1f}",
    MEM_SAVE=f"{LV['peak_rss_mb']['encoder'] - LV['peak_rss_mb']['packed']:.0f}",
    N1=f"{S['n_objects']}", N2=f"{V['n_objects']}", N3=f"{F['n_objects']}", N4=f"{C['n_objects']}",
    FP3=f"{FT['fp16']['noc']:.2f}",
)

TEX = (HERE / "report_template.tex").read_text()
for k in sorted(D, key=len, reverse=True):
    TEX = TEX.replace(f"<<{k}>>", D[k])
assert "<<" not in TEX, TEX[TEX.index("<<"):TEX.index("<<") + 40]
(HERE / "report.tex").write_text("% Generated by report/build_report.py from report_template.tex; edit the template, not this file.\n" + TEX)
subprocess.run(["tectonic", "--chatter", "minimal", "report.tex"], check=True, cwd=HERE)
print("wrote", HERE / "report.pdf")
