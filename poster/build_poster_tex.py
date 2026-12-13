"""Build poster/tex/poster.tex and poster/poster.pdf (beamerposter, Gemini theme, 48 x 36 in) with tectonic.

Every number is read from results/*.json. The poster leads with the decoder-aware vector codec; the tile-ranking
experiments of the first version appear in the ablation table.
"""
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
S = json.load(open(R / "summary.json"))
L = json.load(open(R / "latency.json"))
V = json.load(open(R / "summary_vq.json"))
LV = json.load(open(R / "latency_vq.json"))
F = json.load(open(R / "summary_filter.json"))
C = json.load(open(R / "summary_click_filter.json"))
T, X = S["table"], S["tests"]
VT, VX = V["table"], V["tests"]
FX, CT, CX = F["tests"], C["table"], C["tests"]
TR, POOL = V["transfer"], V["pooled"]["tests"]
PK = V["packed"]["val2"]
FP16 = T["fp16"]["bytes"]
t, tv = L["timings"], LV["timings"]


def ci(test, flip=False):
    d, (lo, hi) = test["clicks_saved"], test["ci95"]
    if flip:
        d, lo, hi = -d, -hi, -lo
    return f"${d:+.2f}$ {{\\small$[{lo:+.2f},\\,{hi:+.2f}]$}}"


def num(x):
    return f"${x:+.2f}$"


def kb(name):
    v = PK[name]["mean"] / 1024
    return f"{v:.0f}" if v >= 10 else f"{v:.1f}"


def ratio(name):
    return f"{FP16 / PK[name]['mean']:.0f}"


# ---- tables
main_rows = ""
for label, n, test, flip in (("FP16, 2~MB", "fp16", "fp16_vs_vq", True),
                             (f"PCA, {kb('pca_u32')}~KB", "pca_u32", "vq_vs_uniform_scalar", False),
                             (f"\\textbf{{Ours, {kb('vq_sens_8')}~KB}}", "vq_sens_8", None, False)):
    pre = "\\rowcolor{oursbg} " if n == "vq_sens_8" else ""
    b = "\\textbf" if n == "vq_sens_8" else ""
    main_rows += f"{pre}{label} & {b}{{{VT[n]['noc']:.2f}}} & {ci(VX[test], flip) if test else '--'} \\\\\n"

filt_rows = f"FP16 & 2 MB & & {CT['fp16']['noc']:.2f} & -- \\\\\n"
for c in ("vq_sens_8", "vq_sens_4", "vq_sens_2"):
    pre = "\\rowcolor{oursbg} " if c == "vq_sens_4" else ""
    filt_rows += (f"{pre}Ours, {ratio(c)}$\\times$ & {kb(c)} KB & {CT[c]['noc']:.2f} & \\textbf{{{CT[c + '+' + C['reported'][c]]['noc']:.2f}}} & "
                  f"{ci(CX['cost:' + c])} \\\\\n")
filt_rows += (f"PCA, scalar codes & {kb('pca_u32')} KB & {CT['pca_u32']['noc']:.2f} & & {num(CT['pca_u32']['noc'] - CT['fp16']['noc'])} \\\\\n")

tr_rows = ""
for name, label in (("grabcut", "GrabCut"), ("berkeley", "Berkeley"), ("davis", "DAVIS")):
    t_ = TR[name]["table"]
    tr_rows += (f"{label} ({TR[name]['n_objects']}) & {t_['fp16']['noc']:.2f} & {t_['pca_u32']['noc']:.2f} & \\textbf{{{t_['vq_sens_8']['noc']:.2f}}} & "
                f"{ci(TR[name]['tests']['vq_vs_uniform_scalar'])} \\\\\n")

abl = [("Vector codebooks instead of scalar codes", ci(VX["vector_vs_scalar_pca"])),
       ("Decoder-aware basis instead of PCA", ci(VX["decoder_aware_vs_pca_vq"])),
       (f"Clean-up filter at {kb('vq_sens_4')} KB", ci(CX["big_vs_none:vq_sens_4"])),
       (f"Larger filter (1.4M vs 0.2M weights)", ci(CX["big_vs_small:vq_sens_4"])),
       ("MID", ""),
       ("Spending more bytes on important image regions", ci(VX["ranked_vq_vs_vq"])),
       ("Sensitivity from corrections instead of first clicks", ci(POOL["corrections_vs_first_vq"])),
       ("Filter trained on corrections instead of first clicks", ci(CX["corr_vs_first:pooled"])),
       ("Filter trained through the mask decoder", ci(CX["decoder_vs_feat:vq_sens_4"]))]
abl_rows = "".join("\\midrule\n" if a == "MID" else f"{a} & {b} \\\\\n" for a, b in abl)

reopen = tv["reopen_packed"]["median_ms"] + tv["filter"]["median_ms"]
shared = LV["shared_total"] / 2**20
shared_big = (LV["shared_total"] - LV["shared_bytes"]["filter_fp16"] + LV["shared_bytes"]["filter_big_fp16"]) / 2**20
cost_rows = (f"Stored per image & 2 MB & {L['bytes']['jpeg'] / 1024:.0f} KB (JPEG) & \\textbf{{{kb('vq_sens_8')} KB}} \\\\\n"
             f"Time until embedding is ready & {t['load_fp16']['median_ms']:.1f} ms & {t['encode_jpeg']['median_ms']:.0f} ms & \\textbf{{{reopen:.0f} ms}} \\\\\n"
             f"Peak memory & {LV['peak_rss_mb']['fp16']:.0f} MB & {LV['peak_rss_mb']['encoder']:.0f} MB & \\textbf{{{LV['peak_rss_mb']['packed']:.0f} MB}} \\\\\n"
             f"Time per click & \\multicolumn{{3}}{{r}}{{{t['click']['median_ms']:.0f} ms for all three}} \\\\\n")

D = dict(
    ALTMAX=f"{max(abs(x['clicks_saved']) for x in (VX['ranked_vq_vs_vq'], POOL['corrections_vs_first_vq'], CX['corr_vs_first:pooled'], CX['decoder_vs_feat:vq_sens_4'])):.2f}",
    MAIN_ROWS=main_rows, FILT_ROWS=filt_rows, TR_ROWS=tr_rows, ABL_ROWS=abl_rows, COST_ROWS=cost_rows,
    TMIN=f"{min(TR[n]['tests']['vq_vs_uniform_scalar']['clicks_saved'] for n in TR):.2f}", TMAX=f"{max(TR[n]['tests']['vq_vs_uniform_scalar']['clicks_saved'] for n in TR):.2f}",
    JPEGX=f"{FP16 / L['bytes']['jpeg']:.0f}", KB8=kb("vq_sens_8"), KB4=kb("vq_sens_4"), KB2=kb("vq_sens_2"),
    R8=ratio("vq_sens_8"), R4=ratio("vq_sens_4"), R2=ratio("vq_sens_2"),
    C8=num(CX["cost:vq_sens_8"]["clicks_saved"]), C4=num(CX["cost:vq_sens_4"]["clicks_saved"]), C2=num(CX["cost:vq_sens_2"]["clicks_saved"]),
    C4CI=ci(CX["cost:vq_sens_4"]), C8V3=ci(FX["fp16_vs_filter_8"]), NOFILT4=num(CX["fp16_vs_none:vq_sens_4"]["clicks_saved"]),
    VS_SCALAR=f"{VX['vq_vs_uniform_scalar']['clicks_saved']:.2f}", VS_SCALAR_CI=ci(VX["vq_vs_uniform_scalar"]),
    COST_NOFILT=ci(VX["fp16_vs_vq"]),
    REP_CI=ci(V["replication"]["tests"]["vq_vs_uniform_scalar"]), PCAKB=kb("pca_u32"),
    V2_SCALAR=f"{CX['big_vs_scalar:vq_sens_2']['clicks_saved']:.2f}", XBYTES=f"{PK['pca_u32']['mean'] / PK['vq_sens_2']['mean']:.0f}",
    REOPEN=f"{reopen:.0f}", ENC=f"{t['encode_jpeg']['median_ms']:.0f}", UNPACK=f"{tv['reopen_packed']['median_ms']:.0f}",
    FILT_MS=f"{tv['filter']['median_ms']:.0f}", FILT_BIG_MS=f"{tv['filter_big']['median_ms']:.0f}", SHARED=f"{shared:.1f}",
    N1=f"{S['n_objects']}", N2=f"{V['n_objects']}", N3=f"{F['n_objects']}", N4=f"{C['n_objects']}",
    S1_OURS=f"{100 * VT['vq_sens_8']['success'][0]:.0f}", S1_PCA=f"{100 * VT['pca_u32']['success'][0]:.0f}", S1_FP=f"{100 * VT['fp16']['success'][0]:.0f}",
    DAVIS_COST=ci(TR["davis"]["tests"]["fp16_vs_vq"]),
    TILE_SCALAR=ci(VX["tile_ranking_vs_uniform_scalar"]),
)

TEX = r"""% Generated by poster/build_poster_tex.py; edit that file, not this one.
\documentclass[final,xcolor=table]{beamer}
\usepackage[size=custom,width=121.92,height=91.44,scale=1.27]{beamerposter}
\usetheme{gemini}
\usecolortheme{mit}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{tabularx}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning}
\definecolor{oursbg}{RGB}{226,238,252}

\newlength{\sepwidth}
\newlength{\colwidth}
\setlength{\sepwidth}{0.02\paperwidth}
\setlength{\colwidth}{0.3066\paperwidth}
\newcommand{\separatorcolumn}{\begin{column}{\sepwidth}\end{column}}
\renewcommand{\arraystretch}{1.2}
\setlength{\tabcolsep}{1.3ex}
\newcommand{\capt}[1]{\vspace{0.8ex}{\footnotesize #1\par}}

\title{One More Click: Preserving Corrective Clicks in Compressed Image Embeddings}
\author{David Delatorre \and Kedus Yared}
\institute[MIT]{Massachusetts Institute of Technology \samelineand 6.5940 TinyML and Efficient Deep Learning Computing, Fall 2026}

\begin{document}
\begin{frame}[t]
\begin{columns}[t]
\separatorcolumn

% ============================================================ column 1
\begin{column}{\colwidth}

\begin{block}{The task: fewer clicks}
\centering
\includegraphics[width=\colwidth]{../../figures/masks.pdf}

\raggedright
\capt{\textbf{Example.} Green dot: the annotator's click. Blue: the mask SAM returns. Dashed: the true object.}
\vspace{0.5ex}
\begin{itemize}
  \item \textbf{Interactive segmentation.} Click an object and SAM returns its mask. A wrong mask costs another click.
  \item Tools cache each image's \textbf{embedding} so that reopening it skips the encoder: \textbf{2 MB per image}
  in 16-bit floats (FP16), <<JPEGX>>$\times$ the JPEG.
  \item \textbf{How small can the cache get before it costs one more click?}
\end{itemize}
\end{block}

\begin{alertblock}{Contributions}
\begin{itemize}
  \item A \textbf{decoder-aware vector codec} for cached SAM embeddings. SAM stays frozen.
  \item \textbf{<<KB8>> KB per image (<<R8>>$\times$ smaller)} for <<C8>> clicks per object; \textbf{<<KB4>> KB (<<R4>>$\times$)} for <<C4>>.
  \item <<VS_SCALAR>> fewer clicks than PCA at equal bytes, and <<TMIN>> to <<TMAX>> fewer on three other datasets with
  nothing refitted.
\end{itemize}
\end{alertblock}

\begin{block}{Setup}
\begin{itemize}
  \item \textbf{Data.} COCO: 850 images to fit, 150 to tune, four held-out sets of 500, each used once.
  \item \textbf{Metric.} Simulated clicks to reach 85\% IoU, with 95\% bootstrap intervals.
  \item \textbf{Baselines.} Scalar quantization; PCA with 2-bit codes and the same packing.
\end{itemize}
\end{block}

\end{column}
\separatorcolumn

% ============================================================ column 2
\begin{column}{\colwidth}

\begin{block}{Method}
\centering
\begin{tikzpicture}[font=\footnotesize, node distance=1.5ex,
  box/.style={draw=mitgray, line width=0.12ex, rounded corners=0.6ex, fill=mitlight, align=center, minimum height=6.6ex, text width=9.6ex, inner sep=0.6ex},
  key/.style={box, draw=ours, fill=oursbg}, arr/.style={-{Latex[length=1.2ex]}, line width=0.16ex, color=mitdark}]
  \node[box] (e) {Embedding\\2 MB};
  \node[key, right=of e] (b) {Decoder-aware\\basis};
  \node[key, right=of b] (v) {Vector\\codebooks};
  \node[key, right=of v] (p) {Lossless\\packing};
  \node[box, right=of p] (c) {Cache\\<<KB4>> to <<KB8>> KB};
  \draw[arr] (e) -- (b); \draw[arr] (b) -- (v); \draw[arr] (v) -- (p); \draw[arr] (p) -- (c);
  \node[box, below=5ex of e] (c2) {Cache};
  \node[box, right=of c2] (u) {Unpack};
  \node[key, right=of u] (f) {Clean-up\\filter};
  \node[box, right=of f] (d) {Frozen mask\\decoder};
  \node[box, right=of d] (m) {Mask};
  \draw[arr] (c2) -- (u); \draw[arr] (u) -- (f); \draw[arr] (f) -- (d); \draw[arr] (d) -- (m);
  \node[below=2.2ex of d, inner sep=0.2ex] (k) {clicks};
  \draw[arr] (k) -- (d);
  \node[anchor=south west, inner sep=0pt] at ([yshift=0.6ex]e.north west) {\textbf{Store}, once per image};
  \node[anchor=south west, inner sep=0pt] at ([yshift=0.6ex]c2.north west) {\textbf{Reopen}, skips the encoder};
\end{tikzpicture}

\raggedright
\begin{enumerate}
  \item \textbf{Decoder sensitivity.} Back-propagate the mask probabilities $p$ of recorded clicks, through a random
  probe $r$, to the embedding $e$:
  \[ G = \mathbb{E}\big[\, g\, g^{\top} \big], \qquad g = \partial \langle r, p \rangle / \partial e . \]
  \item \textbf{Decoder-aware basis.} PCA after whitening by $(G + \lambda I)^{1/2}$: keep the directions the
  decoder reacts to, not the ones with most variance.
  \item \textbf{Vector codebooks.} 64 coefficients in 8 groups, each a one-byte index into a 256-entry codebook.
  \item \textbf{Lossless packing.} A context model and a range coder halve the file.
  \item \textbf{Clean-up filter.} A small shared conv net undoes part of the quantization error.
\end{enumerate}
\end{block}


\begin{block}{Clicks against stored bytes}
\centering
\includegraphics[width=0.84\colwidth]{../../figures/rate_clicks_plain.pdf}

\raggedright
\capt{\textbf{Figure 1.} First held-out set, no clean-up filter.}
\end{block}

\begin{block}{At equal bytes}
\begin{columns}[c]
\begin{column}{0.53\colwidth}
\small\setlength{\tabcolsep}{0.6ex}
\begin{tabularx}{\linewidth}{@{\hspace{0.4ex}}>{\raggedright\arraybackslash}Xrr@{\hspace{0.4ex}}}
\toprule
\textbf{Cache} & \textbf{Clicks} & \textbf{Ours saves [95\% CI]} \\
\midrule
<<MAIN_ROWS>>\bottomrule
\end{tabularx}
\end{column}
\begin{column}{0.44\colwidth}
\includegraphics[width=\linewidth]{../../figures/success_plain.pdf}
\end{column}
\end{columns}

\capt{\textbf{Table 1, Figure 2.} Second held-out set, no clean-up filter.}
\end{block}


\end{column}
\separatorcolumn

% ============================================================ column 3
\begin{column}{\colwidth}

\begin{block}{With the clean-up filter}
\small
\begin{tabularx}{\linewidth}{@{\hspace{0.4ex}}>{\raggedright\arraybackslash}Xrrrr@{\hspace{0.4ex}}}
\toprule
\textbf{Cache} & \textbf{Size} & \textbf{No filter} & \textbf{With filter} & \textbf{Cost vs FP16 [95\% CI]} \\
\midrule
<<FILT_ROWS>>\bottomrule
\end{tabularx}

\capt{\textbf{Table 2.} Fourth held-out set, real file sizes. Third set at <<KB8>> KB: <<C8V3>>.}
\end{block}

\begin{block}{Transfer to other datasets}
\small
\begin{tabularx}{\linewidth}{@{\hspace{0.4ex}}>{\raggedright\arraybackslash}Xrrrr@{\hspace{0.4ex}}}
\toprule
\textbf{Dataset} & \textbf{FP16} & \textbf{PCA} & \textbf{Ours} & \textbf{Ours saves [95\% CI]} \\
\midrule
<<TR_ROWS>>\bottomrule
\end{tabularx}

\capt{\textbf{Table 3.} Clicks to 85\% IoU at <<KB8>> KB, no clean-up filter, fitted on COCO only.}
\end{block}

\begin{block}{Ablations}
\small
\begin{tabularx}{\linewidth}{@{\hspace{0.4ex}}>{\raggedright\arraybackslash}Xr@{\hspace{0.4ex}}}
\toprule
\textbf{Change, at equal bytes} & \textbf{Clicks saved [95\% CI]} \\
\midrule
<<ABL_ROWS>>\bottomrule
\end{tabularx}

\capt{\textbf{Table 4.} Above the line: the parts of the codec. Below: alternatives we tested, each worth <<ALTMAX>> clicks or less.}
\end{block}

\begin{block}{Cost on an Apple M6 CPU}
\small
\begin{tabularx}{\linewidth}{@{\hspace{0.4ex}}>{\raggedright\arraybackslash}Xrrr@{\hspace{0.4ex}}}
\toprule
 & \textbf{FP16 cache} & \textbf{Re-run encoder} & \textbf{Ours} \\
\midrule
<<COST_ROWS>>\bottomrule
\end{tabularx}

\capt{\textbf{Table 5.} Mac mini, four CPU threads; medians. Shared tables and filter: <<SHARED>> MB, stored once.}
\end{block}

\begin{alertblock}{Takeaways}
\begin{itemize}
  \item A 2 MB SAM embedding fits in \textbf{<<KB4>> to <<KB8>> KB} for under 0.1 clicks per object.
  \item \textbf{Ask the decoder what to keep.} Which feature directions are stored matters more than which image
  regions get the bytes.
  \item Scope: simulated clicks, one model (EfficientViT-SAM-L0).
\end{itemize}
\end{alertblock}

\begin{block}{References}
\scriptsize
Zhang et al. EfficientViT-SAM. CVPRW 2024. \ J\'egou et al. Product Quantization for Nearest Neighbor Search. TPAMI 2011. \
Lin et al. Microsoft COCO. ECCV 2014. \ Bamler. constriction entropy-coding library. 2022.
\end{block}

\end{column}
\separatorcolumn
\end{columns}
\end{frame}
\end{document}
"""

for k, v in D.items():
    TEX = TEX.replace(f"<<{k}>>", v)
assert "<<" not in TEX
out = ROOT / "poster" / "tex" / "poster.tex"
out.write_text(TEX)
subprocess.run(["tectonic", "--chatter", "minimal", str(out)], check=True, cwd=out.parent)
shutil.copy(out.with_suffix(".pdf"), ROOT / "poster" / "poster.pdf")
print("wrote", ROOT / "poster" / "poster.pdf")
