# One More Click

**Preserving corrective clicks in compressed image embeddings.**
David Delatorre and Kedus Yared. Final project for MIT 6.5940 (TinyML and Efficient Deep Learning Computing), Fall 2026.

[Report (PDF)](report/report.pdf) · [Poster (PDF)](poster/poster.pdf) · [Demo video](demo/demo.mp4)

Annotation tools built on the Segment Anything Model (SAM) run the image encoder once and cache its embedding, so
that every later click needs only the small mask decoder. For EfficientViT-SAM-L0 that cache is 2 MB per image,
13 times the JPEG it was computed from. This project compresses the cache to 6.7 to 16 KB and measures the cost in
the unit the annotator pays: clicks needed to reach 85% IoU.

![One click on a COCO object, with the full cache, the PCA baseline and our cache](figures/masks.png)

| Cache (fourth held-out set, 906 objects) | Size per image | Clicks to 85% IoU | Cost against the full cache (95% CI) |
|---|---|---|---|
| Full cache, 16-bit floats | 2,048 KB | 3.00 | |
| PCA baseline, 2-bit scalar codes | 17 KB (122x smaller) | 3.83 | +0.83 |
| **Ours, 8 bytes per position** | **16 KB (129x)** | **3.05** | **+0.06 [+0.01, +0.11]** |
| **Ours, 4 bytes per position** | **6.7 KB (304x)** | **3.08** | **+0.09 [+0.03, +0.15]** |
| Ours, 2 bytes per position | 2.8 KB (727x) | 3.26 | +0.26 [+0.19, +0.34] |

Reopening a 16 KB cache takes 36 ms on four CPU threads, against 297 ms to run the encoder again. SAM itself is
never retrained or modified.

## How it works

1. **Decoder sensitivity.** Back-propagate random projections of the mask through the frozen mask decoder on
   recorded clicks, which gives a 256 x 256 matrix saying which directions of the embedding change the masks.
2. **Decoder-aware basis.** PCA in the coordinates whitened by that matrix, so the kept coefficients are the ones
   the decoder uses.
3. **Vector codebooks.** Product quantization of the coefficients: groups of coefficients, one byte per group.
4. **Lossless packing.** A context model over neighboring grid positions and a range coder halve the file with
   identical masks.
5. **Clean-up filter.** A small shared conv net applied when the image is reopened removes part of the
   quantization error.

The report has the details, the ablations and the limits (simulated clicks, one SAM model).

## Quick start: the live demo

Needs [uv](https://docs.astral.sh/uv/), git and curl. Tested on macOS (Apple silicon).

```sh
./setup.sh                      # Python environment, EfficientViT-SAM code and checkpoint (139 MB), fitted codec
uv run python demo/app.py       # then open http://127.0.0.1:8760
```

Click an object in any of the four images. The same clicks go to four caches of the image embedding: the full
2 MB cache, the PCA baseline, ours (8 bytes per grid position, about 16 KB) and ours with half the codes (4 bytes,
about 7 KB). A table lists, for each cache, the real size of its file, what it stores, the time it took to reopen,
and the IoU of its mask with the mask from the full cache. Shift-click or right-click marks background. The file
chooser
accepts any picture. Add `--host 0.0.0.0` to reach the demo from another device and `--device mps` to run on the
Apple GPU (the default is four CPU threads, the setting of the cost table in the report).

![The live demo](demo/screenshot.jpg)

`demo/demo.mp4` is a recording of the simulated annotator of the experiments on four objects, with the three
caches side by side (`demo/make_video.py` renders it; needs ffmpeg and the data from `run_all.sh`).

## Use the codec in your own code

[`demo/example.py`](demo/example.py) is the whole round trip in 40 lines: encode an image, write the cache,
reopen it, and segment with one click.

```sh
uv run python demo/example.py path/to/image.jpg
# image.jpg: FP16 embedding 2048 KB -> cache 15.1 KB (136x smaller)
# reopened in 36 ms
# one click at the image center: the two masks overlap by 99% IoU
```

The core of it:

```python
codec   = pq.load_codecs(ROOT, "cpu")["vq_sens_8"]                      # decoder-aware basis + 8 codebooks
packer  = ContextModel.load(ROOT / "data/vq/vq_sens_8.ctx.npz")         # lossless context model
cleanup = restorer.load(ROOT / "data/vq/vq_sens_8.restorer.pt", "cpu")  # clean-up filter

emb  = sam.encode(sam.preprocess(rgb))[0].float()                       # 256 x 64 x 64, once per image
blob = packer.encode(codec.encode(emb).cpu().numpy().astype(np.uint8).reshape(64, 64, 8))   # about 16 KB

idx     = torch.from_numpy(packer.decode(blob).reshape(-1, 8).astype(np.int64))             # reopen
emb_hat = cleanup(codec.decode(idx)[None])[0]                           # ready for the SAM mask decoder
```

## Reproduce every number

```sh
./run_all.sh
```

One script, no arguments. It downloads the data (about 1 GB: the SAM checkpoint, COCO annotations, 3,000 sampled
COCO images, and GrabCut, Berkeley and DAVIS), fits every part of the codec from scratch, runs every evaluation,
and regenerates the figures, the poster and the report from the result files. It takes about 4 hours on an
Apple-silicon Mac using the built-in GPU (PyTorch MPS) and about 8 GB of disk, most of it cached embeddings. All
sampling is seeded. Fitting on MPS is not bit-exact: a second complete run from a fresh clone reproduced every click
count in the report within 0.02 and every paired difference and interval bound within 0.04. The poster and report steps need [tectonic](https://tectonic-typesetting.github.io) and the
video step needs ffmpeg; both are skipped when the tool is missing.

What it runs, in order:

| Step | Scripts | Output |
|---|---|---|
| Data | `01_prepare` | seeded COCO splits, images, FP16 embeddings in `data/` |
| Baselines and region allocation | `02`-`05`, `08`-`10` | `results/summary.json`, `results/latency.json` |
| Decoder sensitivity and codebooks | `13_sensitivity`, `14_fit_vq` | `data/sens.npz`, `data/vq/*.npz` |
| Clicks at equal bytes, transfer | `19_eval_vq`, `22_prepare_transfer` | `results/*_vq.npz` |
| Lossless packing | `24_fit_entropy`, `25_coded_bytes` | `results/coded_bytes.json` |
| Clean-up filter | `26`-`31` | `results/summary_filter.json`, `results/summary_click_filter.json` |
| Statistics, cost, figures | `20_analyze_vq`, `21_latency_vq`, `11`, `12`, `32` | `results/summary_vq.json`, `results/latency_vq.json`, `figures/` |
| Poster, report, video | `poster/build_poster_tex.py`, `report/build_report.py`, `demo/make_video.py` | PDFs and `demo/demo.mp4` |

The result files of our run are committed in `results/`, including the per-object outcomes (`*.npz`) behind every
confidence interval, so the report can be rebuilt without rerunning anything:
`uv run python report/build_report.py`. Every number in the report and on the poster is read from those files.

## More results

Clicks to reach 85% IoU with at most five clicks (a miss counts as six), from a simulated annotator. Differences
are paired over objects, with 95% bootstrap intervals over images. Each held-out set of 500 COCO validation images
was used once, after the settings of the experiment it serves were frozen.

At equal bytes, without the clean-up filter (second held-out set, 887 objects):

| Cache | Clicks | Ours saves |
|---|---|---|
| Full cache | 3.01 | -0.19 [-0.25, -0.13] |
| PCA + scalar codes (baseline), 17 KB | 3.84 | +0.64 [+0.55, +0.74] |
| Decoder-aware basis + scalar codes | 3.70 | +0.50 [+0.42, +0.58] |
| PCA + vector codebooks | 3.35 | +0.15 [+0.09, +0.21] |
| **Decoder-aware basis + vector codebooks (ours), 16 KB** | **3.20** | |

Transfer with nothing refitted, at 16 KB and without the filter:

| Dataset (objects) | Full cache | PCA | Ours | Ours saves over PCA |
|---|---|---|---|---|
| GrabCut (50) | 1.36 | 1.52 | 1.38 | +0.14 [-0.02, +0.32] |
| Berkeley (100) | 1.48 | 2.05 | 1.63 | +0.42 [+0.21, +0.66] |
| DAVIS (345) | 2.70 | 3.62 | 2.77 | +0.85 [+0.69, +1.01] |

Cost on an Apple M6 Mac mini, four CPU threads, medians over 100 images:

| | Full cache | Re-run the encoder | Ours, 16 KB |
|---|---|---|---|
| Stored per image | 2,048 KB | 155 KB (JPEG) | 16 KB |
| Time until the embedding is ready | 0.2 ms | 297 ms | 36 ms |
| Peak memory | 741 MB | 931 MB | 748 MB |
| Time per click | 11 ms | 11 ms | 11 ms |

The shared transform, codebooks, context model and filter take 1.0 MB, stored once.

Things we tested that did not help much, all reported in Section 5.5 of the report:

- **Choosing which image regions get more bytes.** A learned ranking of 8 x 8 tiles saves +0.22 [+0.15, +0.29]
  clicks on the PCA baseline, but only +0.05 [+0.00, +0.09] on top of our codec, and a ranker trained on corrective
  clicks ties one trained on first clicks (+0.01 [-0.01, +0.03]). This was the project's starting hypothesis.
- **Corrective clicks as the training signal.** Measuring the sensitivity on corrections instead of first clicks is
  worth +0.04 [+0.01, +0.07] pooled over two sets. Supervising the filter with corrections makes no difference.
- **Training the filter through the mask decoder** is not better than training it on the feature error.

## Layout

- `src/omc/model.py` frozen EfficientViT-SAM-L0, with a mask decoder batched over embeddings
- `src/omc/clicks.py` the simulated annotator
- `src/omc/pq.py` decoder-aware transform and vector codebooks
- `src/omc/entropy.py` lossless context model and range coding of the stored indices
- `src/omc/restorer.py` clean-up filter
- `src/omc/codec.py` scalar quantizers, the PCA baseline, tile features
- `src/omc/labels.py`, `src/omc/rank.py` decoder replay, tile labels and rankers for the region-allocation experiments
- `scripts/` numbered pipeline steps; `06`, `07`, `15`-`18b`, `23`, `23b` and `30` are the tuning-set probes behind the
  settings and are not part of `run_all.sh`
- `pretrained/` the fitted codec (14 MB), copied into `data/` by `setup.sh`
- `results/` result files of our run; `figures/` the figures; `report/`, `poster/`, `demo/`

## Acknowledgments and licenses

Code in this repository is under the MIT license. It uses
[EfficientViT-SAM](https://github.com/mit-han-lab/efficientvit) (Apache-2.0, cloned by `setup.sh`), the
[constriction](https://github.com/bamler-lab/constriction) range coder, COCO, and the GrabCut, Berkeley and DAVIS
interactive segmentation benchmarks. The example images in `demo/examples/` are from COCO and keep their own
Creative Commons licenses, listed in `demo/examples/README.md`. The report uses the NeurIPS 2026 style file.
