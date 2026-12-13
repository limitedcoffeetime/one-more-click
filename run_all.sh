#!/bin/sh
# Reproduce every number, figure and table: fit the codec from scratch, run every evaluation, rebuild the report.
# Needs uv, git, curl and unzip. Downloads about 1 GB (checkpoint, COCO annotations, 3,000 COCO images, three transfer
# sets) and uses about 8 GB of disk, most of it cached FP16 embeddings. About 4 hours on an Apple-silicon Mac (MPS).
# Optional: tectonic (poster and report PDFs) and ffmpeg (demo video); those steps are skipped when the tool is missing.
set -e
cd "$(dirname "$0")"
./setup.sh --no-pretrained                          # environment, EfficientViT-SAM code and checkpoint
mkdir -p data/coco/images results figures logs
if [ ! -f data/coco/annotations/instances_val2017.json ]; then
  curl -o data/coco/annotations_trainval2017.zip http://images.cocodataset.org/annotations/annotations_trainval2017.zip
  (cd data/coco && unzip -q -o annotations_trainval2017.zip annotations/instances_train2017.json annotations/instances_val2017.json)
fi
uv run python scripts/01_prepare.py                 # sample splits, download images, cache FP16 embeddings
uv run python scripts/02_pilot.py                   # codebooks + 50-image pilot
uv run python scripts/05_pca.py                     # shared PCA basis
uv run python scripts/03_labels.py 150 1000 data/labels_a.npz   # tile labels (fitting images)
uv run python scripts/04_fit.py                     # ridge rankers
uv run python scripts/08_eval.py train 0 150 results/tune.npz --tune
uv run python scripts/09_analyze.py results/tune.npz --tune      # pick feature set + strongest control
uv run python scripts/08_eval.py val 0 250 results/val_a.npz     # first held-out set, run once (in two halves)
uv run python scripts/08_eval.py val 250 500 results/val_b.npz
uv run python scripts/09_analyze.py results/val_a.npz results/val_b.npz
uv run python scripts/08_eval.py val 0 500 results/val_jitter.npz --jitter 1 --primary-only
uv run python scripts/09_analyze.py results/val_jitter.npz --out results/summary_jitter.json
uv run python scripts/10_latency.py 4
uv run python scripts/13_sensitivity.py 150 1000 data/sens.npz   # decoder sensitivity matrices
uv run python scripts/14_fit_vq.py                  # vector-codebook codecs (settings from scripts/18*_tune*.py)
uv run python scripts/19_eval_vq.py val2 0 500 results/val2_vq.npz   # fresh held-out set, run once
uv run python scripts/19_eval_vq.py val 0 500 results/val_vq.npz     # replication on the original val images
# transfer sets (GrabCut 11 MB, Berkeley 7 MB, DAVIS 43 MB; links from the SimpleClick README)
mkdir -p data/transfer
for kv in GrabCut:1qKorUonIQcn3Z_IB6-en1K5q1K4T6pVK Berkeley:1yo6PMKaMAu5jCCWf-Qf2boeG18b-m4vZ DAVIS:1kyjN6EJSjwGnzSJxVjm3Pl2-XAjV7tac; do
  n=${kv%%:*}; id=${kv##*:}
  [ -d data/transfer/x_$n ] || { curl -sL -o data/transfer/$n.zip "https://drive.usercontent.google.com/download?id=$id&export=download&confirm=t"; mkdir -p data/transfer/x_$n; unzip -q -o data/transfer/$n.zip -d data/transfer/x_$n; }
done
uv run python scripts/22_prepare_transfer.py
for n in grabcut berkeley davis; do uv run python scripts/19_eval_vq.py $n 0 1000 results/${n}_vq.npz; done
uv run python scripts/24_fit_entropy.py             # lossless context models
uv run python scripts/25_coded_bytes.py val2 val grabcut berkeley davis   # real packed bytes per image
uv run python scripts/26_restorer_probe.py vq_sens_8 2000   # clean-up filter, trained on the fitting images
uv run python scripts/26_restorer_probe.py vq_sens_4 2000
uv run python scripts/27_eval_filter.py val3        # third held-out set, run once
# larger filter and decoder-supervised variants (fourth held-out set, run once)
T="uv run python scripts/29_train_click_filter.py"
uv run python scripts/28_trajectories.py
for c in vq_sens_8 vq_sens_4 vq_sens_2; do $T $c feat --h 192 --depth 4 --tag feat_big; done
$T vq_sens_2 feat --tag restorer
for c in vq_sens_4 vq_sens_2; do
  for m in first corr; do
    $T $c $m --init restorer --lr 3e-4 --steps 1500 --tag $m
    $T $c $m --h 192 --depth 4 --init feat_big --lr 3e-4 --steps 1500 --tag ${m}_big
  done
  $T $c all --h 192 --depth 4 --init feat_big --lr 3e-4 --steps 1500 --tag all_big
done
uv run python scripts/31_eval_click_filter.py val4
uv run python scripts/20_analyze_vq.py
uv run python scripts/21_latency_vq.py 4
uv run python scripts/11_figures.py
uv run python scripts/12_qualitative.py
uv run python scripts/32_qualitative_masks.py 1 6   # Figure 1
if command -v tectonic >/dev/null; then
  uv run python poster/build_poster_tex.py          # poster/poster.pdf
  uv run python report/build_report.py              # report/report.pdf, every number read from results/
fi
if command -v ffmpeg >/dev/null; then
  uv run python demo/make_video.py                  # demo/demo.mp4
fi
echo "run_all done"
