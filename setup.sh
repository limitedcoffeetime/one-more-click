#!/bin/sh
# One-time setup: Python environment, EfficientViT-SAM code and checkpoint (139 MB), and the fitted codec for the demo.
# Needs uv (https://docs.astral.sh/uv/), git and curl. After it, `uv run python demo/app.py` starts the live demo.
# usage: ./setup.sh [--no-pretrained]     the flag skips copying pretrained/ into data/ (run_all.sh refits everything)
set -e
cd "$(dirname "$0")"
EFFICIENTVIT_COMMIT=de7d7733cc0329f391b33f1f459271562ec27bd5
mkdir -p data/ckpt data/vq third_party
if [ ! -d third_party/efficientvit ]; then
  git clone -q https://github.com/mit-han-lab/efficientvit.git third_party/efficientvit
  git -C third_party/efficientvit checkout -q $EFFICIENTVIT_COMMIT
fi
[ -f data/ckpt/efficientvit_sam_l0.pt ] || curl -L -o data/ckpt/efficientvit_sam_l0.pt \
  https://huggingface.co/mit-han-lab/efficientvit-sam/resolve/main/efficientvit_sam_l0.pt
uv sync
if [ "$1" != "--no-pretrained" ]; then
  for f in pretrained/*.npz pretrained/vq/*; do
    dst=data/${f#pretrained/}
    [ -f "$dst" ] || cp "$f" "$dst"
  done
fi
echo "setup done"
