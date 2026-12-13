"""Train the clean-up filter through the frozen mask decoder on simulated clicks.

The filter sees the decoded cache. Its output is pushed through the frozen decoder with the prompts of a recorded
full-precision trajectory, and the resulting masks (and predicted IoUs) are matched to what the decoder returns for
the full-precision embedding with the same prompts. MODE picks which decoder calls supervise it:
  feat   no decoder calls, feature error only (the filter of scripts/26_restorer_probe.py)
  first  first-click calls only            corr  correction calls only (clicks 2-5)            all  both
Every mode keeps the feature term. Decoder-supervised modes start from the feature-only filter of the same shape
(--init) and fine-tune gently: training them from scratch at the feature-only learning rate diverged.
usage: 29_train_click_filter.py CODEC MODE [--h H] [--depth D] [--steps N] [--lr LR] [--init TAG] [--tag TAG]
"""
import argparse
import sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omc import clicks, data, pq as pqm
from omc.model import Sam
from omc.restorer import Restorer
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("codec"); ap.add_argument("mode", choices=["feat", "first", "corr", "all"])
ap.add_argument("--h", type=int, default=96); ap.add_argument("--depth", type=int, default=2)
ap.add_argument("--steps", type=int, default=2000); ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--init", default=None); ap.add_argument("--tag", default=None); ap.add_argument("--beta", type=float, default=1.0)
a = ap.parse_args()
name, mode, h, depth, steps = a.codec, a.mode, a.h, a.depth, a.steps
tag = a.tag or f"{mode}_h{h}d{depth}"
B = 8
sam = Sam(); dev = sam.device
decode = Sam.decode.__wrapped__
recs = data.load_split("train")
emb = np.load(ROOT / "data" / "emb_train.npy", mmap_mode="r")
tr = np.load(ROOT / "data" / "traj_train.npz")
outs = np.load(ROOT / "data" / "traj_train_outs.npy", mmap_mode="r")
q = pqm.load_codecs(ROOT, dev)[name]
W = q.t.basis
valid_cache = {}


def valid_of(i):
    if i not in valid_cache:
        valid_cache[i] = clicks.valid_lowres((recs[i]["height"], recs[i]["width"]))
    return valid_cache[i]


def wloss(a, b):
    return (((a - b).permute(0, 2, 3, 1) @ W) ** 2).mean()


def batch(rng):
    """Embeddings, their decoded caches and one decoder call per object. k=0 is the first click."""
    if mode == "first":
        k = 0
    elif mode == "corr":
        k = int(rng.integers(1, 5))
    else:
        k = int(rng.integers(0, 5))
    rows = rng.choice(np.nonzero(tr["ncalls"] > k)[0], B, replace=False)
    ids = tr["img"][rows]
    x = torch.from_numpy(np.stack([emb[i] for i in ids]).astype(np.float32)).to(dev)
    xq = torch.stack([q.qdq(e) for e in x])
    c = torch.from_numpy(tr["coords"][rows, : k + 1]).to(dev)
    l = torch.from_numpy(tr["labels"][rows, : k + 1]).to(dev)
    m = None if k == 0 else torch.from_numpy(np.stack([outs[r, k - 1] for r in rows]).astype(np.float32)).to(dev)[:, None]
    v = torch.from_numpy(np.stack([valid_of(i) for i in ids])).to(dev)
    if rng.random() < 0.5:  # mirror the embedding together with its prompts
        x, xq, v = x.flip(-1), xq.flip(-1), v.flip(-1)
        c = c.clone(); c[..., 0] = 1024 - c[..., 0]
        m = None if m is None else m.flip(-1)
    return x, xq, c, l, m, v, k


def mask_loss(e, ref, c, l, m, v, k):
    """Distance between the decoder's answers for e and the reference answers (masks and predicted IoUs)."""
    masks, iou = decode(sam, e, c, l, m)
    sl = slice(1, 4) if k == 0 else slice(0, 1)
    w = v[:, None].float()
    bce = F.binary_cross_entropy_with_logits(masks[:, sl], torch.sigmoid(ref[0][:, sl]), reduction="none")
    ent = F.binary_cross_entropy_with_logits(ref[0][:, sl], torch.sigmoid(ref[0][:, sl]), reduction="none")
    return ((bce - ent) * w).sum() / (w.sum() * (sl.stop - sl.start)) + ((iou[:, sl] - ref[1][:, sl]) ** 2).mean()


torch.manual_seed(0)
rng = np.random.default_rng(0)
net = Restorer(h=h, depth=depth).to(dev)
if a.init:
    ck = torch.load(ROOT / "data" / "vq" / f"{name}.{a.init}.pt", map_location=dev)
    net.load_state_dict(ck["state"] if "state" in ck else ck)
# scale both terms by what they are with no filter, so that each starts near 1
cf, cm = [], []
with torch.no_grad():
    for _ in range(12):
        x, xq, c, l, m, v, k = batch(rng)
        cf.append(float(wloss(xq, x)))
        if mode != "feat":
            cm.append(float(mask_loss(xq, decode(sam, x, c, l, m), c, l, m, v, k)))
cf = float(np.mean(cf)); cm = float(np.mean(cm)) if cm else 1.0
print(f"{name} {mode} h{h} d{depth} params {sum(p.numel() for p in net.parameters())} no-filter feat {cf:.5f} mask {cm:.5f}", flush=True)
opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
if a.init:
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
else:
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
t0 = time.time(); run = [0.0, 0.0, 0.0]
for step in range(steps):
    x, xq, c, l, m, v, k = batch(rng)
    xr = net(xq)
    lf = wloss(xr, x) / cf
    if mode == "feat":
        lm = torch.zeros((), device=dev)
    else:
        with torch.no_grad():
            ref = decode(sam, x, c, l, m)
            run[2] += mask_loss(xq, ref, c, l, m, v, k).item() / cm
        lm = mask_loss(xr, ref, c, l, m, v, k) / cm
    loss = lf + a.beta * lm
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step(); sched.step()
    run[0] += lf.item(); run[1] += lm.item()
    if step % 100 == 99:
        print(f"step {step+1} feat {run[0]/100:.3f} mask {run[1]/100:.3f} (same batches, no filter: {run[2]/100:.3f}) {time.time()-t0:.0f}s", flush=True)
        run = [0.0, 0.0, 0.0]
out = ROOT / "data" / "vq" / f"{name}.{tag}.pt"
torch.save(dict(h=h, depth=depth, mode=mode, steps=steps, init=a.init, lr=a.lr, state=net.state_dict()), out)
print("saved", out, f"{time.time()-t0:.0f}s")
