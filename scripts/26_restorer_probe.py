"""Tuning images: does a small learned clean-up filter after VQ decoding save clicks?

A residual conv net (about 0.2M shared parameters) is trained on the fitting images to undo quantization error,
with the error measured in the decoder-aware (sensitivity-whitened) coordinates. SAM itself stays frozen.
usage: 26_restorer_probe.py [CODEC] [STEPS]
"""
import sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omc import clicks, data, pq as pqm
from omc.model import Sam
from omc.restorer import Restorer
ROOT = Path(__file__).resolve().parents[1]
name = sys.argv[1] if len(sys.argv) > 1 else "vq_sens_8"
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
sam = Sam(); dev = sam.device
emb = np.load(ROOT / "data" / "emb_train.npy", mmap_mode="r")
q = pqm.load_codecs(ROOT, dev)[name]
W = q.t.basis  # (256,256): Euclidean distance after x @ W is the decoder-aware distance


def wloss(a, b):
    d = (a - b).permute(0, 2, 3, 1) @ W
    return (d ** 2).mean()


torch.manual_seed(0)
net = Restorer().to(dev)
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
rng = np.random.default_rng(0)
fit_ids = np.arange(150, emb.shape[0])
t0 = time.time()
for step in range(steps):
    ids = rng.choice(fit_ids, 8, replace=False)
    with torch.no_grad():
        x = torch.from_numpy(np.stack([emb[i] for i in ids]).astype(np.float32)).to(dev)
        xq = torch.stack([q.qdq(e) for e in x])
        if rng.random() < 0.5:
            x, xq = x.flip(-1), xq.flip(-1)
    loss = wloss(net(xq), x)
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if step % 250 == 0 or step == steps - 1:
        print(f"step {step} loss {float(loss):.5f} (no filter {float(wloss(xq, x)):.5f}) {time.time()-t0:.0f}s", flush=True)
net.eval()
torch.save(net.state_dict(), ROOT / "data" / "vq" / f"{name}.restorer.pt")
print("params", sum(p.numel() for p in net.parameters()))
recs = data.load_split("train")
ious = []
with torch.no_grad():
    for i in range(150):
        r = recs[i]
        e = torch.from_numpy(emb[i].astype(np.float32)).to(dev)
        xq = q.qdq(e)
        batch = torch.stack([e, xq, net(xq[None])[0]])
        for o in r["objects"]:
            ious.append(clicks.run_clicks(sam, batch, data.object_mask(r, o)))
ious = np.stack(ious); noc = clicks.noc(ious)
for j, n in enumerate(["fp16", name, name + " + filter"]):
    print(f"{n:24s} NoC@85 {noc[:, j].mean():.3f}  mIoU {np.round(ious[:, j].mean(0), 3)}")
d = noc[:, 1] - noc[:, 2]
print(f"filter saves {d.mean():+.3f} (se {d.std() / np.sqrt(len(d)):.3f}) on {len(d)} tuning objects")
