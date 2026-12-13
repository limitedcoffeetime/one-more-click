"""Full-precision click trajectories on the fitting images, for training a filter through the decoder.

For every object of train images START..END: the five simulated clicks (prompt coordinates and labels) and the
low-res mask logits after clicks 1-4 (each is the mask input of the next decoder call).
usage: 28_trajectories.py [START] [END] -> data/traj_train.npz, data/traj_train_outs.npy
"""
import sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from omc import clicks, data
from omc.model import Sam
ROOT = Path(__file__).resolve().parents[1]
start = int(sys.argv[1]) if len(sys.argv) > 1 else 150
end = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
sam = Sam(); dev = sam.device
recs = data.load_split("train")
emb = np.load(ROOT / "data" / "emb_train.npy", mmap_mode="r")
img, ncalls, coords, labels, outs = [], [], [], [], []
t0 = time.time()
for i in range(start, min(end, len(recs))):
    r = recs[i]
    e = torch.from_numpy(emb[i].astype(np.float32)).to(dev)
    for o in r["objects"]:
        _, calls = clicks.run_clicks(sam, e[None], data.object_mask(r, o), n_clicks=5, record=True)
        n = len(calls)
        c = np.zeros((5, 2), np.float32); l = np.full(5, -1, np.int32); m = np.zeros((4, 256, 256), np.float16)
        c[:n] = calls[-1]["coords"][:n]; l[:n] = calls[-1]["labels"][:n]
        for j in range(min(n, 4)):
            m[j] = calls[j]["out"].reshape(256, 256)
        img.append(i); ncalls.append(n); coords.append(c); labels.append(l); outs.append(m)
    if (i - start) % 100 == 99:
        print(i + 1 - start, len(img), f"{time.time()-t0:.0f}s", flush=True)
np.savez(ROOT / "data" / "traj_train.npz", img=np.array(img), ncalls=np.array(ncalls), coords=np.stack(coords), labels=np.stack(labels))
np.save(ROOT / "data" / "traj_train_outs.npy", np.stack(outs))
print("objects", len(img), "calls", int(np.sum(ncalls)), f"{time.time()-t0:.0f}s")
