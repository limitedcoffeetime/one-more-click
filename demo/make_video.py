"""Render demo/demo.mp4: the simulated annotator segmenting the same objects from three caches, side by side.

Each cache gets its own corrective clicks, exactly as in the evaluation: the first click is shared, and every later
click goes to the largest error of that cache's current mask. A cache stops receiving clicks once its mask reaches
85% IoU. The objects come from the fourth held-out set and are chosen by eye to show the typical outcome (see PICKS);
the evidence is the averages in the report, not these examples.

usage: uv run python demo/make_video.py [--sheet]      needs data/ from run_all.sh and ffmpeg on PATH
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from omc import clicks, codec, data, pq as pqm, restorer  # noqa: E402
from omc.model import Sam, to_prompt_coords  # noqa: E402

W, H, FPS = 1280, 720, 30
PANEL_W, PANEL_H, TOP = 400, 300, 150
BLUE, GREEN, RED, INK, MUTED = (37, 125, 224), (25, 195, 125), (192, 57, 43), (27, 27, 27), (105, 105, 105)
RES = json.load(open(ROOT / "results" / "summary_click_filter.json"))
PACKED = json.load(open(ROOT / "results" / "summary_vq.json"))["packed"]["val2"]
KB = {n: PACKED[n]["mean"] / 1024 for n in ("pca_u32", "vq_sens_4")}
NAMES = [("Full cache", "2 MB"), ("PCA baseline", f"{KB['pca_u32']:.0f} KB"), ("Ours", f"{KB['vq_sens_4']:.1f} KB")]


def font(size, bold=False):
    for path, idx in (("/System/Library/Fonts/HelveticaNeue.ttc", 1 if bold else 0), ("/System/Library/Fonts/Helvetica.ttc", 1 if bold else 0)):
        try:
            return ImageFont.truetype(path, size, index=idx)
        except OSError:
            pass
    return ImageFont.load_default(size)


@torch.inference_mode()
def trajectory(sam, batch, gt):
    """Per cache: list of (clicks so far, mask, IoU) for each click until 85% IoU or five clicks."""
    b, dev = batch.shape[0], batch.device
    gt_t = torch.from_numpy(gt).to(dev)
    coords = np.zeros((b, clicks.N_CLICKS, 2), np.float32)
    labels = np.full((b, clicks.N_CLICKS), -1, np.int32)
    coords[:, 0] = clicks.deepest_point(gt)
    labels[:, 0] = 1
    out, done, mask_in = [[] for _ in range(b)], [False] * b, None
    for k in range(clicks.N_CLICKS):
        c = torch.from_numpy(to_prompt_coords(coords[:, : k + 1], gt.shape)).to(dev)
        low, _, _ = sam.step(batch, c, torch.from_numpy(labels[:, : k + 1]).to(dev), mask_in)
        pred = (sam.upsample(low, gt.shape)[:, 0] > 0)
        iou = ((pred & gt_t).sum((1, 2)).float() / (pred | gt_t).sum((1, 2)).clamp(min=1)).cpu().numpy()
        pred = pred.cpu().numpy()
        for j in range(b):
            if not done[j]:
                out[j].append(([(float(x), float(y), int(l)) for (x, y), l in zip(coords[j, : k + 1], labels[j, : k + 1])], pred[j], float(iou[j])))
                done[j] = iou[j] >= clicks.IOU_TARGET
            if k + 1 < clicks.N_CLICKS:
                nc = clicks.next_click(pred[j], gt)
                if nc is not None:
                    coords[j, k + 1], labels[j, k + 1] = nc[:2], nc[2]
        mask_in = low
    return out


# (image index, object index) in the fourth held-out set, chosen by eye from `make_video.py --sheet` among the
# candidates that candidates() returns: two where all three caches need the same clicks (the common case) and two
# where the PCA baseline needs at least two more.
PICKS = [(58, 0), (39, 0), (44, 1), (50, 1)]


def candidates(sam, recs, emb, caches, limit=28):
    """Objects where the full cache needs at most two clicks and ours needs the same number. kind is 'gap' when the
    PCA baseline needs at least two more clicks and 'tie' when all three need the same."""
    out = []
    for i, r in enumerate(recs):
        if r["width"] < r["height"]:
            continue
        e = torch.from_numpy(emb[i].astype(np.float32)).to(sam.device)
        batch = torch.stack([f(e) for f in caches])
        for oi, o in enumerate(r["objects"]):
            gt = data.object_mask(r, o)
            if not 0.06 <= gt.mean() <= 0.6:
                continue
            noc = clicks.noc(clicks.run_clicks(sam, batch, gt))
            if noc[0] <= 2 and noc[2] == noc[0] and (noc[1] >= noc[0] + 2 or noc[1] == noc[0]):
                out.append((i, oi, gt, batch, "gap" if noc[1] > noc[0] else "tie", noc.tolist()))
        if len(out) >= limit:
            break
    return out


def sheet(recs, cands, path):
    """Contact sheet of the candidates, to choose PICKS from."""
    tiles = []
    for i, oi, gt, _, kind, noc in cands:
        t = panel(data.load_image(recs[i]), gt, ([], gt, 1.0), True)
        im = Image.new("RGB", (PANEL_W, PANEL_H + 34), "white")
        im.paste(Image.fromarray(t), ((PANEL_W - t.shape[1]) // 2, 34))
        ImageDraw.Draw(im).text((6, 4), f"({i}, {oi})  {kind}  clicks {noc}", font=font(20, True), fill=INK)
        tiles.append(im)
    cols = 4
    out = Image.new("RGB", (cols * PANEL_W, (len(tiles) + cols - 1) // cols * (PANEL_H + 34)), "white")
    for k, t in enumerate(tiles):
        out.paste(t, (k % cols * PANEL_W, k // cols * (PANEL_H + 34)))
    out.save(path)


def panel(img, gt, step, show_mask):
    """One cache's view: the image, its mask so far, the true outline, and its clicks."""
    cl, mask, _ = step
    show = img.astype(np.float32)
    if show_mask:
        show *= 0.4
        show[mask] = 0.5 * np.array(BLUE, np.float32) + 0.5 * img[mask]
    show = show.clip(0, 255).astype(np.uint8)
    s = min(PANEL_W / img.shape[1], PANEL_H / img.shape[0])
    show = cv2.resize(show, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    small = cv2.resize(gt.astype(np.uint8), show.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    for cnt in cv2.findContours(small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        for a in range(0, len(cnt), 6):  # dashed outline of the true object
            cv2.polylines(show, [cnt[a:a + 3]], False, (255, 255, 255), 1, cv2.LINE_AA)
    for x, y, l in cl:
        cv2.circle(show, (round(x * s), round(y * s)), 7, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(show, (round(x * s), round(y * s)), 5, GREEN if l else RED, -1, cv2.LINE_AA)
    return show


def frame(img, gt, traj, k, show_mask, title, final=False):
    """Frame after click k (0-based) on every cache that is still clicking."""
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    d.text((40, 28), "One More Click", font=font(34, True), fill=INK)
    d.text((40, 76), title, font=font(20), fill=MUTED)
    gap = (W - 3 * PANEL_W) // 4
    for j, (name, size) in enumerate(NAMES):
        x = gap + j * (PANEL_W + gap)
        steps = traj[j]
        kk = min(k, len(steps) - 1)
        stopped = kk < k or (kk == len(steps) - 1 and show_mask)
        d.text((x, TOP), name, font=font(24, True), fill=BLUE if name == "Ours" else INK)
        d.text((x + PANEL_W, TOP + 2), size, font=font(24, True), fill=INK, anchor="ra")
        view = panel(img, gt, steps[kk], show_mask or kk < k)
        im.paste(Image.fromarray(view), (x + (PANEL_W - view.shape[1]) // 2, TOP + 44))
        y = TOP + 44 + PANEL_H + 18
        iou = steps[kk][2]
        ok = iou >= clicks.IOU_TARGET
        if show_mask or kk < k:
            if ok:
                d.text((x, y), f"Done in {kk + 1} click{'s' if kk else ''}", font=font(24, True), fill=GREEN)
            elif stopped and kk == clicks.N_CLICKS - 1:
                d.text((x, y), "Still short after 5 clicks", font=font(24, True), fill=RED)
            else:
                d.text((x, y), f"Click {kk + 1}: wrong, click again", font=font(24, True), fill=RED)
            d.text((x, y + 36), f"overlap with the true object {int(100 * iou)}%", font=font(18), fill=MUTED)
        else:
            d.text((x, y), f"Click {kk + 1}", font=font(24, True), fill=INK)
    d.text((40, H - 46), "Green dot: object click.  Red dot: background click.  Blue: the mask SAM returns.  Dashed: the true object.  "
           "Target: 85% overlap.", font=font(17), fill=MUTED)
    return np.asarray(im)


def card(lines):
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    y = 190
    for text, size, bold, color in lines:
        d.text((W // 2, y), text, font=font(size, bold), fill=color, anchor="ma")
        y += int(size * 1.75)
    return np.asarray(im)


def main():
    sam = Sam()
    dev = sam.device
    recs = data.load_split("val4")
    emb = np.load(ROOT / "data" / "emb_val4.npy", mmap_mode="r")
    pca = codec.load_pca(ROOT / "data" / "pca.npz", dev)
    q = pqm.load_codecs(ROOT, dev)["vq_sens_4"]
    net = restorer.load(ROOT / "data" / "vq" / "vq_sens_4.feat_big.pt", dev)
    caches = [lambda e: e, lambda e: pca.qdq(e, 32, 2), lambda e: net(q.qdq(e)[None])[0]]
    with torch.inference_mode():
        if "--sheet" in sys.argv:
            path = Path(__file__).resolve().parent / "candidates.png"
            sheet(recs, candidates(sam, recs, emb, caches), path)
            return print("wrote", path)
        picks = []
        for i, oi in PICKS:
            e = torch.from_numpy(emb[i].astype(np.float32)).to(dev)
            picks.append((i, data.object_mask(recs[i], recs[i]["objects"][oi]), torch.stack([f(e) for f in caches])))
    out = Path(__file__).resolve().parent / "demo.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(out)],
                          stdin=subprocess.PIPE)

    def hold(f, seconds):
        for _ in range(round(seconds * FPS)):
            ff.stdin.write(f.tobytes())

    hold(card([("One More Click", 54, True, INK), ("Compressing SAM's cached image embedding", 28, False, INK),
               ("The same object, segmented from three caches of the same image.", 24, False, MUTED),
               ("A simulated annotator clicks until the mask overlaps the true object by 85%.", 24, False, MUTED)]), 4.5)
    total = np.zeros(3)
    for a, (i, gt, batch) in enumerate(picks):
        img = data.load_image(recs[i])
        traj = trajectory(sam, batch, gt)
        total += [len(t) if t[-1][2] >= clicks.IOU_TARGET else clicks.N_CLICKS + 1 for t in traj]
        title = f"Object {a + 1} of {len(picks)}. Every cache gets the same first click, then its own corrections."
        for k in range(max(len(t) for t in traj)):
            hold(frame(img, gt, traj, k, False, title), 0.9)
            hold(frame(img, gt, traj, k, True, title), 1.7)
        hold(frame(img, gt, traj, clicks.N_CLICKS, True, title), 1.6)
    t = RES["table"]
    hold(card([(f"On {RES['n_objects']} held-out objects", 30, False, MUTED),
               (f"Full cache, 2 MB: {t['fp16']['noc']:.2f} clicks per object", 34, True, INK),
               (f"PCA baseline, {NAMES[1][1]}: {t['pca_u32']['noc']:.2f} clicks", 34, True, INK),
               (f"Ours, {NAMES[2][1]}: {t['vq_sens_4+feat_big']['noc']:.2f} clicks", 34, True, BLUE),
               (f"{2097152 / PACKED['vq_sens_4']['mean']:.0f} times smaller for "
                f"{RES['tests']['cost:vq_sens_4']['clicks_saved']:.2f} extra clicks per object.", 26, False, INK),
               ("The four examples were chosen by hand: two where the caches agree, two where PCA needs more clicks.", 20, False, MUTED)]), 6)
    ff.stdin.close()
    ff.wait()
    print("wrote", out, "clicks on these examples (full, PCA, ours):", total)


if __name__ == "__main__":
    main()
