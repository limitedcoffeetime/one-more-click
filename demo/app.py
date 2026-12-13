"""Side-by-side demo: click an object and compare the masks SAM returns from four caches of the same image.

The four caches are the uncompressed FP16 embedding (2 MB), the PCA baseline with scalar codes, and our codec at
8 and 4 bytes per position with its clean-up filter. Every cache receives the same clicks. Sizes are the real packed
files for the image on screen.

usage: uv run python demo/app.py [--port 8760] [--host 127.0.0.1] [--device cpu|mps|cuda]
The default is the report's cost setting, four CPU threads, where reopening a cache is several times faster than
running the encoder again.
Needs ./setup.sh to have run once (model checkpoint and the fitted codec).
"""
import argparse
import base64
import io
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from omc import codec, pq as pqm, restorer  # noqa: E402
from omc.entropy import ContextModel  # noqa: E402
from omc.model import Sam, to_prompt_coords  # noqa: E402

HERE = Path(__file__).resolve().parent
EXAMPLES = sorted((HERE / "examples").glob("*.jpg"))
MAX_SIDE = 900          # images are shown at most this large
BLUE = np.array((37, 125, 224), dtype=np.float32)
LOCK = threading.Lock()


class Demo:
    def __init__(self, device: str = "cpu"):
        self.sam = Sam(device)
        dev = self.dev = self.sam.device
        vq = pqm.load_codecs(ROOT, dev)
        self.pca = codec.load_pca(ROOT / "data" / "pca.npz", dev)
        self.pca_ctx = ContextModel.load(ROOT / "data" / "pca.ctx.npz").first(32)
        self.ours = []
        for name, tag in (("vq_sens_8", "restorer"), ("vq_sens_4", "feat_big")):
            self.ours.append((vq[name], ContextModel.load(ROOT / "data" / "vq" / f"{name}.ctx.npz"),
                              restorer.load(ROOT / "data" / "vq" / f"{name}.{tag}.pt", dev)))
        self.open(np.zeros((480, 640, 3), np.uint8))   # warm-up, so the first real image shows steady-state timings
        self.masks([[320, 240, 1]])
        self.image = None

    @torch.inference_mode()
    def open(self, rgb: np.ndarray) -> dict:
        """Encode an image once, write the four caches, and reopen each of them."""
        h, w = rgb.shape[:2]
        if max(h, w) > MAX_SIDE:
            s = MAX_SIDE / max(h, w)
            rgb = np.asarray(Image.fromarray(rgb).resize((round(w * s), round(h * s)), Image.LANCZOS))
        t0 = time.perf_counter()
        emb = self.sam.encode(self.sam.preprocess(rgb))[0].float()
        self._sync()
        enc_ms = 1000 * (time.perf_counter() - t0)
        fp16 = emb.half().float()                      # what an FP16 cache returns
        caches = [dict(name="Full cache", tag="uncompressed", detail="256 floats x 16 bits = 512 bytes", bytes=emb.numel() * 2, emb=fp16, reopen_ms=None)]
        sidx = self.pca.indices(emb, 32, 2).cpu().numpy().astype(np.uint8).reshape(64, 64, 32)
        caches.append(dict(name="PCA baseline", tag="PCA, scalar codes", detail="32 codes x 2 bits = 8 bytes", bytes=2 * 32 + len(self.pca_ctx.encode(sidx)),
                           emb=self.pca.qdq(emb, 32, 2), reopen_ms=None))
        for q, ctx, net in self.ours:
            g = len(q.groups)
            blob = ctx.encode(q.encode(emb).cpu().numpy().astype(np.uint8).reshape(64, 64, g))
            t0 = time.perf_counter()                   # reopening: unpack, look up the codebooks, clean up
            idx = torch.from_numpy(ctx.decode(blob).reshape(-1, g).astype(np.int64)).to(self.dev)
            e = net(q.decode(idx)[None])[0]
            self._sync()
            caches.append(dict(name="Ours" if g == 8 else "Ours, smaller", tag="ours",
                               detail=f"{g} codes x 1 byte = {g} bytes", bytes=len(blob), emb=e,
                               reopen_ms=1000 * (time.perf_counter() - t0)))
        self.image, self.batch, self.caches, self.enc_ms = rgb, torch.stack([c["emb"] for c in caches]), caches, enc_ms
        return self.masks([])

    def _sync(self):
        if self.dev == "mps":
            torch.mps.synchronize()

    @torch.inference_mode()
    def masks(self, clicks: list) -> dict:
        """Replay the clicks on every cache. clicks: [[x, y, label], ...] in pixels of the shown image."""
        hw = self.image.shape[:2]
        b = self.batch.shape[0]
        pred, mask_in, ms = None, None, 0.0
        for k in range(len(clicks)):
            xy = np.array([[c[:2] for c in clicks[: k + 1]]] * b, dtype=np.float32)
            lab = torch.tensor([[int(c[2]) for c in clicks[: k + 1]]] * b, dtype=torch.int32, device=self.dev)
            t0 = time.perf_counter()
            low, _, _ = self.sam.step(self.batch, torch.from_numpy(to_prompt_coords(xy, hw)).to(self.dev), lab, mask_in)
            self._sync()
            ms = 1000 * (time.perf_counter() - t0) / b
            pred, mask_in = (self.sam.upsample(low, hw)[:, 0] > 0).cpu().numpy(), low
        img = self.image.astype(np.float32)
        ref = None if pred is None else pred[0]
        out = []
        for j, c in enumerate(self.caches):
            show = img.copy()
            agree = None
            if pred is not None:
                show *= 0.4
                show[pred[j]] = 0.5 * BLUE + 0.5 * img[pred[j]]
                agree = float((pred[j] & ref).sum() / max((pred[j] | ref).sum(), 1))
            buf = io.BytesIO()
            Image.fromarray(show.clip(0, 255).astype(np.uint8)).save(buf, "JPEG", quality=88)
            out.append(dict(name=c["name"], tag=c["tag"], detail=c["detail"], bytes=c["bytes"], ratio=self.caches[0]["bytes"] / c["bytes"],
                            reopen_ms=c["reopen_ms"], agree=agree, jpeg=base64.b64encode(buf.getvalue()).decode()))
        return dict(width=hw[1], height=hw[0], caches=out, encoder_ms=self.enc_ms, click_ms=ms,
                    device="four CPU threads" if self.dev == "cpu" else self.dev)


class Handler(BaseHTTPRequestHandler):
    demo: Demo = None

    def log_message(self, *a):
        pass

    def _send(self, body: bytes, ctype: str, code: int = 200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            return self._send((HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/examples":
            return self._send(json.dumps([p.name for p in EXAMPLES]).encode(), "application/json")
        if self.path.startswith("/examples/"):
            p = HERE / "examples" / Path(self.path).name
            if p in EXAMPLES:
                return self._send(p.read_bytes(), "image/jpeg")
        self._send(b"not found", "text/plain", 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        if n > 25 * 2**20:
            return self._send(b"too large", "text/plain", 413)
        body = self.rfile.read(n)
        try:
            with LOCK:
                if self.path == "/api/open":          # {"example": name} or raw image bytes
                    if self.headers.get("Content-Type", "").startswith("application/json"):
                        p = HERE / "examples" / Path(json.loads(body)["example"]).name
                        if p not in EXAMPLES:
                            return self._send(b"unknown example", "text/plain", 404)
                        body = p.read_bytes()
                    rgb = np.asarray(Image.open(io.BytesIO(body)).convert("RGB"))
                    res = self.demo.open(rgb)
                elif self.path == "/api/clicks":      # {"clicks": [[x, y, label], ...]}
                    if self.demo.image is None:
                        return self._send(b"open an image first", "text/plain", 400)
                    res = self.demo.masks(json.loads(body)["clicks"][:20])
                else:
                    return self._send(b"not found", "text/plain", 404)
            self._send(json.dumps(res).encode(), "application/json")
        except Exception as ex:  # report the problem to the page instead of dropping the connection
            self._send(repr(ex).encode(), "text/plain", 500)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8760)
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to reach the demo from another device")
    ap.add_argument("--device", default="cpu", help="cpu (default, four threads as in the report), mps or cuda")
    a = ap.parse_args()
    torch.set_num_threads(4)
    Handler.demo = Demo(a.device)
    print(f"One More Click demo on http://{a.host}:{a.port}/  (device: {Handler.demo.dev})", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
