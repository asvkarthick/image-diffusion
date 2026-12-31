#!/usr/bin/env python3
"""DiffuseEdit v1.0.1 - run the exported bundle on this PC.

Uses exactly the files and the algorithm of the Android app, so you can judge
quality and tune steps/guidance before copying the model to the phone.

  python preview_on_pc.py --model model_out --image photo.jpg --prompt "make it snowy"
"""
import argparse
import re
import time
from pathlib import Path

from env_check import check

check()  # stops with clear instructions if the wrong Python is used

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

ALPHAS = np.cumprod(1.0 - np.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=np.float64) ** 2)


def lcm_timesteps(n):
    origin = (np.arange(1, 51) * 20 - 1)[::-1]
    return [int(origin[int(i * 50 / n)]) for i in range(n)]


def lcm_step(x, eps, t, t_prev, noise):
    a = ALPHAS[t]
    x0 = (x - np.sqrt(1 - a) * eps) / np.sqrt(a)
    s = t * 10.0
    den = x0 * s / np.sqrt(s * s + 0.25) + x * 0.25 / (s * s + 0.25)
    if t_prev is None:
        return den
    return np.sqrt(ALPHAS[t_prev]) * den + np.sqrt(1 - ALPHAS[t_prev]) * noise


def ddim_timesteps(n):
    return [i * (1000 // n) + 1 for i in range(n)][::-1]


def ddim_step(x, eps, t, n):
    prev = t - 1000 // n
    a, b = ALPHAS[t], ALPHAS[max(prev, 0)]
    x0 = (x - np.sqrt(1 - a) * eps) / np.sqrt(a)
    return np.sqrt(b) * x0 + np.sqrt(1 - b) * eps


def fit_size(w, h, base):
    """Multiples of 64 with roughly base*base pixels and the closest aspect ratio."""
    best = None
    for cw in range(64, 1025, 64):
        for ch in range(64, 1025, 64):
            area = cw * ch / (base * base)
            if not 0.7 <= area <= 1.13:
                continue
            cost = abs(np.log((cw / ch) / (w / h))) + 0.3 * abs(np.log(area))
            if best is None or cost < best[0] - 1e-9:
                best = (cost, cw, ch)
    return best[1:]


class Tokenizer:
    def __init__(self, folder):
        from transformers import CLIPTokenizer
        import json
        import tempfile
        tokens = (folder / "vocab.txt").read_text(encoding="utf-8").split("\n")[:-1]
        tmp = Path(tempfile.mkdtemp())
        (tmp / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(tokens)}))
        (tmp / "merges.txt").write_text("#version: 0.2\n" + (folder / "merges.txt").read_text(encoding="utf-8"),
                                        encoding="utf-8")
        self.t = CLIPTokenizer(str(tmp / "vocab.json"), str(tmp / "merges.txt"))

    def __call__(self, text):
        return self.t(text, padding="max_length", max_length=77, truncation=True).input_ids


class Pipeline:
    def __init__(self, folder):
        self.dir = Path(folder)
        self.cfg = dict(re.split("=", l, maxsplit=1) for l in
                        (self.dir / "model.properties").read_text().splitlines())
        self.tok = Tokenizer(self.dir)
        self.s = {n: ort.InferenceSession(str(self.dir / f"{n}.onnx"), providers=["CPUExecutionProvider"])
                  for n in ("text_encoder", "vae_encoder", "unet", "vae_decoder")}

    def run(self, name, **feeds):
        return self.s[name].run(None, feeds)[0]

    def edit(self, image, prompt, steps, text_g, image_g, noises):
        """image: float32 [1,3,H,W] in -1..1. noises: one array per step (first = start latent)."""
        encode = lambda p: self.run("text_encoder", input_ids=np.array([self.tok(p)], np.int64))
        text, empty = encode(prompt), encode("")
        cond = self.run("vae_encoder", image=image)
        zero = np.zeros_like(cond)
        lcm = self.cfg["scheduler"] == "lcm"
        ts = lcm_timesteps(steps) if lcm else ddim_timesteps(steps)
        # eps = (1-sI) e(0,0) + (sI-sT) e(I,0) + sT e(I,T); skip terms with weight 0
        terms = [(1 - image_g, zero, empty), (image_g - text_g, cond, empty), (text_g, cond, text)]
        terms = [t for t in terms if abs(t[0]) > 1e-6]
        x = noises[0].astype(np.float32)
        for i, t in enumerate(ts):
            t0 = time.time()
            eps = sum(w * self.run("unet", sample=np.concatenate([x, c], 1),
                                   timestep=np.array([t], np.int64), text=e) for w, c, e in terms)
            if lcm:
                last = i == len(ts) - 1
                x = lcm_step(x, eps, t, None if last else ts[i + 1], None if last else noises[i + 1])
            else:
                x = ddim_step(x, eps, t, steps)
            x = x.astype(np.float32)
            print(f"  step {i + 1}/{len(ts)}  t={t}  {time.time() - t0:.1f} s")
        return self.run("vae_decoder", latent=x)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", default="model_out")
    ap.add_argument("--image", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out", default="edited.png")
    ap.add_argument("--size", type=int, default=384, choices=(256, 384, 512))
    ap.add_argument("--steps", type=int)
    ap.add_argument("--text-guidance", type=float)
    ap.add_argument("--image-guidance", type=float)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    p = Pipeline(a.model)
    steps = a.steps or int(p.cfg["default.steps"])
    tg = a.text_guidance if a.text_guidance is not None else float(p.cfg["default.text.guidance"])
    ig = a.image_guidance if a.image_guidance is not None else float(p.cfg["default.image.guidance"])
    img = ImageOps.exif_transpose(Image.open(a.image)).convert("RGB")
    w, h = fit_size(*img.size, a.size)
    img = ImageOps.fit(img, (w, h), Image.LANCZOS)
    arr = (np.asarray(img, np.float32) / 127.5 - 1).transpose(2, 0, 1)[None]
    rng = np.random.default_rng(a.seed)
    noises = [rng.standard_normal((1, 4, h // 8, w // 8), np.float32) for _ in range(steps)]
    print(f"{w}x{h}, {steps} steps, text guidance {tg}, image guidance {ig}")
    out = p.edit(arr, a.prompt, steps, tg, ig, noises)[0].transpose(1, 2, 0)
    Image.fromarray(np.clip((out + 1) * 127.5 + 0.5, 0, 255).astype(np.uint8)).save(a.out)
    print("Saved", a.out)


if __name__ == "__main__":
    main()
