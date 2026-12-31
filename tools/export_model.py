#!/usr/bin/env python3
"""DiffuseEdit v1.0.1 - export InstructPix2Pix to an Android-ready ONNX bundle.

What it does
  1. Downloads InstructPix2Pix (needs internet ONCE, on this PC only).
  2. Fuses the LCM-LoRA into the U-Net so that ~4 steps are enough.
  3. Exports text encoder, VAE encoder, U-Net and VAE decoder to ONNX.
  4. Compresses text encoder + U-Net weights to 8 bits (see quantize.py).
  5. Writes model.properties (settings + checksums) and one model zip.

Usage
  python export_model.py --out ./model_out            # fast model (LCM)
  python export_model.py --out ./model_hq --no-lcm    # original 20-step model
"""
import argparse
import gc
import hashlib
import shutil
import time
import zipfile
from pathlib import Path

from env_check import check

check()  # stops with clear instructions if the wrong Python is used

import torch

from quantize import quantize_model

VERSION = "1.0.1"
OPSET = 17


# --------------------------------------------------------------------------
# Attention: emit ONE MultiHeadAttention node instead of MatMul/Softmax/MatMul.
# ONNX Runtime then works on small tiles rather than allocating the complete
# (tokens x tokens) matrix, which is what makes 512 px possible on a phone.
# --------------------------------------------------------------------------
class _MHA(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, heads):
        b, n, d = q.shape
        split = lambda t: t.view(b, -1, heads, d // heads).transpose(1, 2)
        out = torch.nn.functional.scaled_dot_product_attention(split(q), split(k), split(v))
        return out.transpose(1, 2).reshape(b, n, d)

    @staticmethod
    def symbolic(g, q, k, v, heads):
        out = g.op("com.microsoft::MultiHeadAttention", q, k, v, num_heads_i=heads)
        out.setType(q.type())
        return out


class OnnxAttnProcessor:
    """Drop-in diffusers attention processor used only while exporting."""

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, temb=None, *args, **kwargs):
        residual = hidden_states
        spatial = hidden_states.ndim == 4  # the VAE passes an image, not tokens
        if spatial:
            b, c, h, w = hidden_states.shape
            hidden_states = hidden_states.view(b, c, h * w).transpose(1, 2)
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
        context = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        out = _MHA.apply(attn.to_q(hidden_states), attn.to_k(context),
                         attn.to_v(context), attn.heads)
        out = attn.to_out[0](out)
        if spatial:
            out = out.transpose(1, 2).reshape(b, c, h, w)
        if attn.residual_connection:
            out = out + residual
        return out / attn.rescale_output_factor


# --------------------------------------------------------------------------
# Thin wrappers that give every graph one plain tensor in / tensor out API
# --------------------------------------------------------------------------
class TextEncoder(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids):
        return self.m(input_ids)[0]


class VaeEncoder(torch.nn.Module):
    """Returns the MODE of the latent distribution, NOT multiplied by 0.18215.
    InstructPix2Pix was trained with the unscaled image latent as condition."""

    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, image):
        moments = self.vae.quant_conv(self.vae.encoder(image))
        return moments.chunk(2, dim=1)[0]


class VaeDecoder(torch.nn.Module):
    def __init__(self, vae):
        super().__init__()
        self.vae = vae
        self.scale = vae.config.scaling_factor

    def forward(self, latent):
        return self.vae.decoder(self.vae.post_quant_conv(latent / self.scale))


class UNet(torch.nn.Module):
    def __init__(self, unet):
        super().__init__()
        self.unet = unet

    def forward(self, sample, timestep, text):
        return self.unet(sample, timestep, text, return_dict=False)[0]


def export(module, args, path, inputs, output, axes):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    with torch.no_grad():
        torch.onnx.export(module, args, str(path), input_names=inputs, output_names=[output],
                          dynamic_axes=axes, opset_version=OPSET, do_constant_folding=True,
                          custom_opsets={"com.microsoft": 1}, dynamo=False)
    print(f"  exported {path.name} in {time.time() - t:.0f} s")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def write_tokenizer(tokenizer, out):
    """vocab.txt: line number = token id. merges.txt: one merge per line."""
    vocab = tokenizer.get_vocab()
    by_id = sorted(vocab, key=vocab.get)
    assert [vocab[t] for t in by_id] == list(range(len(by_id))), "token ids are not contiguous"
    (out / "vocab.txt").write_text("\n".join(by_id) + "\n", encoding="utf-8", newline="\n")
    merges = sorted(tokenizer.bpe_ranks, key=tokenizer.bpe_ranks.get)
    (out / "merges.txt").write_text("\n".join(f"{a} {b}" for a, b in merges) + "\n",
                                    encoding="utf-8", newline="\n")


def build_bundle(pipe, out, lcm, bits, source, keep_float=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    work = out / "_float"
    pipe.unet.eval().set_attn_processor(OnnxAttnProcessor())
    pipe.vae.eval().set_attn_processor(OnnxAttnProcessor())
    pipe.text_encoder.eval()
    text_dim = pipe.unet.config.cross_attention_dim
    hw = lambda name: {name: {2: "height", 3: "width"}}

    print("Tokenizer")
    write_tokenizer(pipe.tokenizer, out)

    print("Text encoder")
    export(TextEncoder(pipe.text_encoder), (torch.zeros(1, 77, dtype=torch.int64),),
           work / "text_encoder" / "text_encoder.onnx", ["input_ids"], "embeddings", {})
    quantize_model(work / "text_encoder/text_encoder.onnx", out / "text_encoder.onnx", bits)
    pipe.text_encoder = None
    gc.collect()

    # The VAE stays in 32-bit float: it is small, and it decides pixel quality.
    print("VAE")
    export(VaeEncoder(pipe.vae), (torch.zeros(1, 3, 128, 192),), work / "enc/vae_encoder.onnx",
           ["image"], "latent", {**hw("image"), **hw("latent")})
    quantize_model(work / "enc/vae_encoder.onnx", out / "vae_encoder.onnx", 32)
    export(VaeDecoder(pipe.vae), (torch.zeros(1, 4, 16, 24),), work / "dec/vae_decoder.onnx",
           ["latent"], "image", {**hw("latent"), **hw("image")})
    quantize_model(work / "dec/vae_decoder.onnx", out / "vae_decoder.onnx", 32)
    scale = pipe.vae.config.scaling_factor
    pipe.vae = None
    gc.collect()

    print("U-Net (the big one, takes a few minutes)")
    export(UNet(pipe.unet), (torch.zeros(1, 8, 16, 24), torch.tensor([999], dtype=torch.int64),
                             torch.zeros(1, 77, text_dim)),
           work / "unet/unet.onnx", ["sample", "timestep", "text"], "noise",
           {**hw("sample"), **hw("noise")})
    pipe.unet = None
    gc.collect()
    quantize_model(work / "unet/unet.onnx", out / "unet.onnx", bits)
    if not keep_float:
        shutil.rmtree(work)

    names = ["vocab.txt", "merges.txt"]
    for m in ("text_encoder", "vae_encoder", "unet", "vae_decoder"):
        names += [f"{m}.onnx", f"{m}.onnx.data"]
    settings = {
        "format": "1", "exporter.version": VERSION, "source": source,
        "weight.bits": str(bits), "text.dim": str(text_dim), "vae.scale": str(scale),
        "scheduler": "lcm" if lcm else "ddim",
        "default.steps": "4" if lcm else "20", "max.steps": "12" if lcm else "50",
        "default.text.guidance": "2.0" if lcm else "7.5",
        "max.text.guidance": "5.0" if lcm else "15.0",
        "default.image.guidance": "1.0" if lcm else "1.5",
        "files": ",".join(names),
    }
    lines = [f"{k}={v}" for k, v in settings.items()]
    for n in names:
        lines += [f"size.{n}={(out / n).stat().st_size}", f"sha256.{n}={sha256(out / n)}"]
    (out / "model.properties").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    # Stored, not deflated: weights do not compress and the phone unpacks faster.
    zip_path = out / f"diffuse-edit-model-{settings['scheduler']}-v{VERSION}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:
        for n in ["model.properties", *names]:
            z.write(out / n, n)
    total = sum((out / n).stat().st_size for n in names)
    print(f"\nDone. Model files: {total / 1e6:.0f} MB\nCopy this file to the phone: {zip_path}")
    return zip_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", default="model_out")
    ap.add_argument("--model", default="timbrooks/instruct-pix2pix", help="Hugging Face id or local folder")
    ap.add_argument("--lora", default="latent-consistency/lcm-lora-sdv1-5")
    ap.add_argument("--no-lcm", action="store_true", help="keep the original 20-step model")
    ap.add_argument("--bits", type=int, choices=(4, 8), default=8, help="bits for linear layers (default 8)")
    ap.add_argument("--keep-float", action="store_true", help="keep the uncompressed ONNX files")
    a = ap.parse_args()

    from diffusers import StableDiffusionInstructPix2PixPipeline
    print(f"Loading {a.model}")
    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        a.model, torch_dtype=torch.float32, safety_checker=None, requires_safety_checker=False)
    source = a.model
    if not a.no_lcm:
        print(f"Fusing {a.lora}")
        pipe.load_lora_weights(a.lora)
        pipe.fuse_lora()
        pipe.unload_lora_weights()
        source += " + " + a.lora
    build_bundle(pipe, a.out, not a.no_lcm, a.bits, source, a.keep_float)


if __name__ == "__main__":
    main()
