#!/usr/bin/env python3
"""DiffuseEdit v1.0.1 - weight-only compression of ONNX models.

Only WEIGHTS are compressed; activations stay float32, so no calibration
images are needed and quality loss stays small.

  Linear (MatMul / Gemm) -> MatMulNBits, blocks of 32 weights share a scale.
                            ONNX Runtime has CPU kernels made for this format.
  Conv                   -> int8 weight, one scale per output channel, then
                            DequantizeLinear in front of a normal float Conv.
  Embedding (Gather)     -> float16 table, looked-up rows cast to float32.
  Everything else        -> unchanged float32.

Weights are read and written one tensor at a time, so a 3.4 GB U-Net does not
have to fit in memory twice.
"""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.external_data_helper import ExternalDataInfo, uses_external_data

BLOCK = 32
SMALL = 1024  # tensors below this many elements stay inside the .onnx file
ALIGN = 4096  # page alignment lets ONNX Runtime memory-map every tensor


def _read(t, folder):
    if not uses_external_data(t):
        return numpy_helper.to_array(t)
    info = ExternalDataInfo(t)
    dtype = helper.tensor_dtype_to_np_dtype(t.data_type)
    return np.fromfile(folder / info.location, dtype=dtype, count=int(np.prod(t.dims)),
                       offset=info.offset or 0).reshape(tuple(t.dims))


def pack_nbits(w, bits):
    """w: [K, N] MatMul weight -> (packed uint8 [N, blocks, bytes], scales, zero points)."""
    k, n = w.shape
    blocks = -(-k // BLOCK)
    a = np.zeros((n, blocks * BLOCK), np.float32)
    a[:, :k] = w.T
    a = a.reshape(n, blocks, BLOCK)
    lo = np.minimum(a.min(-1), 0)
    hi = np.maximum(a.max(-1), 0)
    levels = (1 << bits) - 1
    scale = (hi - lo) / levels
    scale[scale == 0] = 1.0
    zero = np.clip(np.round(-lo / scale), 0, levels)
    q = np.clip(np.round(a / scale[..., None] + zero[..., None]), 0, levels).astype(np.uint8)
    zero = zero.astype(np.uint8)
    if bits == 4:  # two values per byte, low nibble first
        q = q[..., 0::2] | (q[..., 1::2] << 4)
        if blocks % 2:
            zero = np.pad(zero, ((0, 0), (0, 1)))
        zero = zero[:, 0::2] | (zero[:, 1::2] << 4)
    return q, scale.astype(np.float32).reshape(-1), zero.reshape(-1)


def quantize_model(src, dst, bits):
    """bits = 4 or 8 for linear layers (convolutions use 8), or 32 to only repack."""
    src, dst = Path(src), Path(dst)
    model = onnx.load(str(src), load_external_data=False)
    g = model.graph
    init = {t.name: t for t in g.initializer}
    uses = {}
    for node in g.node:
        for i in node.input:
            uses[i] = uses.get(i, 0) + 1
    kept, new_init, stats = [], [], {"linear": 0, "conv": 0, "embedding": 0}
    data_path = dst.with_name(dst.name + ".data")

    with open(data_path, "wb") as f:
        def emit(name, arr):
            arr = np.ascontiguousarray(arr)
            t = TensorProto(name=name, data_type=helper.np_dtype_to_tensor_dtype(arr.dtype))
            t.dims.extend(arr.shape)
            if arr.size < SMALL:
                t.raw_data = arr.tobytes()
            else:
                f.write(b"\0" * (-f.tell() % ALIGN))
                t.data_location = TensorProto.EXTERNAL
                for key, val in (("location", data_path.name), ("offset", f.tell()), ("length", arr.nbytes)):
                    t.external_data.add(key=key, value=str(val))
                arr.tofile(f)
                f.flush()
            new_init.append(t)

        def weight(node, index):
            """Large float weight used by this node alone, else None."""
            if bits == 32 or len(node.input) <= index:
                return None
            t = init.get(node.input[index])
            if t is None or t.data_type != TensorProto.FLOAT or uses[t.name] != 1:
                return None
            return t if int(np.prod(t.dims)) >= 4 * SMALL else None

        done = set()
        for idx, node in enumerate(g.node):
            attr = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            t = None
            if node.op_type in ("MatMul", "Gemm"):
                t = weight(node, 1)
                plain_gemm = (attr.get("alpha", 1.0) == 1.0 and attr.get("beta", 1.0) == 1.0
                              and not attr.get("transA", 0))
                if t is not None and len(t.dims) == 2 and (node.op_type == "MatMul" or plain_gemm):
                    w = _read(t, src.parent)
                    if attr.get("transB", 0):
                        w = w.T
                    q, s, z = pack_nbits(w, bits)
                    base = t.name
                    emit(base + "_q", q)
                    emit(base + "_scale", s)
                    emit(base + "_zero", z)
                    bias = node.input[2] if len(node.input) > 2 else None
                    out = node.output[0] + ("_nobias" if bias else "")
                    kept.append(helper.make_node(
                        "MatMulNBits", [node.input[0], base + "_q", base + "_scale", base + "_zero"], [out],
                        name=node.name or f"linear_{idx}", domain="com.microsoft",
                        K=w.shape[0], N=w.shape[1], bits=bits, block_size=BLOCK, accuracy_level=4))
                    if bias:
                        kept.append(helper.make_node("Add", [out, bias], [node.output[0]],
                                                     name=f"linear_{idx}_bias"))
                    done.add(base)
                    stats["linear"] += 1
                    continue
            elif node.op_type == "Conv":
                t = weight(node, 1)
                if t is not None:
                    w = _read(t, src.parent)
                    s = np.abs(w).reshape(w.shape[0], -1).max(1) / 127.0
                    s[s == 0] = 1.0
                    q = np.clip(np.round(w / s.reshape(-1, *[1] * (w.ndim - 1))), -127, 127).astype(np.int8)
                    emit(t.name + "_q", q)
                    emit(t.name + "_scale", s.astype(np.float32))
                    emit(t.name + "_zero", np.zeros(w.shape[0], np.int8))
                    kept.append(helper.make_node(
                        "DequantizeLinear", [t.name + "_q", t.name + "_scale", t.name + "_zero"],
                        [t.name + "_f"], name=f"dq_{idx}", axis=0))
                    node.input[1] = t.name + "_f"
                    done.add(t.name)
                    stats["conv"] += 1
            elif node.op_type == "Gather":
                t = weight(node, 0)
                if t is not None:
                    emit(t.name + "_f16", _read(t, src.parent).astype(np.float16))
                    out = node.output[0]
                    node.input[0] = t.name + "_f16"
                    node.output[0] = out + "_f16"
                    kept += [node, helper.make_node("Cast", [out + "_f16"], [out], name=f"cast_{idx}",
                                                    to=TensorProto.FLOAT)]
                    done.add(t.name)
                    stats["embedding"] += 1
                    continue
            kept.append(node)
        for t in g.initializer:
            if t.name not in done:
                emit(t.name, _read(t, src.parent))
        if f.tell() == 0:
            f.write(b"\0" * ALIGN)

    del g.node[:], g.initializer[:]
    g.node.extend(kept)
    g.initializer.extend(new_init)
    if not any(o.domain == "com.microsoft" for o in model.opset_import):
        model.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    onnx.save(model, str(dst))
    before = sum(p.stat().st_size for p in src.parent.iterdir())
    after = dst.stat().st_size + data_path.stat().st_size
    print(f"  packed {dst.name}: {before / 1e6:.0f} -> {after / 1e6:.0f} MB {stats}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--bits", type=int, choices=(4, 8, 32), default=8)
    a = ap.parse_args()
    quantize_model(a.src, a.dst, a.bits)
