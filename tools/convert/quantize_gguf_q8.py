#!/usr/bin/env python3
"""Quantize 2D matrix tensors of an F32/F16/BF16 GGUF to Q8_0.

Metadata arrays are copied with the gguf-py reader/writer type mapping
below (uint32/int/float/string and arrays thereof). Norms and vectors stay
as written; the depthwise ``ssm_conv1d`` taps also stay dense because the
LFM3 conv kernels read them as F16 device tensors, not through GEMM.
"""
import sys
import numpy as np
import gguf
from gguf import GGUFWriter, GGMLQuantizationType as QT, GGUFValueType as VT

def to_f32(data, ttype):
    if ttype == QT.F32: return data.astype(np.float32)
    if ttype == QT.F16: return data.astype(np.float32)
    if ttype == QT.BF16:
        u = data.astype(np.uint16).view(np.uint16) if data.dtype != np.uint16 else data
        return (u.astype(np.uint32) << 16).view(np.float32)
    raise ValueError(f'unsupported source type {ttype}')

def quant_q8_0(arr):
    rows, cols = arr.shape
    assert cols % 32 == 0, (rows, cols)
    b = arr.reshape(rows, cols // 32, 32)
    amax = np.abs(b).max(axis=-1)
    scale32 = np.where(amax == 0, 1.0, amax / 127.0).astype(np.float32)
    q = np.round(b / scale32[:, :, None]).clip(-127, 127).astype(np.int8)
    scale = scale32.astype(np.float16)
    out = np.empty((rows, cols // 32, 34), dtype=np.uint8)
    out[:, :, :2] = scale.view(np.uint8).reshape(rows, cols // 32, 2)
    # GGUF Q8_0 block: half d + int8 qs[32]; little-endian half bytes
    out[:, :, 2:] = q.view(np.uint8)
    return out.reshape(-1)

def main(src, dst):
    r = gguf.GGUFReader(src)
    w = GGUFWriter(dst, 'lfm3')
    for f in r.fields.values():
        if f.name.startswith('GGUF.'):
            continue
        v = f.contents()
        if isinstance(v, list):
            if v and isinstance(v[0], str):
                w.add_key_value(f.name, v, VT.ARRAY, sub_type=VT.STRING)
            elif v and isinstance(v[0], (int, np.integer)):
                w.add_key_value(f.name, [int(x) for x in v], VT.ARRAY, sub_type=VT.UINT32)
            elif v and isinstance(v[0], float):
                w.add_key_value(f.name, [float(x) for x in v], VT.ARRAY, sub_type=VT.FLOAT32)
            else:
                w.add_key_value(f.name, v, VT.ARRAY, sub_type=VT.STRING)
        elif isinstance(v, bool):
            w.add_key_value(f.name, v, VT.BOOL)
        elif isinstance(v, float):
            w.add_key_value(f.name, v, VT.FLOAT32)
        elif isinstance(v, int):
            w.add_key_value(f.name, v, VT.UINT32)
        elif isinstance(v, str):
            w.add_key_value(f.name, v, VT.STRING)
        else:
            raise ValueError(f'kv {f.name} type {type(v)}')
    nq = 0
    for t in r.tensors:
        shape = list(t.shape)  # gguf dims reversed vs numpy
        if len(shape) == 2 and t.tensor_type in (QT.F32, QT.F16, QT.BF16) and 'ssm_conv1d' not in t.name:
            # reader rows are [out, in]; in is the reduction dim
            data = t.data
            # numpy shape is reversed gguf shape; reduction (cols in gguf) = numpy last dim
            arr = to_f32(np.asarray(data), t.tensor_type)
            if arr.ndim == 2 and arr.shape[1] % 32 == 0:
                packed = quant_q8_0(arr)
                byte_shape = list(arr.shape[:-1]) + [arr.shape[-1] // 32 * 34]
                w.add_tensor(t.name, packed, raw_shape=byte_shape, raw_dtype=QT.Q8_0)
                nq += 1
                continue
        w.add_tensor(t.name, np.asarray(t.data).copy(), raw_shape=list(t.data.shape), raw_dtype=t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    print(f'quantized {nq} tensors -> {dst}')

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
