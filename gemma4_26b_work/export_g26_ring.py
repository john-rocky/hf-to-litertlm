"""Export a sparse F32 checkpoint with memory-mapped expert weights.

BF16_DIR supplies the original weights. FLAT_EXPECT lists the flattened file sizes
and digests. DELETE_BF16 releases the shards after all flattened files match.
STOP_AT_DECODER_QUANT retains the float decoder before quantization.
"""
import atexit
from collections import Counter
from datetime import datetime, timezone
import gc
import hashlib
import json
import mmap
import os
from pathlib import Path
import sys

from litert_torch.generative.export_hf import export_main
import numpy as np
from safetensors import safe_open
import torch
from torch import nn
from litert_torch.backend import inline_consts
from litert_torch.generative.export_hf.core import export_lib, quantization
from litert_torch.generative.layers import moe

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from quantizer_compat import quantizer, recipe as recipes, uniform_quantize_tensor as uniform

run = Path.cwd()
cut = any(a.startswith('--model=') and Path(a.split('=', 1)[1]).name == 'ckpt-six-layers' for a in sys.argv)
totals = Counter()
floor = np.float32(2**-14)
BF16 = os.environ.get('BF16_DIR')
bf16_map = json.load(open(Path(BF16)/'model.safetensors.index.json'))['weight_map'] if BF16 else None
expect = None
if os.environ.get('FLAT_EXPECT'):
    expect = {}
    for row in open(os.environ['FLAT_EXPECT']):
        rel, size, digest = row.rstrip('\n').split('\t')
        expect[rel] = (int(size), digest)
STOP = os.environ.get('STOP_AT_DECODER_QUANT') == '1'
REUSE = os.environ.get('FLAT_REUSE') == '1'
if REUSE and (expect is None or BF16):
    raise SystemExit('FLAT_REUSE=1 needs FLAT_EXPECT and refuses BF16_DIR')


def log(*args):
    print(datetime.now(timezone.utc).isoformat(), *args, flush=True)


stock_scale = uniform.tensor_zp_scale_from_min_max


def floored(min_value, max_value, num_bits, symmetric, granularity, *args, **kwargs):
    zp, scale = stock_scale(min_value, max_value, num_bits, symmetric, granularity, *args, **kwargs)
    if num_bits == 4 and uniform.is_blockwise(granularity):
        if not symmetric:
            raise ValueError('Asymmetric blockwise int4 outside scale floor implementation')
        low = scale < floor
        raised = int(np.count_nonzero(low))
        totals['floor_calls'] += 1
        totals['floor_raised'] += raised
        if raised:
            scale = np.maximum(scale, floor)
    return zp, scale


uniform.tensor_zp_scale_from_min_max = floored
log('PATCHED', uniform.__file__, 'tensor_zp_scale_from_min_max')
stock_clamp = inline_consts._clamp_inf_values


def readonly_clamp(tensor):
    if torch.is_floating_point(tensor):
        totals['clamp_checked'] += 1
        flat = tensor.reshape(-1)
        for block in flat.split(1 << 26):
            if torch.isinf(block).any().item():
                totals['clamp_applied'] += 1
                return stock_clamp(tensor.clone())
    return tensor


inline_consts._clamp_inf_values = readonly_clamp
log('PATCHED inline_consts._clamp_inf_values')


@quantization.progress.task('Quantize model')
def quantize_model(model_path, quantization_recipe):
    model_path = str(model_path)
    out = model_path.removesuffix('.tflite').removesuffix('_quantized') + '_quantized.tflite'
    if quantization_recipe.endswith('.json'):
        recipe = quantization_recipe
    elif quantization_recipe in quantization._LOCAL_QUANTIZATION_RECIPES:
        recipe = quantization._LOCAL_QUANTIZATION_RECIPES[quantization_recipe]()
    else:
        recipe = vars(recipes)[quantization_recipe]()
    log('QUANTIZE_BEGIN', model_path, os.path.getsize(model_path), '->', out)
    # The stock pipeline unlinks the float intermediate. Preserve full-run files
    # without changing the exporter configuration or copying their data.
    if not cut:
        retained = run/'out-full'/'float'/Path(model_path).name
        retained.parent.mkdir(exist_ok=True)
        if not retained.exists():
            os.link(model_path, retained)
        if STOP and Path(model_path).name == 'model.tflite':
            log('STOP_AT_DECODER_QUANT', model_path, os.path.getsize(model_path), 'retained', retained)
            summary()
            os._exit(0)
    with open(model_path, 'rb') as src:
        mapping = mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ)
    qt = quantizer.Quantizer(memoryview(mapping))
    qt.load_quantization_recipe(recipe)
    qt.quantize(serialize_to_path=out)
    totals['quantized_files'] += 1
    log('QUANTIZE_END', out, os.path.getsize(out))
    return out


quantization.quantize_model = quantize_model
log('PATCHED quantization.quantize_model read-only mmap input, serialize_to_path output')
stock_flatten = export_lib.pre_flatten_model_experts


def reused_weight(layer, name, weight):
    if weight.dtype != torch.float32:
        raise ValueError(f'{layer}.{name} dtype {weight.dtype}')
    shape = tuple(moe.flatten_expert_weight(torch.empty(weight.shape, dtype=weight.dtype, device='meta')).shape)
    rel = f'flat/{layer}.{name}.f32'
    path = run/rel
    size = path.stat().st_size
    sha = hashlib.sha256()
    with path.open('rb') as src:
        for block in iter(lambda: src.read(1 << 24), b''):
            sha.update(block)
    digest = sha.hexdigest()
    log('FLAT_REUSED', rel, size, digest)
    if expect.get(rel) != (size, digest) or size != 4 * int(np.prod(shape)):
        raise ValueError(f'{rel}: {size} {digest} shape {shape} differs from FLAT_EXPECT {expect.get(rel)}')
    totals['flat_matched'] += 1
    totals['flat_reused'] += 1
    array = np.memmap(path, mode='r', dtype='float32', shape=shape)
    return nn.Parameter(torch.from_numpy(array))


def mapped_weight(layer, name, weight):
    if REUSE:
        return reused_weight(layer, name, weight)
    flat = moe.flatten_expert_weight(weight)
    if flat.dtype != torch.float32:
        raise ValueError(f'{layer}.{name} dtype {flat.dtype}')
    rel = f'flat/{layer}.{name}.f32'
    path = run/rel
    data = np.ascontiguousarray(flat.numpy())
    digest = hashlib.sha256(memoryview(data).cast('B')).hexdigest()
    with path.open('wb') as dst:
        data.tofile(dst)
        dst.flush()
        os.fsync(dst.fileno())
    log('FLAT', rel, data.nbytes, digest)
    if expect is not None:
        if expect.get(rel) != (data.nbytes, digest):
            raise ValueError(f'{rel}: {data.nbytes} {digest} differs from FLAT_EXPECT {expect.get(rel)}')
        totals['flat_matched'] += 1
    array = np.memmap(path, mode='r', dtype='float32', shape=tuple(flat.shape))
    return nn.Parameter(torch.from_numpy(array))


def bf16_source(layer, name, param):
    key = f'{layer}.{name}'
    with safe_open(str(Path(BF16)/bf16_map[key]), framework='pt') as f:
        tensor = f.get_tensor(key)
    if tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != tuple(param.shape):
        raise ValueError(f'{key}: BF16 shard has {tensor.dtype} {tuple(tensor.shape)}, model has {tuple(param.shape)}')
    totals['bf16_source'] += 1
    return tensor.float()


def flatten(model):
    (run/'flat').mkdir(exist_ok=True)
    for layer, mod in model.named_modules():
        if getattr(mod, 'num_experts', None) is None or not hasattr(mod, 'down_proj'):
            continue
        fused = hasattr(mod, 'gate_up_proj')
        if not fused and not (hasattr(mod, 'gate_proj') and hasattr(mod, 'up_proj')):
            continue
        names = ('gate_up_proj', 'down_proj') if fused else ('gate_proj', 'up_proj', 'down_proj')
        ref = None
        if cut and not totals['expert_modules']:
            ref = nn.Module()
            ref.num_experts = mod.num_experts
            for name in names:
                setattr(ref, name, getattr(mod, name))
            stock_flatten(ref)
        if BF16 and not fused:
            raise ValueError(f'{layer}: BF16_DIR handles fused gate_up_proj experts only')
        if fused:
            gate_up = bf16_source(layer, 'gate_up_proj', mod.gate_up_proj) if BF16 else mod.gate_up_proj.data
            gate, ff1 = gate_up.chunk(2, dim=1)
        else:
            gate, ff1 = mod.gate_proj.data, mod.up_proj.data
        down = bf16_source(layer, 'down_proj', mod.down_proj) if BF16 else mod.down_proj.data
        for name, tensor in [('gate', gate), ('ff1', ff1), ('linear', down)]:
            attr = f'flattened_{name}_weight'
            value = mapped_weight(layer, name, tensor)
            setattr(mod, attr, value)
            if ref is not None:
                equal = torch.equal(value, getattr(ref, attr))
                log('EQUAL' if equal else 'DIFF', layer, attr)
                totals['equal' if equal else 'diff'] += 1
                if not equal:
                    raise ValueError(f'Stock comparison failed for {layer}.{attr}')
        mod.per_expert_scale = nn.Parameter(torch.ones((1, 1, 1, int(mod.num_experts)),
                                                       dtype=torch.float32), requires_grad=False)
        for name in names:
            delattr(mod, name)
        del gate, ff1, tensor, ref, down
        if fused:
            del gate_up
        gc.collect()
        totals['expert_modules'] += 1
        log('FLATTENED', layer)
    log('FLATTEN_DONE', totals['expert_modules'], 'bf16_source', totals['bf16_source'], 'flat_matched',
        totals['flat_matched'], 'expected', None if expect is None else len(expect))
    if expect is not None and totals['flat_matched'] != len(expect):
        raise ValueError(f"{totals['flat_matched']} flat files matched FLAT_EXPECT, {len(expect)} expected")
    if BF16 and os.environ.get('DELETE_BF16') == '1':
        if expect is None:
            raise ValueError('DELETE_BF16=1 needs FLAT_EXPECT')
        for shard in sorted(set(bf16_map.values())):
            os.unlink(Path(BF16)/shard)
            log('BF16_DELETED', shard)
    return model


export_lib.pre_flatten_model_experts = flatten
log('PATCHED export_lib.pre_flatten_model_experts read-only float32 mappings')


@atexit.register
def summary():
    log('TOTALS', ' '.join(f'{k}={totals[k]}' for k in (
        'floor_calls', 'floor_raised', 'clamp_checked', 'clamp_applied', 'quantized_files',
        'expert_modules', 'equal', 'diff', 'bf16_source', 'flat_matched', 'flat_reused')))


if __name__ == '__main__':
    export_main.main(None)
