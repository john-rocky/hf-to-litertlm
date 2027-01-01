"""Balance keys against queries before one step rounds all the keys of a layer.

Collect maxima before the cache write, in the author's coordinates. Store the power of
each channel so a later test can check the fold against the checkpoint. The values keep
their size: a fold in them would have to be taken back in the columns of the attention
output, whose weights would then be rounded more coarsely.
"""
import json
from dataclasses import replace
from importlib import metadata
from threading import Lock

import numpy as np

from . import progress
from .errors import Refused, Unusable
from .graph import single
from .kv_cache import DESCRIPTION, quarters
from .quantize import LARGEST_BLOCK_SCALE, LEAST_BLOCK_SCALE
from .record import Matrix
from .text_inputs import Reading


def eligible(a, settings, c):
    from . import forms, hf_config

    if c.expert_layers or c.mixture:
        raise Refused("--kv-cache int8 cannot balance layers with experts. Use the default cache.")
    if c.latent or c.query_rank or c.heads_per_layer or c.sinks:
        raise Refused("--kv-cache int8 needs ordinary attention with separate keys and values and a fixed head count.")
    if getattr(c, "hybrid", None) or c.mamba_heads:
        raise Refused("--kv-cache int8 does not support this state layout. Use the default cache.")
    kind = hf_config.DECODERS[settings["model_type"]]
    uses_window = not kind.near or "sliding_attention" in (settings.get("layer_types") or ())
    if c.window or uses_window and hf_config.window(settings):
        raise Refused("--kv-cache int8 needs full attention. This model has a sliding window.")
    if not attention_layers(c):
        raise Refused("--kv-cache int8 needs ordinary attention with separate keys and values.")
    if c.parts and (getattr(a, "device", "cpu") != "cpu" or getattr(a, "torch_cpu", False)):
        raise Unusable("--kv-cache int8 measures Dory 2.0 with --device cpu.")
    if a.runtime and forms.VERSION.fullmatch(a.runtime) and forms.version(a.runtime) < forms.version("0.21.0"):
        raise Refused("--kv-cache int8 needs LiteRT-LM 0.21.0 or later. Give a supported version with --runtime or omit --kv-cache int8.")
    if not a.no_test:
        for package in ("litert-lm-api", "litert-lm"):
            try:
                installed = metadata.version(package)
            except metadata.PackageNotFoundError:
                continue
            if forms.version(installed) < forms.version("0.21.0"):
                raise Refused(f"The installed LiteRT-LM is {installed}. Upgrade to LiteRT-LM 0.21.0 or later to test an INT8 cache, or use --no-test.")
            break


def attention_layers(c):
    if c.parts:
        return list(c.unrotated)
    return [i for i in range(c.layers) if (not c.blocks or c.blocks[i] == "*") and i not in c.conv_layers]


def powers(peaks, parts=1):
    """Quarters of a power of two that bring each channel to the middle one, in whole powers with parts=1."""
    live = peaks[peaks > 0]
    if not np.isfinite(peaks).all():
        raise Unusable("The original made a non-finite key or value while reading the text.")
    if not live.size:
        return np.zeros(peaks.shape, "i8")
    middle = (live.size - 1) // 2
    target = np.partition(live, middle)[middle]
    wanted = parts * (np.log2(target) - np.log2(np.where(peaks > 0, peaks, target)))
    return np.clip(np.rint(wanted), -14 * parts, 14 * parts).astype("i8") * (4 // parts)


def paired(x, width, combine):
    """The two halves of the rotated prefix share a factor, even with partial rotation."""
    n = width // 2
    if n:
        x[:, :n] = x[:, n:width] = combine(x[:, :n], x[:, n:width])
    return x


def bounds(scales, shape):
    s = np.asarray(scales, "f4").reshape(*shape, -1)
    return LEAST_BLOCK_SCALE / s.min(-1), LARGEST_BLOCK_SCALE / s.max(-1)


def within(wanted, low, high):
    # Steps towards zero avoid relying on the last bit of a logarithm at the limits.
    for _ in range(14):
        factor = quarters(wanted)
        outside = (factor < low) | (factor > high)
        if not outside.any():
            break
        wanted[outside] -= 4 * np.sign(wanted[outside])
    return wanted


def factors(c, layer, peaks, scales):
    """The quarters of a power of two for each channel of the keys, [key heads or 1, width]."""
    width = 0 if layer in c.unrotated else c.turned or c.head_dim
    shared = c.qk_norm in ("before", "after")
    k = paired(peaks.max(0, keepdims=True) if shared else peaks.copy(), width, np.maximum)
    if c.qk_norm != "none":  # the gains of a norm take any factor
        return powers(k, 4)
    # Whole powers leave the codes of the matrices as they are.
    low, high = bounds(scales["k"], k.shape)
    qlow, qhigh = bounds(scales["q"], (c.kv_heads, c.heads // c.kv_heads, c.head_dim))
    low = np.maximum(low, 1 / qhigh.min(1))
    high = np.minimum(high, 1 / qlow.max(1))
    return within(powers(k), paired(low, width, np.maximum), paired(high, width, np.minimum))


def changes(c, dk, layer=None):
    """What the rows of the projections, or the gains of their norms, are multiplied by."""
    queries = -(dk if c.qk_norm in ("before", "after") else np.repeat(dk, c.heads // c.kv_heads, axis=0)).ravel()
    names = "qk" if c.qk_norm == "none" else ("qn", "kn")
    result = {name: quarters(n) for name, n in zip(names, (queries, dk.ravel()))}
    if c.parts:
        result["qkv"] = np.concatenate([result.pop("q"), result.pop("k"), np.ones(c.kv_heads * c.head_dim, "f4")])
        if layer is not None and layer >= c.layers - c.last:
            result["qkv_bias"] = result["qkv"]
    if c.qkv_bias:
        result.update({p + "_bias": result[p] for p in "qk" if p in result})
    return result


class Rows(Matrix):
    """Keep the original whole numbers. The scale of each block in a row changes by the same factor."""
    def __init__(self, source, times):
        self.source, self.times = source, times
        self.shape, self.bits, self.block, self.scale_bits = source.shape, source.bits, source.block, source.scale_bits

    def codes(self, start, count):
        data = self.source.codes(start, count)
        if self.bits == 32 and count:
            return (np.frombuffer(data, "<f4") * self.times).tobytes()
        return data

    def scales(self, start, count):
        data = self.source.scales(start, count)
        if not data:
            return data
        kind = "<f2" if self.scale_bits == 16 else "<f4"
        result = np.frombuffer(data, kind).reshape(count, -1) * self.times[start:start + count, None]
        if not np.isfinite(result).all() or result.min() < LEAST_BLOCK_SCALE or result.max() > LARGEST_BLOCK_SCALE:
            raise Unusable("A balanced row would have a scale outside the range of the GPU.")
        return result.astype(kind).tobytes()


class Balance:
    def __init__(self, original):
        self.c, self.lock = original.config, Lock()
        self.peaks, self.folds, self.steps = {}, {}, {}
        # Repeated visits to one matrix must use one fold.
        self.owner, first = {}, {}
        for i in attention_layers(self.c):
            w = original.weights[f"{i}.qkv" if self.c.parts else f"{i}.v"]
            self.owner[i] = first.setdefault(id(w), i)

    def observe(self, layer, k, v):
        """Arrays of one piece [heads, tokens, width], or tensors of several [pieces, heads, tokens, width]."""
        seen = np.stack([np.abs(x).max(1) if isinstance(x, np.ndarray) else x.abs().amax((0, 2)).float().cpu().numpy() for x in (k, v)])
        with self.lock:
            self.peaks[layer] = np.maximum(self.peaks.get(layer, 0), seen)

    def restore(self, saved):
        """The maxima of the layers that an interrupted run finished."""
        for i in range(saved.start):
            if i in self.owner:
                self.peaks[i] = np.array(saved.read(f"{i}.peaks"))

    def plain(self, original, pieces, pool, threads):
        reading = Reading(original, pieces, pool, progress.part, head=False, threads=threads, head_only=True)
        reading.observe = self.observe
        for _ in reading:
            pass

    def choose(self, owner, matrices):
        c, scales = self.c, {}
        visits = [i for i in self.peaks if self.owner[i] == owner]
        if c.qk_norm == "none":
            first = 0
            for part, heads in zip("qk", (c.heads, c.kv_heads)):
                m, count = matrices[f"{owner}.{'qkv' if c.parts else part}"], heads * c.head_dim
                scales[part] = np.frombuffer(m.scales(first, count), "<f2" if m.scale_bits == 16 else "<f4")
                first += count if c.parts else 0
        fold = self.folds[owner] = factors(c, owner, np.maximum.reduce([self.peaks[i][0] for i in visits]), scales)
        for i in visits:
            keys, values = self.peaks[i]
            self.steps[i] = tuple(single(max(1.e-9, 1.1 * float(x.max()) / 127)) for x in (keys * quarters(fold), values))

    def apply(self, matrices):
        result = matrices.copy()
        for owner in sorted({self.owner[i] for i in self.peaks}):
            self.choose(owner, matrices)
        for i in self.peaks:
            owner = self.owner[i]
            for part, times in changes(self.c, self.folds[owner], i).items():
                name = f"{i}.{part}"
                result[name] = Rows(matrices[name], times) if i == owner else result[f"{owner}.{part}"]
        return result

    def configuration(self, config):
        quarter_powers = {i: fold.tolist() for i, fold in self.folds.items()}
        return replace(config, kv_scales=tuple(self.steps.get(i, ()) for i in range(config.layers)),
                       kv_balance=DESCRIPTION + json.dumps(quarter_powers, separators=(",", ":"), sort_keys=True))


def sample(talks):
    """Up to six pieces from across the sample, with the same opener as for text rounding."""
    from .text_inputs import LONG

    tokens = [x for talk in talks for x in talk]
    if len(tokens) < LONG:
        unit = "token" if len(tokens) == 1 else "tokens"
        raise Unusable(f"The sample has {len(tokens):,} {unit} and needs at least {LONG} to measure keys and values. "
                       "Give more sample text with --rounding text --text FILE, or omit --kv-cache int8.")
    count = min(6, (len(tokens) - 1) // (LONG - 1))
    return [[tokens[0], *tokens[i:i+LONG-1]] for i in np.linspace(1, len(tokens)-LONG+1, count, dtype=int)]


def stand_ins(c, graph, tied):
    """Shapes for the graph trial before fetching the weights."""
    import math

    from . import read_hf
    from .container import Source
    from .old_graph import Model
    from .prove import Weights
    from .prove_new import ExpertWeights

    if c.parts:
        from .graph import WEIGHT

        decode = Model(Source(graph)).signature("decode")
        shapes = {t.name.removeprefix(WEIGHT): t.shape for t in decode.graph.tensors if t.name.startswith(WEIGHT)}
        for name, shape in shapes.items():
            if name.endswith(".fade"):
                shapes[name] = (1, c.linear_heads)
            elif len(shape) != 2:
                shapes[name] = (1, math.prod(shape))
    else:
        shapes = {name: (1, math.prod(shape)) if len(shape) == 1 or name.endswith(".filter") else shape
                  for name, shape in read_hf.shapes(c).items() if len(shape) < 3}
    stand_in = ExpertWeights if c.mixture else Weights
    return stand_in(shapes, {"head": "embed"} if tied else None)
