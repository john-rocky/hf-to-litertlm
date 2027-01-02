"""Reads an original model as Hugging Face keeps it: config.json and safetensors files. Needs no torch.

    original = read_model(folder, context)      original.config, original.weights {name: Weight or Bank}, original.vectors {name: Vector}

hf_config.py reads the settings. Here we check for missing weights, wrong shapes and unexpected tensors.
"""
import json
import math
import re
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import bailing, classic, granite, expert_bias, fp8, hf_corrected, hf_decoder, nemotron, ocr, olmicro, qwen_next
from .errors import Refused, Unusable
from .expert_weights import Bank
from .hf_config import DECODERS, ENDS, LAYER, factors, language_part, notes, passes, qwen_norms, to_config
from .pack import JOINED
from .record import Config, Matrix
from .refetch import damaged
from .wholes import FLAT_MINICPM, llava_ties, minicpm_text

NUMBERS = {"BF16": "<u2", "F16": "<f2", "F32": "<f4"}
# A shard can also hold numbers the decoder does not use.
ELEMENT_BYTES = {"BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1, "BF16": 2, "F16": 2, "F32": 4, "F64": 8}
ELEMENT_BYTES.update({f"{kind}{bits}": bits // 8 for kind in ("I", "U") for bits in (8, 16, 32, 64)})
ONE, INDEX = "model.safetensors", "model.safetensors.index.json"
ADAPTER = "adapter_config.json", "adapter_model.safetensors"
BANKS = "expert_gate", "expert_up", "expert_down"
DOCLING_VOCAB = 100352  # of Granite Docling 258M; SmolVLM has another


@dataclass(frozen=True)
class Original:
    kind: str        # the type, as config.json names it
    config: Config
    weights: dict
    vectors: dict
    notes: list      # sentences for the user: what of the model is left out
    folder: Path


def unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def read_json(folder, name):
    try:
        return json.loads((folder / name).read_text(encoding="utf-8"), object_pairs_hook=unique_keys if name == INDEX else None)
    except OSError:
        raise Unusable(f"{folder} has no readable {name}.") from None
    except (ValueError, RecursionError):
        raise Unusable(f"{folder / name} is not valid JSON. If it is so on Hugging Face too, tell the author, and name a folder that holds the model with a mended copy.") from None

SMALLEST = np.finfo("f4").tiny


def without_dust(x):
    """Numbers below the smallest normal 32 bit float become 0, as they do on a GPU. Whole channels of LFM2.5-2.6B are such numbers, and with
    them a CPU needs fifty times as long for a product."""
    dust = (x > -SMALLEST) & (x < SMALLEST)
    dust &= x != 0
    x[dust] = 0
    return x


# The high half of a float gives every possible bfloat16, including both zeros.
BF16 = without_dust((np.arange(65536, dtype="<u4") << 16).view("<f4"))


def from_bfloat16(x):
    return BF16[x]


class Weight:
    """Read checkpoint rows on demand. A run alternates with the same number of rows of another matrix."""

    zero_rows = ()

    def __init__(self, path, name, kind, shape, offset, factor=1.0, run=0):
        self.path, self.name, self.kind, self.shape, self.offset = path, name, fp8.dtype(kind, NUMBERS), tuple(shape), offset
        self.scales = kind if isinstance(kind, fp8.Scales) else None
        self.brain, self.factor, self.run = kind == "BF16", np.float32(factor), run

    def rows(self, start, count):
        if not self.run or not count:
            rows = self.read(start, count)
            for token in self.zero_rows:
                if start <= token < start + count:
                    if not np.isfinite(rows[token - start]).all():
                        raise Unusable(f"{self.name} holds values that are not finite numbers.")
                    rows[token - start] = self.read(0, 1)[0]
            return rows
        if isinstance(self.run, tuple):
            return qwen_next.rows(self, start, count)
        at = np.arange(start, start + count)
        at += at // self.run * self.run
        return self.read(int(at[0]), int(at[-1] - at[0]) + 1)[at - at[0]]

    def pass_over(self):
        """Reads the bytes once from the first to the last, so that single rows come out of memory afterwards. Thousands of them from here and there
        can take a disk that turns many minutes."""
        with open(self.path, "rb", buffering=0) as file:
            file.seek(self.offset)
            left = self.shape[0] * self.shape[-1] * np.dtype(self.kind).itemsize
            while left > 0 and (n := len(file.read(min(left, 1 << 24)))):
                left -= n

    def read(self, start, count):
        columns = self.shape[-1]
        x = np.fromfile(self.path, self.kind, count * columns, offset=self.offset + start * columns * np.dtype(self.kind).itemsize)
        if x.size != count * columns:
            raise damaged(Path(self.path).name, f"ends inside {self.name}")
        if self.scales:
            x = self.scales.decode(x.reshape(count, columns), self.offset + start * columns)
        elif self.brain:
            x = from_bfloat16(x)
        else:
            x = without_dust(x.astype("<f4", copy=False))
        return (x if self.factor == 1 else x * self.factor).reshape(count, columns)


class Paired(Weight):
    """Put even q and k channels before odd ones in each head for the graph's half rotation."""

    def rows(self, start, count):
        d = self.run
        at = np.arange(start, start + count)
        indices = at // d * d + 2 * (at % (d // 2)) + (at % d >= d // 2)
        first = start // d * d
        return self.read(first, -(-(start + count) // d) * d - first)[indices - first]


class Columns(Weight):
    """A published vision expert stores output channels along the last axis."""

    def rows(self, start, count):
        stride, first = self.run
        data = np.memmap(self.path, self.kind, "r", offset=self.offset, shape=(self.shape[1], stride))
        rows = data[:, first + start:first + start + count].T.copy()
        return from_bfloat16(rows) if self.brain else without_dust(rows.astype("<f4", copy=False))


def vision_bank(checkpoint, layer, role, shape):
    n, rows, width = shape
    base = f"model.layers.{layer}.mlp.experts."
    part = role.removeprefix("expert_")
    joined = part != "down" and base + "gate_up_proj" in checkpoint.tensors
    key = base + ("gate_up_proj" if joined else part + "_proj")
    stride = rows * (2 if joined else 1)
    first = rows if joined and part == "up" else 0
    # In a square gate/up pair the down projection tells which layout this layer uses.
    down = checkpoint.tensors.get(base + "down_proj")
    hidden = rows if part == "down" else width
    gate_up = checkpoint.tensors.get(base + "gate_up_proj")
    transposed = down is not None and len(down[2]) == 3 and down[2][-1] == hidden
    if down and tuple(down[2][1:]) == (hidden, hidden) and gate_up:
        transposed = tuple(gate_up[2][1:]) == (hidden, 2 * hidden)
    if not transposed:
        return Bank(checkpoint.weight(key, i * stride + first, (n, stride, width), 0, (rows, width)) for i in range(n))
    w = checkpoint.weight(key, 0, (n, width, stride), 0, (rows, width))
    if w.scales:
        raise Refused("Use floating point weights for transposed experts.")
    size = stride * width * np.dtype(w.kind).itemsize
    dtype = checkpoint.tensors[key][1]
    return Bank(Columns(w.path, w.name, dtype, w.shape, w.offset + i * size, run=(stride, first)) for i in range(n))


class Projection(Weight):
    """Select output rows before widening Conv1D columns or interleaved groups of heads."""

    def __init__(self, path, name, kind, shape, offset, stored, first, head, share=1):
        super().__init__(path, name, kind, shape, offset)
        self.stored, self.first, self.head, self.share = stored, first, head, share

    def rows(self, start, count):
        data = np.memmap(self.path, self.kind, "r", offset=self.offset, shape=self.stored)
        if self.head:
            # Each key head follows the queries that use it, then comes its value.
            rows = np.arange(start, start + count) if data.ndim == 2 else np.arange(self.shape[0])
            group, within = divmod(rows, self.head if self.first else self.head * self.share)
            part = self.first // self.shape[0]
            x = data[((self.share + 2) * group + part) * self.head + within].reshape(count, -1)
        else:
            x = data.T[self.first + start:self.first + start + count]
        return from_bfloat16(x) if self.brain else without_dust(np.array(x, dtype="<f4", order="C"))


class Vector(Matrix):
    """The gain of a norm, a bias or a filter: one row, kept as 32 bit numbers. `more` is added to them. A checkpoint keeps a filter channel by
    channel, and here all channels of the oldest token come first."""

    bits, scale_bits = 32, 0

    def __init__(self, weight, more=0.0):
        self.weight, self.shape, self.more = weight, (1, math.prod(weight.shape)), np.float32(more)

    def codes(self, start, count):
        x = self.weight.rows(0, 1 if len(self.weight.shape) == 1 else self.weight.shape[0])
        if not np.isfinite(x).all():
            raise Unusable(f"{self.weight.name} holds values that are not finite numbers.")
        if self.weight.name.endswith("e_score_correction_bias") and not expert_bias.bounded(x):
            raise Refused(f"Use router corrections smaller than 8 in absolute value in {self.weight.name}.")
        x = x.T.reshape(self.shape) if len(self.weight.shape) > 1 else x
        return (x + self.more if self.more else x)[start : start + count].tobytes()

    def scales(self, start, count):
        return b""


class Rate(Vector):
    """The negative rate, computed once from the author's logarithm."""

    def codes(self, start, count):
        # In 64 bits, then rounded: the 32-bit exponential of numpy ends differently on other processors.
        with np.errstate(over="ignore"):
            values = np.frombuffer(super().codes(start, count), "<f4")
            rate = (-np.exp(values.astype("f8"))).astype("<f4")
        if not (np.isfinite(rate) & (rate < 0)).all():
            raise Refused(f"Check {self.weight.name}. Its rates must be finite and negative in 32 bits.")
        return rate.tobytes()


def read_header(path, source=None):
    """{tensor: (type, shape, place in the file)} of one safetensors file. A file that was cut off is found here."""
    size = path.stat().st_size if path.is_file() else 0
    if size < 8:
        raise damaged(path.name, "is missing or empty", source)
    with open(path, "rb") as f:
        def read(offset, count):
            f.seek(offset)
            return f.read(count)

        return tensor_header(path.name, size, read, source=source)


def tensor_header(file, size, read, remote=False, source=None):
    """Check the two consecutive reads of a safetensors header before using any data offsets."""
    length = int.from_bytes(read(0, 8), "little")
    limit = 16 << 20 if remote else 100_000_000
    if not 2 <= length <= min(size - 8, limit):
        raise damaged(file, "has an invalid header length", source)
    start = 8 + length
    try:
        header = json.loads(read(8, length), object_pairs_hook=unique_keys)
        header.pop("__metadata__", None)
        places = []
        for name, x in header.items():
            begin, end = x["data_offsets"]
            kind, shape = x["dtype"], x["shape"]
            if not isinstance(shape, list) or len(shape) > 32 or not isinstance(x["data_offsets"], list) or not isinstance(kind, str):
                raise ValueError
            if not all(type(n) is int and 0 <= n < 2**63 for n in (begin, end, *shape)) or end < begin:
                raise ValueError
            if remote and (kind not in ELEMENT_BYTES or end > size - start):
                raise damaged(file, f"has an unknown type or lies outside the file at {name}", source)
            if kind in ELEMENT_BYTES and end - begin != math.prod(shape) * ELEMENT_BYTES[kind]:
                raise damaged(file, f"has a byte range of {name} that does not fit its shape and type", source)
            places.append((begin, end))
        places.sort()
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        raise damaged(file, "has a damaged list of tensors", source) from None
    if any(begin < end for (_, end), (begin, _) in zip(places, places[1:])):
        raise damaged(file, "has two tensors that overlap", source)
    expected = start + (places[-1][1] if places else 0)
    if expected != size:
        raise damaged(file, f"has {size:,} bytes but its header asks for {expected:,}. Check the file length", source)
    return {k: (x["dtype"], x["shape"], start + x["data_offsets"][0]) for k, x in header.items()}


def weight_files(folder, names=None):
    """The files that hold the weights. `names` are the files of the whole repository, when the weights are not in the folder yet. An adapter beside
    whole weights is refused: which model was meant?"""
    names = {f.name for f in folder.iterdir()} if names is None else names
    if any(name in names for name in ADAPTER):
        if ONE not in names and INDEX not in names:
            raise Refused(f"{folder} holds an adapter and not a whole model. Merge it into its model first.")
        raise Refused(
            f"{folder} holds whole weights and an adapter, and does not say whether the adapter is merged into them. "
            "If it is, take the files adapter_* out of a copy of the folder; if not, merge it first."
        )
    listed = sorted(set(weights_index(folder, names).values()))
    if ONE not in names and not listed:
        raise Unusable(
            f"{folder} holds no weights: neither {ONE} nor {INDEX}. A folder needs these files as they lie on Hugging Face: config.json, tokenizer.json or tokenizer.model, "
            "tokenizer_config.json and all .safetensors files. A name from there works too, such as Qwen/Qwen3-0.6B."
        )
    if ONE in listed and len(listed) > 1 and (missing := [name for name in listed if name not in names]):
        raise Unusable(f"{INDEX} names {missing[0]}, but it is missing.")
    if ONE not in names:
        return listed
    others = [name for name in listed if name != ONE and name in names]
    return [ONE, *others]  # an index beside it often names nothing else; it can add files, such as model_mtp.safetensors with the draft layer


def read_index(folder):
    """{tensor: file}"""
    listed = read_json(folder, INDEX)
    listed = listed.get("weight_map") if isinstance(listed, dict) else None
    if not isinstance(listed, dict) or not listed or not all(isinstance(name, str) for name in listed.values()):
        raise Unusable(f"{INDEX} does not say which file holds which tensor. Download it again.")
    return listed


def weights_index(folder, names=None):
    """{tensor: file}, or {} where no index counts. Beside a model.safetensors that it does not name, it lists a second set of weights. The
    Transformers library reads model.safetensors then, and so does this tool. `names` as in weight_files."""
    names = {f.name for f in folder.iterdir()} if names is None else names
    listed = read_index(folder) if INDEX in names else {}
    return {} if ONE in names and ONE not in listed.values() else listed


def check_index(file, header, listed):
    """An index can name more than a shard holds, for example an output matrix that is the token table. What the work misses is refused where it is read."""
    if listed and (wrong := next((k for k in header if listed.get(k) != file), None)):
        raise Refused(f"{wrong} lies in {file}, and the index or another file says otherwise. Download the model again.")


def read_tensors(folder, files=None, listed=None, *, keep_rotary=False):
    """{tensor: (path, type, shape, place)} over all files of the checkpoint."""
    files, tensors = files or weight_files(folder), {}
    if listed is None and (files != [ONE] or (folder / INDEX).is_file()):
        listed = weights_index(folder)
    if files == [ONE] and listed:
        if missing := set(listed.values()) - {ONE}:
            raise Unusable(f"{INDEX} names a missing file, {min(missing)}.")
        listed = None
    for name in files:
        header = read_header(folder / name)
        check_index(name, header, listed)
        for k, x in header.items():
            k = k.replace(".self_attn.softmax_offset", ".self_attn.sinks")  # Flint's own files and Transformers have two names for it
            if k in tensors:
                raise Refused(f"{k} lies in {name}, and the index or another file says otherwise. Download the model again.")
            tensors[k] = (folder / name, *x)
    if keep_rotary:
        return tensors
    return {k: x for k, x in tensors.items() if not k.endswith("rotary_emb.inv_freq")}  # old files keep these numbers, and nobody reads them


def shapes(c):
    """{name: shape} of every weight that a decoder with these sizes has."""
    if getattr(c, "sage", False):
        from .sage_weights import shapes as sage_shapes
        return sage_shapes(c)
    if getattr(c, "inkling", False):
        from .inkling_weights import shapes as inkling_shapes
        return inkling_shapes(c)
    if getattr(c, "hybrid", None):
        from .small_hybrids import shapes as hybrid_shapes

        return hybrid_shapes(c)
    q, k = c.heads * c.head_dim, c.kv_heads * c.head_dim
    layer = dict(q=(q, c.hidden), k=(k, c.hidden), v=(k, c.hidden), o=(c.hidden, q), gate=(c.ffn, c.hidden), up=(c.ffn, c.hidden), down=(c.hidden, c.ffn))
    if c.latent:
        from .latent_weights import sources
        layer = {k: v for k, v in layer.items() if k not in ("q", "k", "v", "o")} | sources(c)
    if getattr(c, "dash", False):
        layer.update({key: (c.head_dim, c.hidden) if key in ("idx_k", "idx_q") else (c.head_dim,) for key in ocr.ROUTER})
    if c.sinks:
        layer["sinks"] = (c.heads,)
    if c.head_gates:
        layer["head_gate"] = c.heads, c.hidden
    norms = ("attn_post_norm", "ffn_post_norm") if c.norms_behind else ("in_norm",) if c.side_by_side else ("in_norm", "post_norm")
    norms = dict.fromkeys(norms + (("attn_post_norm", "ffn_post_norm") if c.extra_norms else ()), (c.hidden,))
    layer |= norms
    if c.qk_norm != "none" and not c.unit_qk:
        layer |= dict(qn=(q,), kn=(k,)) if c.qk_norm == "whole" else dict(qn=(c.head_dim,), kn=(c.head_dim,))
    if c.qkv_bias:
        layer |= dict(q_bias=(q,), k_bias=(k,), v_bias=(k,))
    if c.channel_gates:
        layer["channel_gate"] = q, c.hidden
    ends = dict(embed=(c.vocab, c.hidden), norm=(c.hidden,), head=(c.vocab, c.hidden))
    if c.layer_norm_bias:
        layer.update({key + "_bias": shape for key, shape in norms.items()})
        ends["norm_bias"] = c.hidden,
    if c.table_norm:
        ends.update(table_norm=(c.hidden,), table_norm_bias=(c.hidden,))
    if c.o_bias:
        layer["o_bias"] = c.hidden,
    if c.ungated:
        del layer["gate"]
    if c.mlp_bias:
        layer.update({key + "_bias": layer[key][:1] for key in ("gate", "up", "down") if key in layer})
    if c.head_bias:
        ends["head_bias"] = c.vocab,
    if c.learned_positions:
        ends["position"] = (c.learned_positions, c.hidden)
    if c.back:
        ends["back"] = c.hidden, c.hidden
    if c.blocks:
        from . import nemotron

        return ends | nemotron.shapes(c)
    shared = norms | {role: layer[role] for role in ("gate", "up", "down") if role in layer}  # the norms and the feed-forward part are the same in all layers
    other = shared | (linear_shapes(c) if c.linear_heads else {"abc": (3 * c.hidden, c.hidden), "filter": (c.hidden, c.conv_length), "o": (c.hidden, c.hidden)})
    if c.mamba_heads:
        other = shared | granite.shapes(c)
    if c.query_rank:
        linear, latent = bailing.attention_shapes(c)
        other, layer = shared | linear, shared | latent
    all_sizes = ends | {f"{i}.{role}": shape for i in range(c.layers) for role, shape in (other if i in c.conv_layers else layer).items()}
    for i, count in enumerate(c.heads_per_layer):
        if i in c.conv_layers:
            continue
        width = count * c.head_dim
        local = dict(q=(width, c.hidden), o=(c.hidden, width), head_gate=(count, c.hidden),
                     channel_gate=(width, c.hidden), q_bias=(width,), qn=(width,) if c.qk_norm == "whole" else (c.head_dim,))
        all_sizes.update({f"{i}.{r}": shape for r, shape in local.items() if r in layer})
    if c.mixture:
        n, h, f = c.mixture.experts, c.hidden, c.mixture.width
        own = dict(expert_router=(n, h), expert_gate=(n, f, h), expert_up=(n, f, h), expert_down=(n, h, f))
        if not c.mixture.gate:
            del own["expert_gate"]
        if c.mixture.bias:
            own["expert_bias"] = (n,)
        for i in c.expert_layers:
            all_sizes.update({f"{i}.{role}": shape for role, shape in own.items()})
            width = c.shared_width or c.ffn
            for role in ("gate", "up", "down"):
                name = f"{i}.{role}"
                if i not in c.shared_layers or role == "gate" and not c.mixture.gate:
                    del all_sizes[name]
                else:
                    all_sizes[name] = (h, width) if role == "down" else (width, h)
        for i in c.gated_shared:
            all_sizes[f"{i}.shared_gate"] = (1, h)
    return all_sizes


def linear_shapes(c):
    """{role: shape} of what only a layer with linear attention has."""
    if c.channels_apart:
        return olmicro.linear_shapes(c)
    heads, wide = c.linear_heads, c.linear_heads * c.linear_value
    own = dict(channels=(c.channels, c.hidden), z=(wide, c.hidden), b=(heads, c.hidden), a=(heads, c.hidden), o=(c.hidden, wide))
    return own | dict(filter=(c.channels, 4), a_bias=(heads,), a_log=(heads,), out_norm=(c.linear_value,))


def place(name, sizes, kind, expert=0, fused=None, head_dim=None):
    """(tensor, its first row that belongs to the weight, the shape that the whole tensor has to have, how many rows stand together: see Weight)"""
    if kind is DECODERS.get("nemotron_h"):
        from . import nemotron

        return nemotron.place(name, sizes, expert)
    i, _, role = name.rpartition(".")
    if not i:
        return {**ENDS, **kind.tensors}[name], 0, sizes[name], 0
    if kind is DECODERS.get("ernie4_5_moe") and role == "expert_bias":
        return f"model.layers.{i}." + kind.tensors[role], 0, (1, *sizes[name]), 0
    if role in BANKS:
        n, rows, width = sizes[name]
        part = role.removeprefix("expert_")
        if kind is DECODERS.get("lfm2_moe"):
            matrix = {"gate": "w1", "down": "w2", "up": "w3"}[part]
            return f"model.layers.{i}.feed_forward.experts.{expert}.{matrix}.weight", 0, (rows, width), 0
        base = f"model.layers.{i}.mlp.experts."
        packed = kind.tensors.get("expert_router") == granite.ROUTER
        if packed:
            base, fused = f"model.layers.{i}.block_sparse_moe.", True
        if fused is None:
            fused = kind is not DECODERS.get("minicpm5_moe") and kind is not DECODERS.get(qwen_next.KIND)
        if isinstance(fused, set):
            fused = i in fused
        if not fused:
            return f"{base}{expert}.{part}_proj.weight", 0, (rows, width), 0
        if part == "down" or f"{i}.expert_gate" not in sizes:
            tensor = "output_linear.weight" if packed else part + "_proj"
            return base + tensor, expert * rows, (n, rows, width), 0
        tensor = "input_linear.weight" if packed else "gate_up_proj"
        return base + tensor, (2 * expert + (part == "up")) * rows, (n, 2 * rows, width), 0
    if role in ("gate", "up", "down") and f"{i}.expert_router" in sizes and role not in kind.tensors and "gu" not in kind.joined:
        many = kind is DECODERS.get("ernie4_5_moe") or kind is DECODERS.get(ocr.TEXT) or kind is DECODERS.get(bailing.KIND) or "kv" in kind.tensors or kind is DECODERS.get("minicpm5_moe") or kind.name in hf_corrected.CLASSES.values()
        branch = "shared_experts" if many else "shared_expert"
        return f"model.layers.{i}.mlp.{branch}.{role}_proj.weight", 0, sizes[name], 0
    if f"{i}.filter" in sizes and (f"{i}.mamba" not in sizes or role in kind.other):
        if kind is DECODERS.get(qwen_next.KIND) and role in ("channels", "z", "a", "b"):
            return qwen_next.projection(i, role, sizes)
        rows, *more = sizes[name]
        return f"model.layers.{i}.{ {**LAYER, **kind.tensors, **kind.other}[role] }", 0, (rows, 1, *more) if role == "filter" else sizes[name], 0
    if role in kind.by_head:
        run = head_dim or sizes.get(f"{i}.qn", (kind.head_dim,))[0]
        return f"model.layers.{i}.{ {**LAYER, **kind.tensors}[kind.by_head[0]] }", run * kind.by_head.index(role), (2 * sizes[name][0], *sizes[name][1:]), run
    for one, tensor in kind.joined.items():
        if role in JOINED[one]:
            rows = [sizes[f"{i}.{part}"][0] for part in JOINED[one]]
            return f"model.layers.{i}.{tensor}", sum(rows[: JOINED[one].index(role)]), (sum(rows), *sizes[name][1:]), 0
    return f"model.layers.{i}.{ {**LAYER, **kind.tensors}[role] }", 0, sizes[name], 0


def same_numbers(a, b):
    step = 4096
    return a.shape == b.shape and all((a.rows(i, n) == b.rows(i, n)).all() for i in range(0, a.shape[0], step) for n in [min(step, a.shape[0] - i)])


def mixtral_name(name, layouts, minimax=False):
    """Translate the older block names only when the whole layer uses them."""
    match = re.fullmatch(r"model\.layers\.(0|[1-9][0-9]*)\.(block_sparse_moe|mlp)\.(.+)", name)
    if not match:
        return name
    layer, root, part = match.groups()
    if layouts.setdefault(layer, root) != root:
        raise Refused(f"Layer {layer} mixes block_sparse_moe and mlp tensors.")
    if root == "mlp":
        return name
    if minimax and part == "e_score_correction_bias":
        return f"model.layers.{layer}.mlp.{part}"
    if part == "gate.weight":
        return f"model.layers.{layer}.mlp.gate.weight"
    if row := re.fullmatch(r"experts\.(\d+)\.w([123])\.weight", part):
        role = {"1": "gate", "2": "down", "3": "up"}[row[2]]
        return f"model.layers.{layer}.mlp.experts.{row[1]}.{role}_proj.weight"
    raise Refused(f"The checkpoint holds an unknown Mixtral weight {name}.")


class Checkpoint:
    """The tensors of the decoder, by the names that they have in a model which is nothing but this decoder."""

    def __init__(self, folder, kind, whole, tensors=None, *, outer=None, skip=None, declared=True):
        self.begin, others = (whole.begin, whole.others) if whole else (kind.begin, kind.others if declared else ())
        self.tensors, self.names, self.used = {}, {}, set()
        layouts = {}
        decoder = {}
        if tensors is None:
            tensors = read_tensors(folder)
        if outer and outer.get("model_type") in FLAT_MINICPM:
            minicpm_text(outer, tensors)
        for name, entry in tensors.items():
            plain = self.plain(name)
            if kind.loader is classic.config and classic.canonical(kind.name, plain) is None:
                continue
            if plain.startswith("model.layers."):
                number, dot, _ = plain.removeprefix("model.layers.").partition(".")
                if not dot or not re.fullmatch(r"0|[1-9][0-9]*", number):
                    raise Refused(f"Give a decimal layer number without leading zeros in {name}.")
                if skip and int(number) in skip:
                    continue
            if kind is DECODERS.get("ernie4_5_moe") and any(part.startswith("mtp_") for part in plain.split(".")):
                continue
            if any(x.startswith(others) or x.removeprefix("model.").startswith(others) for x in (name, plain)):
                continue
            if skip is not None and plain.startswith(("mtp.", "model.mtp.", "model.mtp_layers.", "mtp_layers.")):
                continue
            decoder[name] = entry
        for name, entry in fp8.paired(decoder, outer).items():
            tensor = self.plain(name)
            if kind.loader is classic.config:
                tensor = classic.canonical(kind.name, tensor)
            if kind is DECODERS.get("nemotron_h") and tensor in nemotron.TABLES:
                tensor = kind.tensors["embed"]
            if kind is DECODERS.get(bailing.KIND):
                tensor = bailing.canonical(tensor)
            if kind.tensors.get("expert_router") == granite.ROUTER:
                tensor = granite.canonical(tensor)
            if kind is DECODERS.get("lfm3"):
                tensor = tensor.replace(".self_attn.g_proj.", ".self_attn.gate_proj.")
            if kind is DECODERS.get("minimax_m2") or kind is DECODERS.get("mixtral"):
                tensor = mixtral_name(tensor, layouts, kind is DECODERS.get("minimax_m2"))
            if tensor in self.tensors:
                raise Refused(f"The checkpoint holds {self.names[tensor]} and {name}, and a decoder has one such weight.")
            self.tensors[tensor], self.names[tensor] = entry, name
        self.renamed = bool(whole) or any(k != name for k, name in self.names.items())

    def plain(self, name):
        """The name of a tensor without what the model around the decoder puts in front of it."""
        begin = next((x for x in self.begin if name.startswith(x)), None)
        return name if begin is None else self.begin[begin] + name[len(begin):]

    def name(self, tensor):
        """What the author calls this weight, or would call it."""
        begin = next((x for x, ours in self.begin.items() if self.renamed and tensor.startswith(ours)), None)
        return self.names.get(tensor) or (tensor if begin is None else begin + tensor[len(self.begin[begin]) :])

    def weight(self, tensor, first, whole, run, shape, factor=1.0):
        if tensor not in self.tensors:
            raise Refused(f"The checkpoint has no {self.name(tensor)}.")
        self.used.add(tensor)
        return weight_at(self.name(tensor), self.tensors[tensor], first, whole, shape, factor, run)

    def tie(self, shape, table=ENDS["embed"], head=ENDS["head"]):
        """The last matrix is the token table. Some checkpoints hold it a second time, and then the two have to be the same."""
        if head in self.tensors:
            if not same_numbers(*(self.weight(name, 0, shape, 0, shape) for name in (table, head))):
                raise Refused("config.json says that the token table is also the last matrix, but the checkpoint holds two different ones.")

    def check_all_used(self):
        if left := sorted(set(self.tensors) - self.used):
            raise Refused(f"The checkpoint holds {len(left)} tensors that such a decoder does not have, such as {self.name(left[0])}.")

    def fused_experts(self):
        fused, separate = set(), set()
        for name in self.tensors:
            layer, _, part = name.removeprefix("model.layers.").partition(".mlp.experts.")
            if part in ("gate_up_proj", "gate_proj", "up_proj", "down_proj"):
                fused.add(layer)
            elif part.partition(".")[0].isdecimal():
                separate.add(layer)
        if both := fused & separate:
            raise Refused(f"Layer {min(both)} mixes fused tensors with individual experts, so use one layout within that layer.")
        return fused


def checkpoint_notes(c, whole):
    # These loaders validate all keys, including the ones that only affect training.
    return [] if granite.applies(c) or c["model_type"] in classic.DEFAULTS else notes(c, whole)


def read_settings(folder, context=None, count=None):
    """(config.json of the decoder, the model that it is a part of or None, its Config). Needs no weights and no tensor headers."""
    c, whole = language_part(read_json(Path(folder), "config.json"))
    if granite.applies(c):
        c = granite.defaults(c)
    config = to_config(c, context, count, whole=whole)
    if whole and whole.name == "Idefics3ForConditionalGeneration" and config.vocab == DOCLING_VOCAB:
        # The numbers of Granite Docling 258M do not fit 16 bits on a GPU. SmolVLM, with another vocabulary, needs no more than 16.
        config = replace(config, activation_note="fp32")
    return c, whole, config


def read_model(folder, context=None, count=None):
    outer = read_json(Path(folder), "config.json")
    c, whole, config = read_settings(folder, context, count)
    if c["model_type"] == "sage_ncp":
        from .sage_weights import read
        return read(Path(folder), config)
    if c["model_type"] == "inkling2_loop_text":
        from .inkling_weights import read
        return read(Path(folder), config, whole, outer)
    kind, skip = DECODERS[c["model_type"]], None
    if getattr(config, "latent", None) or c["model_type"] in hf_corrected.TYPES or c["model_type"] == "laguna":
        ahead = hf_corrected.prediction_count(c) if c["model_type"] in hf_corrected.TYPES else c.get("num_nextn_predict_layers")
        skip = range(config.layers, config.layers + (ahead or 0))
    tensors = read_tensors(Path(folder), keep_rotary=True) if getattr(config, "hybrid", None) or config.blocks and config.mixture or granite.applies(c) else None
    declared = c["model_type"] != "nemotron_h" or nemotron.look_ahead(c)
    if c["model_type"] == "falcon" and config.parallel_mlp:
        kind = replace(kind, tensors=kind.tensors | classic.pairs(in_norm="ln_attn", post_norm="ln_mlp"))
    factor, checkpoint = factors(c), Checkpoint(Path(folder), kind, whole, tensors, outer=outer, skip=skip, declared=declared)
    if getattr(config, "hybrid", None):
        from .small_hybrids import read
        return read(Path(folder), c, config, checkpoint)
    if config.parts:
        from .condition import prepare
        return prepare(config, checkpoint, Path(folder))
    if c["model_type"] in hf_corrected.TYPES:
        hf_corrected.check_queries(config, checkpoint.tensors)
    config, warnings = qwen_norms(c, config, checkpoint.tensors, whole)
    sizes, tied, found = shapes(config), c.get("tie_word_embeddings", kind.tied), {}
    # Earlier Falcon files include their own head. Newer tied files can leave out both the flag and the copy.
    if c["model_type"] == "falcon" and "tie_word_embeddings" not in c:
        tied = ENDS["head"] not in checkpoint.tensors
    # Docling keeps a separate head despite the tying flag.
    if c["model_type"] == "granite_docling_text" and ENDS["head"] in checkpoint.tensors:
        tied = False
    fused = checkpoint.fused_experts() if config.mixture else False
    if tied:
        checkpoint.tie(sizes["embed"], kind.tensors.get("embed", ENDS["embed"]), kind.tensors.get("head", ENDS["head"]))
    own = config.layers // passes(c)  # the layers that the checkpoint holds; the weights of a further pass are the same ones
    split_filters = {}
    for name, shape in sizes.items():
        layer, _, role = name.rpartition(".")
        if layer and int(layer) >= own:
            found[name] = found[f"{int(layer) % own}.{role}"]
            continue
        if config.query_rank and role == "filter" and f"model.layers.{layer}.self_attn.q_conv1d.weight" in checkpoint.tensors:
            split_filters[name] = bailing.filters(checkpoint, layer, [config.channels // 3] * 3)
            continue
        if config.channels_apart and role == "filter":
            split_filters[name] = olmicro.filters(checkpoint, layer, config)
            continue
        if role in BANKS:
            if c["model_type"] == "qwen3_vl_moe_text" and layer in fused:
                found[name] = vision_bank(checkpoint, layer, role, shape)
                continue
            # Granite scales both branches of the feed-forward sum.
            gain = factor.get("down", 1.) if role == "expert_down" else 1.
            found[name] = Bank(checkpoint.weight(*place(name, sizes, kind, e, fused), shape[1:], gain) for e in range(shape[0]))
            continue
        where = "embed" if name == "head" and tied else name
        tensor, first, whole_shape, run = place(where, sizes, kind, head_dim=config.head_dim)
        conv = c["model_type"] == "gpt2" and layer and len(shape) == 2
        interleaved = (c["model_type"] in ("gpt_neox", "gpt_bigcode", "falcon", "bloom", "internlm2") and config.kv_heads > 1
                       and role in ("q", "k", "v", "q_bias", "k_bias", "v_bias"))
        if conv or interleaved:
            stored = whole_shape[::-1] if conv else whole_shape
            w = checkpoint.weight(tensor, 0, stored, 0, stored)
            found[name] = Projection(w.path, w.name, checkpoint.tensors[tensor][1], shape, w.offset, stored, first,
                                     config.head_dim if interleaved else 0, config.heads // config.kv_heads)
        elif c["model_type"] == "ernie4_5_moe" and role in ("q", "k"):
            w = checkpoint.weight(tensor, first, whole_shape, run, shape, factor.get(role, 1.0))
            found[name] = Paired(w.path, w.name, checkpoint.tensors[w.name][1], shape, w.offset, run=config.head_dim)
        else:
            # A bias has one number per output, a matrix one row per output.
            flat = (math.prod(shape),) if role == "position" else shape
            found[name] = checkpoint.weight(tensor, first, whole_shape, run, flat, factor.get(role, 1.0))
        if role == "expert_bias" and c["model_type"] in ("minicpm5_moe", "nemotron_h") and found[name].kind != NUMBERS["F32"]:
            raise Refused(f"Store {found[name].name} in F32.")
    if config.latent:
        from .latent_weights import fold
        fold(config, found)
    if config.query_rank:
        bailing.fold(config, found)
    if getattr(config, "dash", False):
        # The inference indexer supplies coordinates and masks only. Its learned
        # projections belong to the training path, but must still fit each layer.
        for i in range(config.layers):
            for role, suffix in ocr.ROUTER.items():
                if role != "head_cls":
                    shape = sizes[f"{i}.{role}"]
                    checkpoint.weight(f"model.layers.{i}." + suffix.replace("dash_router", "indexer"), 0, shape, 0, shape)
    if config.channels_apart:
        olmicro.first_norm(c, checkpoint, found)
        tied = False  # Only the input rows pass through the embedding norm.
    checkpoint.check_all_used()
    if getattr(config, "dash", False):
        from .ocr_dash import check_scores
        bound = check_scores(config, found)
        warnings = [*warnings, f"DASH block scores have absolute value at most {math.ceil(bound*1000)/1000} before masking at -10000."]
    if outer["model_type"] == "muse_glimmer":
        # The wrapper looks up token zero for media placeholders. Only the input table changes.
        found["embed"].zero_rows = (outer.get("image_token_id", 200092), outer.get("video_token_id", 200091))
    if tied and found["head"].factor == found["embed"].factor:
        found["head"] = found["embed"]
    rows = {k for k, w in found.items() if len(w.shape) == 1 or k.endswith(".filter")}
    weights = {k: w for k, w in found.items() if k not in rows}
    vectors = {k: Vector(w, float(k.rpartition(".")[2] in kind.less_one)) for k, w in found.items() if k in rows}
    if config.mamba_heads or config.query_rank or config.channels_apart:
        for i in config.conv_layers:
            name = f"{i}.rate"
            vectors[name] = Rate(found[name])
    return Original(c["model_type"], config, weights, vectors | split_filters, checkpoint_notes(c, whole) + warnings, Path(folder))


def weight_at(name, entry, first, whole, shape, factor, run=0):
    path, kind, there, offset = entry
    if tuple(there) != whole:
        raise Refused(f"{name} has the shape {there}; config.json asks for {list(whole)}.")
    if kind not in NUMBERS and not isinstance(kind, fp8.Scales):
        raise Refused(f"{name} is stored as {kind}; this tool reads {', '.join(NUMBERS)}.")
    return Weight(path, name, kind, shape, offset + first * (whole[-1] if len(whole) > 1 else 1) * np.dtype(fp8.dtype(kind, NUMBERS)).itemsize, factor, run)


def read_head(source, shape):
    """Only the matrix of the scores. The index tells us which shard to fetch before we open any of them."""
    folder = source.folder
    outer = read_json(folder, "config.json")
    text = outer.get("text_config", outer) if isinstance(outer, dict) else None
    if isinstance(text, dict) and "model_type" not in text:
        outer = hf_decoder.unpack(outer, head_only=True)
        c = outer.get("text_config", outer)
        said = llava_ties(outer), c
    else:
        c, _ = language_part(outer)
        said = (c,)  # it has settled what the two places say
    kind = DECODERS.get(c.get("model_type"))
    ties = {v for d in said if (v := d.get("tie_word_embeddings")) is not None}
    if len(ties) > 1:
        raise Refused("The outer and text model settings disagree on whether the output weights share the token table. "
                      "Use a checkpoint with consistent tie_word_embeddings settings.")
    names = listed = read_index(folder) if (folder / INDEX).is_file() and source.read != [ONE] else None
    if listed is None:
        source.get_weights(lambda text: None, only=source.read[0])
        names = read_header(folder / source.read[0])
    heads = (ENDS["head"], "language_model.lm_head.weight", "model.language_model.lm_head.weight", "llm.lm_head.weight")
    tables = {ENDS["embed"], "backbone.embeddings.weight", "language_model.model.embed_tokens.weight", "model.language_model.embed_tokens.weight", "llm.model.embed_tokens.weight"}
    if kind and kind.tensors.get("embed") in ("wte.weight", "word_embeddings.weight"):
        tables.add("transformer." + kind.tensors["embed"])
    if kind is DECODERS["internlm2"]:
        heads = ("output.weight", "language_model.output.weight")
        tables = {"model.tok_embeddings.weight", "language_model.model.tok_embeddings.weight"}
    if kind is DECODERS["gpt_neox"]:
        heads += ("embed_out.weight",)
    if kind and "embed" in kind.tensors:
        tables.add(kind.tensors["embed"])
    if kind is DECODERS.get("nemotron_h"):
        tables.update(nemotron.TABLES)
    tied = next(iter(ties), kind.tied if kind else not set(heads).intersection(names))
    if kind is DECODERS["falcon"] and not ties:
        tied = ENDS["head"] not in names
    if outer.get("model_type") in ("idefics3", "smolvlm"):
        tables.add("model.text_model.embed_tokens.weight")
    if kind is DECODERS.get("granite_docling_text"):
        tables.add("model.text_model.embed_tokens.weight")
        tied = tied and ENDS["head"] not in names
    candidates = [n for n in (tables if tied else heads) if n in names]
    if len(candidates) != 1:
        what = "token table" if tied else "output matrix"
        raise Refused(f"Expected one recognized {what}, found {len(candidates)}. Use the original checkpoint with its matching configuration and weights.")
    name = candidates[0]
    file = listed[name] if listed else source.read[0]
    if Path(file).name != file or not file.endswith(".safetensors"):
        raise Refused(f"{INDEX} points {name} to {file!r}, which is not a safetensors shard name in the model folder. Use the index and shards from the same checkpoint revision.")
    if listed:
        source.get_weights(lambda text: None, only=file)
        names = read_header(folder / file)
        check_index(file, names, listed)
        if name not in names:
            raise Refused(f"{file} is missing {name}, which {INDEX} lists there. Use the index and shards from the same checkpoint revision.")
    size = (c.get("vocab_size", shape[0]), c.get("hidden_size", shape[1]))
    if size != shape or tuple(names[name][1]) != shape:
        raise Refused(f"OLD expects output weights of shape {shape}, the checkpoint declares {size}, and {name} has shape {tuple(names[name][1])}. "
                      "Use --original with the checkpoint that produced OLD.")
    factor = factors(c).get("head", 1.0) if kind else 1.0
    return weight_at(name, (folder / file, *names[name]), 0, shape, shape, factor)
