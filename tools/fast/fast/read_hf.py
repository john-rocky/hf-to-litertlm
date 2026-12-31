"""Reads an original model as Hugging Face keeps it: config.json and safetensors files. Needs no torch.

    original = read_model(folder, context)      original.config, original.weights {name: Weight or Bank}, original.vectors {name: Vector}

What config.json means is settled in hf_config.py. Here the checkpoint has to hold exactly the weights of the decoder that it describes: a
tensor that is missing, one of another shape and one that nobody asked for all end the work with one sentence.
"""
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .errors import Refused, Unusable
from .expert_weights import Bank
from .hf_config import DECODERS, ENDS, LAYER, factors, language_part, notes, passes, to_config
from .pack import JOINED
from .record import Config, Matrix

NUMBERS = {"BF16": "<u2", "F16": "<f2", "F32": "<f4"}
# A shard can also hold numbers the decoder does not use.
ELEMENT_BYTES = {"BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1, "BF16": 2, "F16": 2, "F32": 4, "F64": 8}
ELEMENT_BYTES.update({f"{kind}{bits}": bits // 8 for kind in ("I", "U") for bits in (8, 16, 32, 64)})
ONE, INDEX = "model.safetensors", "model.safetensors.index.json"
ADAPTER = "adapter_config.json", "adapter_model.safetensors"
BANKS = "expert_gate", "expert_up", "expert_down"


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


# The tensors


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
    """One matrix or row of the checkpoint, or some rows of one. They are read from the disk when they are asked for, as 32 bit numbers.
    `run`: so many rows stand together, and as many of another matrix follow them."""

    def __init__(self, path, name, kind, shape, offset, factor=1.0, run=0):
        self.path, self.name, self.kind, self.shape, self.offset = path, name, NUMBERS[kind], tuple(shape), offset
        self.brain, self.factor, self.run = kind == "BF16", np.float32(factor), run

    def rows(self, start, count):
        if not self.run or not count:
            return self.read(start, count)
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
        if self.brain:
            x = from_bfloat16(x)
        else:
            x = without_dust(x.astype("<f4", copy=False))
        return (x if self.factor == 1 else x * self.factor).reshape(count, columns)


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


def read_header(path):
    """{tensor: (type, shape, place in the file)} of one safetensors file. A file that was cut off is found here."""
    size = path.stat().st_size if path.is_file() else 0
    if size < 8:
        raise Unusable(f"{path.name} is missing or empty.")
    with open(path, "rb") as f:
        def read(offset, count):
            f.seek(offset)
            return f.read(count)

        return tensor_header(path.name, size, read)


def tensor_header(file, size, read, remote=False):
    """Check the two consecutive reads of a safetensors header before using any data offsets."""
    length = int.from_bytes(read(0, 8), "little")
    limit = 16 << 20 if remote else 100_000_000
    if not 2 <= length <= min(size - 8, limit):
        raise Unusable(f"Choose another copy of {file} because its header length is invalid.")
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
                raise Unusable(f"Choose another copy of {file} because {name} has an unknown type or lies outside the file.")
            if kind in ELEMENT_BYTES and end - begin != math.prod(shape) * ELEMENT_BYTES[kind]:
                raise Unusable(f"Download {file} again because the byte range of {name} does not fit its shape and type.")
            places.append((begin, end))
        places.sort()
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        raise Unusable(f"Download {file} again because its list of tensors is damaged.") from None
    if any(begin < end for (_, end), (begin, _) in zip(places, places[1:])):
        raise Unusable(f"Download {file} again because two tensors overlap.")
    if (places[-1][1] if places else 0) != size - start:
        if remote:
            raise Unusable(f"Choose another copy of {file} because its length disagrees with its header.")
        raise Unusable(f"{file} does not have the length that its own list of tensors asks for. Download it again.")
    return {k: (x["dtype"], x["shape"], start + x["data_offsets"][0]) for k, x in header.items()}


def weight_files(folder, names=None):
    """The files that hold the weights. `names` are the files of the whole repository, when the weights are not in the folder yet. Two models in
    one place are refused: which one was meant?"""
    names = {f.name for f in folder.iterdir()} if names is None else names
    if any(name in names for name in ADAPTER):
        if ONE not in names and INDEX not in names:
            raise Refused(f"{folder} holds an adapter and not a whole model. Merge it into its model first.")
        raise Refused(
            f"{folder} holds whole weights and an adapter, and does not say whether the adapter is merged into them. "
            "If it is, take the files adapter_* out of a copy of the folder; if not, merge it first."
        )
    listed = sorted(set(read_index(folder).values())) if INDEX in names else []
    if ONE not in names and not listed:
        raise Unusable(
            f"{folder} holds no weights: neither {ONE} nor {INDEX}. A folder needs these files as they lie on Hugging Face: config.json, tokenizer.json, "
            "tokenizer_config.json and all .safetensors files. A name from there works too, such as Qwen/Qwen3-0.6B."
        )
    if ONE in listed and len(listed) > 1:
        for name in listed:
            if name not in names:
                raise Unusable(f"{INDEX} names {name}, but it is missing.")
    if ONE not in names:
        return listed
    others = [name for name in listed if name != ONE and name in names]
    if others and ONE not in listed:
        raise Refused(f"{folder} holds two sets of weights: {ONE}, and the files that {INDEX} names, such as {others[0]}. Name a folder that holds only one of them.")
    return [ONE, *others]  # an index beside it often names nothing else; it can add files, such as model_mtp.safetensors with the draft layer


def read_index(folder):
    """{tensor: file}"""
    listed = read_json(folder, INDEX)
    listed = listed.get("weight_map") if isinstance(listed, dict) else None
    if not isinstance(listed, dict) or not listed or not all(isinstance(name, str) for name in listed.values()):
        raise Unusable(f"{INDEX} does not say which file holds which tensor. Download it again.")
    return listed


def check_index(file, header, listed):
    """An index can name more than a shard holds, for example an output matrix that is the token table. What the work misses is refused where it is read."""
    if listed and (wrong := next((k for k in header if listed.get(k) != file), None)):
        raise Refused(f"{wrong} lies in {file}, and the index or another file says otherwise. Download the model again.")


def read_tensors(folder, files=None, listed=None, *, keep_rotary=False):
    """{tensor: (path, type, shape, place)} over all files of the checkpoint."""
    files, tensors = files or weight_files(folder), {}
    if listed is None and files != [ONE]:
        listed = read_index(folder)
    for name in files:
        header = read_header(folder / name)
        check_index(name, header, listed)
        for k, x in header.items():
            if k in tensors:
                raise Refused(f"{k} lies in {name}, and the index or another file says otherwise. Download the model again.")
            tensors[k] = (folder / name, *x)
    if keep_rotary:
        return tensors
    return {k: x for k, x in tensors.items() if not k.endswith("rotary_emb.inv_freq")}  # old files keep these numbers, and nobody reads them


def shapes(c):
    """{name: shape} of every weight that a decoder with these sizes has."""
    q, k = c.heads * c.head_dim, c.kv_heads * c.head_dim
    layer = dict(q=(q, c.hidden), k=(k, c.hidden), v=(k, c.hidden), o=(c.hidden, q), gate=(c.ffn, c.hidden), up=(c.ffn, c.hidden), down=(c.hidden, c.ffn))
    if c.head_gates:
        layer["head_gate"] = c.heads, c.hidden
    norms = ("attn_post_norm", "ffn_post_norm") if c.norms_behind else ("in_norm",) if c.side_by_side else ("in_norm", "post_norm")
    norms = dict.fromkeys(norms + (("attn_post_norm", "ffn_post_norm") if c.extra_norms else ()), (c.hidden,))
    layer |= norms
    if c.qk_norm != "none":
        layer |= dict(qn=(q,), kn=(k,)) if c.qk_norm == "whole" else dict(qn=(c.head_dim,), kn=(c.head_dim,))
    if c.qkv_bias:
        layer |= dict(q_bias=(q,), k_bias=(k,), v_bias=(k,))
    if c.channel_gates:
        layer["channel_gate"] = q, c.hidden
    ends = dict(embed=(c.vocab, c.hidden), norm=(c.hidden,), head=(c.vocab, c.hidden))
    if c.back:
        ends["back"] = c.hidden, c.hidden
    if c.blocks:
        from . import nemotron

        return ends | nemotron.shapes(c)
    shared = norms | {role: layer[role] for role in ("gate", "up", "down")}  # the norms and the feed-forward part are the same in all layers
    other = shared | (linear_shapes(c) if c.linear_heads else {"abc": (3 * c.hidden, c.hidden), "filter": (c.hidden, c.conv_length), "o": (c.hidden, c.hidden)})
    all_sizes = ends | {f"{i}.{role}": shape for i in range(c.layers) for role, shape in (other if i in c.conv_layers else layer).items()}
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
    heads, wide = c.linear_heads, c.linear_heads * c.linear_value
    own = dict(channels=(c.channels, c.hidden), z=(wide, c.hidden), b=(heads, c.hidden), a=(heads, c.hidden), o=(c.hidden, wide))
    return own | dict(filter=(c.channels, 4), a_bias=(heads,), a_log=(heads,), out_norm=(c.linear_value,))


def place(name, sizes, kind, expert=0, fused=None, head_dim=None):
    """(tensor, its first row that belongs to the weight, the shape that the whole tensor has to have, how many rows stand together: see Weight)"""
    if kind is DECODERS["nemotron_h"]:
        from . import nemotron

        return nemotron.place(name, sizes, expert)
    i, _, role = name.rpartition(".")
    if not i:
        return {**ENDS, **kind.tensors}[name], 0, sizes[name], 0
    if role in BANKS:
        n, rows, width = sizes[name]
        part = role.removeprefix("expert_")
        base = f"model.layers.{i}.mlp.experts."
        if fused is None:
            fused = kind is not DECODERS["minicpm5_moe"]
        if isinstance(fused, set):
            fused = i in fused
        if not fused:
            return f"{base}{expert}.{part}_proj.weight", 0, (rows, width), 0
        if part == "down" or f"{i}.expert_gate" not in sizes:
            return base + part + "_proj", expert * rows, (n, rows, width), 0
        return base + "gate_up_proj", (2 * expert + (part == "up")) * rows, (n, 2 * rows, width), 0
    if f"{i}.filter" in sizes:  # a layer without an ordinary attention
        rows, *more = sizes[name]
        return f"model.layers.{i}.{ {**LAYER, **kind.tensors, **kind.other}[role] }", 0, (rows, 1, *more) if role == "filter" else sizes[name], 0
    if role in kind.by_head:
        run = head_dim or sizes.get(f"{i}.qn", (kind.head_dim,))[0]
        return f"model.layers.{i}.{ {**LAYER, **kind.tensors}[kind.by_head[0]] }", run * kind.by_head.index(role), (2 * sizes[name][0], *sizes[name][1:]), run
    if kind is DECODERS["minicpm5_moe"] and f"{i}.expert_router" in sizes and role in ("gate", "up", "down"):
        return f"model.layers.{i}.mlp.shared_experts.{role}_proj.weight", 0, sizes[name], 0
    for one, tensor in kind.joined.items():
        if role in JOINED[one]:
            rows = [sizes[f"{i}.{part}"][0] for part in JOINED[one]]
            return f"model.layers.{i}.{tensor}", sum(rows[: JOINED[one].index(role)]), (sum(rows), *sizes[name][1:]), 0
    return f"model.layers.{i}.{ {**LAYER, **kind.tensors}[role] }", 0, sizes[name], 0


def same_numbers(a, b):
    step = 4096
    return a.shape == b.shape and all((a.rows(i, n) == b.rows(i, n)).all() for i in range(0, a.shape[0], step) for n in [min(step, a.shape[0] - i)])


class Checkpoint:
    """The tensors of the decoder, by the names that they have in a model which is nothing but this decoder."""

    def __init__(self, folder, kind, whole, tensors=None):
        self.begin, others = (whole.begin, whole.others) if whole else (kind.begin, kind.others)
        self.tensors, self.names, self.used = {}, {}, set()
        for name, entry in (read_tensors(folder) if tensors is None else tensors).items():
            begin = next((x for x in self.begin if name.startswith(x)), None)
            tensor = name if begin is None else self.begin[begin] + name[len(begin) :]
            if tensor.startswith(others) or tensor.removeprefix("model.").startswith(others):
                continue
            if kind is DECODERS["lfm3"]:
                tensor = tensor.replace(".self_attn.g_proj.", ".self_attn.gate_proj.")
            if tensor in self.tensors:
                raise Refused(f"The checkpoint holds {self.names[tensor]} and {name}, and a decoder has one such weight.")
            self.tensors[tensor], self.names[tensor] = entry, name
        self.renamed = bool(whole) or any(k != name for k, name in self.names.items())

    def name(self, tensor):
        """What the author calls this weight, or would call it."""
        begin = next((x for x, ours in self.begin.items() if self.renamed and tensor.startswith(ours)), None)
        return self.names.get(tensor) or (tensor if begin is None else begin + tensor[len(self.begin[begin]) :])

    def weight(self, tensor, first, whole, run, shape, factor=1.0):
        if tensor not in self.tensors:
            raise Refused(f"The checkpoint has no {self.name(tensor)}.")
        self.used.add(tensor)
        return weight_at(self.name(tensor), self.tensors[tensor], first, whole, shape, factor, run)

    def tie(self, shape, table=ENDS["embed"]):
        """The last matrix is the token table. Some checkpoints hold it a second time, and then the two have to be the same."""
        if ENDS["head"] in self.tensors:
            if not same_numbers(*(self.weight(name, 0, shape, 0, shape) for name in (table, ENDS["head"]))):
                raise Refused("config.json says that the token table is also the last matrix, but the checkpoint holds two different ones.")

    def check_all_used(self):
        if left := sorted(set(self.tensors) - self.used):
            raise Refused(f"The checkpoint holds {len(left)} tensors that such a decoder does not have, such as {self.name(left[0])}.")

    def fused_experts(self):
        fused, separate = set(), set()
        for name in self.tensors:
            layer, _, part = name.removeprefix("model.layers.").partition(".mlp.experts.")
            if part in ("gate_up_proj", "up_proj", "down_proj"):
                fused.add(layer)
            elif part.partition(".")[0].isdecimal():
                separate.add(layer)
        if both := fused & separate:
            raise Refused(f"Layer {min(both)} mixes fused tensors with individual experts, so use one layout within that layer.")
        return fused


def read_settings(folder, context=None, count=None):
    """(config.json of the decoder, the model that it is a part of or None, its Config). Needs no weights."""
    c, whole = language_part(read_json(Path(folder), "config.json"))
    return c, whole, to_config(c, context, count)


def read_model(folder, context=None, count=None):
    c, whole, config = read_settings(folder, context, count)
    kind = DECODERS[c["model_type"]]
    tensors = read_tensors(Path(folder), keep_rotary=True) if config.blocks and config.mixture else None
    factor, checkpoint = factors(c), Checkpoint(Path(folder), kind, whole, tensors)
    if config.parts:
        from .condition import prepare
        return prepare(config, checkpoint, Path(folder))
    sizes, tied, found = shapes(config), c.get("tie_word_embeddings", kind.tied), {}
    fused = checkpoint.fused_experts() if config.mixture else False
    if tied:
        checkpoint.tie(sizes["embed"], kind.tensors.get("embed", ENDS["embed"]))
    own = config.layers // passes(c)  # the layers that the checkpoint holds; the weights of a further pass are the same ones
    for name, shape in sizes.items():
        layer, _, role = name.rpartition(".")
        if layer and int(layer) >= own:
            found[name] = found[f"{int(layer) % own}.{role}"]
            continue
        if role in BANKS:
            found[name] = Bank(checkpoint.weight(*place(name, sizes, kind, e, fused), shape[1:]) for e in range(shape[0]))
            continue
        where = "embed" if name == "head" and tied else name
        found[name] = checkpoint.weight(*place(where, sizes, kind, head_dim=config.head_dim), shape, factor.get(role, 1.0))
        if role == "expert_bias" and found[name].kind != NUMBERS["F32"]:
            raise Refused(f"Store {found[name].name} in F32.")
    checkpoint.check_all_used()
    if tied and found["head"].factor == found["embed"].factor:
        found["head"] = found["embed"]
    rows = {k for k, w in found.items() if len(w.shape) == 1 or k.endswith(".filter")}
    weights = {k: w for k, w in found.items() if k not in rows}
    vectors = {k: Vector(w, float(k.rpartition(".")[2] in kind.less_one)) for k, w in found.items() if k in rows}
    if config.blocks:
        for i in config.conv_layers:
            name = f"{i}.rate"
            vectors[name] = Rate(found[name])
    return Original(c["model_type"], config, weights, vectors, notes(c, whole), Path(folder))


def weight_at(name, entry, first, whole, shape, factor, run=0):
    path, kind, there, offset = entry
    if tuple(there) != whole:
        raise Refused(f"{name} has the shape {there}; config.json asks for {list(whole)}.")
    if kind not in NUMBERS:
        raise Refused(f"{name} is stored as {kind}; this tool reads {', '.join(NUMBERS)}.")
    return Weight(path, name, kind, shape, offset + first * whole[-1] * np.dtype(NUMBERS[kind]).itemsize, factor, run)


def read_head(source, shape):
    """Only the matrix of the scores. The index tells us which shard to fetch before we open any of them."""
    folder = source.folder
    outer, _ = language_part(read_json(folder, "config.json"))
    c = outer.get("text_config", outer)
    kind = DECODERS.get(c.get("model_type"))
    ties = {v for d in (outer, c) if (v := d.get("tie_word_embeddings")) is not None}
    if len(ties) > 1:
        raise Refused("The outer and text model settings disagree on whether the output weights share the token table. "
                      "Use a checkpoint with consistent tie_word_embeddings settings.")
    listed = read_index(folder) if (folder / INDEX).is_file() and source.read != [ONE] else None
    names = listed
    if listed is None:
        source.get_weights(lambda text: None, only=source.read[0])
        names = read_header(folder / source.read[0])
    heads = (ENDS["head"], "language_model.lm_head.weight", "model.language_model.lm_head.weight")
    tables = (ENDS["embed"], "backbone.embeddings.weight", "language_model.model.embed_tokens.weight", "model.language_model.embed_tokens.weight")
    if kind is DECODERS["nemotron_h"]:
        tables += ("model.embeddings.weight",)
    tied = next(iter(ties), kind.tied if kind else not set(heads).intersection(names))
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
