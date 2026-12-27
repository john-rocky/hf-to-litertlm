"""Reads an original model as Hugging Face keeps it: config.json and safetensors files. Needs no torch.

    original = read_model(folder, context)      original.config, original.weights {name: Weight}, original.vectors {name: Vector}

What config.json means is settled in hf_config.py. Here the checkpoint has to hold exactly the weights of the decoder that it describes: a
tensor that is missing, one of another shape and one that nobody asked for all end the work with one sentence.
"""
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .errors import Refused, Unusable
from .hf_config import ENDS, LAYER, TYPES, factors, language_part, notes, passes, to_config
from .pack import JOINED
from .record import Config, Matrix

NUMBERS = {"BF16": "<u2", "F16": "<f2", "F32": "<f4"}
ONE, INDEX = "model.safetensors", "model.safetensors.index.json"
ADAPTER = "adapter_config.json", "adapter_model.safetensors"


@dataclass(frozen=True)
class Original:
    kind: str        # the type, as config.json names it
    config: Config
    weights: dict
    vectors: dict
    notes: list      # sentences for the user: what of the model is left out


def read_json(folder, name):
    try:
        return json.loads((folder / name).read_text(encoding="utf-8"))
    except OSError:
        raise Unusable(f"{folder} has no readable {name}.") from None
    except ValueError:
        raise Unusable(f"{folder / name} is not valid JSON. If it is so on Hugging Face too, tell the author, and name a folder that holds the model with a mended copy.") from None


# The tensors


class Weight:
    """One matrix or row of the checkpoint, or some rows of one. They are read from the disk when they are asked for, as 32 bit numbers."""

    def __init__(self, path, name, kind, shape, offset, factor=1.0):
        self.path, self.name, self.kind, self.shape, self.offset = path, name, NUMBERS[kind], tuple(shape), offset
        self.brain, self.factor = kind == "BF16", np.float32(factor)

    def rows(self, start, count):
        columns = self.shape[-1]
        x = np.fromfile(self.path, self.kind, count * columns, offset=self.offset + start * columns * np.dtype(self.kind).itemsize)
        x = (x.astype("<u4") << 16).view("<f4") if self.brain else x.astype("<f4")
        return (x if self.factor == 1 else x * self.factor).reshape(count, columns)


class Vector(Matrix):
    """The gain of a norm or a bias: one row, kept as 32 bit numbers."""

    bits, scale_bits = 32, 0

    def __init__(self, weight):
        self.weight, self.shape = weight, (1, weight.shape[0])

    def codes(self, start, count):
        x = self.weight.rows(0, 1)
        if not np.isfinite(x).all():
            raise Unusable(f"{self.weight.name} holds values that are not finite numbers.")
        return x[start : start + count].tobytes()

    def scales(self, start, count):
        return b""




def read_header(path):
    """{tensor: (type, shape, place in the file)} of one safetensors file. A file that was cut off is found here."""
    size = path.stat().st_size if path.is_file() else 0
    if size < 8:
        raise Unusable(f"{path.name} is missing or empty.")
    with open(path, "rb") as f:
        length = struct.unpack("<Q", f.read(8))[0]
        if length > size - 8:
            raise Unusable(f"{path.name} is not a whole safetensors file.")
        text = f.read(length)
    try:
        header = json.loads(text)
        header.pop("__metadata__", None)
        # File length alone cannot keep a read from crossing into the next tensor.
        places = []
        for name, x in header.items():
            begin, end = x["data_offsets"]
            kind, shape = x["dtype"], x["shape"]
            if not all(type(n) is int and n >= 0 for n in (begin, end, *shape)) or end < begin:
                raise ValueError
            if kind in NUMBERS and end - begin != math.prod(shape) * np.dtype(NUMBERS[kind]).itemsize:
                raise Unusable(f"The byte range of {name} in {path.name} does not fit its shape and type. Re-download or re-export this shard.")
            places.append((begin, end))
        places.sort()
    except (ValueError, KeyError, TypeError, AttributeError):
        raise Unusable(f"The list of tensors at the beginning of {path.name} is damaged. Download the file again.") from None
    if any(begin < end for (_, end), (begin, _) in zip(places, places[1:])):
        raise Unusable(f"Two tensors of {path.name} lie at the same place.")
    if (places[-1][1] if places else 0) != size - 8 - length:
        raise Unusable(f"{path.name} does not have the length that its own list of tensors asks for. Download it again.")
    return {k: (x["dtype"], x["shape"], 8 + length + x["data_offsets"][0]) for k, x in header.items()}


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
    if ONE not in names:
        return listed
    if other := next((name for name in listed if name != ONE and name in names), None):
        raise Refused(f"{folder} holds two sets of weights: {ONE}, and the files that {INDEX} names, such as {other}. Name a folder that holds only one of them.")
    return [ONE]  # many tools write an index beside it that names nothing else


def read_index(folder):
    """{tensor: file}"""
    listed = read_json(folder, INDEX)
    listed = listed.get("weight_map") if isinstance(listed, dict) else None
    if not isinstance(listed, dict) or not listed or not all(isinstance(name, str) for name in listed.values()):
        raise Unusable(f"{INDEX} does not say which file holds which tensor. Download it again.")
    return listed


def read_tensors(folder):
    """{tensor: (path, type, shape, place)} over all files of the checkpoint."""
    files, tensors = weight_files(folder), {}
    listed = read_index(folder) if files != [ONE] else None
    for name in files:
        for k, x in read_header(folder / name).items():
            if k in tensors or listed and listed.get(k) != name:
                raise Refused(f"{k} lies in {name}, and the index or another file says otherwise. Download the model again.")
            tensors[k] = (folder / name, *x)
    return {k: x for k, x in tensors.items() if not k.endswith("rotary_emb.inv_freq")}  # old files keep these numbers, and nobody reads them


def shapes(c):
    """{name: shape} of every weight that a decoder with these sizes has."""
    q, k = c.heads * c.head_dim, c.kv_heads * c.head_dim
    layer = dict(q=(q, c.hidden), k=(k, c.hidden), v=(k, c.hidden), o=(c.hidden, q), gate=(c.ffn, c.hidden), up=(c.ffn, c.hidden), down=(c.hidden, c.ffn))
    if c.head_gates:
        layer["head_gate"] = c.heads, c.hidden
    norms = ("attn_post_norm", "ffn_post_norm") if c.norms_behind else ("in_norm",) if c.side_by_side else ("in_norm", "post_norm")
    layer |= {name: (c.hidden,) for name in norms}
    if c.qk_norm != "none":
        layer |= dict(qn=(q,), kn=(k,)) if c.qk_norm == "whole" else dict(qn=(c.head_dim,), kn=(c.head_dim,))
    if c.qkv_bias:
        layer |= dict(q_bias=(q,), k_bias=(k,), v_bias=(k,))
    ends = dict(embed=(c.vocab, c.hidden), norm=(c.hidden,), head=(c.vocab, c.hidden))
    if c.back:
        ends["back"] = c.hidden, c.hidden
    return ends | {f"{i}.{role}": shape for i in range(c.layers) for role, shape in layer.items()}


def place(name, sizes, kind):
    """(tensor, its first row that belongs to the weight, the shape that the whole tensor has to have)"""
    i, _, role = name.rpartition(".")
    if not i:
        return ENDS[name], 0, sizes[name]
    for one, tensor in kind.joined.items():
        if role in JOINED[one]:
            rows = [sizes[f"{i}.{part}"][0] for part in JOINED[one]]
            return f"model.layers.{i}.{tensor}", sum(rows[: JOINED[one].index(role)]), (sum(rows), *sizes[name][1:])
    return f"model.layers.{i}.{ {**LAYER, **kind.tensors}[role] }", 0, sizes[name]


def same_numbers(a, b):
    step = 4096
    return a.shape == b.shape and all((a.rows(i, n) == b.rows(i, n)).all() for i in range(0, a.shape[0], step) for n in [min(step, a.shape[0] - i)])


class Checkpoint:
    """The tensors of the decoder, by the names that they have in a model which is nothing but this decoder."""

    def __init__(self, folder, whole):
        prefix, others = (whole.prefix, whole.others) if whole else ("", ())
        self.prefix = prefix
        self.tensors = {k.removeprefix(prefix): x for k, x in read_tensors(folder).items() if not (others and k.startswith(others))}
        self.used = set()

    def weight(self, tensor, first, whole, shape, factor=1.0):
        name = self.prefix + tensor
        if tensor not in self.tensors:
            raise Refused(f"The checkpoint has no {name}.")
        self.used.add(tensor)
        return weight_at(name, self.tensors[tensor], first, whole, shape, factor)

    def tie(self, shape):
        """The last matrix is the token table. Some checkpoints hold it a second time, and then the two have to be the same."""
        if ENDS["head"] in self.tensors:
            if not same_numbers(*(self.weight(ENDS[name], 0, shape, shape) for name in ("embed", "head"))):
                raise Refused("config.json says that the token table is also the last matrix, but the checkpoint holds two different ones.")

    def check_all_used(self):
        if left := sorted(set(self.tensors) - self.used):
            raise Refused(f"The checkpoint holds {len(left)} tensors that such a decoder does not have, such as {self.prefix}{left[0]}.")


def read_settings(folder, context=None):
    """(config.json of the decoder, the model that it is a part of or None, its Config). Needs no weights."""
    c, whole = language_part(read_json(Path(folder), "config.json"))
    return c, whole, to_config(c, context)


def read_model(folder, context=None):
    c, whole, config = read_settings(folder, context)
    factor, checkpoint = factors(c), Checkpoint(Path(folder), whole)
    kind, sizes, tied, found = TYPES[c["model_type"]], shapes(config), c.get("tie_word_embeddings", TYPES[c["model_type"]].tied), {}
    if tied:
        checkpoint.tie(sizes["embed"])
    own = config.layers // passes(c)  # the layers that the checkpoint holds; the weights of a further pass are the same ones
    for name, shape in sizes.items():
        layer, _, role = name.rpartition(".")
        if layer and int(layer) >= own:
            found[name] = found[f"{int(layer) % own}.{role}"]
            continue
        where = "embed" if name == "head" and tied else name
        found[name] = checkpoint.weight(*place(where, sizes, kind), shape, factor.get(role, 1.0))
    checkpoint.check_all_used()
    if tied and found["head"].factor == found["embed"].factor:
        found["head"] = found["embed"]
    weights = {k: w for k, w in found.items() if len(w.shape) == 2}
    vectors = {k: Vector(w) for k, w in found.items() if len(w.shape) == 1}
    return Original(c["model_type"], config, weights, vectors, notes(c, whole))


def weight_at(name, entry, first, whole, shape, factor):
    path, kind, there, offset = entry
    if tuple(there) != whole:
        raise Refused(f"{name} has the shape {there}; config.json asks for {list(whole)}.")
    if kind not in NUMBERS:
        raise Refused(f"{name} is stored as {kind}; this tool reads {', '.join(NUMBERS)}.")
    return Weight(path, name, kind, shape, offset + first * whole[-1] * np.dtype(NUMBERS[kind]).itemsize, factor)


def read_head(source, shape):
    """Only the matrix of the scores. The index tells us which shard to fetch before we open any of them."""
    folder = source.folder
    outer, _ = language_part(read_json(folder, "config.json"))
    c = outer.get("text_config", outer)
    kind = TYPES.get(c.get("model_type"))
    ties = {v for d in (outer, c) if (v := d.get("tie_word_embeddings")) is not None}
    if len(ties) > 1:
        raise Refused("The outer and text model settings disagree on whether the output weights share the token table. Use a checkpoint with consistent tie_word_embeddings settings.")
    listed = read_index(folder) if (folder / INDEX).is_file() and source.read != [ONE] else None
    names = listed
    if listed is None:
        source.get_weights(lambda text: None, only=source.read[0])
        names = read_header(folder / source.read[0])
    heads = (ENDS["head"], "language_model.lm_head.weight", "model.language_model.lm_head.weight")
    tables = (ENDS["embed"], "language_model.model.embed_tokens.weight", "model.language_model.embed_tokens.weight")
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
        if name not in names:
            raise Refused(f"{file} is missing {name}, which {INDEX} lists there. Use the index and shards from the same checkpoint revision.")
    size = (c.get("vocab_size", shape[0]), c.get("hidden_size", shape[1]))
    if size != shape or tuple(names[name][1]) != shape:
        raise Refused(f"OLD expects output weights of shape {shape}, the checkpoint declares {size}, and {name} has shape {tuple(names[name][1])}. Use --original with the checkpoint that produced OLD.")
    factor = factors(c).get("head", 1.0) if kind else 1.0
    return weight_at(name, (folder / file, *names[name]), 0, shape, shape, factor)
