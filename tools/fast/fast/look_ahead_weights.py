"""Read the extra full-attention layer with the language model's reader.

The two halves of fc read the embedding and the normalized state respectively.
On later steps the state comes from this layer, so its half has two sets of gains.
All three products write in the coordinates used by the file.
"""
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import read_hf, spread
from .drafter_weights import Numbers, scaled
from .embedder import same_numbers
from .errors import Refused, Unusable
from .hf_config import TYPES
from .look_ahead import layer
from .look_ahead_download import NoRanges, TABLES, check_shard, extract, wanted
from .quantize import LEAST_BLOCK_SCALE, Rounded
from .reading import numbers_of

TYPE = "qwen3_5_text"
KINDS = ("qwen3_5", TYPE, "qwen3_5_moe", "qwen3_5_moe_text")
MISSING = "Take a checkpoint that includes the look-ahead layer (mtp.*), such as the model this one was made from."


def read_settings(folder, context=None):
    """Some compressed decoders explicitly exclude every linear map in the dense MTP layer.
    Only the floating-point table and layer are read here. Keep the ordinary decoder policy intact.
    """
    from .draft_settings import load

    raw = load(folder)
    q = raw.get("quantization_config")
    if (raw.get("model_type") in (TYPE, "qwen3_5") and isinstance(q, dict)
            and q.get("quant_method") == "compressed-tensors" and q.get("format") in ("nvfp4-pack-quantized", "mxfp4-pack-quantized")):
        groups, ignored = q.get("config_groups"), q.get("ignore")
        projections = {"mtp.fc"} | {"mtp.layers.0." + role + "_proj" for role in
                                    ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "mlp.gate", "mlp.up", "mlp.down")}
        if (not isinstance(groups, dict) or not groups or not all(isinstance(g, dict) and g.get("targets") == ["Linear"] for g in groups.values())
                or not isinstance(ignored, list) or not all(isinstance(x, str) for x in ignored) or not projections.issubset(ignored)
                or q.get("transform_config") or q.get("sparsity_config")):
            raise Refused("Use a checkpoint whose quantization_config targets only Linear and explicitly excludes every mtp projection.")
        raw.pop("quantization_config")
        text, whole = read_hf.language_part(raw)
        return text, whole, read_hf.to_config(text, context)
    return read_hf.read_settings(folder, context)


def selected(source, tell, shape):
    """Read whole local shards and extract just the needed parts of the others."""
    folder = source.folder
    listed = read_hf.read_index(folder) if (folder / read_hf.INDEX).is_file() else {}
    files = sorted({file for name, file in listed.items() if wanted(name)}) if listed else [read_hf.ONE]
    if listed and not any(name.startswith("mtp.") and wanted(name) for name in listed):
        raise Refused(f"{source.name} has no look-ahead layer. {MISSING}")
    source.read, source.extract = files, None
    local, missing = [], {}
    for file in files:
        if file != Path(file).name or not file.endswith(".safetensors"):
            raise Refused(f"The index names {file!r} as a shard. Take the index and shards of one checkpoint.")
        if source.sizes is None or (folder / file).is_file():
            local.append(file)
        else:
            size = source.sizes.get(file)
            if type(size) is not int or not 10 <= size < 2**63 or not source.revision:
                raise Unusable(f"Choose a checkpoint with a known revision and a valid size for {file}.")
            missing[file] = size
    def from_disk(files):
        found = {}
        for name in files:
            if source.sizes is not None:
                source.check_length(name)
            header = read_hf.read_header(folder / name, source)
            check_shard(name, header, listed)
            found.update({k: (folder / name, *entry) for k, entry in header.items() if wanted(k)})
        return found

    tensors = from_disk(local)
    if missing:
        try:
            tensors.update(extract(source, missing, listed, shape, tell))
        except OSError:
            raise Unusable("Check the free space and write access under HF_HOME, then retry the look-ahead download.") from None
        except NoRanges:
            size, free = sum(missing.values()), shutil.disk_usage(folder).free
            tell(f"the server cannot send byte ranges. The whole missing shards need {size:,} bytes.")
            if size > free:
                raise Unusable(f"The shards need {size:,} bytes and this disk has {free:,} bytes free. Check HF_HOME.")
            for file in missing:
                source.get_weights(tell, only=file)
            source.read = files
            tensors.update(from_disk(missing))
    return tensors


class Checkpoint:
    def __init__(self, source, old, tell):
        settings, whole, c = read_settings(source.folder, old.config.cache)
        base = old.config
        if not base.linear_heads or not base.channel_gates or settings["model_type"] not in KINDS or settings.get("mtp_use_dedicated_embeddings"):
            raise Refused("The draft layer needs a Qwen 3.5 checkpoint with shared token vectors. Choose one trained for this model.")
        if bool(c.mixture) != bool(base.mixture or getattr(old, "experts", None)):
            raise Refused("The look-ahead layer and the language model must agree on the use of experts.")
        if getattr(old, "experts", None):
            part = next(iter(old.experts.parts["decode"].values()))
            if part.inside:
                base = replace(base, ffn=part.inside * part.moe.attributes["hidden_dim"])
        for field in ("hidden", "heads", "kv_heads", "head_dim", "ffn", "vocab"):
            if getattr(c, field) != getattr(base, field):
                raise Refused(f"The look-ahead layer has another {field} size. Take a checkpoint with the same sizes as the file.")
        tied = same_numbers(old.matrices["embed"], old.matrices["head"])
        self.drafter = replace(layer(c, tied), taps=(base.layers - 1,))
        kind = TYPES[settings["model_type"]]
        tensors = selected(source, tell, (c.vocab, c.hidden))
        extra = {name: entry for name, entry in tensors.items() if name.startswith("mtp.")}
        checkpoint = read_hf.Checkpoint(source.folder, replace(kind, begin={"mtp.": "model."}, others=()), None, extra)
        n = c.hidden
        sizes = read_hf.shapes(self.drafter.config)
        sizes["0.channel_gate"] = sizes["0.q"]
        self.weights = {}
        try:
            fused = checkpoint.fused_experts()
            for name, shape in sizes.items():
                role = name.removeprefix("0.")
                if role in read_hf.BANKS:
                    self.weights[role] = read_hf.Bank(checkpoint.weight(*read_hf.place(name, sizes, kind, i, fused), shape[1:]) for i in range(shape[0]))
                elif name.startswith("0.") or name == "norm":
                    self.weights[name.removeprefix("0.")] = checkpoint.weight(*read_hf.place(name, sizes, kind), shape)
            for name, width in (("fc", 2 * n), ("pre_fc_norm_embedding", 0), ("pre_fc_norm_hidden", 0)):
                shape = (n, width) if width else (n,)
                self.weights[name] = checkpoint.weight("model." + name + ".weight", 0, shape, 0, shape)
            checkpoint.check_all_used()
        except Refused as why:
            raise Refused(f"{why} {MISSING}") from None
        tables = {name: entry for name, entry in tensors.items() if name in TABLES}
        language = read_hf.Checkpoint(source.folder, kind, whole, tables)
        if source.extract and "table_rows" in source.extract:
            sizes["embed"] = (len(source.extract["table_rows"]), c.hidden)
        self.table = language.weight(*read_hf.place("embed", sizes, kind), sizes["embed"])

    def row(self, name):
        more = name in TYPES[TYPE].less_one or name.startswith("pre_fc_norm")
        return numbers_of(read_hf.Vector(self.weights[name], float(more)), 0, 1)[0]

    def matrix(self, name):
        w = self.weights[name]
        return w.rows(0, w.shape[0])


class Rows:
    """An array for the tool's row quantizer."""

    def __init__(self, name, x):
        self.name, self.shape, self.data = name, x.shape, np.ascontiguousarray(x, "f4")

    def rows(self, at, count):
        return self.data[at:at + count]


def head_order(c):
    """Place rotary partners half a head apart, leaving the other numbers in order."""
    half = c.head_dim // 2
    count = np.count_nonzero(c.frequencies) if c.frequencies else half
    a, b, rest = np.split(np.arange(c.head_dim), [count, 2 * count])
    left, right = np.split(rest, 2)
    return np.concatenate([a, left, b, right])


def matrices(checkpoint, old, last_gain, turned, pool):
    c, row = checkpoint.drafter.config, checkpoint.row
    order, groups = head_order(c), old.config.norm_groups
    read = lambda x: spread.spread(x, groups) if turned else x
    write = lambda x: read(x.T).T
    found = {}

    def put(name, x, bits=4):
        # A scale must stay within one row, as must each pair of four-bit weights.
        if x.shape[1] % 2:
            bits = 8
        block = 32 if bits == 4 and x.shape[1] % 32 == 0 else 0
        least = 0 if name in ("o", "down") else LEAST_BLOCK_SCALE
        found["look." + name] = Rounded(Rows(name, x), bits, pool, block, search="error", least=least)

    # The file's last norm keeps either the entire gain or only its mean.
    kept = numbers_of(old.matrices["norm"], 0, 1)[0]
    own = row("norm")
    last = kept if last_gain is None else last_gain
    # Rounding a tied table at two precisions separates the matrices after spreading.
    absorbed = turned and not old.config.back_at_head
    between = own / last if absorbed and checkpoint.drafter.table == "head" else own
    if not np.isfinite(between).all() or between.mean() <= 0 or not np.any(last):
        raise Refused("The last norm has no usable gain. Choose the original model and a layer with finite gains.")
    put("back", write(read(np.diag(between / between.mean() - 1))), 8)
    embedding, hidden = np.split(checkpoint.matrix("fc"), 2, axis=1)
    put("e", write(read(embedding * row("pre_fc_norm_embedding"))))
    hidden = hidden * row("pre_fc_norm_hidden")
    # Approximate the second norm of an already normalized state by the RMS of its gain.
    rms = lambda gain: np.sqrt(np.mean(gain * gain))
    ratio = np.divide(last, kept, out=np.ones_like(last), where=kept != 0)
    put("h", write(read(hidden * ratio / rms(last))), 8)
    put("h2", write(read(hidden * own / rms(own))), 8)
    for name in ("q", "k", "v", "channel_gate", "gate", "up"):
        matrix = checkpoint.matrix(name)
        if name in ("q", "k"):
            matrix = matrix.reshape(-1, c.head_dim, c.hidden)[:, order].reshape(matrix.shape)
            found[f"look.{name}n"] = Numbers(row(name + "n")[order])
        gain = row("post_norm" if name in ("gate", "up") else "in_norm")
        put(name, read(matrix * gain))
    for name in ("o", "down"):
        put(name, write(checkpoint.matrix(name)))
    if c.mixture:
        from . import look_experts
        found.update(look_experts.matrices(checkpoint, pool))
    return scaled(checkpoint.drafter, found) if checkpoint.drafter.state != 1 else found
