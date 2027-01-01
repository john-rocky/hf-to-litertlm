"""Keep prompt rows, cache slots and fixed dimensions distinct in the draft proof."""
import numpy as np

from . import draft_settings, prove_dflash2
from .draft_caches import scratch
from .drafter_weights import DIGIT, SMALL
from .errors import Refused
from .graph import WEIGHT
from .lengths import SHORT, NotAlike, Unsure, free, other_sizes, rename, short_sizes, window_constants
from .old_graph import Model as GraphModel


class Model(GraphModel):
    copy_casts = True  # Prove the graph in full precision. The range trial uses the stored casts.


def sizes_beside(language, drafter, drafts):
    """Numbers in the graphs that are neither the length of a prompt nor that of the cache."""
    d, c = drafter, drafter.config
    heads = c.layers * c.kv_heads
    keys = heads * c.head_dim
    fixed = {DIGIT, SMALL, d.mask, d.short, d.rank, d.block, heads, keys, 2 * keys, len(d.taps) * c.hidden, *d.windows}
    fixed.update(h // language.kv_heads * (drafts + 1) for h in (language.heads, *language.heads_per_layer))
    fixed.update(i * c.kv_heads for i in range(c.layers))
    if d.kind == "look_ahead":
        from .look_ahead import COLUMNS

        fixed.update((COLUMNS, d.groups))
        for m in (language.mixture, c.mixture):
            if m:
                fixed.update((m.experts, m.chosen, m.width))
        for start, count, size in d.runs():
            fixed.update((start, count, size, count * size))
    else:
        rows = d.rows(drafts)
        fixed.update((rows - 1, rows, rows + drafts + 1, c.heads // c.kv_heads * rows))
        fixed.update(range(0, rows, 2))  # starts of pairs of rows
    if d.kind == "dflash2":
        fixed.update(prove_dflash2.fixed_sizes(d, drafts))
    return other_sizes(c) | fixed


def shortened(source, sizes, tokens, prompts, c, beside, first):
    """The model with its prompt graph for `tokens` tokens about as long as the first prompt, if it can be made so. Two graphs of the same file show which numbers are its length.
    `sizes` makes the cache shorter."""
    if tokens <= SHORT:
        return Model(source, sizes=sizes)
    name, few = f"prefill_{tokens}", free(c, first, beside)
    unsure = {a: Unsure(b) for a, b in sizes.items()} if c.heads // c.kv_heads * tokens in sizes else sizes  # that number stands in the graph as well
    for others in [n for n in prompts if 1 < n != tokens][-2:]:
        model = Model(source, sizes=unsure)
        try:
            rename(model.signature(name).graph, Model(source, sizes=unsure).signature(f"prefill_{others}").graph, tokens, others, few)
            return model
        except (NotAlike, Refused):
            continue
    more = {a: b for a, b in short_sizes(c, tokens).items() if a != c.cache}
    return Model(source, sizes=sizes if set(more) & beside else sizes | more)


def count(c, d, asked, default):
    """Check pass width and the fused head norm before reading weights."""
    from .drafted import maximum

    drafts = draft_settings.count(asked, maximum(c, d), default, d.kind)
    width = d.config.head_dim
    if width % 8 or d.kind != "eagle3" and width & (width - 1) and d.config.norm_eps < 1e6:
        raise Refused("The draft head width must be a power of two and at least eight for the GPU norm.")
    return drafts


def has_rows(model):
    """Inspect both kinds of attention, including a block beside two language products."""
    from .contract import ATTENTION

    return any(op.kind == ATTENTION and op.inputs[3].shape[1] > 1 for op in model.signature("verify").graph.operators)


def check_logits(s, c, name):
    """Every position must return the decoder projection with its declared scale."""
    by = {t: op for op in s.graph.operators for t in op.outputs}
    op = by.get(s.outputs.get("logits"))
    if c.logit_scale != 1:
        scale = op.inputs[1] if op and op.kind == "MUL" else None
        if not scale or not scale.place or scale.shape or scale.values() != np.float32(c.logit_scale):
            raise Refused(f"The logits of {name} need the decoder's logit_scale.")
        op = by.get(op.inputs[0])
    if (not op or op.kind != "FULLY_CONNECTED" or len(op.inputs) != 3 or op.inputs[2] is not None
            or not op.inputs[1] or op.inputs[1].name != WEIGHT + "head"):
        raise Refused(f"The logits of {name} must come directly from the decoder's output matrix.")


def check(model, c, d, drafts):
    """Check the original dimensions before the proof can rename any of them."""
    extra = scratch(d.rows(drafts))
    for name in model.signature_names:
        s = model.signature(name)
        if name in ("decode", "verify"):
            check_logits(s, c, name)
        slots, ports = {}, {}
        for port, t in s.inputs.items():
            if port.startswith(("kv_cache_k_", "kv_cache_v_")):
                layer = int(port.rsplit("_", 1)[1])
                length = c.cache + (extra if layer >= c.draft_start else 0)
                slots[port], ports[t] = length, port
                axis = 2 if port.startswith("kv_cache_k_") else 3
                if len(t.shape) != 4 or t.shape[axis] != length or port not in s.outputs or s.outputs[port].shape != t.shape:
                    raise Refused(f"The cache {port} of {name} needs {length} slots at both ends.")
        if c.window_layers:
            window_constants(s, c, slots)
        for op in s.graph.operators:
            if op.kind == "odml.cache_update":
                key, value = (ports.get(t) for t in op.inputs[3:5])
                if (not key or not key.startswith("kv_cache_k_") or value != key.replace("_k_", "_v_")
                        or tuple(op.outputs) != (s.outputs[key], s.outputs[value])):
                    raise Refused(f"The write in {name} needs a matching key and value cache.")
                width = slots[key]
                layer = int(key.rsplit("_", 1)[1])
                block = d.rows(drafts) if name == "verify" and layer >= c.draft_start else 0
                rows = s.inputs["input_pos"].shape[0] + block
                if (op.attributes.get("cache_size") != width or op.attributes.get("is_ring_buffer")
                        or any(x.shape[2] != rows for x in op.inputs[:2])):
                    raise Refused(f"The write to {key} in {name} needs {rows} rows and {width} slots.")
            if c.sinks and op.kind == "SOFTMAX" and len(op.inputs[0].shape) == 4:
                if op.inputs[0].shape[-1] != c.cache + 1 or op.outputs[0].shape != op.inputs[0].shape:
                    raise Refused(f"The sink of {name} needs one column after {c.cache} attention scores.")
