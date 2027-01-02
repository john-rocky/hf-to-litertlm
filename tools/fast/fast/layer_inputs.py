"""Read the second embedding, the two rotations and the cache read by each layer."""
import math
from collections import deque
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from google.protobuf.message import DecodeError

from . import given
from .embedder import equal, prove_table, same_numbers
from .errors import Refused
from .flow import Flow
from .metadata import ExecutorMetadata, LlmMetadata, caches
from .prompt_lengths import minimum_context
from .record import LayerInputs
from .rotation import computed_row, partial
from .stored import StoredMatrix, StoredRow
from .weight_map import opened

PORT = "per_layer_embeddings"
FUSED = "odml.qkv_norm_rope"
RMS = "odml.rms_norm"


def scalar(t):
    if not t.place or t.type != "FLOAT32" or math.prod(t.shape) != 1 or not np.isfinite(t.values()).all():
        raise Refused("Use one finite multiplier for each layer.")
    return float(t.values().item())


def table(old, kind, shape):
    section, = [s for s in old.container.sections if s.kind == "TFLiteModel" and s.model_type == "tf_lite_" + kind]
    model = opened(old.container, section)
    first = None
    prefix = f"prefill_{kind}_"
    lengths = {int(name[len(prefix):]) for name in model.signature_names if name.startswith(prefix)}
    if set(old.lengths) - lengths:
        raise Refused(f"Check the prompt graphs of the {kind}.")
    for n in [*lengths, None]:
        call = model.signature(f"decode_{kind}" if n is None else f"{prefix}{n}")
        ids = call.inputs["tokens"]
        if ids.shape != (1, 1 if n is None else n) or call.outputs["embeddings"].shape != (*ids.shape, *shape):
            raise Refused(f"Check the input and result of {call.name}.")
        lookup, = [o for o in call.graph.operators if o.kind == "EMBEDDING_LOOKUP"]
        scale, = [scalar(o.inputs[1]) for o in call.graph.operators if o.kind == "MUL"]
        matrix = StoredMatrix(call.graph, lookup.inputs[1])
        if matrix.shape != (old.config.vocab, math.prod(shape)) or first and not (same_numbers(matrix, first) or equal(matrix, first)):
            raise Refused(f"Check the token table of {call.name}.")
        if scale != np.float32(math.sqrt(shape[-1])):
            raise Refused(f"Check the embedding scale of {call.name}.")
        prove_table(call, matrix, scale=scale)
        first = matrix
    return first, scale, lengths


def schedule(call):
    """Trace both attention products back to a cache update, also for a single attention operator."""
    ops = call.graph.operators
    writers = [o for o in ops if o.kind == "odml.cache_update"]
    sources = {}
    for i, op in enumerate(writers):
        for part, x, y in zip("kv", op.inputs[3:5], op.outputs, strict=True):
            name = f"kv_cache_{part}_{i}"
            if call.inputs[name] is not x or call.outputs[name] is not y:
                raise Refused(f"Check the writer of {name} in {call.name}.")
            sources[y] = i, part
    keys, values = [], []
    for op in ops:
        if op.kind == "odml.sdpa_transposed":
            keys.append(op.inputs[1])
            values.append(op.inputs[2])
        elif op.kind == "odml.runtime_bmm":
            (values if op.attributes["is_src"] else keys).append(op.inputs[1])
    owners = []
    for i, (k, v) in enumerate(zip(keys, values, strict=True)):
        owner, part = sources[k]
        if part != "k" or sources[v] != (owner, "v") or owner > i or i < len(writers) and owner != i:
            raise Refused(f"Check the cache read by layer {i} in {call.name}.")
        owners.append(owner)
    return tuple(owners), len(writers)


def rotation(op):
    body = op.inputs[0].model.graph(op.body)
    flow = Flow(SimpleNamespace(graph=body, inputs={}, outputs=dict(enumerate(body.outputs))))
    return computed_row(flow, flow.outputs, op.outputs[0].shape[-1])


def cap(call):
    ops = call.graph.operators
    if ops[-1].kind == "FULLY_CONNECTED":
        return 0.
    a, b, d = ops[-3:]
    if (a.kind, b.kind, d.kind) == ("MUL", "TANH", "MUL") and a.outputs[0] is b.inputs[0] and b.outputs[0] is d.inputs[0]:
        limit = scalar(d.inputs[1])
        if limit > 0 and scalar(a.inputs[1]) == np.float32(1 / limit) and d.outputs[0] is call.outputs["logits"]:
            return limit
    raise Refused("Check the soft cap after the output matrix.")


def read_weights(old, writers, widths):
    """Read products and gains in layer order. The proof checks their uses."""
    call = old.decode
    ops = call.graph.operators
    products = deque(o for o in ops if o.kind == "FULLY_CONNECTED")
    gains = iter(t for o in ops for t in (o.inputs[1:2] if o.kind == RMS else o.inputs[2:] if o.kind == FUSED else ()))
    hidden = call.inputs["embeddings"].shape[-1]
    _, _, layers, group = call.inputs[PORT].shape
    heads = next(o.outputs[0].shape[1] for o in ops if o.kind in (FUSED, "odml.rope"))
    keys = call.inputs["kv_cache_k_0"].shape[1]
    weights, rows = {}, {}
    old.unit_gains = set()
    prefix = ""

    def norm(role, width=hidden):
        t = next(gains)
        if t.shape != (width,) or t.type != "FLOAT32":
            raise Refused(f"Check the gain of {prefix + role}.")
        if role == "vn":
            old.unit_gains.add(t.place[0])
            if not np.all(t.values() == 1):
                raise Refused("The norm on values needs unit gain.")
        else:
            weights[prefix + role] = StoredRow(call.graph, t)

    def product(names, columns=hidden):
        op = products.popleft()
        t = op.inputs[1]
        if t.shape != (sum(names.values()), columns) or any(op.inputs[2:]):
            raise Refused(f"Check the size and bias of {prefix + next(iter(names))}.")
        start = 0
        for role, count in names.items():
            runs = [(start, count)] if len(names) > 1 else None
            rows[prefix + role] = runs
            weights[prefix + role] = StoredMatrix(call.graph, t, runs)
            start += count

    product(dict(layer_projection=layers * group))
    norm("projection_norm", group)
    joined = any(o.kind == "odml.swiglu" for o in ops)
    ffn = next(o.outputs[0].shape[-1] for o in ops if o.kind in ("odml.swiglu", "GELU"))
    fused = [o for o in ops if o.kind == FUSED]
    combined = products[0].inputs[1].shape[0] == (heads + 2 * keys) * widths[0]
    for i, d in enumerate(widths):
        prefix = f"{i}."
        norm("in_norm")
        qkv = dict(q=heads*d)
        if i < writers:
            qkv.update(k=keys*d, v=keys*d)
        if combined:
            product(qkv)
        else:
            for role, count in qkv.items():
                product({role: count})
        norm("qn", d)
        if i < writers:
            norm("kn", d)
            if not fused:
                norm("vn", d)
        product(dict(o=hidden), heads*d)
        norm("attn_post_norm")
        norm("post_norm")
        if joined:
            product(dict(gate=ffn, up=ffn))
        else:
            product(dict(gate=ffn))
            product(dict(up=ffn))
        product(dict(down=hidden), ffn)
        norm("ffn_post_norm")
        product(dict(layer_gate=group))
        product(dict(layer_out=hidden), group)
        norm("layer_norm")
    prefix = ""
    norm("norm")
    vocab = call.outputs["logits"].shape[-1]
    product(dict(head=vocab))
    if products or next(gains, None):
        raise Refused("The decoder has extra projections or norms.")
    old.matrices, old.roles = weights, SimpleNamespace(rows=rows, first="0.")
    return hidden, heads, keys, ffn, vocab


def ports(call, c):
    tokens = 1 if call.name == "decode" else int(call.name.split("_")[1])
    caches = {}
    for i in range(c.writers):
        d = c.width_at(i)
        caches[f"kv_cache_k_{i}"] = (1, c.kv_heads, c.cache, d)
        caches[f"kv_cache_v_{i}"] = (1, c.kv_heads, d, c.cache)
    inputs = {"embeddings": (1, tokens, c.hidden), PORT: (1, tokens, c.layers, c.layer_width)}
    for side, expected in ((call.inputs, caches | inputs), (call.outputs, caches)):
        if {name for name in side if name.startswith("kv_cache_")} != set(caches):
            raise Refused(f"Check the number of cache ports in {call.name}.")
        for name, shape in expected.items():
            if name not in side or side[name].shape != shape or side[name].type != "FLOAT32":
                raise Refused(f"Check the shape and type of {name} in {call.name}.")
    if call.inputs["mask"].shape != (1, 1, tokens, c.cache):
        raise Refused(f"Check the mask of {call.name}.")


def check_metadata(container, config, lengths):
    try:
        executor, = (s for s in container.sections if s.kind == "ExecutorMetadataProto")
        notes, = (s for s in container.sections if s.kind == "LlmMetadataProto")
        meta = ExecutorMetadata.FromString(bytes(container.data(executor)))
        limit = LlmMetadata.FromString(bytes(container.data(notes))).max_num_tokens
    except (ValueError, DecodeError):
        raise Refused("Check the model settings and cache metadata.") from None
    expected = {s.decode_input_name: (s.type, s.sequence_axis) for s in caches(config).llm_executor_metadata.state_buffers}
    for state in meta.llm_executor_metadata.state_buffers:
        name = state.decode_input_name
        if (not name == state.decode_output_name == state.prefill_input_name == state.prefill_output_name
                or expected.pop(name, None) != (state.type, state.sequence_axis)):
            raise Refused(f"Check the cache metadata for {name}.")
    if expected:
        raise Refused("The metadata must describe every cache.")
    room = given.by_itself(config.cache, limit)
    if limit > 0:
        room = min(limit, room)
    minimum_context(lengths, room)
    return room


def load(old):
    try:
        read(old)
        old.room = check_metadata(old.container, old.config, old.lengths)
    except (ValueError, KeyError, IndexError, StopIteration, TypeError, ZeroDivisionError) as e:
        raise Refused(f"Check the per-layer projections, gains and cache ports ({e}).") from None


def read(old):
    call = old.decode
    ops = call.graph.operators
    _, _, layers, group = call.inputs[PORT].shape
    owners, writers = schedule(call)
    widths = [call.inputs[f"kv_cache_k_{i}"].shape[-1] for i in owners]
    if len(owners) != layers or len(set(widths)) != 2 or not 1 < writers < layers:
        raise Refused("Use two head widths and one embedding group per layer.")
    near, far = sorted(set(widths))
    last = {}
    for i, (owner, width) in enumerate(zip(owners, widths)):
        if i < writers:
            last[width] = i
        if owner != last[width]:
            raise Refused(f"Layer {i} must read the last cache of its width.")
    turns = {o.outputs[0].shape[-1]: o for o in ops if o.kind in (FUSED, "odml.rope")}
    local = tuple(i for i, d in enumerate(widths) if d == near)
    full = tuple(i for i, d in enumerate(widths) if d == far)
    width, = {int(o.inputs[1].values().item()) for o in ops if o.kind == "SUB" and o.inputs[1].place}
    eps, = {o.attributes["epsilon"] for o in ops if o.kind in (RMS, FUSED)}
    scales = [scalar(o.inputs[1]) for o in ops if o.kind == "MUL" and o.inputs[1].place]
    limit = cap(call)
    projection, mixing, *factors = scales[:-2] if limit else scales
    if "final_logit_softcapping" in old.section.items and limit != float(old.section.items["final_logit_softcapping"]):
        raise Refused("The declared soft cap does not match the scores.")
    if len(factors) != layers:
        raise Refused("Use one scalar after each layer.")
    hidden, heads, keys, ffn, vocab = read_weights(old, writers, widths)
    row = rotation(turns[far])
    if not partial(row):
        raise Refused("Full attention needs a rotation of the first pairs of each head.")
    old.config = LayerInputs(layers, hidden, heads, keys, near, ffn, vocab, call.inputs["mask"].shape[-1],
                             turns[near].attributes["max_timescale"], eps, q_scale=1., qk_norm="before",
                             activation="gelu_tanh", decode_input="embeddings", decode_causal=False, prefill_causal=False,
                             window=width, window_layers=local, frequencies=row, frequency_layers=full,
                             full_width=far, owners=owners, layer_width=group, factors=tuple(factors), cap=limit,
                             projection_scale=projection, group_scale=mixing, table_scales=())
    for name in old.model.signature_names:
        ports(old.model.signature(name), old.config)
    old.tables, scales, lengths = zip(table(old, "embedder", (hidden,)), table(old, "per_layer_embedder", (layers, group)))
    old.embedder_lengths = set.intersection(*lengths)
    old.config = replace(old.config, table_scales=scales)
    old.prompt_rows = {}
    for n in old.lengths:
        prompt = old.model.signature(f"prefill_{n}")
        seen, count = schedule(prompt)
        if count != writers or seen != owners[:layers if "logits" in prompt.outputs else writers - 1]:
            raise Refused(f"Check the caches of {prompt.name}.")
        if "logits" in prompt.outputs and cap(prompt) != limit:
            raise Refused(f"Check the soft cap of {prompt.name}.")
        for role in ("k", "v"):
            name = f"{writers - 1}.{role}"
            m = old.matrices[name]
            start, rows = m.runs[0]
            if not start:
                continue
            at = m.at + start * m.shape[1] * m.bits // 8
            for op in prompt.graph.operators:
                if op.kind == "FULLY_CONNECTED" and op.inputs[1].place[0] == at:
                    part = StoredMatrix(prompt.graph, op.inputs[1])
                    if ((m.shape, m.bits, m.block, m.scale_bits) != (part.shape, part.bits, part.block, part.scale_bits)
                            or m.scale_bits and m.scales(0, rows) != part.scales(0, rows)):
                        raise Refused(f"Check the rows and scales of {name} in {prompt.name}.")
                    old.prompt_rows[at] = name
    old.biases = {}
    old.front = old.experts = None
    old.passes = old.in_pieces = old.is_wide = False
