"""Compare the two files on disk without consulting the prepared weights."""
import math
from dataclasses import dataclass

import numpy as np
from google.protobuf.message import DecodeError

from . import embedder, metadata, read_lm, table_lift
from .check_file import BITS, TYPE, File, Line, tfl
from .check_text import TOKENIZERS
from .container import Container
from .errors import Refused, Unusable
from .forms import version
from .passes import Looped
from .roles import own_axes
from .recurrent import token_blocks
from .given import by_itself, opened

# The order of rows in a joined projection. A bias has one number per row.
PARTS = dict(qkv=("q", "k", "v"), gu=("gate", "up"), qkv_bias=("q_bias", "k_bias", "v_bias"),
             zba=("z", "b", "a"), ba=("b", "a"), in_proj=("z", "channels", "dt"))
PARTS.update({name + "_control": (name + "_forget", name + "_gain") for name in ("q", "k", "v", "mlp")})
PARTS.update(query_parts=("q", "rel", "sink", "gate_attn"), attention_parts=("q", "rel", "sink", "gate_attn", "k", "v"))


GPU_REQUIRED = "This decoder needs a GPU for drafts. Omit --path cpu or use OLD on the CPU."
VECTOR_PROMPTS = "Pictures and sound need vector prompts. Copy and drafts for models with experts need a text-only file."


def needs_vectors(container):
    """Media can be declared by a helper graph or by the chat settings."""
    for section in container.sections:
        if any(word in section.model_type for word in ("vision", "image", "audio")):
            return True
        if section.kind == "LlmMetadataProto":
            try:
                generic = metadata.LlmMetadata.FromString(bytes(container.data(section))).llm_model_type.generic_model
            except DecodeError:
                raise Unusable("Could not read the settings in OLD. Check the file and try again.") from None
            if generic.image_enabled or generic.audio_enabled:
                return True
    return False


def check_request(a, runtime, *, stack=None):
    """Reject incompatible options and file headers before fetching a checkpoint."""
    from pathlib import Path

    from . import passes, precision
    from .check_conditions import check_input
    from .draft_command import decoder_options
    from .forms import VERSION
    from .hand_out import DRAFTER

    if getattr(a, "gpu", False) and a.no_test:
        raise Unusable("Remove --no-test to check the replies with --gpu.")
    if getattr(a, "mask_token", None) is not None and a.drafter in ("copy", "auto"):
        raise Unusable(f"Omit --mask-token for {a.drafter}. Give a specific draft checkpoint to supply its mask.")
    container = Container(a.old)
    a.texture_notice = check_input(container, getattr(a, "path", None))
    a = decoder_options(a)
    if stack is not None:
        from .draft_file import plain

        base = stack.enter_context(plain(a.old, container))
        if base != a.old:
            container = Container(base)
    sections = container.sections
    if sum(s.kind in TOKENIZERS for s in sections) > 1:
        raise Refused("OLD holds more than one tokenizer. Write it again with the one that belongs to this model.")
    inkling = any("inkling2_loop" in s.items for s in sections)
    if getattr(a, "inkling_embedding_norm", False) and not inkling:
        raise Refused("Use --inkling-embedding-norm only with an Inkling target.")
    if inkling and a.drafter == "copy":
        raise Refused("Give a DFlash 2 draft model for Inkling instead of copy.")
    looped = any("model_passes" in s.items for s in sections)
    if looped:
        if any(s.model_type == DRAFTER or "model_drafts" in s.items for s in sections):
            raise Refused("The dory2 file already holds a draft model.")
        if a.drafter == "copy":
            raise Refused("Copy cannot use a dory2 file. Give a DFlash 2 checkpoint folder or OWNER/MODEL.")
        passes.options(a, a.form)
        if Path(a.drafter).is_absolute() and not Path(a.drafter).is_dir():
            raise Refused("Give a DFlash 2 checkpoint folder or OWNER/MODEL for dory2.")
    target = getattr(a, "runtime", None)
    if target and not VERSION.fullmatch(target):
        raise Unusable("Give --runtime a release number.")
    if target and version(target) < version(runtime):
        raise Unusable(f"A file with a draft model needs LiteRT-LM {runtime} or later, not {target}.")
    if precision.requested(getattr(a, "form", ())):
        raise Unusable("Set the activation precision with file first. Use its output as OLD and omit the activation form.")
    base_history(container)
    check_ports(container, a.drafter, cpu=not looped and getattr(a, "path", None) == "cpu")
    return container


def check_ports(container, drafter=None, *, cpu=False):
    """Check the prompt ports before finding a drafter or proving either graph."""
    from .drafted import check_inputs
    from .kinds import unrolled
    from .kv_cache import PORTS
    from .old_graph import Model
    from .skim import MOE, Skim

    for section in container.sections:
        if section.kind != "TFLiteModel" or section.model_type and not section.model_type.endswith("prefill_decode"):
            continue
        model = Model(container.source, section.begin)
        if "decode" in model.signature_names and "verify" not in model.signature_names:
            calls = Skim(model).signatures
            decode = calls["decode"]
            if any(name.startswith(PORTS) and decode.graph.kind(t) == TYPE.INT8 for name, t in decode.inputs):
                if drafter == "copy":
                    raise Refused("Copy cannot use a file that keeps keys and values in 8 bits.")
                raise Refused("This tool has no form for the file with a draft model: it keeps the conversation's keys and values in 8 bits.")
            ports = dict(decode.inputs)
            if kind := unrolled(ports, (t.text(3) or "" for t in decode.graph._tensors)):
                raise Refused(f"This tool cannot restore the {kind} state after a wrong draft. Use the base file without drafts.")
            experts = MOE in model.codes and any(op.code == MOE for op in decode.graph.operators)
            vectors = any(name.startswith("prefill_") and "embeddings" in dict(call.inputs) for name, call in calls.items())
            token_prompts = (drafter == "copy" or experts) and ("embeddings" in ports or vectors)
            if token_prompts and needs_vectors(container):
                raise Refused(VECTOR_PROMPTS)
            if drafter == "copy" and experts and vectors:
                check_inputs(experts, vectors)  # a trained draft model would be refused too
            if drafter == "copy" and experts:
                raise Refused("This tool has no form for the file with a draft model: it has layers with experts. Use a trained draft model instead of copy.")
            if token_prompts:
                lookup = any(s.kind == "TFLiteModel" and s.model_type == embedder.EMBEDDER for s in container.sections)
                if not lookup and drafter == "copy" and vectors:
                    raise Refused("This tool has no form for the file with a draft model: copy needs token prompts. Use a text-only base file.")
                if not lookup:
                    check_inputs(experts, vectors)
            if "inkling2_loop" in section.items or not any(k.startswith("kv_cache_c_") for k in ports):
                continue
            if cpu:
                raise Unusable(GPU_REQUIRED)
            if drafter and drafter not in ("copy", "auto") and MOE in model.codes and not any(k.startswith("kv_cache_r_") for k in ports):
                from .draft_settings import check_lfm_source
                check_lfm_source(container.system, drafter)


def base_history(container):
    """The rollback limit and the context that the settings name (0 where they name none). verify needs a causal prefix."""
    from .hand_out import DRAFTER

    history = asked = 0
    for s in container.sections:
        if s.model_type == DRAFTER or "model_drafts" in s.items:
            raise Refused("The file holds a draft model already. Take the file that it was made from.")
        if s.kind == "LlmMetadataProto":
            try:
                asked = metadata.LlmMetadata.FromString(bytes(container.data(s))).max_num_tokens
            except DecodeError:
                raise Unusable("Could not read the settings in OLD. Check the file and try again.") from None
        if s.kind == "ExecutorMetadataProto":
            try:
                executor = metadata.ExecutorMetadata.FromString(bytes(container.data(s)))
            except DecodeError:
                raise Unusable("Could not read the attention settings in OLD. Check the file and try again.") from None
            history = executor.llm_executor_metadata.max_history_size
            masks = executor.llm_executor_metadata.attention_mask_settings
            if masks.attention_mask_type not in (0, 1) or masks.local_attention_mask_type not in (0, 1):
                raise Refused("The verifier needs causal attention. Choose a language model that uses causal attention.")
    return history, asked


def require(ok, reason):
    if not ok:
        raise Refused(reason)


def layout(g, sub, t, *, channel_filter=False):
    """Validate each use, even if its data buffer was compared earlier."""
    name, q = g.label(t), t.quantization
    if ".expert_" in name and name.endswith("_codes"):
        d = q.details if q else None
        require(isinstance(d, tfl.BlockwiseQuantizationT) and d.zeroPoints == -1 and q.scale is None and q.zeroPoint is None
                and 0 <= d.scales < len(sub.tensors) and d.blockSize > 0 and not q.quantizedDimension
                and tuple(d.blockShape) == (1, 1, 1, d.blockSize), f"{name} has invalid expert scales")
        scale = sub.tensors[d.scales]
        require(len(t.shape) == 4 and tuple(scale.shape) == (*t.shape[:3], t.shape[-1] // d.blockSize)
                and scale.type == TYPE.FLOAT16 and not scale.isVariable, f"{name} has the wrong expert scale shape")
        return 0, None, None  # The scales have their own weight and byte comparison.
    axis = 3 if (channel_filter or name.endswith(".filter")) and t.type == TYPE.INT8 else 0
    if q is None:
        require(t.type in (TYPE.FLOAT32, TYPE.FLOAT16), f"{name} has no scales")
        return 0, None, None
    require(q.quantizedDimension == axis, f"{name} has the wrong scale axis")
    zeros = q.zeroPoint
    if zeros is not None:
        require(len(zeros) == t.shape[axis] and not np.any(zeros), f"{name} has wrong zero points")
    if q.detailsType or q.details is not None:
        d = q.details
        require(isinstance(d, tfl.BlockwiseQuantizationT) and d.zeroPoints == -1 and zeros is None and q.scale is None
                and (d.blockShape is None or len(d.blockShape) == 0) and 0 <= d.scales < len(sub.tensors),
                f"{name} has invalid block scales or zero points")
        scale = sub.tensors[d.scales]
        block = d.blockSize
        require(len(t.shape) == 2 and block > 0 and t.shape[1] % block == 0
                and scale.shape is not None and tuple(scale.shape) == (t.shape[0], t.shape[1] // block) and not scale.isVariable
                and scale.type in (TYPE.FLOAT16, TYPE.FLOAT32) and g.stored(scale) is not None,
                f"{name} has the wrong block or scale shape")
        require(not scale.quantization or not (scale.quantization.quantizedDimension or scale.quantization.detailsType
                or scale.quantization.zeroPoint is not None or scale.quantization.scale is not None), f"{name} has quantized scales")
        values = g.constant(scale)
        require(values.size == np.prod(scale.shape), f"{name} has the wrong number of block scales")
        return block, values, None
    if t.type in (TYPE.FLOAT16, TYPE.FLOAT32):
        require(q.scale is None and zeros is None, f"{name} has unexpected scales or zero points")
    else:
        require(q.scale is not None and len(q.scale) == t.shape[axis], f"{name} has the wrong number of scales")
    return 0, q.scale, zeros


@dataclass
class Rows:
    bits: int
    block: int
    codes: np.ndarray
    scales: np.ndarray | None
    zeros: np.ndarray | None

    def compare(self, other, name):
        require((self.bits, self.block) == (other.bits, other.block), f"{name} changed precision or block size")
        for role in ("codes", "scales", "zeros"):
            x, y = getattr(self, role), getattr(other, role)
            if x is None and y is None:
                continue
            why = f"{name} {role} differ from OLD"
            require(x is not None and y is not None and x.dtype == y.dtype and x.size == y.size, why)
            a, b = x.view('u1'), y.view('u1')
            for i in range(0, a.size, 1 << 22):
                require(np.array_equal(a[i:i + (1 << 22)], b[i:i + (1 << 22)]), why)


def floats(values):
    return Rows(32, 0, np.asarray(values, '<f4').ravel().view('u1'), None, None)


def filter_rows(t, codes, scales):
    # The singleton spatial axis may precede or follow time. The oldest of five taps is padding.
    width = int(t.shape[-1])
    require(t.type in (TYPE.INT8, TYPE.FLOAT32) and codes.size * 8 == math.prod(map(int, t.shape)) * BITS[t.type],
            "wrong filter type or size")
    require(tuple(t.shape[1:-1]) in ((4,), (4, 1), (1, 4), (5,), (5, 1), (1, 5)) and t.shape[0] == 1, "wrong filter shape")
    if t.type == TYPE.INT8:
        require(codes.size == 4 * width, "expected four signed filter taps")
        taps = codes.view('i1').reshape(4, width) * scales
    else:
        require(t.type == TYPE.FLOAT32, "unexpected filter type")
        taps = codes.view('<f4').reshape(-1, width)
    require(np.isfinite(taps).all(), "a filter tap is not finite")
    if len(taps) == 5:
        require(not np.any(taps[0].view('u1')), "the first filter tap is not zero")
        taps = taps[1:]
    require(len(taps) == 4, "expected four filter taps")
    return floats(taps)


def weights(file, sizes):
    """Collect independent views by logical name and compare all copies within the file."""
    g, found, seen = file.decoder, {}, set()
    for sub in g.model.subgraphs:
        for t in sub.tensors:
            name = t.name.decode().removeprefix("weight:")
            layer, _, role = name.rpartition(".")
            parts = [f"{layer}.{part}" for part in PARTS[role]] if role in PARTS and layer.isdigit() else [name]
            if file.passes:
                parts = [name]
            if parts[0] not in sizes or name.endswith("_scales") and ".expert_" not in name:
                continue
            if name == "embed":
                require(tuple(t.shape) == sizes[name], "embed changed shape")
            block, scales, zeros = layout(g, sub, t)
            codes = g.stored(t)
            require(codes is not None, f"{name} has no stored numbers")
            key = (name, t.type, tuple(t.shape), block, zeros is None, codes.ctypes.data, codes.size,
                   None if scales is None else (scales.ctypes.data, scales.dtype, scales.size))
            if key in seen:
                continue
            seen.add(key)
            bits = BITS[t.type]
            if role == "shared_gate" and t.shape[0] == 4:
                require(not np.any(codes[codes.size // 4:]), "the extra rows of the gate must be zero")
                codes = codes[:codes.size // 4]
            if role == "fade":
                require(t.type == TYPE.FLOAT32 and codes.size == 4 * math.prod(map(int, t.shape)),
                        f"{name} needs one 32-bit float per element")
                length = sizes[name][1]
                require(codes.size and codes.size % (12 * length) == 0 and t.shape[-1] == 3, f"{name} lacks a complete row")
                steps = codes.view("<f4").reshape(-1, 3)
                first = steps[:length, 0]
                require(np.isfinite(first).all() and (first > 0).all(), f"{name} needs positive finite values")
                require(not steps[:, 1:].view("u1").any() and np.all(steps[:, 0].reshape(-1, length) == first), f"{name} changed across steps")
                codes = first.copy().view("u1")
            if block and len(t.shape) == 2 and block == t.shape[1]:
                # A row scale holds the same value, widened exactly to 32 bits.
                block, scales = 0, scales.astype("<f4").ravel()
                if bits != 2:
                    zeros = np.zeros(t.shape[0], "<i8")
            offset = start = 0
            for part in parts:
                rows, cols = sizes[part]
                stop = start + rows
                end = offset + rows * cols * bits // 8
                count = cols // block if block else 1
                # A short convolution keeps all its float taps. Only linear attention can pad or quantize them.
                if role == "filter" and f"{layer}.abc" not in sizes:
                    require(not file.passes or t.type == TYPE.FLOAT32 and tuple(t.shape) == (1, 4, cols // 4),
                            f"{name} needs four rows of 32-bit floats")
                    row = filter_rows(t, codes, scales)
                    require(row.codes.size == 4 * rows * cols, f"{name} changed size")
                    end = codes.size
                else:
                    row = Rows(bits, block, codes[offset:end], None if scales is None else scales[start * count:stop * count],
                               None if zeros is None else zeros[start:stop])
                if part in found:
                    found[part].compare(row, part)
                else:
                    found[part] = row
                start, offset = stop, end
            require(offset == codes.size, f"{name} changed size")
    return found


def repacked(language):
    """The source proof identifies rows that need a different packing for verify."""
    decode, roles = getattr(language, "decode", None), getattr(language, "roles", None)
    return bool(decode and token_blocks(decode) or getattr(roles, "masked_values", False) or getattr(roles, "split", None))


def by_role(file, language):
    """Read anonymous source tensors again with the independent schema reader.

    A single buffer can hold several projections. Use the proved row ranges,
    then check the corresponding scales in every signature sharing the buffer.
    """
    from .stored import StoredFilter, StoredRow

    g, found, places = file.decoder, {}, {}
    decode = g.subgraph("decode")
    for name, weight in language.matrices.items():
        pieces = getattr(weight, "pieces", (weight,))
        for i, matrix in enumerate(pieces):
            t = decode.tensors[matrix.tensor.index]
            require(tuple(t.shape) == matrix.tensor.shape, f"wrong source shape for {name}")
            key = name if len(pieces) == 1 else (name, i)
            places.setdefault(g.place(t), []).append((key, matrix))
    for signature in g.signatures:
        sub = g.subgraph(signature)
        for t in sub.tensors:
            if not (roles := places.get(g.place(t))):
                continue
            channel_filter = all(isinstance(m, StoredFilter) for _, m in roles)
            block, scales, zeros = layout(g, sub, t, channel_filter=channel_filter)
            bits, codes = BITS[t.type], g.stored(t)
            if block and len(t.shape) == 2 and block == t.shape[1]:
                block, scales = 0, scales.astype("<f4").ravel()
                if bits != 2:
                    zeros = np.zeros(t.shape[0], "<i8")
            for name, matrix in roles:
                require(tuple(t.shape) == matrix.tensor.shape and bits == matrix.bits, f"inconsistent source for {name}")
                width = 1 if isinstance(matrix, StoredRow) else matrix.shape[1]

                def take(data, size):
                    if data is None:
                        return None
                    pieces = [data[i * size:(i + n) * size] for i, n in matrix.runs]
                    return pieces[0] if len(pieces) == 1 else np.concatenate(pieces)

                if channel_filter:
                    row = filter_rows(t, codes, scales)
                else:
                    row = Rows(bits, block, take(codes, width * bits // 8), take(scales, width // block if block else 1), take(zeros, 1))
                if name in found:
                    found[name].compare(row, name)
                else:
                    found[name] = row
    return found


def compare_pieces(before, after, name, pieces):
    """Walk the joined output without copying its entire source matrix."""
    offset = 0
    for i, part in enumerate(pieces):
        require((name, i) in before, f"missing group of rows for {name}")
        length, width = part.shape

        def take(data, size):
            return None if data is None else data[offset * size:(offset + length) * size]

        row = Rows(after.bits, after.block, take(after.codes, width * after.bits // 8),
                   take(after.scales, width // after.block if after.block else 1), take(after.zeros, 1))
        before[name, i].compare(row, name)
        offset += length


def shared_weights(c):
    """Names tied to the first visit. The loop gives each visit its own gains and shifts."""
    from .condition import projections
    from .passes import LINEAR

    for j in range(c.first + c.middle, c.layers - c.last):
        i = c.order[j]
        first, last, _ = projections(c, c.parts[i])
        roles = [*first, last, "reduce", "expand"]
        if c.parts[i] == LINEAR:
            roles.extend(("ab_bias", "filter", "fade", "out_norm"))
        if c.ends(j):
            roles.extend(("update", "update_bias"))
        for role in roles:
            yield f"{j}.{role}", f"{i}.{role}"


def compare_table(old, after, shape, power=0):
    """Locate the original table independently, including unnamed and inline buffers."""
    graphs = [g for g in old.helpers if g.model_type.lower() == embedder.EMBEDDER]
    require(len(graphs) == 1 and graphs[0].signatures, "expected one token embedder in OLD")
    graph, = graphs
    for name in graph.signatures:
        sub = graph.subgraph(name)
        used = {i for op in sub.operators for i in op.inputs if i >= 0}
        tables = [t for i, t in enumerate(sub.tensors) if i in used and t.shape is not None and tuple(t.shape) == shape and graph.stored(t) is not None]
        require(len({graph.place(t) for t in tables}) == 1, f"expected one token table in {name}")
        for table in tables:
            block, scales, zeros = layout(graph, sub, table)
            bits = BITS[table.type]
            if block == shape[1]:
                block, scales = 0, scales.astype("<f4").ravel()
                if bits != 2:
                    zeros = np.zeros(shape[0], "<i8")
            if power:
                scales = table_lift.raised(scales, power)
            Rows(bits, block, graph.stored(table), scales, zeros).compare(after, "embed")


def compare_weights(old, new, language):
    if language.config.token_lift:
        require(new.processor_table is not None and new.processor_table.lookup_power == language.config.token_lift[0],
                "verify must undo the same token lift as decode")
    sizes = {k: v.shape for k, v in language.matrices.items()}
    linear = language.config.conv_layers if language.config.linear_heads and not isinstance(language.config, Looped) else ()
    for i in linear:
        for role in ("a_log", "rate"):
            sizes[f"{i}.{role}"] = (1, language.config.linear_heads)
    c = language.config
    moved = getattr(c, "decode_input", None) == "embeddings"
    moved_prompts = getattr(c, "prefill_input", None) == "embeddings" and all("embeddings" not in new.decoder.ports(n)[0] for n in new.decoder.signatures)
    before = by_role(old, language) if repacked(language) or moved and not c.expert_layers else weights(old, sizes)
    if moved:
        sizes["embed"] = c.vocab, c.hidden
    after = weights(new, sizes)
    if isinstance(language.config, Looped):
        for visit, first in shared_weights(language.config):
            before[first].compare(before[visit], visit)
    for i in linear:
        log, rate = f"{i}.a_log", f"{i}.rate"
        if language.config.log_rate:
            expected = floats(-np.exp(before[log].codes.view('<f4')))
            before.setdefault(rate, expected).compare(expected, rate)
        else:
            expected = floats(np.log(-before[rate].codes.view('<f4').astype('f8')))
            before.setdefault(log, expected).compare(expected, log)
    for name in sizes:
        require(name in after, f"missing language weight {name}")
        if name == "embed" and (moved or moved_prompts):
            # Reading processor_table checks every reciprocal against the retained embedder.
            power = new.processor_table.lookup_power if moved and new.processor_table is not None else 0
            compare_table(old, after[name], sizes[name], power)
            if moved:
                continue
        if pieces := getattr(language.matrices.get(name), "pieces", None):
            compare_pieces(before, after[name], name, pieces)
        else:
            require(name in before, f"missing language weight {name}")
            before[name].compare(after[name], name)
    return len(sizes)


def check_buffer(buf, shape, slots, reference):
    name = buf.decode_input_name
    expected = metadata.StateBuffer(prefill_input_name=name, prefill_output_name=name, decode_input_name=name, decode_output_name=name)
    role = name.removeprefix("kv_cache_").partition("_")[0]
    if role in ("c", "lc", "mc", "r", "lr", "mr"):
        expected.type = metadata.StateBuffer.TYPE_LINEAR_ATTENTION
        fits = len(shape) == (3 if role.endswith("c") else 4)
    else:
        key = name.startswith("kv_cache_k_")
        expected.type = metadata.StateBuffer.TYPE_GLOBAL_KEY_CACHE if key else metadata.StateBuffer.TYPE_GLOBAL_VALUE_CACHE
        expected.sequence_axis = 2 if key else 3
        expected.maximum_sequence_length = slots
        fits = (key or name.startswith("kv_cache_v_")) and len(shape) == 4 and shape[expected.sequence_axis] == slots
    require(fits and shape == reference and buf == expected, f"ExecutorMetadata describes {name} differently from the graph. Keep OLD and report this mismatch.")


def check_blocks(caches, old_ports):
    for name in old_ports:
        require(name not in caches.blocks, f"The verifier writes a draft block into OLD's {name}.")


def executor(before, after, graph, original=None):
    a, b = (metadata.ExecutorMetadata.FromString(x).llm_executor_metadata for x in (own_axes(before), after))
    n, slots = len(a.state_buffers), graph.slots()
    require(a.max_history_size == b.max_history_size, "ExecutorMetadata changed max_history_size")
    require(a.attention_mask_settings == b.attention_mask_settings, "ExecutorMetadata changed the attention settings")
    if original is not None and opened(original) != original:
        for state in a.state_buffers:
            if state.maximum_sequence_length in (original, opened(original)) and state.type in (metadata.StateBuffer.TYPE_GLOBAL_KEY_CACHE, metadata.StateBuffer.TYPE_GLOBAL_VALUE_CACHE):
                state.maximum_sequence_length = slots
    require(list(a.state_buffers) == b.state_buffers[:n], "ExecutorMetadata changed OLD's state buffers or their order")
    caches = graph.cache_layout
    check_blocks(caches, (buf.decode_input_name for buf in a.state_buffers))
    shapes = {}
    for signature in graph.signatures:
        prefix = "prefill" if signature.startswith("prefill_") else "decode"
        for side, ports in zip(("input", "output"), graph.ports(signature)):
            field = f"{prefix}_{side}_name"
            names = [getattr(buf, field) for buf in b.state_buffers]
            wanted = {port for port in ports if port.startswith("kv_cache_")}
            require(len(names) == len(set(names)) and set(names) == wanted, f"ExecutorMetadata {field} has duplicate, missing or unknown ports in {signature}")
            require(all(buf.decode_input_name == name for buf, name in zip(b.state_buffers, names)), f"ExecutorMetadata {field} connects different caches")
            for buf in b.state_buffers:
                name = buf.decode_input_name
                shape = tuple(graph.subgraph(signature).tensors[ports[name]].shape)
                length = caches.lengths.get(name, slots)
                check_buffer(buf, shape, length, shapes.setdefault(name, shape))


def notes(file):
    return next(s.items for s in Container(file.path).sections if s.begin == file.decoder.begin)


def draft_info(call, note):
    """Read the form from verify itself. A block can have a different width and number of heads from the language model."""
    from .contract import ATTENTION, Net

    net, w = Net(call), call.inputs["tokens"].shape[-1]
    names = {t.name.removeprefix("weight:") for t in call.graph.tensors}
    kind = "look_ahead" if "look.h" in names else "dflash2" if "draft.state" in names else "dspark" if "draft.w1" in names else "dflash"
    if "d0.hidden_norm" in names:
        kind = "eagle3"
    if not any(n.startswith(("look.", "draft.")) for n in names):
        kind = "copy"
    fault = "model_drafts disagrees with verify"
    require(w > 1, fault)
    parts, per_head, checked = {}, False, set()
    net.count = w  # use a full verify pass, including its sixth and seventh rows
    for op in call.graph.operators:
        if op.kind != ATTENTION:
            continue
        require(len(op.inputs) == 5 and None not in op.inputs, fault)
        q, k, v, mask, live = op.inputs
        require(len(q.shape) == len(k.shape) == len(mask.shape) == 4 and len(op.outputs) == 1, fault)
        _, h, rows, size = q.shape
        _, j, slots, _ = k.shape
        behind = net.rows_behind(op)
        t = behind or w
        require(mask.type == "BOOL" and live.type == "INT32" and op.outputs[0].shape == q.shape, fault)
        require(j > 0 and h % j == 0 and k.shape == (1, j, slots, size) and v.shape == (1, j, size, slots), fault)
        if mask.shape[1] > 1:
            require(t > 2 and size <= 128 and h > 1 and (h == j or j == 1 and rows == t), fault)
            require(rows >= t and rows % t == 0 and mask.shape == (1, h, rows, slots) and not op.attributes.get("is_causal"), fault)
            if not behind and mask not in checked:
                # The language mask may have a sliding window. Every copy must
                # end at the current word, even on the last pass in the cache.
                visible = net.value(mask, slots - w)
                require(visible is not None and slots >= w, fault)
                copies = visible.reshape(-1, w, slots)
                require(all(np.array_equal(copy, copies[0]) for copy in copies[1:]), fault)
                for at, row in enumerate(copies[0], slots - w):
                    require(row[at] and not row[at + 1:].any(), fault)
                checked.add(mask)
            if rows > t:
                shape = (1, h * (rows // t), t, size)
                before, after = net.maker.get(id(q)), net.readers[id(op.outputs[0])]
                require(before and before.kind == "RESHAPE" and before.inputs[0].shape == shape, fault)
                require(len(after) == 1 and after[0].kind == "RESHAPE" and after[0].outputs[0].shape == shape, fault)
            per_head = True
        else:
            require(mask.shape == (1, 1, rows, slots), fault)
            if rows < t:
                require(not op.attributes.get("is_causal"), fault)
            parts.setdefault((k, t), []).append(rows)
    split = any(len(rows) > 1 for rows in parts.values())
    for (_, t), rows in parts.items():
        expected = [2] * (t // 2) + [1] * (t % 2) if per_head or split else [t]
        require(rows == expected, fault)
    # With two products or a short block there may be nothing to split. Old Metal files still say pairs.
    methods = {"rows"} if per_head else {"pairs"} if split else {"one_operator"}
    if not per_head and all(t <= 2 for _, t in parts):
        methods.add("pairs")
    require(note in {f"{kind} {w - 1} {method}" for method in methods}, fault)
    return {"kind": kind, "for_each_pass": w - 1, "check": note.split()[-1]}


def score_path(signature):
    """The steps from the output matrix to the scores: every kind that changes a number, with its constants of one value."""
    made = {t: op for op in signature.graph.operators for t in op.outputs}
    steps, t = [], signature.outputs["logits"]
    while op := made.get(t):
        constants = [x for x in op.inputs if x is not None and x.place]
        if op.kind == "FULLY_CONNECTED":
            return [*steps, (op.kind, *sorted(x.place[:2] for x in constants))]
        if op.kind not in ("RESHAPE", "CONCATENATION", "PADV2", "PAD", "SLICE", "STRIDED_SLICE", "TRANSPOSE"):
            steps.append((op.kind, *(float(x.values().flat[0]) for x in constants if np.size(x.values()) == 1)))
        moving = [x for x in op.inputs if x is not None and not x.place]
        if len(moving) != 1:
            break
        t, = moving
    return steps


def compare_notes(old, new, path):
    from .check_conditions import _open

    g, call, items = new.decoder, _open(new).signature("verify"), notes(new)
    require(old.activation_note == new.activation_note, "the GPU activation precision differs from OLD")
    info = draft_info(call, items.get("model_drafts"))
    require(path != "metal" or info["check"] != "one_operator", "model_drafts disagrees with the Metal form")
    state = any(k.startswith(("kv_cache_r_", "kv_cache_lr_")) or not new.passes and k.startswith("kv_cache_c_") for k in call.inputs)
    backend = "gpu" if state and "inkling2_loop" not in items else notes(old).get("backend_constraint")
    require(items.get("backend_constraint") == backend, "backend_constraint disagrees with the decoder")
    # Independently of the reader of the proof, which leaves the filling out.
    words, decode, verify = (scores_a_row(x, name) for x, name in ((old.decoder, "decode"), (g, "decode"), (g, "verify")))
    require(decode == verify == (words + 3) // 4 * 4, f"decode and verify need {(words + 3) // 4 * 4} scores a row for {words} words")
    model = _open(new)
    require(score_path(model.signature("decode")) == score_path(call), "the scores of verify take other steps than those of decode")
    return info["for_each_pass"], verify


def scores_a_row(g, name):
    ports = g.ports(name)[1]
    require("logits" in ports, f"{name} gives no scores")
    shape = g.subgraph(name).tensors[ports["logits"]].shape
    require(shape is not None and len(shape), f"the scores of {name} have no row")
    return int(shape[-1])


def compare_sections(old, new, original=None):
    before, after = old.others(), new.others()
    variable = original is not None and opened(original) != original
    require(before.keys() == after.keys(), "the tokenizer or metadata sections changed")
    if not any(key[0] == "ExecutorMetadataProto" for key in before):
        check_blocks(new.decoder.cache_layout, old.decoder.ports("decode")[0])
    if variable:
        asked = next((metadata.LlmMetadata.FromString(data.tobytes()).max_num_tokens for (kind, *_), data in before.items() if kind == "LlmMetadataProto"), 0)
        require(new.decoder.slots() == by_itself(original, asked), "verify did not use the runtime context length")
    for key, value in before.items():
        kind, a, b = key[0], value.tobytes(), after[key].tobytes()
        if kind == "LlmMetadataProto":
            x, y = (metadata.LlmMetadata.FromString(data) for data in (a, b))
            if variable and x.max_num_tokens > new.decoder.slots():
                x.max_num_tokens = new.decoder.slots()
            require(x.max_num_tokens == y.max_num_tokens, "Wrong max_num_tokens for the draft graph. Keep OLD and rebuild the file.")
            if not x.min_runtime_version or version(x.min_runtime_version) < version("0.21.0"):
                x.min_runtime_version = "0.21.0"
            require(x.min_runtime_version == y.min_runtime_version, "wrong min_runtime_version for verify")
            require(x == y, "LlmMetadata differs from OLD")
        elif kind == "ExecutorMetadataProto":
            executor(a, b, new.decoder, original)
        elif "Tokenizer" in kind:
            require(a == b or kind == "HF_Tokenizer_Zlib" and metadata.with_line_ends(a) == b, "the tokenizer differs from OLD")


def compare(path, new, backend, prepared):
    from .prove_hand_out import packed

    try:
        from .pass_file import Language

        old = File(path)
        if "inkling2_loop" in notes(old):
            from .inkling_draft_file import Language as InklingLanguage
            language = InklingLanguage(old)
        else:
            language = Language(old) if old.passes else read_lm.read(path, for_draft=True)
        # Compare the actual raised scales as well. Regrouping projections must
        # not cost the target an extra division on the input to a product.
        count = compare_weights(old, new, language)
        details, extra = prepared.details, ""
        if language.config.expert_layers:
            from .draft_experts import memory
            added = memory(old, new)
            details = details | added
            extra = (f" Added {added['added_file_bytes']:,} bytes in the file and {added['added_state_bytes']:,} in caches. "
                     f"Verify adds {added['verify_scratch_bytes']:,} bytes of scratch state and {added['extra_output_bytes']:,} of output.")
        compare_sections(old, new, old.decoder.slots())
        drafts, vocab = compare_notes(old, new, backend)
        packed(new, vocab, drafts, old)
    except (Refused, Unusable, DecodeError, KeyError, IndexError, ValueError) as why:
        return Line(False, f"file comparison failed. {why}")
    bindings = "executor buffers and history" if any(kind == "ExecutorMetadataProto" for kind, _ in old.others()) else "implicit caches (no executor notes)"
    return Line(True, f"{prepared.sentence}. Compared {count} language weights with OLD, including codes, scales, zero points, axes and blocks. "
                f"Checked tokenizer, LlmMetadata, {bindings}, model_drafts, minimum runtime, backend_constraint and the two small models that hand out the drafts.{extra}", details)
