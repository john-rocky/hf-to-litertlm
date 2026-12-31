"""Compare the two files on disk without consulting the prepared weights."""
import math
from dataclasses import dataclass

import numpy as np
from google.protobuf.message import DecodeError

from . import metadata, read_lm
from .check_file import BITS, TYPE, File, Line, tfl
from .container import Container
from .errors import Refused, Unusable
from .forms import version
from .passes import Looped
from .roles import own_axes
from .recurrent import token_blocks
from .given import by_itself, opened

# The order of rows in a joined projection. A bias has one number per row.
PARTS = dict(qkv=("q", "k", "v"), gu=("gate", "up"), qkv_bias=("q_bias", "k_bias", "v_bias"),
             zba=("z", "b", "a"), ba=("b", "a"))


def require(ok, reason):
    if not ok:
        raise Refused(reason)


def layout(g, sub, t, *, channel_filter=False):
    """Validate each use, even if its data buffer was compared earlier."""
    name, q = g.label(t), t.quantization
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
            name = t.name.decode()
            layer, _, role = name.rpartition(".")
            parts = [f"{layer}.{part}" for part in PARTS[role]] if role in PARTS and layer.isdigit() else [name]
            if file.passes:
                parts = [name]
            if parts[0] not in sizes or name.endswith("_scales"):
                continue
            block, scales, zeros = layout(g, sub, t)
            codes = g.stored(t)
            require(codes is not None, f"{name} has no stored numbers")
            key = (name, t.type, tuple(t.shape), block, zeros is None, codes.ctypes.data, codes.size,
                   None if scales is None else (scales.ctypes.data, scales.dtype, scales.size))
            if key in seen:
                continue
            seen.add(key)
            bits = BITS[t.type]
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
            if block and block == t.shape[1]:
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
                if role == "filter":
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
            if block and block == t.shape[1]:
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


def compare_weights(old, new, language):
    sizes = {k: v.shape for k, v in language.matrices.items()}
    linear = () if isinstance(language.config, Looped) else language.config.conv_layers
    for i in linear:
        for role in ("a_log", "rate"):
            sizes[f"{i}.{role}"] = (1, language.config.linear_heads)
    before = by_role(old, language) if repacked(language) else weights(old, sizes)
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


def executor(before, after, graph, original=None):
    a, b = (metadata.ExecutorMetadata.FromString(x).llm_executor_metadata for x in (own_axes(before), after))
    n, slots = len(a.state_buffers), graph.slots()
    require(a.max_history_size == b.max_history_size, "ExecutorMetadata changed max_history_size")
    require(a.attention_mask_settings == b.attention_mask_settings, "ExecutorMetadata changed the attention settings")
    if original is not None and opened(original) != original:
        for state in a.state_buffers:
            if state.maximum_sequence_length == original and state.type in (metadata.StateBuffer.TYPE_GLOBAL_KEY_CACHE, metadata.StateBuffer.TYPE_GLOBAL_VALUE_CACHE):
                state.maximum_sequence_length = slots
    require(list(a.state_buffers) == b.state_buffers[:n], "ExecutorMetadata changed OLD's state buffers or their order")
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
                check_buffer(buf, shape, slots, shapes.setdefault(name, shape))


def notes(file):
    return next(s.items for s in Container(file.path).sections if s.begin == file.decoder.begin)


def compare_notes(old, new, path):
    g, items = new.decoder, notes(new)
    sub = g.subgraph("verify")
    w = int(sub.tensors[g.ports("verify")[0]["tokens"]].shape[-1])
    names = {t.name for t in sub.tensors}
    kind = "look_ahead" if b"look.h" in names else "dflash2" if b"draft.state" in names else "dspark" if b"draft.w1" in names else "dflash"
    if not any(n.startswith((b"look.", b"draft.")) for n in names):
        kind = "copy"
    attention = [o for o in sub.operators if g.name(o) == "odml.sdpa_transposed"]
    # With two products the remaining attention may be a single short block, or absent for look-ahead.
    split = len({o.inputs[1] for o in attention}) < len(attention)
    paired = all(sub.tensors[o.inputs[0]].shape[-2] <= 2 for o in attention) and (split or path == "metal")
    method = "pairs" if paired else "one_operator"
    require(items.get("model_drafts") == f"{kind} {w - 1} {method}", "model_drafts disagrees with verify")
    state = any(k.startswith(("kv_cache_r_", "kv_cache_lr_")) for k in g.ports("verify")[0])
    backend = "gpu" if state else notes(old).get("backend_constraint")
    require(items.get("backend_constraint") == backend, "backend_constraint disagrees with the decoder")
    return w - 1, int(sub.tensors[g.ports("verify")[1]["logits"]].shape[-1])


def compare_sections(old, new, original=None):
    before, after = old.others(), new.others()
    variable = original is not None and opened(original) != original
    require(before.keys() == after.keys(), "the tokenizer or metadata sections changed")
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
        language = Language(old) if old.passes else read_lm.read(path)
        count = compare_weights(old, new, language)
        compare_sections(old, new, old.decoder.slots())
        drafts, vocab = compare_notes(old, new, backend)
        packed(new, vocab, drafts)
    except (Refused, Unusable, DecodeError, KeyError, IndexError, ValueError) as why:
        return Line(False, f"file comparison failed. {why}")
    bindings = "executor buffers and history" if any(kind == "ExecutorMetadataProto" for kind, _ in old.others()) else "implicit caches (no executor notes)"
    return Line(True, f"{prepared.sentence}. Compared {count} language weights with OLD by name, including codes, scales, zero points, axes and blocks. "
                f"Checked tokenizer, LlmMetadata, {bindings}, model_drafts, minimum runtime, backend_constraint and the two small models that hand out the drafts.", prepared.details)
