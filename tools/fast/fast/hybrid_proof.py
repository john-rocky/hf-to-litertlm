"""Check the small hybrids, including state carried across full and padded prompt calls."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import contract, given, hybrid_reference as reference, precision, simulate
from .check_file import Line
from .check_limits import HIDE_METAL, NEAR
from .prove import difference
from .container import Container, Source
from .errors import Differs, Refused
from .graph import WEIGHT
from .lexical import indexes
from .old_graph import Model
from .pack import JOINED
from .quantize import rounded
from .report import collected, weights_hash
from .stored import StoredMatrix, StoredRow


def inputs(signature, tokens, start, cache):
    n = len(tokens)
    t = signature.inputs["input_pos"].shape[0]
    for port in signature.graph.inputs:
        name = port.name
        if name == "tokens":
            yield np.pad(np.array(tokens, "i4"), (0, t - n)).reshape(1, t)
        elif name == "input_pos":
            yield np.pad(np.arange(start, start + n, dtype="i4"), (0, t - n))
        elif name == "mask":
            slots = port.shape[-1]
            rows = np.arange(t)[:, None]
            yield ((rows < n) & (np.arange(slots) <= start + rows)).reshape(port.shape)
        elif name == "param_tensor":
            yield np.array([start, start+n, start+n, 0, 0, 0, 0], "i4").reshape(port.shape)
        elif name.startswith("kv_cache_"):
            yield cache[name] if start else np.zeros(port.shape, "f4")
        else:
            raise Refused(f"Unexpected graph input {name}.")


def parts(name):
    prefix, _, role = name.rpartition(".")
    return [prefix + "." + role for role in JOINED[role]] if role in JOINED else [name]


def execute(model, name, weights, tokens, start=0, cache=None):
    """Run an unpacked or bound graph with the supplied matrices, including joined projections."""
    signature = model.signature(name)

    def bind(tensor):
        key = tensor.name.removeprefix(WEIGHT)
        if key in weights:
            return weights[key].reshape(tensor.shape)
        names = parts(key)
        if len(names) > 1:
            return np.concatenate([weights[n] for n in names])
        return None

    graph = signature.graph
    out = simulate.run(graph, inputs(signature, tokens, start, cache), bind, single=True)
    by_tensor = dict(zip(graph.outputs, out, strict=True))
    answers = {k: by_tensor[v] for k, v in signature.outputs.items()}
    return answers.pop("logits", None), answers


def probes(c, keys, count):
    ids = np.random.default_rng(735).integers(c.vocab, size=count)
    if keys:
        for i, word in enumerate(("trigram", "bigram")):
            key = int(keys[word][len(keys[word]) // 2])
            for j in range(3 - i):
                ids[(4*i + 2 - j) % count] = key % c.vocab
                key //= c.vocab
        for at in (7, 15, 20, 21):
            if at < count:
                ids[at] = c.eos
    return ids


def interpreted(model, programs, threads, name, tokens, start, cache):
    """Run the actual LiteRT bodies. As in check_logits, keep products in float32."""
    from .check_run import look_up, multiply

    signature = model.signature(name)
    program = programs[name]
    values = {program.inputs[port.name]: x for port, x in zip(signature.graph.inputs, inputs(signature, tokens, start, cache))}
    with ThreadPoolExecutor(threads) as pool:
        for d in range(program.depths):
            values.update(program.run(d, values, threads))
            for product in program.products[d]:
                x = values[product.source]
                y = look_up(product.matrix, x) if product.table else multiply(product.matrix, x, pool)
                values[product.target] = y.reshape(product.shape)
            for i in list(values):
                if program.last_use.get(i, -1) <= d and i not in program.outputs.values():
                    del values[i]
    answers = {k: values[i] for k, i in program.outputs.items()}
    return answers.pop("logits", None), answers


def trials(model, c, w, keys, programs=None, threads=1):
    if programs:
        from .check_logits import LIMIT as limit, _gap as measure
    else:
        # The proof simulates in single precision and needs no installed interpreter.
        limit = 1e-4

        def measure(expected, actual):
            return difference(actual, expected)

    largest, limits = 0., []
    for name in model.signature_names:
        if name == "decode":
            continue
        t = model.signature(name).inputs["input_pos"].shape[0]
        ids = probes(c, keys, min(given.opened(c.cache), 2 * t + 5))
        begin, cache = 0, {}
        for length in (t, 1, max(t - 3, 1), 1, 1):
            end = begin + length
            if end > len(ids):
                break
            which = name if length != 1 else "decode"
            if programs:
                logits, cache = interpreted(model, programs, threads, which, ids[begin:end], begin, cache)
            else:
                logits, cache = execute(model, which, w, ids[begin:end], begin, cache)
            scores, states = reference.decode(c, w, ids[:end], keys, limits)
            if set(states) != set(cache):
                raise Refused(f"Check the state ports of {which}.")
            if length in (1, t):
                if logits is None:
                    raise Refused(f"The check needs logits from {which}.")
                states["logits"] = scores[-1]
            for port, expected in states.items():
                if port == "logits":
                    actual = logits.reshape(-1)
                else:
                    actual = cache[port]
                    if port.startswith("kv_cache_k_"):
                        actual = actual[:, :, :end]
                    if port.startswith("kv_cache_v_"):
                        actual = actual[..., :end]
                gap = measure(expected, actual) if actual.shape == expected.shape else np.inf
                if not gap <= limit:
                    raise Differs(f"{which} differs from the plain decoder at {port} after {end} tokens by {gap:.4g}.", gap)
                largest = max(largest, gap)
            begin = end
    if not limits:
        raise Refused("The check needs a prompt graph and an attention layer.")
    return largest, min(limits)


def prove(model, c, weights):
    rng = np.random.default_rng(241)
    keys, w = {}, {}
    for name, shape in weights.shapes.items():
        if name.startswith(("bigram", "trigram")) and name not in ("bigram", "trigram"):
            continue
        if name == "head":
            continue
        role = name.rpartition(".")[2]
        scale = .15 / np.sqrt(shape[-1]) if role in ("o", "down") else .5 / np.sqrt(shape[-1])
        center = 1. if name.endswith(("norm", ".qn", ".kn", ".gain")) else 0.
        if shape[0] == 1 and role not in ("a", "b", "f0", "g0", "erase0", "factor0", "factor1", "factor2"):
            shape, scale = shape[1:], .2
        w[name] = rng.normal(center, scale, shape).astype("f4")
        if role == "rate":
            w[name] = -np.abs(w[name])
    w["head"] = w["embed"]
    for i, n in enumerate(c.lexical):
        word = ("bigram", "trigram")[i]
        keys[word] = np.sort(rng.integers(c.vocab ** (2+i), size=n))
        w.update({k: v.data for k, v in indexes(word, keys[word], c.vocab, 2+i).items()})
    return trials(model, c, w, keys)[0]


def opened(path):
    container = Container(path)
    section, = [s for s in container.sections if s.kind == "TFLiteModel" and s.model_type == "tf_lite_prefill_decode"]
    return Model(container.source, section.begin, lambda group: container.weights_of(section.model_type))


def stored(model, matrices, *, prompt_omits=()):
    """Recover every named part from each signature. Check duplicate bindings and scales."""
    found = {}
    for signature in model.signature_names:
        seen = set()
        for graph in contract.with_bodies(model.signature(signature).graph):
            for tensor in graph.tensors:
                names = parts(tensor.name.removeprefix(WEIGHT))
                if names[0] not in matrices:
                    continue
                start = 0
                for name in names:
                    shape = matrices[name].shape
                    m = StoredRow(graph, tensor) if len(tensor.shape) != 2 else StoredMatrix(graph, tensor, ((start, shape[0]),))
                    if m.shape != shape:
                        raise Refused(f"The file gives {name} the wrong shape.")
                    if name in found and not found[name].same_binding(m):
                        raise Refused(f"Check the copies of {name} in the file.")
                    found[name] = m
                    seen.add(name)
                    start += shape[0]
        if signature != "decode":
            seen.update(prompt_omits)
        if missing := set(matrices) - seen:
            raise Refused(f"{signature} lacks {min(missing)}.")
    return found


def compare_file(path, matrices, graph):
    before = collected(matrices)
    model = opened(path)
    model.check_constants(Model(Source(graph)))
    after = weights_hash(stored(model, matrices))
    return dict(before=before, after=after, same=before == after)


def unpack(m):
    n, width = m.shape
    raw = m.codes(0, n)
    if m.bits == 32:
        return np.frombuffer(raw, "<f4").reshape(m.shape if n > 1 or isinstance(m, StoredMatrix) else (width,))
    codes = np.frombuffer(raw, "i1")
    if m.bits == 4:
        codes = np.stack([(codes << 4) >> 4, codes >> 4], axis=1)
    scales = np.frombuffer(m.scales(0, n), "<f2" if m.scale_bits == 16 else "<f4")
    return (codes.reshape(len(scales), -1) * scales.astype("f4")[:, None]).reshape(n, width)


def check(path, original, threads):
    from .check_file import File

    file = File(path)
    if file.activation_note not in precision.FULL or file.half_products:
        raise Refused("This check needs 32-bit activations and products.")
    model = opened(path)
    c = original.config
    sage = getattr(c, "sage", False)
    if sage and any(op.kind == "FULLY_CONNECTED" and len(op.inputs) > 2 and op.inputs[2] is not None
                    for name in model.signature_names for op in model.signature(name).graph.operators):
        yield "weights", Line(False, "A Sage-NCP product has an extra bias.")
        return
    found = stored(model, original.weights | original.vectors, prompt_omits=("head", "decoder_norm") if sage else ())
    bits = found["0.q"].bits
    with ThreadPoolExecutor(threads) as pool:
        want = dict(rounded(original.weights, bits, pool, table=found["embed"].bits, output=found["head"].bits)) | original.vectors
        if weights_hash(want) != weights_hash(found):
            yield "weights", Line(False, "The file differs from the rounded checkpoint.")
            return
    yield "weights", Line(True, f"All {len(found)} weights and tables match the rounded checkpoint.")
    from .check_conditions import compare_conditions
    from .check_kernels import compare_kernels
    from .check_run import Program
    from .check_logits import LIMIT, _gap

    programs = {name: Program(file.decoder, name) for name in model.signature_names}
    for program in programs.values():
        program.document_mask = not sage and bool(c.lexical)
    kernels = compare_conditions(None, file)
    if kernels is None or kernels.passed:
        kernels = compare_kernels(programs.values(), threads)
    yield "kernels", kernels
    if not kernels.passed:
        return
    if sage:
        from .sage_reference import check_written
        yield from check_written(file, original, found, programs, threads)
        return
    w = {name: unpack(value) for name, value in found.items()}
    keys = reference.keys_of(original)
    gap, minimum = trials(model, c, w, keys, programs, threads)
    yield "logits", Line(True, f"The largest relative difference in logits or state is {gap:.3g}.", {"largest_difference": gap})
    tokens = probes(c, keys, 1)
    normal, _ = execute(model, "decode", w, tokens)
    wrong = w["head"].copy()
    wrong[::2] *= 1.01
    changed, _ = execute(model, "decode", w | {"head": wrong}, tokens)
    error = _gap(normal, changed)
    yield "control", Line(error > LIMIT, f"Changing alternate output rows moved the logits by {error:.3g}.")
    yield "limits", Line(minimum > HIDE_METAL + NEAR, f"The lowest visible attention score was {minimum:.4g}.")
