"""A line of the test for what a CPU run can not see: do the operators tell a GPU the same that their bodies compute on a CPU?

An operator such as `odml.qkv_norm_rope` has a name, attributes and a body. A GPU has a kernel for the name and goes by the
attributes and the inputs. A CPU runs the body. The two can differ: the body of a fused rotation may hold the scale of q itself,
while the kernel takes it from an input that the body never reads. Then a wrong scale is right on a CPU and wrong on a GPU.

So every such operator of the new file runs once on random numbers and is compared with its definition, see check_definitions. The
operators at the cache are also told which slots are in use, and which of them a token may look at. A body reads one of the two and
a kernel the other, so both are computed and compared with what they have to be.

A kernel that does something else than its definition is not found here: that takes --gpu."""
import numpy as np
from ai_edge_litert.interpreter import Interpreter

from .check_definitions import Disagree, definition
from .check_file import TYPE, Line
from .check_logits import Question, Text, _gap
from .check_run import _Copy, attributes
from .errors import Refused

LIMIT = 1e-3  # LiteRT allows its own kernels as much in 32 bits
POSITIONS = 1500  # further back the angles of a body in 32 bits are no longer exact enough for LIMIT
WRITE, PRODUCT, ATTENTION = "odml.cache_update", "odml.runtime_bmm", "odml.sdpa_transposed"
TOLD = {WRITE: (2, 5, 6), PRODUCT: (2,), ATTENTION: (3, 4)}  # the inputs that say which slots, not what to compute with


def compare_kernels(programs, threads):
    """The line for the operators of these graphs, see check_run.Program."""
    random, largest, seen, names = np.random.default_rng(0), 0.0, set(), set()
    for program in programs:
        made = {int(i): op for op in program.sub.operators for i in op.outputs}
        is_value = {i: n.startswith("kv_cache_v_") for n, i in program.outputs.items() if n.startswith(("kv_cache_k_", "kv_cache_v_"))}
        try:
            name = "the cache"
            _compare_slots(program, made, threads)
            _compare_counts(program, made, threads)
            for op in program.sub.operators:
                name = program.graph.name(op)
                if op.builtinOptions2 is None:
                    continue
                names.add(name)
                if name == PRODUCT and len(op.inputs) == 3 and op.inputs[1] in is_value:
                    if attributes(op).get("is_src") != is_value[op.inputs[1]]:
                        raise Disagree("is_src disagrees with the cache output")
                if (key := _key(program, op)) in seen:
                    continue
                seen.add(key)
                gap = _difference(program, made, op, random, threads)
                largest = max(largest, gap)
                if gap > LIMIT:
                    raise Disagree(f"its attributes and inputs tell a GPU something else than its body computes on a CPU (difference {gap:.1e}, limit {LIMIT:g})")
        except Disagree as reason:
            return Line(False, f"{name} in {program.signature}: {reason}", {"operator": name, "largest_difference": largest, "limit": LIMIT})
    details = {"operators": sorted(names), "largest_difference": largest, "limit": LIMIT}
    if not names:
        return Line(True, "the new file has no operators with kernels of their own", details)
    return Line(True, f"{len(names)} kinds of operators tell a GPU what their bodies compute on a CPU, largest difference {largest:.1e}", details)


def _key(program, op):
    """Operators with the same key need only one run. Of a norm's gain only the shape counts: kernel and body both read it as an input."""
    name, inputs = program.graph.name(op), []
    for i in op.inputs:
        data = program.constant(program.sub, i)
        tensor = program.sub.tensors[i]
        # File has checked every step against the update, ports and body. A reader
        # uses it as an input, just like the gain of a norm.
        inputs.append((tuple(tensor.shape), tensor.type, None if data is None or name == "odml.rms_norm" else data.tobytes()))
    body = op.builtinOptions2.decompositionSubgraphIndex if name == "gated_delta_update" else _content(program.graph, op.builtinOptions2)
    return name, str(attributes(op)), tuple(inputs), body


def _content(graph, options):
    """All that a body consists of. Files often hold the same body once for every layer."""
    sub = graph.model.subgraphs[options.decompositionSubgraphIndex]
    tensors, operators = [], []
    for i, t in enumerate(sub.tensors):
        data = None if i in sub.inputs else graph.stored(t)
        tensors.append((t.type, None if t.shape is None else tuple(t.shape), None if data is None else data.tobytes()))
    for op in sub.operators:
        inner = _content(graph, op.builtinOptions2) if hasattr(op.builtinOptions2, "decompositionSubgraphIndex") else None
        settings = sorted((k, np.asarray(v).tolist()) for k, v in vars(op.builtinOptions).items()) if op.builtinOptions else []
        operators.append((graph.name(op), tuple(op.inputs), tuple(op.outputs), str(settings), inner))
    return tuple(tensors), tuple(operators), tuple(sub.inputs), tuple(sub.outputs)


def _difference(program, made, op, random, threads):
    """The largest difference between the definition of an operator and its body, as a part of the largest number."""
    name, told, inputs = program.graph.name(op), attributes(op), [int(i) for i in op.inputs]
    int8_cache = False
    if name == WRITE and len(inputs) == 7:
        int8_cache, int8_values = (program.sub.tensors[i].type == TYPE.INT8 for i in inputs[3:5])
        if int8_cache != int8_values:
            raise Refused("An 8-bit cache must store both keys and values in 8 bits.")
    compute = definition(name, told, len(inputs), int8_cache)
    sage = "kv_cache_c_pool" in getattr(program, "inputs", {})
    if sage and name == "odml.short_conv_step":
        from .short_conv import attributes as settings, kernel
        compute = lambda a, *args: kernel(settings(told), *args)
    if "cache_size" in told:  # the runtime replaces this number when it opens the file, and so does the program
        told["cache_size"] = program.resized([told["cache_size"]])[0]
    cache = made.get(inputs[1]) if name in (PRODUCT, ATTENTION) else None
    length = program.capacities.get(inputs[1], program.slots) if cache is not None else program.slots
    place = {"slots": length, "written": cache is not None and program.graph.name(cache) == WRITE}
    if name in (ATTENTION, PRODUCT) and program.sub.tensors[inputs[1]].type == TYPE.INT8:
        place["steps"] = [program.sub.tensors[i].quantization.scale[0] for i in inputs[1:3 if name == ATTENTION else 2]]
    size = told["epsilon"] ** 0.5 if 0 < told.get("epsilon", 0) < 1 else 4  # numbers so small that the epsilon of a norm counts
    values = {i: _value(program, i, random, size) for i in inputs}
    ways = [{}]
    if name == "gated_delta_update":
        for i in inputs[:2]:
            values[i] /= np.sqrt((values[i] ** 2).sum(-1, keepdims=True) + 1e-6)
        values[inputs[3]] = 1 / (1 + np.exp(-values[inputs[3]]))
        values[inputs[4]] = -np.abs(values[inputs[4]])
        values[inputs[4]][..., 1::3] = values[inputs[4]][..., 2::3] = 0
    if name == "odml.gated_delta_block":
        if (any(values[i].dtype != np.float32 for i in inputs)
                or [program.constant(program.sub, i) is not None for i in inputs] != [j in (2, 3, 4) for j in range(len(inputs))]):
            raise Disagree("the block needs 32-bit numbers and constant rates, biases and gains")
        if len(inputs) == 7:
            rows = values[inputs[0]].shape[1] if sage else program.count
            values[inputs[6]].flat[:] = np.arange(rows) < (rows + 1) // 2
    if name == "odml.short_conv_step":
        if program.constant(program.sub, inputs[2]) is None or any(values[i].dtype != np.float32 for i in inputs[:3]):
            raise Disagree("the filter must be constant and the numbers must be 32-bit floats")
        if "channels_last" in told and (len(inputs) < 4 or program.constant(program.sub, inputs[3]) is None):
            raise Disagree("the Mamba bias must be constant")
        if len(inputs) == 4 + ("channels_last" in told):
            # behind fewer real tokens than the state holds, its last rows have to stay
            rows = values[inputs[0]].shape[1] if sage else program.count
            counts = {1, min(3, rows), max(1, rows // 2), rows}
            if sage:
                counts.add(0)
            ways = [{inputs[-1]: np.full_like(values[inputs[-1]], real)} for real in sorted(counts)]
    if name == WRITE:
        if int8_cache:
            # Stay off exact half steps. Some CPU kernels break ties away from zero.
            for i, part in zip(inputs, "kv"):
                values[i] = (random.integers(-160, 161, values[i].shape).astype("f4") + .25) * told["scale_" + part]
        start = int(random.integers(0, program.slots - program.count + 1))
        live, *places = _expected(program, start)
        if block := program.blocks.get(op.outputs[0]):
            live.flat[1:3] += block
            live.flat[3] = program.count + block
        values |= dict(zip((inputs[n] for n in TOLD[WRITE]), (live, *places)))
        if inputs[5] == inputs[6]:
            values[inputs[5]] = np.arange(start, start + program.count, dtype="i4")
    gaps = []
    for way in ways:
        expected = compute(told | place, *((values | way)[i] for i in inputs))
        if name == ATTENTION and program.count == 1 and len(program.sub.tensors[op.outputs[0]].shape) == 3:
            expected = [expected[0].reshape(1, 1, -1)]
        out = _run(program, [op], [int(i) for i in op.outputs], values | way, threads)
        if len(out) != len(expected):
            return np.inf
        gaps += [(0. if np.array_equal(x, y) else np.inf) if x.dtype == np.int8 else _gap(y, x) if x.shape == y.shape else np.inf for x, y in zip(out, expected)]
    return max(gaps)


def _value(program, i, random, size=4):
    """A constant as it stands in the file, and random numbers for what is computed."""
    tensor = program.sub.tensors[i]
    data = program.constant(program.sub, i)
    if data is not None:
        return data.view({TYPE.FLOAT32: "<f4", TYPE.INT32: "<i4", TYPE.BOOL: "?"}[tensor.type]).reshape(tensor.shape)
    shape = program.resized(tensor.shape)
    if tensor.type == TYPE.INT8:
        return random.integers(-32, 33, shape, dtype="i1")
    if tensor.type == TYPE.INT32:  # positions, one behind the other, as far back as they may be: a wrong angle grows with them
        count = int(np.prod(shape))
        return (max(0, min(POSITIONS, program.slots - count)) + np.arange(count)).astype("i4").reshape(shape)
    if tensor.type == TYPE.BOOL:  # a mask: every token sees the first slots
        return np.broadcast_to(np.arange(shape[-1]) < random.integers(1, shape[-1]), shape).copy()
    return random.normal(0, size, shape).astype("f4")


def _expected(program, start):
    """What an operator at the cache has to be told: the live slots, and where k and v are written."""
    end = start + program.count
    return np.array([[[[start, end, end, 0, 0, 0, 0]]]], "i4"), np.array([0, 0, start, 0], "i4"), np.array([0, 0, 0, start], "i4")


def _compare_slots(program, made, threads):
    """Computes what the operators at the cache are told when the tokens stand at the beginning of the cache, in its middle and at its end."""
    operators = [(op, name) for op in program.sub.operators if (name := program.graph.name(op)) in TOLD and len(op.inputs) > max(TOLD[name])]

    def fields(op, name):
        # Document and block masks depend on token history or acceptance.
        # Only a causal kernel drops the mask.
        if name == ATTENTION and (getattr(program, "document_mask", False) or op.inputs[1] in program.blocks) and not attributes(op).get("is_causal"):
            return (4,)
        return TOLD[name]

    wanted = sorted({int(op.inputs[n]) for op, name in operators for n in fields(op, name)})
    room = program.slots - program.count
    starts = {0, min(1, room), room // 2, room}
    window = 0
    if "per_layer_embeddings" in program.inputs and any(name == ATTENTION for _, name in operators):
        widths = {program.sub.tensors[i].shape[-1] for n, i in program.inputs.items() if n.startswith("kv_cache_k_")}
        limits = {int(x.view("<i4").item()) for op in program.sub.operators if program.graph.name(op) == "SUB"
                  and (x := program.constant(program.sub, op.inputs[1])) is not None and x.size == 4}
        if len(widths) != 2 or len(limits) != 1 or min(limits) <= 0:
            raise Disagree("the two widths need a single sliding window")
        window, narrow = limits.pop(), min(widths)
        starts.update(n for n in (window - 1, window) if n <= room)
    trials = [(start, program.count) for start in sorted(starts)]
    if program.count > 1:
        trials.extend([(0, 1), (room // 2, program.count // 2), (room, program.count - 1)])
    for start, real in trials if wanted else ():
        told = _computed(program, made, wanted, start, threads, filled=real)
        _, *places = _expected(program, start)
        checked = set()
        for op, name in operators:
            given = [told[int(op.inputs[n])] for n in fields(op, name)]
            slots = given[fields(op, name).index({WRITE: 2, PRODUCT: 2, ATTENTION: 4}[name])].reshape(-1)
            block = program.blocks.get(op.outputs[0] if name == WRITE else op.inputs[1], 0)
            end = start + real + block
            expected = [start, end, end]
            # With direct runtime parameters a block supplies the full count itself.
            counts = (real + block, program.count + block) if block else (0, real)
            if list(slots[:3]) != expected or slots[3] not in counts or slots[4:].any():
                raise Disagree(f"{name} is told that the slots {slots[:4].tolist()} are in use, and they are {expected}")
            if name == WRITE and op.inputs[5] == op.inputs[6] == program.inputs["input_pos"]:
                if not np.array_equal(given[1][:real], np.arange(start, start + real)):
                    raise Disagree("the cache does not receive the token positions")
                continue
            if name == WRITE and any(x.tolist() != y.tolist() for x, y in zip(given[1:], places)):
                raise Disagree(f"{name} is told to write to {given[1].tolist()} and {given[2].tolist()}, and the tokens begin at {start}")
            if name == ATTENTION and window:
                sliding = program.sub.tensors[op.inputs[1]].shape[-1] == narrow
                if sliding and attributes(op).get("is_causal"):
                    raise Disagree("the causal kernel ignores the sliding window")
                key = op.inputs[3], sliding
                if key in checked:
                    continue
                checked.add(key)
                mask = given[0] if given[0].dtype == bool else given[0] > -1
                keys = np.arange(program.slots)
                query = start + np.arange(program.count)[:, None]
                rows = keys <= query
                if sliding:
                    rows &= keys > query - window
                rows[real:] = False
                if not np.array_equal(mask, np.broadcast_to(rows, mask.shape)):
                    raise Disagree("the mask does not show the right keys for this head width")
            if name == ATTENTION and attributes(op).get("is_causal"):
                mask = given[0] if given[0].dtype == bool else given[0] > -1
                rows = np.arange(program.slots) <= start + np.arange(mask.shape[2])[:, None]
                rows[real:] = False
                if not np.array_equal(mask, np.broadcast_to(rows, mask.shape)):
                    raise Disagree(f"{name} is told that a token sees all tokens before it, and its mask says something else; a GPU does not read that mask")


def _numbers(rows):
    """How many real tokens a prompt graph is tried with: every number in a short one, the two ends and the middle of a long one."""
    return range(1, rows + 1) if rows <= 16 else sorted({1, 2, 3, rows // 2, rows - 2, rows - 1, rows})


def _compare_counts(program, made, threads):
    """The count comes from the mask, also when a real token has the same number as the padding."""
    if "kv_cache_c_pool" in program.inputs:
        from .sage_reference import check_counts
        return check_counts(program, made, threads)
    counts = {int(op.inputs[-1]) for op in program.sub.operators if program.graph.name(op) == "odml.short_conv_step" and len(op.inputs) == 4 + ("channels_last" in attributes(op))}
    masks = {int(op.inputs[6]) for op in program.sub.operators if program.graph.name(op) == "odml.gated_delta_block" and len(op.inputs) == 7}
    if program.count > 1 and counts and any(n.startswith("kv_cache_mr_") for n in program.inputs):
        # The convolution sees only a total. A misplaced flag can change the matrix without changing that total.
        def source(x, kind, at=0):
            op = made.get(int(x))
            if op is None or program.graph.name(op) != kind or len(op.inputs) <= at:
                raise Disagree("cannot identify the mask of a Mamba update")
            return int(op.inputs[at])

        for name, result in program.outputs.items():
            if name.startswith("kv_cache_mr_"):
                history = program.outputs.get(name.replace("_mr_", "_mc_"), -1)
                count = source(history, "odml.short_conv_step", 4)
                flags = source(source(count, "CAST"), "SUM")
                for i in (3, 4):
                    if program.graph.name(made[result]) == "gated_delta_update":
                        gate = source(result, "gated_delta_update", i)
                        dt = source(source(source(gate, "RESHAPE"), "TRANSPOSE"), "RESHAPE")
                        if source(source(dt, "MUL", 1), "RESHAPE") != flags:
                            raise Disagree("the three updates and convolution use different mask rows")
                        continue
                    gate = source(result, "CUSTOM", i)
                    if gate in made and program.graph.name(made[gate]) == "GATHER":
                        op = made[gate]
                        gate = source(gate, "GATHER")
                        heads = program.sub.tensors[gate].shape[1]
                        indices = program.constant(program.sub, op.inputs[1])
                        if (op.builtinOptions.axis != 1 or op.builtinOptions.batchDims or indices is None
                                or not np.array_equal(indices.view("<i4"), np.repeat(np.arange(heads), 5))):
                            raise Disagree("the Mamba update must repeat each gate five times along the head axis")
                    dt = source(source(gate, "TRANSPOSE"), "MUL")
                    if source(dt, "MUL", 1) != flags:
                        raise Disagree("the Mamba update and convolution use different mask rows")
                masks.add(flags)
    if not counts and not masks:
        return
    for real in _numbers(program.count):
        got = _computed(program, made, sorted(counts | masks), 0, threads, real)
        for i in masks:
            if not np.array_equal(got[i].reshape(-1), np.arange(program.count) < real):
                raise Disagree("the mask of a gated delta update counts the wrong tokens")
        for i in counts:
            if got[i].dtype != np.int32 or got[i].tolist() != [real]:
                raise Disagree(f"a short convolution is told to keep {got[i].tolist()} tokens where the mask has {real} real rows")


def _computed(program, made, wanted, start, threads, real=None, filled=None):
    """{tensor: its value} for these tensors, computed by the graph from the inputs that the runtime gives it for tokens from `start` on."""
    chain, todo, ports = set(), list(wanted), {i: name for name, i in program.inputs.items()}
    values, question, text = {}, Question(program, start, program.count, filled=filled), Text(np.zeros(program.slots, "i4"))
    while todo:
        i = todo.pop()
        if i in ports:
            if ports[i] == "tokens" and real is not None and program.empty_token() == 0:
                values[i] = (np.arange(program.count) < real).astype("i4")[None]
                continue
            if ports[i] not in ("mask", "input_pos", "param_tensor"):
                raise Disagree(f"which slots are in use depends on {ports[i]}")
            values[i] = text.port(question, ports[i])
            if real is not None and ports[i] == "mask":
                values[i][..., real:, :] = False if values[i].dtype == bool else np.finfo("f4").min
        elif i in made and id(made[i]) not in chain:
            chain.add(id(made[i]))
            todo += [int(n) for n in made[i].inputs if n >= 0]
        elif i not in made and i in wanted:
            values[i] = _value(program, i, None)
    results = [i for i in wanted if i in made]
    return values | dict(zip(results, _run(program, [op for op in program.sub.operators if id(op) in chain], results, values, threads)))


def _run(program, operators, results, values, threads, cache=None):
    """The values of these results after these operators of a program."""
    if not operators:
        return []
    if cache is None:
        cache = {}
    key = id(program.sub), tuple(map(id, operators)), tuple(results)
    if key not in cache:
        part = _Part(program, operators, results)
        run = Interpreter(model_content=_Copy(part, 0).serialize(), num_threads=threads).get_signature_runner("run")
        cache[key] = run, part.needs(0)
    run, needs = cache[key]
    out = run(**{f"t{i}": values[i] for i in needs})
    return [out[f"t{i}"] for i in results]


class _Part:
    """Some operators of a program, in the shape that _Copy takes."""

    def __init__(self, program, operators, results):
        self.graph, self.sub, self.operators, self.results = program.graph, program.sub, {0: operators}, results
        self.resized, self.constant = program.resized, program.constant

    def needs(self, d):
        made = {int(i) for op in self.operators[d] for i in op.outputs}
        read = dict.fromkeys(int(i) for op in self.operators[d] for i in op.inputs if i >= 0)
        return [i for i in read if i not in made and self.constant(self.sub, i) is None]

    def gives(self, d):
        return self.results
