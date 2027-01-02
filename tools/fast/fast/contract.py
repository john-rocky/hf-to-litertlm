"""What a GPU would refuse or misread in a graph, found without a GPU.

An operator such as `odml.rope` has a name and a body. A CPU runs the body. A GPU has a kernel for the name: it goes by the attributes, the
shapes, the types and the neighbours of the operator. So a file can be right on a CPU, and on a GPU be refused, or be wrong without an error.
check_kernels compares the numbers of kernel and body. Here stand the conditions under which a GPU takes a graph as it is meant.

    broken(model)       a list of Break, empty when nothing was found

No graph shows whether a true score is so low that a GPU takes it for a hidden one: check_limits works that out from the weights.
The conditions were read in LiteRT e12b78b3, the one of LiteRT-LM 0.21.0, and in ML Drift 22c0ba79. Files named below without a folder
lie in ml_drift_delegate/delegate/composite of LiteRT."""
import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from . import textures
from .errors import Unusable
from .forms import OLDEST_RUNTIME, version
from .given import WINDOW, Given, before, opened
from .graph import ARITHMETIC, CONSTANT_INPUT_OPS, SIDE_BY_SIDE, TWO_TENSORS
from .old_graph import NUMPY, OPERATORS, constant
from .stored import BLOCKWISE

REFUSED = "refused"  # a GPU does not open the file
WRONG = "wrong"  # it opens the file and computes something else, without an error
OTHER = "other way"  # right, but a GPU takes another way than the one that the graph was written for
UNREAD = "unread"  # no fault was found, but this release does not read what is odd here, or the graph does not show enough

NORM, TURN, FUSED, GATE = "odml.rms_norm", "odml.rope", "odml.qkv_norm_rope", "odml.swiglu"
WRITE, PRODUCT, ATTENTION = "odml.cache_update", "odml.runtime_bmm", "odml.sdpa_transposed"
WHOLE, MASK, FLOATS = {"INT32"}, {"BOOL", "FLOAT32", "FLOAT16"}, {"FLOAT32", "FLOAT16", "BFLOAT16"}
NUMBERS, SUMS = FLOATS | {"INT16", "INT8", "INT4", "UINT8"}, ("ADD", "SUB", "MINIMUM", "MAXIMUM")
ARITHMETIC_NAMES = {OPERATORS[code] for code in ARITHMETIC}
CONSTANTS_ALONE = {OPERATORS[code] for code in CONSTANT_INPUT_OPS}
IN_PAIRS, LISTS = {OPERATORS[code] for code in SIDE_BY_SIDE}, {"INT64", "INT32", "INT16", "BOOL"}
ONCE = {OPERATORS[code] for code in TWO_TENSORS} | {WRITE}
WHOLE_ATTENTION = {ATTENTION, "odml.scaled_dot_product_attention"}  # as one operator, in the newer and the older spelling
WIDEST = 8 * 65535  # batch times width of one result. A GPU works on 8 of them in a group, and WebGPU starts 65,535 groups in one direction
LONG_STEP = "0.21.0"  # from this version on a GPU takes a short convolution over 7 tokens as one operator, before it over 2 to 4
TWO_LIBRARIES = "0.21.0"  # from this version on LiteRT-LM chooses between two libraries of kernels on a CPU
KINDS = {  # name: (numbers of inputs and outputs, types of the inputs, {attribute that is read: what a GPU does without it})
    NORM: ([(2, 1)], [NUMBERS, NUMBERS], {"epsilon": None}),
    TURN: ([(2, 1), (3, 2)], [NUMBERS, NUMBERS | WHOLE, NUMBERS | WHOLE],
           {"max_timescale": 10000, "min_timescale": None, "proportion": None, "kernel_type": None}),
    FUSED: ([(4, 3), (3, 1)], [NUMBERS, NUMBERS | WHOLE, NUMBERS, NUMBERS], {"max_timescale": 1000000, "epsilon": 1e-6}
            | dict.fromkeys(("num_heads", "num_kv_heads", "head_dim", "min_timescale", "proportion", "has_v_norm"))),
    GATE: ([(1, 1), (2, 1)], [NUMBERS, NUMBERS], {"gate_size": None, "activation": None}),
    WRITE: ([(3, 2), (7, 2)], [NUMBERS, NUMBERS, WHOLE], {"kv_cache_batch_size": REFUSED, "cache_size": REFUSED, "head_size": REFUSED}
            | dict.fromkeys(("is_ring_buffer", "scale_k", "scale_v", "k_cache_ts_idx", "v_cache_ts_idx", "k_update_ts_idx", "v_update_ts_idx"))),
    PRODUCT: ([(3, 1)], [NUMBERS, NUMBERS, WHOLE], {"is_global": REFUSED, "is_src": REFUSED, "rhs_cache_update": None, "scale": None}),
    ATTENTION: ([(3, 1), (4, 1), (5, 1)], [FLOATS | {"INT8"}, *[FLOATS | {"INT8", "INT4"}] * 2, MASK | WHOLE, WHOLE],
                dict.fromkeys(("from_cache_update", "is_causal", "k_ts_idx", "v_ts_idx", "softcap", "logit_cap"))),
}
SAME = {"base": "max_timescale", "rope_theta": "max_timescale", "theta": "max_timescale", "partial_rotary_factor": "proportion"}  # to odml.rope
# Operators with a kernel for which no condition stands here (custom_parsers.cc, and tflite/model_builder.cc of the delegate).
NOT_JUDGED = {"odml.group_norm", "odml.scaled_dot_product_attention", "custom_call.rotary_positional_embedding", "moe", "odml.short_conv_step",
              "odml.l2_clip", "gated_delta_update", "odml.gated_delta_block", "odml.fused_sdpa_cache_update", "odml.blocked_ffw",
              "odml.block_ffw", "odml.qsa_indexer_update", "odml.sparse_sdpa_transposed", "odml.rotated_linear"}


# These change a state where it lies. With param_tensor the runtime binds the states to them alone (runtime/executor/litert/state.cc in LiteRT-LM 0.21.0).
IN_PLACE = {WRITE, "odml.short_conv_step", "gated_delta_update", "odml.gated_delta_block", "odml.fused_sdpa_cache_update", "odml.qsa_indexer_update"}

LEFT_MATRIX = "BATCH_MATMUL has a constant on the left and a computed matrix on the right. Put the constant on the right, or pick rows with GATHER."


@dataclass(frozen=True)
class Break:
    check: str  # the name of the condition
    effect: str
    text: str
    where: str

    def __str__(self):
        return f"{self.where}: {self.text}"


def one_block(graph, tensor):
    if len(tensor.shape) != 2 or tensor.type not in ("INT2", "INT4", "INT8") or not constant(graph, tensor):
        return False
    q = tensor.quantization
    return q and q.number(4, "B") == BLOCKWISE and (d := q.table(5)) and d.number(2) == tensor.shape[1]


def draft_layout(container):
    """The verify graph holds the matrices of the draft model as well as the decoder's."""
    from .weight_map import opened

    for section in container.sections:
        if section.kind != "TFLiteModel" or not section.model_type.endswith("prefill_decode"):
            continue
        model = opened(container, section)
        if "verify" in model.signature_names:
            for graph in with_bodies(model.signature("verify").graph):
                for t in graph.tensors:
                    if one_block(graph, t):
                        return (f"{t.name} is stored in a layout that a GPU refuses. "
                                "Run draft again on the file without a draft model.")


def broken(model):
    """Every condition that a graph of the model breaks."""
    from .kv_cache import scales
    from .errors import Refused
    found = []
    try:
        scales(model)  # Checks both ends of each persistent cache.
    except Refused as why:
        found.append(Break("cache_scale", WRONG, str(why), "cache"))
    found += [Break(*b) for b in rows_of_scores(model)]
    for name in model.signature_names:
        net = Net(model.signature(name))
        found += [Break(*b, name) for around in (net.shapes, net.places, net.norms, net.word_tables, net.states) for b in around()]
        found.extend(Break(*b) for b in net.runtime_inputs())
        found.extend(Break(*b) for b in choices(net.graph, name))
        for i, o in enumerate(net.graph.operators):
            if o.body is not None and o.kind not in NOT_JUDGED:
                found += [Break(*b, f"{name}, operator {i} ({o.kind})") for b in net.operator(o)]
    found.extend(b for b in gpu_inputs([(model, "")]) if b.check != "left_matrix")  # runtime_inputs has found those
    return found


def rows_of_scores(model):
    """Seen on an NVIDIA card with LiteRT-LM 0.21.0: it looks for each row of `verify` at the next multiple of four. See whole_groups."""
    if "verify" in model.signature_names and (row := getattr(model.signature("verify"), "row", 0)) % 4:
        yield ("rows_of_scores", WRONG, f"LiteRT-LM 0.21.0 misreads every row of its {row:,} scores but the first on a GPU, so replies with drafts are wrong. "
               "Add the draft model again with this version of the tool.", "verify")
    rows = {name: model.signature(name).row for name in ("decode", "verify") if name in model.signature_names and "logits" in model.signature(name).outputs}
    if len(set(rows.values())) > 1:
        yield ("rows_of_scores", WRONG, f"decode gives {rows['decode']:,} scores a row and verify {rows['verify']:,}. LiteRT-LM reads both with one number.", "verify")


def gpu_inputs(models):
    return (Break(*finding) for finding in input_rules(models))


def batch_width(shape):
    """Batch times width as the GPU path lays a tensor out: [b], [b, c], [b, w, c], [b, h, w, c]. Seen with LiteRT-LM 0.21.0 on an Apple M5 Max:
    a list of 524,288 places and 1,204,224 picked pixels were too much. Both files opened and gave wrong answers.
    A large prime in a side only holds the place of the context (`opened`), which is 4,096 where nobody asks for more."""
    def real(side):
        rest, n = side, 2
        while n * n <= rest:
            if rest % n:
                n += 1
            else:
                rest //= n
        return side // rest * 4096 if rest > 4096 else side

    sides = [shape[0], shape[-2]] if len(shape) > 2 else [*shape[:1]]
    return math.prod(sides) if math.prod(sides) <= WIDEST else math.prod(map(real, sides))


def input_rules(models):
    """Common to builders and readers. A refusal applies everywhere. Report
    the largest required texture just once across layers and signatures."""
    largest = textures.LIMIT
    for model, prefix in models:
        if not {"EMBEDDING_LOOKUP", "GATHER", "BATCH_MATMUL", "FULLY_CONNECTED", "CONV_2D", "STABLEHLO_COMPOSITE"}.intersection(model.codes):
            continue
        for name, graph in [(n, model.signature(n).graph) for n in model.signature_names] or [("graph", model.graph(0))]:
            widened = {id(o.outputs[0]) for o in graph.operators if o.kind == "DEQUANTIZE" and constant(graph, o.inputs[0])}
            for o in graph.operators:
                if o.added:
                    continue
                where = f"{prefix}{name}, operator {o.at} ({o.kind})"
                # A composite operator is a kernel of its own, which need not touch every place of its result: a cache gets one row.
                if o.body is None and (side := max((batch_width(t.shape) for t in o.outputs if t is not None), default=1)) > WIDEST:
                    text = (f"{side:,} places side by side are more than WebGPU starts at once. It leaves the operator out with no more than a line in the log, "
                            "and the replies are wrong. Write the file again with this version, or cut the operator into pieces.")
                    yield "too_wide", WRONG, text, where
                if o.kind == "EMBEDDING_LOOKUP":
                    table = o.inputs[1]
                    if id(table) in graph.made and id(table) not in widened:
                        text = (f"{o.kind} needs a constant table on a GPU. {table.name} is computed. "
                                "Use GATHER with a vector of INT32 indices.")
                        yield "computed_table", REFUSED, text, where
                elif o.kind == "GATHER":
                    table, rows = o.inputs
                    halves = constant(graph, table) and (table.type, o.outputs[0].type) == ("FLOAT16", "FLOAT32")  # the reader has taken the DEQUANTIZE away
                    fits = rows.type in WHOLE and len(rows.shape) == 1 and len(table.shape) <= 4 and (halves or table.type == o.outputs[0].type != "INT64")
                    if not fits:
                        text = f"no GPU takes a GATHER from {list(table.shape)} in {table.type} at {list(rows.shape)} in {rows.type}."
                        yield "gather", REFUSED, text, where
                elif o.kind == "BATCH_MATMUL" and constant(graph, o.inputs[0]) and id(o.inputs[1]) in graph.made:
                    yield "left_matrix", REFUSED, LEFT_MATRIX, where
                elif prefix or "verify" in model.signature_names:  # without drafts, no other driver than a software one was seen to need it
                    shape = textures.attention(o) if o.kind in WHOLE_ATTENTION else textures.product(o)
                    if shape and max(shape) > largest:
                        largest, dimensions, place = max(shape), shape, where
    if largest > textures.LIMIT:
        width, height = dimensions
        advice = ("An Apple M5 Max and an NVIDIA A100 read pages with such files. Where a GPU refuses yours, try fewer cells or a smaller grid."
                  if place.startswith("picture ") else "Where a GPU refuses it, try a shorter context or prompt block.")
        text = f"One product can need a {width} x {height} texture. A GPU whose textures are smaller may refuse the file. {advice}"
        yield "texture", OTHER, text, place


def choices(graph, name):
    """SELECT_V2 broadcasts the condition. A literal of shape [1] counts as a scalar."""
    for o in graph.operators:
        if o.kind != "SELECT_V2":
            continue
        shape = tuple(o.outputs[0].shape)
        for t in o.inputs[1:]:
            whole = (1,) * (len(shape) - len(t.shape)) + tuple(t.shape)
            if constant(graph, t) and tuple(t.shape) not in ((), (1,)) and whole != shape:
                text = (f"SELECT_V2 has a constant value of shape {t.shape}. "
                        f"Give it the result shape {shape} or use a scalar.")
                yield "select_shape", REFUSED, text, f"{name}, operator {o.at} ({o.kind})"


def uneven_constants(graph, name):
    """The delegate multiplies and adds numbers of the file itself, and wants the rank of the result on both sides."""
    made, uneven = graph.made | {id(t) for t in graph.inputs}, defaultdict(list)
    for o in graph.operators:
        inputs = [t for t in o.inputs if t is not None]
        if (not o.added and inputs and o.kind in ARITHMETIC_NAMES and not any(id(t) in made for t in inputs)
                and any(len(t.shape) != len(o.outputs[0].shape) for t in inputs)):
            uneven[o.kind].append(o)
    for kind, ops in uneven.items():
        ranks = ", ".join(str(len(t.shape)) for t in ops[0].inputs if t is not None)
        text = (f"{len(ops)} {kind} {'operator has' if len(ops) == 1 else 'operators have'} only constant inputs of the wrong rank. "
                f"The first has input ranks {ranks} and output rank {len(ops[0].outputs[0].shape)}. "
                "Give each input as many axes as the result or store the result as a constant.")
        yield "constant_inputs", REFUSED, text, f"{name}, operator {ops[0].at} ({kind})"


def attributes(o):
    return {SAME.get(n, n): x for n, x in o.attributes.items()} if o.kind == TURN else o.attributes


def with_bodies(graph):
    yield graph
    for body in {o.body for o in graph.operators} - {None}:
        yield from with_bodies(graph.model.graph(body))


def expert_runtime(model):
    # Earlier GPU kernels can fuse the sum into moe incorrectly.
    from .skim import MOE

    if MOE in model.codes and any(o.kind == MOE for name in model.signature_names for o in model.signature(name).graph.operators):
        return "0.21.0"
    return ""


def oldest_runtime(model, *, cpu=False, runtime=None):
    """The first version of LiteRT-LM for the graph. The length of a short convolution matters only on a GPU."""
    if first := expert_runtime(model):
        if runtime and version(runtime) < version(first):
            raise Unusable(f"Files with experts need LiteRT-LM {first} or later. Give a supported version with --runtime.")
        return first
    from .kv_cache import PORTS

    if "decode" in model.signature_names and "per_layer_embeddings" in model.signature("decode").inputs:
        if runtime and version(runtime) < version("0.21.0"):
            raise Unusable("Use LiteRT-LM 0.21.0 or later with per-layer embeddings.")
        return "0.21.0"
    if "decode" in model.signature_names and any(n.startswith(PORTS) and t.type == "INT8" for n, t in model.signature("decode").inputs.items()):
        return LONG_STEP
    if cpu:
        return OLDEST_RUNTIME
    found = [o.attributes for name in model.signature_names for o in model.signature(name).graph.operators if o.kind == "odml.short_conv_step"]
    return LONG_STEP if any(a.get("conv_L_cache", 0) > 4 for a in found) else OLDEST_RUNTIME


def slower_somewhere(path, runtime, form, kind, other):
    """What a reader of --path cpu has to know: the attention in two products keeps the older one of the two libraries, which computes the whole cache for
    every token. Which library is faster depends on the processor. Every Gemma keeps the older one anyhow.

    `other` builds the graph without --path. Where that one stays with the older library as well, or is not known, there is nothing to say."""
    chooses = not runtime or version(runtime) >= version(TWO_LIBRARIES)
    if path != "cpu" or not chooses or "gemma" in (kind or "") or {parts.get("attention") for parts in form.values()} != {"two_products"}:
        return None
    graph = other()
    if graph is None or not newer_library(graph):
        return None
    return ("Under Linux or Windows on an x86 computer, a file written with --path cpu can write its replies much slower than one written without --path. On an Arm "
            "processor, as in Android phones, it can be the faster one. Write both and time them on the machine that they are for.")


def newer_library(model):
    """Whether the runtime runs this decoder with the newer one of its two libraries on a CPU when nobody chooses: it does as soon as any graph has the
    attention as one operator (runtime/executor/llm_executor_settings_utils.cc in LiteRT-LM 0.21.0, 355-367). iOS and every Gemma keep the older one, and
    a build for Windows has no other (.bazelrc, 275-286)."""
    kinds = {o.kind for name in model.signature_names for graph in with_bodies(model.signature(name).graph) for o in graph.operators}
    return bool(kinds & WHOLE_ATTENTION) and "odml.fused_sdpa_cache_update" not in kinds


def holds(graph, number):
    """Whether a constant of the graph, or of a body in it, is this number, or the frequencies that belong to this base."""
    own = [t.values().ravel() for g in with_bodies(graph) for t in g.tensors if constant(g, t) and t.type == "FLOAT32" and 0 < np.prod(t.shape) < 1e3]
    return any(np.allclose(x, number ** -(np.arange(x.size) / x.size) if x.size > 1 else number, rtol=1e-6) for x in own)


class Net(Given):
    """The graph of a signature and its conditions. Each gives (name, effect, sentence), with a place if it finds a group of operators."""

    def __init__(self, signature):
        super().__init__(signature)
        self.name, self.outputs = signature.name, signature.outputs
        self.exits = {id(t): name for name, t in self.outputs.items()}
        self.readers = defaultdict(list)
        for o, t in ((o, t) for o in self.graph.operators for t in o.inputs):
            self.readers[id(t)].append(o)

    def made_by(self, tensor):
        return self.maker[id(tensor)].kind if id(tensor) in self.maker else None

    def operator(self, o):
        """IsSupported() in *_parser.cc: when a GPU refuses one operator, the runtime does not open the file. Then what the kernels assume."""
        if o.kind not in KINDS:
            yield "known_operator", REFUSED, "no GPU has a kernel of this name."
            return
        (counts, types, without), has = KINDS[o.kind], set(attributes(o))
        if (len(o.inputs), len(o.outputs)) not in counts or None in o.inputs:
            yield "inputs", REFUSED, f"its kernel does not take {len(o.inputs)} inputs with {len(o.outputs)} outputs."
        elif wrong := [f"{t.type} for input {i}" for i, (t, allowed) in enumerate(zip(o.inputs, types)) if t.type not in allowed]:
            yield "inputs", REFUSED, f"its kernel does not take {' and '.join(wrong)}."
        elif missing := [n for n in without if without[n] == REFUSED and n not in has]:
            yield "attributes", REFUSED, f"the attribute {missing[0]} is missing."
        else:
            for n in (n for n in without if n not in has and without[n] is not None and not holds(self.graph.model.graph(o.body), without[n])):
                yield "attributes", WRONG, f"the attribute {n} is missing. A GPU takes {without[n]:g} for it, its body another number."
            for n in sorted(has - set(without)):
                yield "attributes", UNREAD, f"no GPU reads its attribute {n}."
            try:
                for condition in CONDITIONS[o.kind]:
                    yield from condition(self, o)
            except (IndexError, ValueError):  # fewer axes than any graph we know has here
                yield "inputs", UNREAD, f"its shapes {[list(t.shape) for t in o.inputs]} are unusual, so its conditions were not checked."
            for i, t in enumerate(o.outputs):  # it gets memory of its own (delegate/delegate_kernel.cc)
                if not self.readers[id(t)] and id(t) not in self.exits:
                    yield "every_output_read", OTHER, f"nobody reads its output {i}, {list(t.shape)}, and a GPU computes it all the same."

    def gains(self, o):
        """CompositeRmsNormParser in tflite/model_builder.cc of the delegate, and qkv_norm_rope_kernel.cc"""
        width = o.outputs[0].shape[-1]
        for t in o.inputs[2:] if o.kind == FUSED else o.inputs[1:]:
            if o.kind == FUSED and t.shape != (width,):
                yield "gain", WRONG, f"a gain has the shape {list(t.shape)}, and a GPU reads it right only as [{width}]."
            if o.kind == NORM and (id(t) in self.graph.made or t.shape[-1:] != (width,) or np.prod(t.shape) != width):
                yield "gain", REFUSED, f"its gain {list(t.shape)} has to be a constant with one number for each of the {width} columns."
            if t.type == "FLOAT32" and constant(self.graph, t) and np.abs(t.values()).max() > 65504:
                yield "gain", WRONG, "a gain is larger than 65,504, the largest number of the 16 bits in which a GPU keeps it."

    def rotation(self, o):
        """rope_parser.cc, qkv_norm_rope_kernel.cc, and common/kernels/rope.cc of ML Drift"""
        fused, a, (*_, tokens, columns) = o.kind == FUSED, attributes(o), o.inputs[0].shape
        at, width = (o.inputs[1], o.outputs[0].shape[-1]) if fused else (o.inputs[-1], columns * (len(o.inputs) - 1))
        sizes = [("num_heads", 16, o.outputs[0].shape[1]), ("head_dim", 128, width), ("num_kv_heads", 8, o.outputs[-1].shape[1])] if fused else []
        for n, default, real in sizes if len(o.outputs) == 3 else sizes[:2]:  # one that is missing counts as 16, 128 or 8, and has to fit as well
            if a.get(n, default) != real:
                yield "attributes", REFUSED, f"a GPU takes {n} as {a.get(n, default)}, and the result has {real}."
        count = at.shape[-1] if len(at.shape) == 2 else at.shape[-2] if len(at.shape) in (3, 4) else 0
        if count != tokens and not (fused and count == 1):  # there one position stands for all tokens
            yield "positions", WRONG if fused else REFUSED, f"its positions {list(at.shape)} have to be one for each token, [1, {tokens}]."
        if at.type not in WHOLE and self.slots > 2048:
            yield "positions", WRONG, f"its positions are {at.type}, not exact beyond 2,048 in the 16 bits of most GPUs. Pass them as INT32."
        pairs = a.get("proportion", 1) * width / 2
        if width % 8 or round(pairs, 3) % 4:
            yield "whole_groups", WRONG, f"it turns {pairs:g} pairs in a head of {width} columns. A GPU needs multiples of 4 pairs and of 8 columns."
        if fused and width & (width - 1) and a.get("epsilon", 0) < 1e6:  # an epsilon beyond that lets the numbers pass the norm
            yield "power_of_two", WRONG, f"a head has {width} columns, no power of two: the norm of a GPU then leaves some of them out."

    def gate(self, o):
        """glu_parser.cc and glu_kernel.cc"""
        columns, name = o.inputs[0].shape[-1], o.attributes.get("activation", "silu")
        size = o.attributes.get("gate_size") or columns // 2
        if len(o.inputs) == 1 and (size * 2 != columns or size % 4):
            yield "gate", WRONG, f"gate_size is {size} in a row of {columns}, and a GPU needs the half of the row and a multiple of 4."
        if name not in ("silu", "swish", "gelu_tanh", "gelu_pytorch_tanh"):
            yield "gate", WRONG, f"no GPU knows the activation {name}: it takes SiLU for it."
        elif len(o.inputs) == 2 and name.startswith("gelu"):
            yield "gate", REFUSED, f"with two inputs a GPU knows SiLU only, and not {name}."

    def rows_behind(self, o):
        """How many rows a write puts behind those of the new tokens. The block of a draft model stands there (drafted.py), for the attention that reads this cache and for no later one."""
        write = o if o.kind == WRITE else self.maker.get(id(o.inputs[1]))
        if write is None or write.kind != WRITE or not self.tokens:
            return 0
        return max(write.inputs[0].shape[write.attributes.get("k_update_ts_idx", 2)] - self.tokens, 0)

    def live_range(self, o):
        """A kernel is told the first slot to write, the end of those in use, twice, and the number of new tokens, which is read for a ring only.
        The runtime gives the first three. A cache shorter than the context is a ring, for which the graph has to work them out."""
        t, a, behind = o.inputs[-1] if o.kind == ATTENTION else o.inputs[2], o.attributes, self.rows_behind(o)
        count = self.count + behind
        if t.type not in WHOLE:
            return  # an attention that is told no slots
        if t.shape not in ((1, 1, 1, 7), (1, 1, 7), (1, 7)):
            yield "live_range", REFUSED if o.kind == PRODUCT else WRONG, f"its range of slots has the shape {list(t.shape)}, and not [1, 1, 1, 7]."
            return
        cache = a["cache_size"] if o.kind == WRITE else o.inputs[1].shape[3 if a.get("is_src") else 2]
        short, ring, old = cache < self.slots, bool(a.get("is_ring_buffer")), WRITE not in (o.kind, self.made_by(o.inputs[1]))
        early = max(min(7, cache - count), 0)
        for first in (early, cache + early) if short else (early,):
            if (told := self.value(t, first)) is None:
                yield "live_range", UNREAD, "its range of slots follows from more than the inputs that the runtime fills, so it was not checked."
                return
            (*live, new), end = told.flat[:4].tolist(), min(first + count, cache)
            least, most = min(first, cache) if old else end, min(first + max(self.tokens, 1) + behind, cache)  # old: k and v without the new tokens
            if live[0] != first % cache or live[1] != live[2] or not least <= live[1] <= most:
                yield "live_range", WRONG, f"for {count} tokens from position {first} on it is told {live}, and right is {[first % cache, end, end]}."
                return
        if o.kind == WRITE and (ring != short or short and new != count):
            text = f"is_ring_buffer is {ring} for {cache} slots in a context of {self.slots}, and its range counts {new} new tokens, not {count}."
            yield "ring", WRONG if short or new != count else UNREAD, text
        elif new != count and (new or o.kind == ATTENTION):
            yield "live_range", UNREAD, f"the fourth number of its range is {new} and not {count}, the number of new tokens."

    def cache(self, o):
        """Only under a name with kv_cache_ in it the kernel writes into the memory that the runtime keeps (delegate/litert_op_selector.cc). There
        the numbers lie as those of weights do (add_values_to_cache_kernel.cc), which only the operators for attention know."""
        if names := [n for t in o.outputs if (n := self.exits.get(id(t))) and "kv_cache_" not in n]:
            yield "cache_name", WRONG, f"the name of its cache, {names[0]}, has to contain kv_cache_, or what it writes is lost."
        if (o.attributes.get("k_cache_ts_idx", 2), o.attributes.get("v_cache_ts_idx", 3)) != (2, 3):
            yield "cache_order", REFUSED, "a GPU keeps the slots of k on axis 2 and those of v on axis 3, and takes no other order."
        caches = [*o.outputs, *(self.inputs[n] for t in o.outputs if (n := self.exits.get(id(t))) in self.inputs)]  # the new one and the old one
        for reader in (r for t in caches for r in self.readers[id(t)]):
            if reader.body is None and reader.kind != "RESHAPE" and any(self.readers[id(x)] or id(x) in self.exits for x in reader.outputs):
                effect = REFUSED if reader.kind == "BATCH_MATMUL" else WRONG
                yield "cache_readers", effect, f"{reader.kind} reads its cache in the order of the shape, and a GPU keeps it in another one."

    def cache_order(self, o):
        """odml.cache_update keeps k and v in an order of its own. The kernel that reads them learns of it by an attribute, or by the operator
        in front of it (sdpa_transposed_parser.cc, runtime_batched_matmul_parser.cc)."""
        a, made = o.attributes, self.made_by(o.inputs[1]) == WRITE
        name, caches = ("from_cache_update", o.inputs[1:3]) if o.kind == ATTENTION else ("rhs_cache_update", o.inputs[1:2])
        makers = {self.made_by(self.outputs.get(self.ports.get(id(t)), t)) for t in caches} - {None, "RESHAPE"}  # an input goes by its output
        told = a.get(name, made) or caches[0].type in ("INT8", "INT4") if o.kind == ATTENTION else a.get(name) or "scale" in a or made
        if any((maker == WRITE) != bool(told) for maker in makers):
            yield "cache_order", REFUSED, f"its cache is {'not ' if told else ''}in the order of {WRITE}, and {name} says otherwise."

    def attention(self, o):
        """sdpa_transposed_parser.cc, _kernel.cc and _support.cc. One kernel does it all where the cache is one of odml.cache_update in floats. With
        is_causal and the slots in use it drops a mask of BOOL and hides only what comes behind a token. For a prompt it takes each row of q for
        a token, and the one of Metal writes zeros from the row on where the new tokens end. Rows behind the new tokens count as new to it."""
        (*_, rows, width), k, causal, ranged = o.inputs[0].shape, o.inputs[1], o.attributes.get("is_causal"), o.inputs[-1].type in WHOLE
        mask, slots = next((t for t in o.inputs[3:4] if t.type not in WHOLE), None), k.shape[2]
        if k.type not in FLOATS or not o.attributes.get("from_cache_update", self.made_by(k) == WRITE):
            return
        if slots % 4 and opened(slots) == slots:
            yield "whole_blocks", OTHER, f"its cache has {slots} slots, no multiple of 4, so a GPU takes it apart into single operators."
            return
        if dropped := causal and ranged and mask is not None and mask.type == "BOOL":
            at = 7, slots - self.count  # at the end of the cache as well: a window hides nothing from the first tokens
            both = [(self.value(mask, first), np.arange(slots) > first + np.arange(self.count)[:, None]) for first in at]
            if any(sees is None for sees, _ in both):
                yield "causal_mask", UNREAD, "with is_causal a GPU ignores its mask of BOOL. What that hides does not follow from the graph."
            elif not all(np.all(np.atleast_2d(sees)[..., : self.count, :] ^ hides) for sees, hides in both):
                yield "causal_mask", WRONG, "with is_causal a GPU ignores its mask of BOOL, which hides not only later tokens."
        if rows > 2 and width <= 128 and (mask is None or dropped or len(mask.shape) < 4 or mask.shape[1] == 1):  # the kernel of Metal for a prompt
            count = self.tokens if causal else self.rows_behind(o) or self.tokens
            if causal and not ranged:
                yield "causal_mask", WRONG, "is_causal is set without the slots in use, and Metal then takes the first token of a prompt for slot 0."
            elif ranged and count and rows != count:
                yield "rows_of_heads", WRONG, f"q has {rows} rows for {count} tokens, and Metal takes each row for a token."

    def mask_behind_product(self, o):
        """A product writes only the slots in use, rounded up to 32. An operator right behind it that works number by number becomes a part of
        its kernel (common/transformations/merge_nodes.cc of ML Drift), and the other slots keep what was in memory until something hides them."""
        t, added = o.outputs[0], False
        while len(self.readers[id(t)]) == 1:
            reader = self.readers[id(t)][0]
            if reader.kind not in (*SUMS, "MUL", "DIV", "TANH", "CAST", "RESHAPE") or not added and reader.outputs[0].shape != t.shape:
                break
            t, added = reader.outputs[0], added or reader.kind in SUMS
        if added and "SOFTMAX" in {r.kind for r in self.readers[id(t)]}:
            yield "mask_behind_product", WRONG, "a mask added right behind it does not reach the unused slots. Choose by it with SELECT_V2."

    def shapes(self):
        """The runtime puts the real length into every shape that holds a multiple of the place holder, and leaves the numbers of a constant as
        they are (litert/runtime/magic_number_utils.cc). A row or a front of them is still right, and so are numbers that are all the same."""
        tensors = [(g, t) for g in with_bodies(self.graph) for t in g.tensors]
        if missing := [t for _, t in tensors if t.table.vector(0)[0] is None and not t.table.number(8, "B")]:  # core/model/verifier.cc wants one
            yield "written_shape", UNREAD, f"the tensor {missing[0].name} has no shape. A single number should have an empty one."
        for g, t in tensors:
            if one_block(g, t):
                yield "one_block", REFUSED, f"a GPU does not open the matrix {t.name}, because its scales are stored in a layout that the GPU path refuses"
        for name in set(WINDOW) & set(self.inputs):  # this one is about speed only (llm_litert_compiled_model_executor.cc of LiteRT-LM)
            yield "window_input", OTHER, f"with the input {name} the runtime does not start the next token on the GPU ahead of time."
        lengths = {t.shape[-1] for name, t in self.inputs.items() if "mask" in name or "pos" in name and self.name.startswith("prefill")}
        for n, g, t in ((n, g, t) for n in lengths if opened(n) != n for g, t in tensors if constant(g, t) and t.place[1]):
            side = next((i for i, x in enumerate(t.shape) if x and x % n == 0), None)
            floating = t.type in ("FLOAT32", "FLOAT16")  # a GPU wants as many bytes as the shape says (tflite/model_builder.cc of the delegate)
            table = any(o.kind == "EMBEDDING_LOOKUP" and o.inputs[1] is t for o in g.operators)  # a CPU divides its bytes by the number of rows
            moved = table or max(t.shape[:side], default=1) > 1 or not floating and t.type not in ("INT32", "BOOL")
            if side is not None and (floating and g is self.graph or moved and not (t.type in NUMPY and len(np.unique(t.values())) == 1)):
                text = f"the constant {t.name} has a side of {n}, for which the runtime puts in the real length, and its numbers do not fit that one."
                yield "open_length", REFUSED if floating and g is self.graph else WRONG, text

    def states(self):
        """With param_tensor a state has one buffer, and no ordinary operator gets it. Without, it has two that change places after each call."""
        at_once = "param_tensor" in self.inputs
        for name, t in self.inputs.items():
            kinds = {o.kind for o in self.readers[id(t)]} if name.startswith("kv_cache_") else set()
            if at_once and (other := sorted(k for k in kinds if k in OPERATORS.values() or k in (NORM, TURN, FUSED, GATE))):
                text = f"{other[0]} reads the state {name}. Beside param_tensor an ordinary operator does not get a state."
                if name.startswith(("kv_cache_c_", "kv_cache_r_")):
                    text += " Use separate input and output buffers for all states, including the attention cache."
                yield "states", REFUSED, text
            elif not at_once and (other := sorted(kinds & IN_PLACE)):
                yield "states", REFUSED, f"{other[0]} changes the state {name} in place, and the runtime does that only in a graph with param_tensor."

    def runtime_inputs(self):
        """Most operators of a GPU want at least one input that is computed, those of arithmetic want an axis on every computed one, and some do not take
        one tensor twice. A constant list that is not of floats keeps its own shape (ParseInputsWithConstTensor in tflite/model_builder.cc of the delegate):
        its first axis is the batch. With fewer axes than the result, only a batch of one lines up correctly."""
        made = self.graph.made | self.ports.keys()
        constants, scalars, twice, lists = (defaultdict(list) for _ in range(4))
        for o in self.graph.operators:
            if o.added:
                continue
            inputs = [t for t in o.inputs if t is not None]
            runtime = [t for t in inputs if id(t) in made]
            if o.kind == "BATCH_MATMUL" and len(inputs) == 2 and runtime == [inputs[1]]:
                yield "left_matrix", REFUSED, LEFT_MATRIX, f"{self.name}, operator {o.at} ({o.kind})"
            if inputs and not runtime and o.kind not in CONSTANTS_ALONE and all(constant(self.graph, t) for t in inputs):
                constants[o.kind].append(o)
            elif o.kind in ARITHMETIC_NAMES and any(not t.shape for t in runtime):
                scalars[o.kind].append(o)
            elif o.kind in ONCE and len({id(t) for t in runtime}) < len(runtime):
                # A channels-last decoder can give both cache positions directly as input_pos.
                if (o.kind == WRITE and len(inputs) == 7 and inputs[5] is inputs[6] is self.inputs.get("input_pos")
                        and len(set(runtime)) == len(runtime) - 1):
                    continue
                twice[o.kind].append(o)
            elif o.kind in IN_PAIRS and any(id(t) not in made and t.type in LISTS and t.shape and t.shape[0] != 1 and len(t.shape) < len(o.outputs[0].shape) for t in inputs):
                lists[o.kind].append(o)
        for kind, ops in constants.items():
            count = len(ops)
            text = f"{count} {kind} {'operator has' if count == 1 else 'operators have'} only constant inputs. Store each result as a constant."
            yield "constant_inputs", REFUSED, text, f"{self.name}, operator {ops[0].at} ({kind})"
        yield from uneven_constants(self.graph, self.name)
        for kind, ops in scalars.items():
            count = len(ops)
            text = (f"{count} {kind} {'operator takes' if count == 1 else 'operators take'} a runtime input without dimensions. "
                    "Give each such input at least one axis.")
            yield "scalar_arithmetic", REFUSED, text, f"{self.name}, operator {ops[0].at} ({kind})"
        for kind, ops in twice.items():
            count = len(ops)
            text = f"{count} {kind} {'operator takes' if count == 1 else 'operators take'} one tensor at two inputs. Give each input a tensor of its own."
            yield "same_input", REFUSED, text, f"{self.name}, operator {ops[0].at} ({kind})"
        for kind, ops in lists.items():
            count = len(ops)
            text = (f"{count} {kind} {'operator takes' if count == 1 else 'operators take'} a constant list of whole numbers with fewer axes than the result. "
                    "Give the list as many axes.")
            yield "fewer_axes", WRONG, text, f"{self.name}, operator {ops[0].at} ({kind})"

    def word_tables(self):
        """A GPU looks tokens up in a table of 8 or 4 bits, or in one of 32-bit floats that lies in the section of the graph."""
        tables = [o.inputs[1] for o in self.graph.operators if o.kind == "EMBEDDING_LOOKUP" and constant(self.graph, o.inputs[1])]
        for t in {id(t): t for t in tables}.values():
            if t.type == "FLOAT16":
                yield "word_table", REFUSED, f"a GPU does not look tokens up in a table of 16-bit floats ({t.name}). Move the lookup into a separate graph, which the runtime runs on the processor."
            elif t.type == "FLOAT32" and t.table.number(10, "I"):
                yield "word_table", REFUSED, f"the table {t.name} of 32-bit floats lies outside of the section of the graph, where a GPU does not take it."

    def norms(self):
        """A norm made of ordinary operators squares the hidden state, in 16 bits on most GPUs, where the square of 256 is infinite and the norm then gives
        zeros. One kind is safe, because a GPU makes a single kernel of it that adds up in 32 bits: y / sqrt(mean(y^2) + epsilon) with y = x - mean(x),
        in this order, with no other reader and no reshape in between (common/kernels/mean_stddev_normalization_parser.cc of ML Drift)."""
        made = lambda t, *kinds: o if (o := self.maker.get(id(t))) is not None and o.kind in kinds else None
        unshaped = lambda t: unshaped(o.inputs[0]) if (o := made(t, "RESHAPE")) else t
        follow = lambda *chain: all(any(t is a.outputs[0] for t in b.inputs) for a, b in zip(chain, chain[1:]))
        alone = lambda t, count=1: len({id(o) for o in self.readers[id(t)]}) == count and id(t) not in self.exits
        across = lambda o: o is not None and len(o.inputs) == 2 and self.value(o.inputs[1], 0) is not None and (
            [int(n) % len(o.inputs[0].shape) for n in self.value(o.inputs[1], 0).ravel()] == [len(o.inputs[0].shape) - 1])
        for root in (o for o in self.graph.operators if o.kind in ("RSQRT", "SQRT")):
            add = made(unshaped(root.inputs[0]), "ADD")
            mean = next((o for t in (add or root).inputs if (o := made(unshaped(t), "MEAN", "SUM"))), None)
            square = made(unshaped(mean.inputs[0]), "MUL", "SQUARE") if across(mean) else None
            if square is None or square.inputs[0] is not square.inputs[-1]:
                continue  # no norm
            y = made(unshaped(square.inputs[0]), "SUB")
            first = made(unshaped(y.inputs[1]), "MEAN") if y else None
            ends = self.readers[id(root.outputs[0])]
            epsilon = next((t for t in add.inputs if constant(self.graph, t)), None) if add else None
            if not (across(first) and first.inputs[0] is y.inputs[0] and root.kind == "RSQRT" and mean.kind == "MEAN" and epsilon is not None and np.prod(epsilon.shape) == 1
                    and follow(first, y, square, mean, add, root) and all(alone(o.outputs[0]) for o in (first, square, mean, add, root)) and alone(y.outputs[0], 2)
                    and ends[0].kind == "MUL" and any(t is y.outputs[0] for t in ends[0].inputs)):
                yield "written_norm", UNREAD, f"the norm that ends with {ends[0].outputs[0].name if ends else root.outputs[0].name} is written out in a way of which " \
                    "a GPU makes no single kernel. In 16 bits it gives zeros where a number of the hidden state lies beyond 255."

    def places(self):
        """What ordinary operators do with rows and positions. No GPU looks whether a table has the row (common/kernels/gather.cc of ML Drift), and
        most compute in 16 bits (common/gpu_model_util.cc there), in which no number beyond 2,048 is odd: two tokens in a row get one angle."""
        angles = before(self.graph, "COS", "SIN")
        for o in self.graph.operators:
            if o.kind in ("GATHER", "EMBEDDING_LOOKUP"):
                table, rows, axis = (*o.inputs, o.option(0)) if o.kind == "GATHER" else (*o.inputs[::-1], 0)
                for slots, effect in ((opened(self.slots), WRONG), (self.slots, UNREAD)):
                    at = self.value(rows, max(slots - self.count, 0))
                    if at is not None and np.any(outside := (at < 0) | (at >= table.shape[axis])):
                        text = f"reads the row {at[outside][0]} of {table.name}, which has {table.shape[axis]}, and a GPU does not notice"
                        yield "table_rows", effect, f"with a context of {slots} {o.kind} {text}."
                        break
            elif o.kind in ("MUL", "DIV", "BATCH_MATMUL", "FULLY_CONNECTED") and id(o.outputs[0]) in angles:
                for t in (t for t in o.inputs if id(t) in self.known and t.type in FLOATS):
                    at = self.value(t, max(self.slots - self.count - 1, 0) | 1)
                    if at is not None and np.any((at > 2048) & (at % 2 == 1)):
                        yield "float_positions", WRONG, f"{o.kind} takes positions as {t.type}, not exact beyond 2,048 in the 16 bits of most GPUs."


CONDITIONS = {
    NORM: (Net.gains,), TURN: (Net.rotation,), FUSED: (Net.gains, Net.rotation), GATE: (Net.gate,), WRITE: (Net.live_range, Net.cache),
    PRODUCT: (Net.live_range, Net.cache_order, Net.mask_behind_product), ATTENTION: (Net.live_range, Net.cache_order, Net.attention),
}
