"""Command line interface for faster_tflite."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile
from time import perf_counter
import zipfile

import numpy as np

from . import Buckets
from .accept import Gate, energy as output_energy, energy_db, fast_failure, random_gate, verify
from .auto import auto, tool_command
from .worker import isolated
from .cut import (
    CutPlan, Cutter, axis_labels, compare_cut, compare_on_random_inputs, cut, cut_commands, finish_forms, form_cases,
    limit_on_cases, mask_outputs, masked_lengths, write_forms,
)
from .deconv import ComparisonFailed, deconv, multiply_adds
from .fuse import (
    ATTENTION_BLOCKS, DEFAULT_MAX_KEYS, DEFAULT_PARTS, fuse, fusion_candidates, long_attentions,
    print_attention_advice, print_result,
)
from .half_cpu import native
from .model import (
    OP, TYPE, TYPE_NAMES, Buffers, Error, Model, code, ensure_destination, fixed, items, name, op_name,
    CPU16_VALUE, NO_FUSED, NO_PAIR, PRECISION_KEY, fused_attention, has_cpu16, mark_cpu16, payload_size, publish, shape, small_weights, staging, unchecked_path,
)
from .norm import MIN_ROOT_INPUT, Matcher, normalize, trace
from .probe import random_values
from .roots import protect
from .weights import execution_model, weight_session
from .runtime import (
    THREADS, FP16_MAX, Case, CompiledRunner, CpuRunner, case_selectors, compile_model, gpu_available, gpu_placement,
    input_values, load_cases, matched, output_metrics, split_cases,
)
from .trim import WORTH, saving, trim
from .transforms import (
    constant_matmuls, convert_weights, fully_connect, join, lift, mean, rank3_sites, split,
    split_model_argument, split_sites, sum_means, weight_sites,
)


def _row(label, tensor):
    layout = list(shape(tensor))
    signature = list(items(tensor.shapeSignature))
    dynamic = f" with shape signature {signature}" if signature and signature != layout else ""
    return f"{label} {TYPE_NAMES.get(tensor.type, tensor.type)} {layout}{dynamic}"


def _operator_counts(counts):
    return ", ".join(f"{label} ×{count}" for label, count in sorted(counts.items())) or "none"


def _decoder_evidence(model, graph, matcher):
    scalar_inputs = {i for i in items(graph.inputs) if math.prod(shape(graph.tensors[i])) == 1
                     and graph.tensors[i].type in (TYPE.INT32, TYPE.INT64)}
    if not scalar_inputs:
        return set()
    indexing = {OP.CAST, OP.RESHAPE, OP.SQUEEZE, OP.EXPAND_DIMS, OP.PACK, OP.CONCATENATION,
                OP.ADD, OP.SUB, OP.MUL, OP.MINIMUM, OP.MAXIMUM}
    indexed = set(scalar_inputs)
    evidence = set()
    for op in graph.operators:
        builtin = code(model.operatorCodes[op.opcodeIndex])
        if builtin in indexing and indexed.intersection(items(op.inputs)):
            indexed.update(items(op.outputs))
        if builtin not in (OP.GATHER, OP.SLICE, OP.STRIDED_SLICE) or len(items(op.inputs)) < 2:
            continue
        data, index = map(int, op.inputs[:2])
        previous = matcher.producer.get(data)
        if index not in indexed or previous is None:
            continue
        data_shape = shape(graph.tensors[data])
        if len(data_shape) < 2:
            continue
        if builtin == OP.GATHER:
            axis = getattr(op.builtinOptions, "axis", 0)
            single = (-len(data_shape) <= axis < len(data_shape) and data_shape[axis] > 1
                      and math.prod(shape(graph.tensors[index])) == 1)
        else:
            output_shape = shape(graph.tensors[op.outputs[0]])
            shrunk = [(before, after) for before, after in zip(data_shape, output_shape) if before != after]
            single = len(data_shape) == len(output_shape) and len(shrunk) == 1 and shrunk[0][0] > 1 and shrunk[0][1] == 1
        if single:
            evidence.update((op_name(model, previous), op_name(model, op)))
    return evidence


def _weights(model):
    by_type = defaultdict(set)
    by_buffer = defaultdict(set)
    by_graph = defaultdict(set)
    f32_ops = set()
    for gi, graph in enumerate(model.subgraphs):
        for op, _, _, tensor in weight_sites(model, graph, through_dequantize=True):
            label = op_name(model, op)
            by_type[tensor.type].add(tensor.buffer)
            by_buffer[tensor.buffer].add(label)
            by_graph[tensor.buffer].add(gi)
            if tensor.type == TYPE.FLOAT32:
                f32_ops.add(label)
    print("Weight storage")
    for dtype, buffers in sorted(by_type.items()):
        size = sum(payload_size(model.buffers[i].data) for i in buffers)
        print(f"  {TYPE_NAMES[dtype]} {len(buffers)} buffers, {size:,} bytes")
    if not by_type:
        print("  No stored weights found in known parameter slots.")
    tracker = Buffers()
    duplicate_bytes, cross_bytes, equal_ops = 0, 0, set()
    for index in by_buffer:
        data = model.buffers[index].data
        original = tracker.add(data, index)
        if index != original:
            duplicate_bytes += len(data)
            if len(by_graph[index] | by_graph[original]) > 1:
                cross_bytes += len(data)
            equal_ops.update(by_buffer[index] | by_buffer[original])
    shared = sum(payload_size(model.buffers[i].data) for i, graphs in by_graph.items() if len(graphs) > 1)
    if duplicate_bytes:
        print(f"  {duplicate_bytes:,} duplicate weight bytes stored separately.")
        print(f"  Equal weights on {', '.join(sorted(equal_ops))} include {cross_bytes:,} duplicate bytes across subgraphs.")
        print("  Use join on the individual exports to store byte-identical weights once.")
    if shared:
        print(f"  {shared:,} weight bytes are already shared across subgraphs.")
    if f32_ops:
        print(f"Float32 weights on {', '.join(sorted(f32_ops))}.")
        print("  Try half for storage" + ("" if has_cpu16(model) else " or int8 for CPU throughput") + " and verify with check.")


def _gpu_summary(report):
    print(f"LiteRT GPU placement {report['gpu_nodes']}/{report['total_nodes']} nodes on GPU, "
          f"{report['cpu_nodes']} on CPU.")
    operators = report["reported_unsupported_ops"]
    if operators:
        print(f"  LiteRT GPU delegate rejected {', '.join(operators)}.")
        print("  Compare time on cpu and gpu16 to measure the cost of fallback.")
    elif report["cpu_nodes"]:
        print("  Use a delegate report with per-operator details to identify the CPU operators.")


def _norm_ranges(matcher, sites, gi, stats, *, warn=False):
    for site in sites:
        square = site.square.outputs[0]
        label = f"{site.kind} graph {gi} {matcher.square_tag(site.square)}"
        value = stats.ranges.get(square) if stats is not None else None
        if value is None or square in stats.unread:
            print(f"  {label} square range unavailable.")
            continue
        print(f"  {label} max square {value.maximum:.7g}, {value.room:.2f} bits of room "
              f"(worst case {value.worst_case}).")
        if warn and value.room < 1:
            print(f"  Warning: {label} has less than 1 bit of float16 square room.")


def _hint_source(source):
    src = str(source.path)
    return "./" + src if src.startswith("-") else src


def _hint_destinations(base, *, unchecked=False):
    number = 0
    while True:
        number += 1
        stem = base if number == 1 else f"{base}-{number}"
        path = Path(stem + ".tflite")
        destinations = (path, unchecked_path(path)) if unchecked else (path,)
        if not any(p.exists() or p.is_symlink() for p in destinations):
            yield path


def _hint_signature(source, key):
    if len(source.signatures) == 1:
        return []
    return [f"--signature={key}"] if key.startswith("-") else ["--signature", key]


def _show_cuts(source):
    destinations = _hint_destinations("short", unchecked=True)
    seen = False
    for signature, lengths, axes, required in cut_commands(source):
        seen = True
        old, new = next(iter(lengths.items()))
        command = ["cut", _hint_source(source), next(destinations), f"{old}={new}"]
        command.extend(_hint_signature(source, signature.key))
        if required:
            flags = axis_labels(required)
            if any(label.startswith("-") for label in flags):
                command.extend(f"--axis={label}" for label in flags)
            else:
                command.extend(["--axis", *flags])
        labels = axis_labels(axes)
        print(f"cut can shorten {old} ({', '.join(labels)}): {tool_command(*command)}")
    if seen:
        print("  Change the second number to the length that you need. cut compares the answers of both forms.")


def _show_steps(source, ops):
    from . import kvstep, stream

    src = _hint_source(source)
    if ops["BATCH_MATMUL"] >= 2 and ops["SOFTMAX"]:
        try:
            match = kvstep.suggestion(source)
        except Exception:
            # An unsupported graph must not interrupt inspection.
            match = None
        if match:
            counts, rows = match
            labels = [f"{key} ({n} layer{'s' if n != 1 else ''})" for key, n in counts.items()]
            options = ["--rows"] if rows else []
            command = tool_command("kvstep", src, next(_hint_destinations("rows")), *options)
            print(f"kvstep can rewrite {', '.join(labels)}: {command}")

    destinations = _hint_destinations("pieces")
    for key, sig in source.signatures.items():
        try:
            match = stream.suggestion(source, sig)
        except Exception:
            continue
        if match:
            info, lookahead = match
            options = ["--chunk", info["chunk"], *_hint_signature(source, key)]
            if lookahead:
                options.append("--lookahead")
            command = tool_command("stream", src, next(destinations), *options)
            print(f"stream can split {key} ({info['input']}, {info['window']} frames, "
                  f"{info['samples_per_frame']:g} output samples per frame): {command}")


def look(args):
    source = Model(args.file)
    model = source.model
    print(f"{Path(args.file).name} {len(source.data):,} bytes, {len(model.subgraphs)} subgraph(s)")
    if has_cpu16(model):
        print(f"cpu16 metadata {PRECISION_KEY}={CPU16_VALUE.decode()}")
        if small_weights(model):
            print(f"WARNING: {NO_PAIR}.")
        if fused_attention(model):
            print(f"WARNING: {NO_FUSED}.")
    print_attention_advice(long_attentions(source, source.signatures))
    for key, signature in source.signatures.items():
        graph = model.subgraphs[signature.graph]
        print(f"Signature {key if signature.named else key + ' (unnamed)'}")
        for heading, mapping in (("Input", signature.inputs), ("Output", signature.outputs)):
            for label, index in mapping.items():
                print(f"  {heading} {_row(label, graph.tensors[index])}")
        passed = [label for label, index in signature.outputs.items() if index in signature.inputs.values()]
        if passed:
            print(f"  WARNING: output(s) {', '.join(passed)} are inputs of the model. CompiledModel of LiteRT 2.5.0 does not fill them, and "
                  "the graph can read zeros in their place. Export the model without them.")
        if getattr(args, "operators", False):
            for i, op in enumerate(graph.operators):
                inputs = ", ".join(str(int(j)) for j in items(op.inputs))
                outputs = ", ".join(f"{j} {shape(graph.tensors[j])}" for j in items(op.outputs))
                print(f"  {i} {op_name(model, op)} ({inputs}) -> {outputs}")
    ops = Counter(op_name(model, op) for graph in model.subgraphs for op in graph.operators)
    print(f"Operators {_operator_counts(ops)}")
    if ops["TRANSPOSE_CONV"]:
        part, total = multiply_adds(model)
        share = f"{part / total:.2%}" if total else "unknown share"
        print(f"TRANSPOSE_CONV {share} of multiply-adds at declared shapes, on ARM CPUs try deconv.")
    _weights(model)

    if len(source.signatures) == 1:
        signature = next(iter(source.signatures.values()))
        graph = model.subgraphs[signature.graph]
        fixed_inputs = {i for i in signature.inputs.values() if fixed(graph.tensors[i]) and
                        any(dim > 1 for dim in shape(graph.tensors[i]))}
        if fixed_inputs:
            users = {op_name(model, op) for op in graph.operators if set(items(op.inputs)) & fixed_inputs}
            print(f"One exported shape for fixed input(s) {', '.join(label for label, i in signature.inputs.items() if i in fixed_inputs)}.")
            if users:
                print(f"  Fixed inputs feed {', '.join(sorted(users))}.")
    else:
        print("Use time by signature to measure the cost of each input shape.")
    _show_cuts(source)
    _show_steps(source, ops)
    if (share := saving(source)) >= WORTH:
        command = tool_command("trim", _hint_source(source), next(_hint_destinations("trimmed")))
        print(f"trim can leave out {share:.1%} of the multiplications, for rows that nothing reads: {command}")

    rank3 = sum(len(list(rank3_sites(model, graph))) for graph in model.subgraphs)
    if rank3:
        print(f"Rank-3 runtime BATCH_MATMUL ×{rank3}.")
        print("  If your GPU leaves them to the CPU, try lift, then check and time.")

    _tell_split(model)

    scaled_sums = {}
    matchers = [Matcher(model, graph) for graph in model.subgraphs]
    entry_graphs = {signature.graph for signature in source.signatures.values()}
    longest = 0
    for gi, graph in enumerate(model.subgraphs):
        if gi in entry_graphs:
            parts, width = fusion_candidates(model, graph)
            longest = max(longest, width)
            if any(site.kind == "LayerNorm" for site in matchers[gi].norms()):
                parts.append("layernorm")
            if parts:
                print(f"Graph {gi} has possible transformer fusion sites.")
                print(f"  Try fuse --parts {','.join(parts)}, then use check and time on the target GPU.")
        for oi, op in constant_matmuls(model, graph):
            output = op.outputs[0]
            label = name(graph.tensors[output].name) or f"#{output}"
            print(f"Graph {gi} node {oi} BATCH_MATMUL {label} has a constant RHS and can fail with CPU FORCE_FP16. Use fc.")
        scaled_sums[gi] = {graph.operators[i].outputs[0] for i, _ in sum_means(model, graph)}
        if scaled_sums[gi]:
            print(f"Graph {gi} takes {len(scaled_sums[gi])} mean(s) as SUM times one over the count. "
                  "The sum can pass float16. Use mean.")

    if longest:
        src = source.path.absolute()
        dst = src.with_suffix(".blocked.tflite")
        number = 1
        while dst.exists() or dst.is_symlink():
            number += 1
            dst = src.with_suffix(f".blocked-{number}.tflite")
        command = tool_command("fuse", src, dst, "--parts", ATTENTION_BLOCKS)
        print(f"An attention sum over {longest} keys can be split. A GPU can lose accuracy there in 16-bit floats. "
              f"If check --backend gpu16 shows a difference, try {command}")

    evidence = set().union(*(_decoder_evidence(model, matcher.graph, matcher) for matcher in matchers))
    if evidence:
        print(f"Possible whole-sequence work before an indexed step on {', '.join(sorted(evidence))}.")
        print("  Profile successive decoder steps and export a step graph if the same frames are recomputed.")

    if gpu_available():
        try:
            # A crash in here must not end look.
            _gpu_summary(isolated(gpu_placement, source.path.resolve()))
        except (Error, RuntimeError, ValueError) as error:
            print(f"Run look on a device where LiteRT can compile the GPU graph ({_single_line(error)}).")
    else:
        print("Run look on the target GPU for LiteRT's delegation report.")

    if not args.inputs:
        print("Run look with --inputs to measure float16 overflow on CPU intermediates.")
        return 0
    cases = load_cases(args.inputs)
    selected = matched(source, cases)
    for key, pairs in selected.items():
        samples = [values for _, values in pairs]
        empty = [label for label, _, used, _ in masked_lengths(source, source.signatures[key], samples)
                 if not used]
        if empty:
            print(f"{key}: {', '.join(empty)} empty in all {len(samples)} cases. Try cutting to 1 and check the answers.")
    measured = trace(source, selected)
    overflowing = 0
    for gi, matcher in enumerate(matchers):
        graph = matcher.graph
        stats = measured.get(gi)
        sites = list(matcher.norms())
        for op, index in matcher.reciprocal_inputs(sites):
            output = op.outputs[0]
            label = name(graph.tensors[output].name) or f"#{output}"
            prefix = f"Graph {gi} {op_name(model, op)} {label}"
            value = stats.ranges.get(index) if stats is not None else None
            if value is None or index in stats.unread:
                print(f"  {prefix} minimum input unavailable.")
                continue
            if value.minimum == math.inf:
                print(f"  {prefix} has no finite input values.")
            else:
                warning = f" (below {MIN_ROOT_INPUT:g})" if value.minimum < MIN_ROOT_INPUT else ""
                print(f"  {prefix} minimum input {value.minimum:.7g}{warning}.")
        if stats is None:
            _norm_ranges(matcher, sites, gi, stats)
            continue
        print(f"CPU ranges for graph {gi} covered {len(stats.ranges)} float tensor(s).")
        _norm_ranges(matcher, sites, gi, stats)
        norm_repairs = {site.square.outputs[0] for site in sites}
        norm_repairs.update(op.outputs[0] for site in sites for op in site.reductions
                            if code(model.operatorCodes[op.opcodeIndex]) == OP.SUM)
        for i, value in stats.ranges.items():
            if value.maximum <= FP16_MAX and not value.nonfinite:
                continue
            overflowing += 1
            label = name(graph.tensors[i].name) or f"#{i}"
            op = matcher.producer.get(i)
            producer = op_name(model, op) if op is not None else "input or constant"
            print(f"  {label} from {producer} has max abs {value.maximum:.7g} and {value.nonfinite} non-finite value(s).")
            if i in scaled_sums[gi]:
                print("    Run mean to replace this scaled sum.")
            elif i in norm_repairs:
                print("    Run norm with these cases to scale this normalization.")
            else:
                print("    Use gpu32 and measure this tensor on the target GPU.")
        for i, bound in sorted(stats.reductions.items()):
            if bound > FP16_MAX:
                label = name(graph.tensors[i].name) or f"#{i}"
                print(f"  MEAN {label} has an absolute input sum as high as {bound:.7g}.")
                print("    Measure this reduction on the target GPU to check its accumulator precision.")
        if stats.unread:
            print(f"  Supply cases that materialize the {len(stats.unread)} unread float tensor(s).")
    unmeasured = sorted(set(range(len(model.subgraphs))) - measured.keys())
    if unmeasured:
        print(f"Supply cases or export inspectable signatures for unmeasured subgraphs {unmeasured}.")
    if not overflowing:
        print("The measured float tensors stayed finite and within float16 range.")
    return 0


def _source_signatures(argument):
    path, key = split_model_argument(argument)
    source = Model(path)
    if key is not None and key not in source.signatures:
        raise Error(f"Choose a signature in {path} from {', '.join(source.signatures)}")
    return source, [key] if key is not None else list(source.signatures)


def _padded_pairs(base, left_keys, candidate, right_keys):
    """Match fixed prefix forms with their smallest compatible reference."""
    def sizes(source, sig):
        graph = source.model.subgraphs[sig.graph]
        return {(port, key): (t.type, shape(t)) for port in ("inputs", "outputs")
                for key, i in getattr(sig, port).items() for t in [graph.tensors[i]] if fixed(t)}

    def contains(full, part):
        return (full.keys() == part.keys() and
                all(dtype == full[k][0] and len(dims) == len(full[k][1]) and
                    all(x <= y for x, y in zip(dims, full[k][1])) for k, (dtype, dims) in part.items()))

    pairs = []
    for key in right_keys:
        right = candidate.signatures[key]
        small = sizes(candidate, right)
        choices = []
        for label in left_keys:
            left = base.signatures[label]
            big = sizes(base, left)
            if (len(big) == len(left.inputs) + len(left.outputs) and
                    len(small) == len(right.inputs) + len(right.outputs) and contains(big, small)):
                choices.append((sum(math.prod(dims) for _, dims in big.values()), label != key, label))
        if not choices:
            raise Error(f"No fixed reference can hold {key}")
        choices.sort()
        if len(choices) > 1 and choices[0][:2] == choices[1][:2]:
            raise Error(f"Choose an explicit reference for {key}")
        pairs.append((choices[0][2], key))
    return pairs


def _pad_case(base, candidate, left, right, case):
    actual = input_values(candidate, right, case.values)
    graph = base.model.subgraphs[left.graph]
    expected = {}
    for key, value in actual.items():
        dims = shape(graph.tensors[left.inputs[key]])
        pad = [(0, a-b) for a,b in zip(dims, value.shape, strict=True)]
        expected[key] = np.pad(value, pad) if any(b for _, b in pad) else value
    return expected, actual


def _case_pair(base, candidate, left, right, case):
    actual = input_values(candidate, right, case.values, (left.key,))
    expected = input_values(base, left, case.values, (right.key,))
    if set(expected) != set(actual) or any(
        expected[k].shape != actual[k].shape or expected[k].dtype != actual[k].dtype
        or not _same_input(expected[k], actual[k]) for k in expected
    ):
        raise Error("Supply identical input arrays with matching names to both models")
    return expected, actual


def _same_input(reference, candidate):
    if reference is candidate:
        return True
    # Compare even the bit patterns of floating-point values, including NaNs and signed zeros.
    if reference.dtype.kind == "O":
        return reference.tolist() == candidate.tolist()
    return memoryview(reference.reshape(-1)).cast("B") == memoryview(candidate.reshape(-1)).cast("B")


_SIMULATED = "Checking in simulated 16-bit floats. Check the new files on the device they are for."


def _half_notice(simulated=False):
    if simulated or not native():
        print("Simulating cpu16 rounding at operator boundaries. Float32 kernels can miss errors "
              "from ARM fusion and accumulation. Check accuracy and speed on the target device.")


def longer_outputs(base, left, expected, actual, full, short, *, allow_longer=False):
    """Check complete output shapes before taking any prefixes."""
    changes = {left.inputs[k]: a.shape for k, a in actual.items() if a.shape != expected[k].shape}
    if not changes:
        return set()
    try:
        work = Cutter(base.model, left.graph, preview=True)
        work.run(changes)
    except Error:
        # A width alone cannot predict a derived length for an unsupported op.
        lengths = {x for k, a in actual.items() for x, y in zip(expected[k].shape, a.shape) if x > y}
        dependent = set(changes)
        for op in base.model.subgraphs[left.graph].operators:
            if dependent.intersection(items(op.inputs)):
                dependent.update(items(op.outputs))
        return {k for k, a in full.items() if a.ndim != short[k].ndim or
                not allow_longer and left.outputs[k] in dependent and
                any(x == y and x in lengths for x, y in zip(a.shape, short[k].shape))}
    stale = set()
    for k, a in full.items():
        i = left.outputs[k]
        wanted = work.new[i]
        optional = False
        if wanted == a.shape and i in work.mask_shapes:
            wanted, optional = work.mask_shapes[i]
        got = short[k].shape
        if got == wanted or optional and got == a.shape:
            continue
        if allow_longer and len(got) == len(wanted) == a.ndim and all(
                y in (x, w) for x, y, w in zip(a.shape, got, wanted)):
            continue
        stale.add(k)
    return stale


@weight_session()
def check(args, *, references=None, cases=None):
    tap = getattr(args, "tap", False) or getattr(args, "tap_all", False)
    if tap:
        if args.backend.startswith("gpu"):
            raise Error("--tap runs on the host CPU. Choose cpu or cpu16")
        args.backend = "cpu16"
    base, left_keys = _source_signatures(args.base)
    candidate, right_keys = _source_signatures(args.fast)
    if args.backend == "gpu16":
        print_attention_advice(long_attentions(candidate, right_keys))
    if args.backend == "cpu" and has_cpu16(candidate.model):
        if native():
            print(f"{Path(args.fast).name} is marked for 16-bit floats, which this CPU uses. Checking as with --backend cpu16.")
            args.backend = "cpu16"
        else:
            print("This CPU ignores the cpu16 mark and computes in 32-bit floats. "
                  "Also run check --backend cpu16, which simulates 16-bit floats.")
    if args.backend == "cpu16":
        _half_notice(tap and small_weights(candidate.model))
        if small_weights(candidate.model):
            print(f"WARNING: {NO_PAIR}. One right result here proves nothing.")
        if fused_attention(candidate.model):
            # A later LiteRT may open it, so an ARM CPU tries.
            if not native():
                raise Error(f"{NO_FUSED}. Use the file from before fuse")
            print(f"WARNING: {NO_FUSED}.")
    base = execution_model(base, args.backend)
    candidate = execution_model(candidate, args.backend, candidate=True)
    pad = getattr(args, "zero_pad", False)
    if pad:
        if not args.inputs or tap:
            raise Error("--zero-pad needs real candidate inputs and cannot be combined with --tap")
        pairs = _padded_pairs(base, left_keys, candidate, right_keys)
    elif set(left_keys) == set(right_keys):
        pairs = [(key, key) for key in left_keys]
    elif len(left_keys) == 1:
        pairs = [(left_keys[0], key) for key in right_keys]
    elif len(right_keys) == 1:
        pairs = [(key, right_keys[0]) for key in left_keys]
    else:
        raise Error("Use models with matching signature names or select FILE:signature on each side")
    if cases is None:
        cases = load_cases(args.inputs) if args.inputs else []
    if not cases:
        print("Random inputs. Real ones (--inputs) tell more, above all after int8.")
    energy = defaultdict(lambda: [0., 0., 0])
    coverage = set()
    problems = defaultdict(list)
    norm_graphs = set()
    for gi in {candidate.signatures[key].graph for key in right_keys}:
        matcher = Matcher(candidate.model, candidate.model.subgraphs[gi])
        if any(matcher.was_scaled(site) for site in matcher.norms()):
            norm_graphs.add(gi)
    range_cases = defaultdict(dict)
    # In 16-bit floats, right answers measured 37 to 55 dB on a GPU and wrong ones less than 20.
    limit = args.min_db if args.min_db is not None else 30 if args.backend.endswith("16") else 60
    gate = Gate(limit)
    dual = args.backend == "cpu" and small_weights(base.model)
    compiled = compile_model(candidate.path, args.backend) if args.backend != "cpu" and not tap else None
    for left_key, right_key in pairs:
        left, right = base.signatures[left_key], candidate.signatures[right_key]
        if not left.outputs or set(left.outputs) != set(right.outputs) or set(left.inputs) != set(right.inputs):
            raise Error("Supply models whose selected signatures have matching input and output names "
                        f"({left_key}/{right_key})")
        runners = None
        pair_cases = cases or [Case(Path(f"random inputs {seed + 1}"), random_values(base, left, seed=seed))
                               for seed in range(2)]
        for index, case in enumerate(pair_cases):
            selectors = case_selectors(case, base.signatures.keys() | candidate.signatures.keys()) if cases else set()
            if references is not None:
                if (left_key, case.path) not in references:
                    continue
            elif (selectors and not selectors & {left_key, right_key}
                  and not set(left.inputs) <= case.values.keys()):
                continue
            if pad and selectors and right_key not in selectors:
                continue
            try:
                pair = _pad_case if pad else _case_pair
                expected, actual = pair(base, candidate, left, right, case)
            except Error as error:
                # In a one-to-many comparison only the many side selects a
                # particular pair. Never drop an explicitly selected case.
                selected = right_key if pad or len(right_keys) > 1 else left_key
                if references is not None or selected in selectors:
                    raise Error(f"Supply a matching case for {case.path}, signature {selected} ({error})") from error
                problems[left_key, right_key].append(str(error))
                continue
            if tap:
                from .tap import compare
                runners = True
                base_answers, answers = compare(base, left, expected, candidate, right, actual,
                                                f"{right_key}/{case.path.name}", verbose=getattr(args, "tap_all", False))
            elif runners is None:
                optimized = (CpuRunner(candidate, right, reference=dual) if compiled is None
                             else CompiledRunner(candidate, right, args.backend, compiled))
                if isinstance(optimized, CompiledRunner) and optimized.delegation is not None:
                    _gpu_summary(optimized.delegation)
                runners = (CpuRunner(base, left, reference=True) if references is None else None), optimized
                if dual:
                    old_fast, new_fast = CpuRunner(base, left), CpuRunner(candidate, right)
            if not tap:
                reference, optimized = runners
                if isinstance(optimized, CompiledRunner):
                    optimized.prepare(actual)
                base_answers = reference.call(expected) if references is None else references[left_key, case.path]
                answers = optimized.call(actual)
            if pad:
                stale = longer_outputs(base, left, expected, actual, base_answers, answers,
                                       allow_longer=getattr(args, "allow_longer_outputs", False))
                if stale:
                    print(f"FAIL {left_key}/{right_key} unchanged output length for {', '.join(sorted(stale))}. "
                          "Use --allow-longer-outputs only if intentional.")
                    return 1
            extra = (old_fast.call(expected), new_fast.call(actual)) if dual else None
            if pad:
                crop = {k: tuple(map(slice, v.shape)) for k, v in answers.items()}
                base_answers = {k: a[crop[k]] for k, a in base_answers.items()}
                if extra:
                    extra = {k: a[crop[k]] for k, a in extra[0].items()}, extra[1]
            metrics = gate.compare(left, case.path, base_answers, answers, fast=extra)
            coverage.add(index)
            if right.graph in norm_graphs:
                range_cases[right_key][index] = (case, actual)
            for label, truth in base_answers.items():
                db, difference, base_bad, fast_bad, share = metrics[label][:5]
                if getattr(args, "energy", False) and truth.dtype.kind == "f":
                    signal, error = output_energy(truth, answers[label])
                    for key in (right_key, None):
                        totals = energy[key]
                        totals[0] += signal
                        totals[1] += error
                        totals[2] += 1
                if getattr(args, "padding_bias", None):
                    bias = actual.get(args.padding_bias)
                    if bias is None or bias.ndim < 1 or bias.size != bias.shape[-1]:
                        raise Error("--padding-bias needs an input with one value per sequence entry")
                    keep = bias.reshape(-1) == 0
                    if truth.ndim < 2 or truth.shape[-2] != keep.size or not keep.any():
                        raise Error("Supply nonempty bias matching the penultimate output dimension")
                    live = output_metrics(truth[..., keep, :], answers[label][..., keep, :])
                    print(f"{case.path.name} {label} {keep.sum()} unmasked entries {live[0]:.2f} dB")
                failure = fast_failure(metrics[label], limit)
                good = db >= limit and not failure
                argmax = "n/a" if share is None else f"{share:.2%}"
                print(f"{left_key}/{right_key} {case.path.name} {label}  {db:.2f} dB  "
                      f"max_abs={difference:.7g}  nonfinite={base_bad}/{fast_bad}  argmax={argmax}  "
                      f"{'PASS' if good else 'FAIL'}" + (f" — {failure}" if failure else ""))
        if runners is None and references is None:
            detail = problems[left_key, right_key]
            first = f" ({detail[0]})" if detail else ""
            if not cases or len(pairs) == 1 or not getattr(args, "unmeasured", False):
                raise Error(f"Supply a matching case for {left_key}/{right_key}{first}")
            print(f"{left_key}/{right_key} not checked (no matching case){first}")
    if not coverage and not cases:
        raise Error("Choose signatures with matching input and output names")
    if len(coverage) < len(cases):
        label = ", ".join(case.path.name for index, case in enumerate(cases) if index not in coverage)
        raise Error(f"Supply matching model inputs for {label}")
    measured = trace(candidate, {key: selected.values() for key, selected in range_cases.items()})
    for gi, stats in sorted(measured.items()):
        print(f"CPU normalization ranges for the candidate on the supplied cases in graph {gi}")
        matcher = Matcher(candidate.model, candidate.model.subgraphs[gi])
        _norm_ranges(matcher, matcher.norms(), gi, stats, warn=True)
    for key, (signal, error, count) in energy.items():
        score = energy_db(signal, error)
        print(f"{key or 'All signatures'} pooled {count} float outputs: {score:.2f} dB "
              f"(signal={signal:.8g}, error={error:.8g})")
    if gate.passed:
        print(f"All compared outputs met the {limit:g} dB threshold.")
        return 0
    if gate.fast_failure and not gate.failures:
        print("At least one output missed its fast kernel threshold.")
        return 1
    print(f"At least one output missed the {limit:g} dB threshold.")
    return 1


def _timing_report(path, data):
    with staging(path) as temporary:
        temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if json.loads(temporary.read_text(encoding="utf-8")) != data:
            raise Error("Retry the timing run because its round report did not verify")


def _timing_graphs(argument, source, keys, cases, covered, backend, compiled):
    graphs = []
    for key in keys:
        signature = source.signatures[key]
        usable = []
        for i, case in enumerate(cases):
            selectors = case_selectors(case, source.signatures)
            if selectors and key not in selectors and not signature.inputs.keys() <= case.values.keys():
                continue
            try:
                values = input_values(source, signature, case.values)
            except Error as error:
                if key in selectors:
                    raise Error(f"Supply a matching case for {case.path}, signature {key} ({error})") from error
                continue
            usable.append((str(case.path), values))
            covered.add(i)
        if not cases:
            usable.append(("random inputs", random_values(source, signature)))
        if not usable:
            raise Error(f"Supply matching timing inputs for {argument} signature {key}")
        runner = CompiledRunner(source, signature, backend, compiled, timing=True)
        runner.prepare(usable[0][1])
        row = {"file": str(source.path), "signature": key, "samples_ms": [], "cases": []}
        if runner.delegation is not None:
            row["delegation"] = runner.delegation
        graphs.append((runner, usable, row))
    return graphs


def _time_round(graphs, round_index):
    start = round_index % len(graphs)
    for runner, usable, row in graphs[start:] + graphs[:start]:
        label, values = usable[round_index % len(usable)]
        runner.prepare(values)
        before = perf_counter()
        runner.call(values)
        elapsed = (perf_counter() - before) * 1000
        samples = row["samples_ms"]
        samples.append(elapsed)
        row["cases"].append(label)
        row.update(median_ms=statistics.median(samples), min_ms=min(samples),
                   first_ms=samples[0], last_ms=samples[-1])


# XNNPACK packs the 16-bit copies of the weights, which the cache does not know, and ends the process.
NO_CACHE = ("An ARM CPU can not compute in 16-bit floats with a weight cache (xnnpack_weight_cache_path): "
            "LiteRT 2.5.0 then ends the whole app")


def _share_run(path, keys, inputs, backend, rounds, shared, threads=THREADS):
    """Time LiteRT compilation and measure peak RSS for one file and mode."""
    import resource

    cases = load_cases(inputs)
    source = Model(path)
    covered = set()
    with tempfile.TemporaryDirectory(prefix="timing-") as directory:
        cache = Path(directory) / "weights.cache"
        start = perf_counter()
        compiled = compile_model(path, backend, share=shared, cache_path=cache, threads=threads)
        load_ms = (perf_counter() - start) * 1000
        graphs = _timing_graphs(path, source, keys, cases, covered, backend, compiled)
        for i in range(rounds):
            _time_round(graphs, i)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_mib = peak / (1024 ** 2 if sys.platform == "darwin" else 1024)
        if sys.platform.startswith("linux"):
            # ru_maxrss can include the parent's footprint before exec.
            # VmHWM belongs to the current process image and is in KiB.
            for line in Path("/proc/self/status").read_text().splitlines():
                if line.startswith("VmHWM:"):
                    peak_mib = int(line.split()[1]) / 1024
                    break
        rows = []
        for _, _, row in graphs:
            row.update(shared=shared, load_ms=load_ms, peak_rss_mib=peak_mib)
            rows.append(row)
        return rows, covered


def _compare_sharing(args, specifications, cases, output):
    inputs = [case.path.absolute() for case in cases]
    report = dict(backend=args.backend, threads=args.threads, rounds=args.rounds, rows=[])
    covered = set()
    for _, source, _ in specifications:
        if native() and (args.backend == "cpu16" or args.backend == "cpu" and has_cpu16(source.model)):
            raise Error(f"{source.path.name}: {NO_CACHE}. Leave out --share")
    for _, source, keys in specifications:
        runs = []
        for shared in (False, True):
            rows, hits = isolated(_share_run, source.path.absolute(), keys, inputs,
                                  args.backend, args.rounds, shared, args.threads)
            covered.update(hits)
            runs.append(rows)
            report["rows"].extend(rows)
        option = "GPU constant sharing" if args.backend.startswith("gpu") else "an XNNPACK packed-weight cache"
        print(f"{source.path.name}  without / with {option}")
        for field, label, unit in (("load_ms", "LiteRT load", "ms"), ("peak_rss_mib", "peak RSS", "MiB")):
            print(f"  {label} {runs[0][0][field]:.2f} / {runs[1][0][field]:.2f} {unit}")
        for plain, shared in zip(*runs, strict=True):
            print(f"  {plain['signature']}  median {plain['median_ms']:.3f} / {shared['median_ms']:.3f} ms")
    if len(covered) != len(cases):
        raise Error("Supply timing cases that match at least one requested signature")
    _timing_report(output, report)
    print(f"The times of all {args.rounds} rounds are in {output}.")
    return 0


def time_models(args):
    cases = load_cases(args.inputs) if args.inputs else []
    graphs = []
    covered = set()
    destinations = [case.path for case in cases]
    output = Path(args.output) if args.output else Path(
        f"faster_tflite-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.json"
    )
    specifications = [(argument, *_source_signatures(argument)) for argument in args.files]
    destinations.extend(source.path for _, source, _ in specifications)
    ensure_destination(output, destinations)
    if args.share:
        return _compare_sharing(args, specifications, cases, output)
    for argument, source, keys in specifications:
        compiled = compile_model(source.path, args.backend, threads=args.threads)
        graphs.extend(_timing_graphs(argument, source, keys, cases, covered, args.backend, compiled))
    if len(covered) != len(cases):
        raise Error("Supply timing cases that match at least one requested signature")

    report = {"backend": args.backend, "threads": args.threads, "rounds": 0, "rows": [row for _, _, row in graphs]}
    with tempfile.TemporaryDirectory(prefix=".timing-", dir=output.parent) as directory:
        previous = None
        try:
            for round_index in range(args.rounds):
                _time_round(graphs, round_index)
                report["rounds"] = round_index + 1
                saved = Path(directory) / f"{round_index}.json"
                _timing_report(saved, report)
                if previous is not None:
                    previous.unlink()
                previous = saved
        finally:
            saved = max(Path(directory).glob("[0-9]*.json"), key=lambda path: int(path.stem), default=None)
            if saved is not None:
                publish(saved, output)
    for _, _, row in graphs:
        print(f"{Path(row['file']).name}:{row['signature']}  median {row['median_ms']:.3f} ms  "
              f"min {row['min_ms']:.3f} ms  first {row['first_ms']:.3f} ms  last {row['last_ms']:.3f} ms")
        if "delegation" in row:
            _gpu_summary(row["delegation"])
    print(f"The times of all {args.rounds} rounds are in {output}.")
    return 0


def _weight_command(args):
    requested = [label for value in args.ops for label in value.split(",")] if getattr(args, "ops", None) else None
    if getattr(args, "inputs", None):
        from .sensitivity import calibrated
        floor = args.min_db if args.min_db is not None else 30
        train, held = split_cases(args.inputs)
        result = calibrated(args.src, args.dst, requested, train, floor, held=held)
    else:
        if getattr(args, "min_db", None) is not None:
            raise Error("Supply --inputs to calibrate --min-db")
        result = convert_weights(args.src, args.dst, args.command, requested)
    if result.get("far"):
        print("On random numbers, some answers differ by more than about 3 %. Compare both files on your inputs, "
              "or let --inputs choose the operators.")
    if requested and "DEPTHWISE_CONV_2D" in requested:
        print("XNNPACK does not run DEPTHWISE_CONV_2D with 8-bit weights and float inputs.")
    print(f"{_operator_counts(result['operators'])} converted to {'FLOAT16' if args.command == 'half' else 'INT8'}.")
    print(f"Wrote and verified {Path(args.dst).name} ({result['bytes']:,} bytes).")
    print("Run check on representative inputs and time on the target device.")
    return 0


@weight_session()
def _cpu16_command(args):
    cases = load_cases(args.inputs) if args.inputs else []
    undecided = []
    with staging(args.dst, [args.src, *(c.path for c in cases)], undecided=undecided) as temporary:
        source = Model(args.src)
        if small_weights(source.model):
            raise Error(f"{NO_PAIR}. Run cpu16 on a file without 8-bit weights")
        if fused_attention(source.model):
            raise Error(f"{NO_FUSED}. Run cpu16 on the file from before fuse")
        if len(source.signatures) > 1:
            print(f"Without a weight cache each open form holds a copy of the weights "
                  f"({len(source.signatures)} forms × weights if all are open).")
        references = {}
        if cases:
            protect(source, matched(source, cases), args.unmeasured, references=references)
        output = mark_cpu16(source, temporary)
        if args.inputs:
            result = check(argparse.Namespace(base=args.src, fast=str(temporary), backend="cpu16",
                                              inputs=args.inputs, min_db=args.min_db, unmeasured=args.unmeasured),
                           references=references, cases=cases)
            if result:
                raise Error("The cpu16 check failed. Nothing written")
        else:
            from .half_cpu import runner
            _half_notice()
            base = Model(args.src)
            for key, sig in base.signatures.items():
                graph = base.model.subgraphs[sig.graph]
                if not graph.operators and not sig.inputs:
                    verify(base, output, mapping={key: key}, command="cpu16")
                    continue
                right = output.signatures[key]
                fast = CpuRunner(output, right) if native() else runner(output, right)
                if not random_gate(base, sig, fast.call, args.min_db, "cpu16", half=True):
                    undecided.append(key)
                del fast
    written = unchecked_path(args.dst) if undecided else Path(args.dst)
    print(f"Wrote {written.name} ({len(output.data):,} bytes) and verified the mark "
          f"{PRECISION_KEY}={CPU16_VALUE.decode()}.")
    print(f"{NO_CACHE}.")
    if undecided:
        print(f"Random inputs were inconclusive for {', '.join(undecided)}, so check real cases with --inputs.")
        return 1
    return 0


def _fit16_command(args):
    from .fit16 import HALF_FALLBACK, fit16
    if args.allow_linked_difference or args.links or args.out_dir or args.inputs_dir or args.print_scales or len(args.files) != 2:
        from .pipeline import pipeline
        if args.unmeasured:
            raise Error("Use --unmeasured with one file")
        if not (args.out_dir and args.inputs_dir) or args.inputs or (len(args.files) > 1 and not args.links):
            raise Error("Use fit16 OLD NEW --inputs CASES for one file. For a pipeline use "
                        "--out-dir and --inputs-dir, plus --links for multiple files")
        links = json.loads(args.links.read_text()) if args.links else []
        print(_SIMULATED)
        pipeline(args.files, links, args.out_dir, args.inputs_dir, margin=args.margin,
                 print_scales=args.print_scales, check_inputs=args.check_inputs,
                 allowed=args.allow_linked_difference)
        return 0
    args.src, args.dst = args.files
    if not args.inputs:
        raise Error("Supply --inputs for fit16")
    cases, held = split_cases(args.inputs, args.check_inputs)
    result = fit16(args.src, args.dst, cases, args.margin, check_cases=held, unmeasured=args.unmeasured)
    if result["unmeasured"]:
        print(f"Signature(s) {', '.join(result['unmeasured'])} had no cases, so their ranges were not repaired.")
    for line in result["trouble"] + result["masks"]:
        print(line)
    if result["masks"]:
        print("Softmax mask changes are approximate. Include fractional and overlapping masks "
              "in --check-inputs if your app uses them.")
    if result["reused"]:
        print(f"Reused scales for {result['reused']} matching graph(s).")
    print(f"Rewrote {result['constants']} constants and added {result['added']} MUL operators.")
    print(f"Largest magnitude {result['before']:.7g} -> {result['after']:.7g}. "
          f"CPU float32 minimum {result['db']:.2f} dB. Solved in {result['seconds']:.3f} s.")
    if "held" in result:
        print(f"On the held cases, the lowest output reached {result['held']:.2f} dB in simulated 16-bit floats.")
    print(f"Calibration outputs reached {result['half']:.2f} dB in simulated 16-bit floats.")
    if not result["arm"]:
        print(f"{HALF_FALLBACK}" + ("" if small_weights(Model(args.dst).model) else
              " For an ARM CPU, run cpu16 on the new file with --inputs. It tries to repair that."))
    print("Run check with real inputs and the backend of your app, such as --backend gpu16.")
    print(f"Wrote {args.dst} ({result['bytes']:,} bytes).")
    return 0


def _norm_command(args):
    cases, held = split_cases(args.inputs, args.check_inputs)
    result = normalize(args.src, args.dst, cases, args.margin, args.prefer_overflow, check_cases=held)
    for row in result["norms"]:
        before, after = row["before"], row["after"]
        print(f"{row['kind']} graph {row['graph']} {row['tensor']}  scale=2^{row['exponent']}  "
              f"max square {before.maximum:.7g} to {after.maximum:.7g}  "
              f"room {before.room:.2f} to {after.room:.2f} bits (worst case {after.worst_case})  "
              f"using {row['method']}")
        print(f"  Minimum root input {row['root_before']:.7g} to {row['root_after']:.7g}.")
        if row["root_after"] <= MIN_ROOT_INPUT:
            print(f"  Warning: kept the overflow margin with a root input at or below {MIN_ROOT_INPUT:g}.")
    print(f"Wrote and verified {Path(args.dst).name} ({result['bytes']:,} bytes).")
    return 0


def _join_command(args):
    result = join(args.dst, args.files)
    print(f"Signatures {', '.join(result['signatures'])}.")
    print(f"Shared {result['shared_bytes']:,} of {result['payload_bytes_before']:,} constant payload bytes.")
    if result["cross_graph_weight_bytes"]:
        print(f"  {result['cross_graph_weight_bytes']:,} weight bytes shared across exports on "
              f"{', '.join(result['shared_weight_operators'])}.")
    else:
        print("No byte-identical weight buffers were found across exports.")
        print("  Compare export layouts because a transpose or dtype change can change the stored bytes.")
    if result["metadata_conflicts"]:
        print(f"Kept the first available value for conflicting metadata {', '.join(result['metadata_conflicts'])}.")
    print(f"Wrote and verified {Path(args.dst).name} ({result['bytes']:,} bytes).")
    print("Use check on each signature with representative inputs.")
    return 0


def _lift_command(args):
    result = lift(args.src, args.dst)
    print(f"Lifted {result['lifted']} BATCH_MATMUL operator(s) from rank 3 to rank 4.")
    print(f"Wrote and verified {Path(args.dst).name} ({result['bytes']:,} bytes).")
    print("Run check and time on the target GPU.")
    return 0


def _tell_split(model):
    affected = [dims for graph in model.subgraphs for _, dims in split_sites(model, graph)]
    if affected:
        shapes = ", ".join(f"{list(lhs)} × {list(rhs)} → {list(out)}" for lhs, rhs, out in dict.fromkeys(affected))
        print(f"Batched runtime BATCH_MATMUL ×{len(affected)} ({shapes}) can give wrong answers on Apple GPUs. Use split.")


def _split_command(args):
    result = split(args.src, args.dst)
    print(f"Split {result['split']} BATCH_MATMUL operator(s) along the output columns.")
    print(f"Wrote and verified {Path(args.dst).name} ({result['bytes']:,} bytes).")
    return 0


def _trim_command(args):
    cases = load_cases(args.inputs) if args.inputs else []
    try:
        message, rows, size = trim(args.src, args.dst, signature=args.signature, cases=cases, minimum=args.min_db)
    except ComparisonFailed as error:
        print(f"{error}.", file=sys.stderr)
        return 1
    if not message:
        raise Error("No operator can work on fewer rows. All rows are needed or the selection cannot move safely. Nothing written")
    print(message)
    for row in rows:
        print(row)
    print(f"Wrote and verified {Path(args.dst).name} ({size:,} bytes).")
    return 0


def _layout_command(args):
    from .layout import layout
    cases = load_cases(args.inputs) if args.inputs else []
    try:
        count, rows, size = layout(args.src, args.dst, signature=args.signature, cases=cases, minimum=args.min_db)
    except ComparisonFailed as error:
        print(f"{error}.", file=sys.stderr)
        return 1
    if not count:
        raise Error("Keep the source because no TRANSPOSE pair can go")
    print(f"Replaced {count} inverse transposes.")
    for row in rows:
        print(row)
    print(f"Wrote and verified {Path(args.dst).name} ({size:,} bytes).")
    return 0


def _deconv_command(args):
    cases = load_cases(args.inputs) if args.inputs else []
    try:
        changed, skipped, rows, size = deconv(args.src, args.dst, force=args.all, cases=cases, minimum=args.min_db)
    except ComparisonFailed as error:
        print(f"{error}.", file=sys.stderr)
        return 1
    for label in skipped:
        print(f"Left {label}.")
    if not changed:
        raise Error("No TRANSPOSE_CONV here can be rewritten. Nothing written")
    for label in changed:
        print(f"Rewrote {label}.")
    for row in rows:
        print(row)
    print(f"Wrote and verified {Path(args.dst).name} ({size:,} bytes).")
    return 0


def _fc_command(args):
    result = fully_connect(args.src, args.dst)
    print(f"Replaced {result['matmuls']} constant-RHS BATCH_MATMUL operator(s) with "
          f"{result['dense']} FULLY_CONNECTED operator(s).")
    print(f"Wrote and verified {Path(args.dst).name} ({result['bytes']:,} bytes).")
    return 0


def _mean_command(args):
    result = mean(args.src, args.dst)
    print(f"Replaced {result['means']} scaled SUM operator(s) with MEAN operators.")
    print(f"Wrote and verified {Path(args.dst).name} ({result['bytes']:,} bytes).")
    return 0


def _parse_axes(values):
    axes = {}
    for value in values or ():
        label, axis = value.rsplit(":", 1)
        axes.setdefault(label, []).append(int(axis))
    return axes or None


def _length_pairs(pairs):
    lengths = {}
    try:
        for a, b in pairs:
            if isinstance(b, (float, bool)) or int(a) in lengths:
                raise ValueError
            lengths[int(a)] = int(b)
    except (ValueError, TypeError) as error:
        raise Error("Write each length once as OLD=NEW using whole numbers") from error
    if not lengths:
        raise Error("Supply at least one OLD=NEW length")
    return lengths


def _form_specs(args):
    """{name of the new form: (signature, lengths)}, the prefix of these names, and new names for forms that stay.

    A single cut has no name of its own, because it takes the place of its signature.
    """
    if not args.forms:
        if not any("," in value for value in args.length):
            return {None: (args.signature, _length_pairs(value.split("=") for value in args.length))}, None, {}
        # As auto does: a file of one signature gets the lengths as names, and other files keep their names.
        old, _, values = args.length[0].partition("=")
        lengths = [_length_pairs([(old, value)]) for value in values.split(",")]
        if len(args.length) > 1 or len({*map(str, lengths)}) < len(lengths):
            raise Error("Give several new lengths for one old length, such as 256=128,64. Use --forms for other combinations")
        signatures = Model(args.src).signatures
        if args.signature is None and len(signatures) > 1:
            raise Error(f"Choose --signature from {', '.join(signatures)}")
        key = args.signature or next(iter(signatures))
        prefix = "" if len(signatures) == 1 else f"{key}-{int(old)}-"
        return ({f"{prefix}{new}": (key, pair) for pair in lengths for new in pair.values()}, prefix,
                {} if prefix or key.isdecimal() else {key: str(int(old))})
    if args.length:
        raise Error("Choose OLD=NEW lengths or --forms")

    def unique(pairs):
        mapping = dict(pairs)
        if len(mapping) != len(pairs):
            raise Error("Use unique form names and length keys in --forms")
        return mapping

    raw = json.loads(args.forms.read_text(), object_pairs_hook=unique)
    if not isinstance(raw, dict) or not raw:
        raise Error("Supply a JSON object of named forms")
    source = Model(args.src)
    default = args.signature
    if default is None and len(source.signatures) == 1:
        default = next(iter(source.signatures))
    forms = {}
    for label, spec in raw.items():
        key = default
        if isinstance(spec, list) and len(spec) == 2:
            key, spec = spec
        elif isinstance(spec, dict) and "lengths" in spec:
            key, spec = spec.get("signature", default), spec["lengths"]
        if not isinstance(spec, dict) or not isinstance(key, str) or key not in source.signatures:
            raise Error(f"Choose an existing signature and a length mapping for form {label!r}")
        forms[label] = key, _length_pairs(spec.items())
    return forms, None, {}


def _cut_command(args):
    try:
        axes = _parse_axes(args.axis)
    except ValueError as error:
        raise Error("Write an axis as INPUT:AXIS") from error
    dst = Path(args.dst)
    unchecked, failed = unchecked_path(dst), dst.with_name(f"{dst.stem}.failed{dst.suffix}")
    ensure_destination(dst, [args.src])
    cases = load_cases(args.inputs) if args.inputs else None
    specs, prefix, renamed = _form_specs(args)
    several = None not in specs
    source = Model(args.src)
    selected = matched(source, cases) if cases else {}
    undecided = []
    with mask_outputs(*args.mask_output), tempfile.TemporaryDirectory(prefix=".cut-", dir=dst.parent) as directory:
        candidate = Path(directory) / "short.tflite"
        if several:
            notes = set()
            size, plans = write_forms(args.src, candidate, specs, axes, cases=cases or (), undecided=undecided, notes=notes)
            for note in sorted(notes):
                print(f"  {note}")
            small = Model(candidate)
        limits, mismatch = {}, False
        for target, (key, lengths) in specs.items():
            old, new = next(iter(lengths.items()))
            if several:
                plan = plans[target]
                print(f"Added {target} from {key} with lengths {lengths}.")
            else:
                result = cut(source, candidate, old, new, key, axes, cases=cases or (), undecided=undecided,
                             lengths=lengths if len(lengths) > 1 else None)
                plan = result.get("plan", CutPlan(lengths, axes))
                size, key = result["bytes"], result["signature"]
                small = Model(candidate)
                change = ", ".join(f"from {a} to {b}" for a, b in lengths.items())
                print(f"Cut signature {key} {change}: {result['operands']} shape operand(s), {result['tables']} table(s).")
                for label, dims in [*result["inputs"].items(), *result["outputs"].items()]:
                    print(f"  {label} {list(dims)}")
                if result["notes"]:
                    print("Where the length matters, if the answers should differ:")
                for note in result["notes"]:
                    print(f"  {note}")
            before, after = source.signatures[key].outputs, small.signatures[target or key]
            shapes = {label: (shape(source.model.subgraphs[source.signatures[key].graph].tensors[i]),
                              shape(small.model.subgraphs[after.graph].tensors[after.outputs[label]])) for label, i in before.items()}
            whole = [f"{label} {list(a)}" for label, (a, b) in shapes.items() if a == b]
            if len(whole) < len(shapes) and whole:
                print(f"These outputs keep their full shape: {', '.join(whole)}. Cut them in your app if the next step expects the new length.")
            samples, _ = form_cases(source.signatures[key], selected, new, len(specs) > 1, old)
            if samples:
                rows = compare_cut(source, small, samples, key, target=target, primary=old, linked=plan.linked)
                good = limit_on_cases(source, small, key, old, new, plan.axes, samples, rows, args.min_db,
                                      target=target, lengths=plan.lengths, linked=plan.linked)
                mismatch |= not good
            else:
                if cases:
                    print(f"No supplied inputs fit {target}. Checking on random inputs.")
                rows, good = compare_on_random_inputs(source, small, key, old, plan.axes,
                                                      (new, max(1, new * 3 // 4)), args.min_db,
                                                      target=target, lengths=plan.lengths, linked=plan.linked)
            for case, label, metrics in rows:
                db, difference, source_bad = metrics[:3]
                if source_bad:
                    print(f"{case}  {label}  inconclusive because the source returned non-finite values.")
                    continue
                failure = fast_failure(metrics, args.min_db)
                status = "PASS" if db >= args.min_db and not failure else "FAIL"
                print(f"{case}  {label}  {db:.2f} dB  max_abs={difference:.7g}  {status}" +
                      (f" — {failure}" if failure else ""))
            if good and good < new:
                reason = "the answers differ or the model does not run" if samples else "the answers to the random inputs differ"
                if samples and plan.linked:
                    reason = "the answers differ, or not all of them could be compared"
                print(f"USE IT UP TO {good} REAL ENTRIES. At {good + 1}, {reason}.")
            limits[target or key] = good
        passed = all(limits.values()) and not undecided
        if passed:
            if not several:
                specs = {key: (key, lengths)}
            selected_forms, kept = finish_forms(small, Path(directory) / "selected.tflite", specs, limits, prefix, renamed)
            if selected_forms:
                small = selected_forms
                candidate, size = small.path, len(small.data)
                for label in specs:
                    if label not in kept:
                        print(f"Left out {label} because a shorter form has the same limit of {limits[label]}.")
                    elif label != kept[label]:
                        print(f"Named {label} as {kept[label]}, the length up to which it is right.")
        written = dst if passed else failed if mismatch else unchecked
        ensure_destination(written, [args.src])
        _tell_split(small.model)
        publish(candidate, written)
    print(f"Wrote {written.name} ({size:,} bytes).")
    if not passed:
        if mismatch:
            print("Keep the full length: the shorter form gives other answers on these cases.")
        else:
            print("Random inputs did not show that its answers are right. Compare it on real cases with --inputs before using it.")
    elif not cases:
        print("The answers agree on random inputs. Try real cases with --inputs too.")
    return 0 if passed else 1


def _bundle_command(args):
    try:
        from .bundle import bundle
    except ModuleNotFoundError as error:
        if error.name != "litert_lm_builder":
            raise
        raise Error("Install the optional builder with `pip install litert-lm-builder==0.21.0`") from error

    try:
        lengths = sorted(map(int, args.lengths.split(",")))
        axes = _parse_axes(args.axis)
    except ValueError as error:
        raise Error("Write lengths as comma-separated whole numbers and each axis as INPUT:AXIS") from error
    if lengths[0] < 1 or len(set(lengths)) != len(lengths):
        raise Error("Choose distinct positive lengths")
    bundle(Path(args.src), Path(args.dst), lengths, args.model_type, args.signature, axes, args.inputs)
    return 0


def _fuse_command(args):
    cases = load_cases(args.inputs) if args.inputs else ()
    result = fuse(args.src, args.dst, args.parts, args.signature, cases=cases,
                  merge_lora=args.merge_lora, max_keys=args.max_keys)
    print_result(result)
    print(f"Wrote {Path(args.dst).name} ({result['after']:,} bytes from {result['before']:,} source bytes).")
    if result["compared"]:
        if cases:
            print("The CPU answers agree on the supplied cases.")
        else:
            print("The CPU answers agree on random inputs. Try real cases with --inputs too.")
    if result["checked"]:
        print("Run check and time on the target GPU.")
    elif result["compared"]:
        print("No groups fused. Keep the original.")
    else:
        print("No groups fused. No CPU answers were compared. Keep the original.")
    return 0


def _pick_command(args):
    try:
        lengths = [float(value) for value in args.lengths.split(",")] if args.lengths else None
    except ValueError as error:
        raise Error("Supply the lengths as numbers with commas between them") from error
    print(Buckets(args.file, lengths).pick(args.length))
    return 0


def _single_line(error):
    return " ".join(str(error).split()).rstrip(".")


def _positive_number(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("use a positive whole number")
    return count


def _finite_number(value):
    result = float(value)
    if not math.isfinite(result):
        raise argparse.ArgumentTypeError("use a finite number")
    return result


def _nonnegative_number(value):
    result = _finite_number(value)
    if result < 0:
        raise argparse.ArgumentTypeError("use a non-negative number of bits")
    return result


class CommandParser(argparse.ArgumentParser):
    def parse_args(self, args=None, namespace=None):
        args = sys.argv[1:] if args is None else args
        # argparse supports intermixed options on individual commands only.
        if args and args[0] in ("cut", "time", "fit16"):
            sub = self.commands.choices[args[0]]
            if "--" in args:
                return sub.parse_args(args[1:], namespace)
            return sub.parse_intermixed_args(args[1:], namespace)
        return super().parse_args(args, namespace)


def parser():
    main = CommandParser(prog="faster.py", description="Make a finished .tflite file faster.")
    main.commands = main.add_subparsers(dest="command", required=True, parser_class=argparse.ArgumentParser)

    def command(label, fn, help_text, arguments):
        sub = main.commands.add_parser(label, help=help_text)
        sub.set_defaults(command=label, function=fn)
        for argument in arguments:
            sub.add_argument(argument)
        return sub

    def inputs(sub, required=True):
        sub.add_argument("--inputs", metavar="NPZ_OR_DIR", action="extend", nargs="+", required=required,
                         help="NPZ files or directories of NPZ files with named arrays, optionally prefixed by SIGNATURE/")

    def backend(sub, help_text="execution backend (default cpu)"):
        sub.add_argument("--backend", choices=("cpu", "cpu16", "gpu16", "gpu32"), default="cpu", help=help_text)

    sub = command("auto", auto, "try rewrites and keep the ones that help", ["file"])
    sub.add_argument("--out", type=Path, required=True, help="new directory for the reports and any selected model")
    inputs(sub, required=False)
    sub.add_argument("--check-inputs", nargs="+", default=[], help="NPZ files or directories for checking, excluded from fitting")
    backend(sub, "backend to tune (default cpu). On x86, cpu16 accuracy is simulated")
    sub.add_argument("--min-db", type=_finite_number, help="minimum output dB (default 30 for cpu16 and gpu16, "
                     "at least 60 for cpu and gpu32)")
    sub.add_argument("--rounds", type=_positive_number, default=12, help="timed calls per form in each run, at least (default 12)")
    sub.add_argument("--threads", type=_positive_number, default=THREADS, help="CPU worker count for timing")
    sub.add_argument("--shortest", type=_positive_number, help="stop before trying a shorter length")
    sub.add_argument("--minutes", type=_finite_number, default=30,
                     help="search budget (default 30). Finish the current step and check answers before saving")
    sub.add_argument("--unmeasured", action="store_true", help="allow unmeasured forms in the optional cpu16 offer")
    sub.add_argument("--keep-deconv", action="store_true",
                     help="keep a verified CPU deconv even without a local speedup")
    sub = command("look", look, "inspect a model and diagnose bottlenecks", ["file"])
    inputs(sub, required=False)
    sub.add_argument("--operators", action="store_true", help="show connections and output shapes")
    command("half", _weight_command, "store weights in FLOAT16 with float compute", ["src", "dst"])
    sub = command("cpu16", _cpu16_command, "mark a model for FP16 arithmetic on supported ARM CPUs", ["src", "dst"])
    sub.description = ("With --inputs, repair small operands, large variances and additive softmax masks, "
                       "then check the marked model "
                       "(simulated on x86). Without inputs, check the mark on random inputs.")
    inputs(sub, required=False)
    sub.add_argument("--unmeasured", action="store_true", help="allow signatures without input cases")
    sub.add_argument("--min-db", type=_finite_number, default=30, help="minimum output dB (default 30)")
    sub = command("int8", _weight_command, "quantize weights for CPU execution", ["src", "dst"])
    sub.description = "Quantize dense FLOAT32 weights or constant FLOAT16 weights read through DEQUANTIZE."
    sub.add_argument("--ops", action="extend", nargs="+",
                     help="FULLY_CONNECTED (default), CONV_2D, TRANSPOSE_CONV, DEPTHWISE_CONV_2D, "
                          "separated by commas or spaces")
    inputs(sub, required=False)
    sub.add_argument("--min-db", type=_finite_number, help="minimum calibration dB on every output (default 30)")
    sub = command("fit16", _fit16_command, "fit measured tensor ranges to float16", [])
    sub.add_argument("files", nargs="+", type=Path)
    sub.add_argument("--links", type=Path, help="JSON list of [source file, output, destination file, input] links")
    sub.add_argument("--out-dir", type=Path, help="directory for changed pipeline stages")
    sub.add_argument("--inputs-dir", type=Path, help="pipeline NPZ cases with matching filenames under each stage name")
    sub.add_argument("--allow-linked-difference", action="append", default=[], metavar="FILE/OUTPUT",
                     help="allow this linked integer output to change in the pipeline")
    sub.add_argument("--print-scales", action="store_true", help="allow host scaling and print the factors your app must apply")
    sub.add_argument("--unmeasured", action="store_true", help="allow signatures without input cases")
    inputs(sub, required=False)
    sub.add_argument("--check-inputs", nargs="+", default=[], help="NPZ files or directories to check after calibration")
    sub.add_argument("--margin", type=_nonnegative_number, default=2, metavar="BITS",
                     help="minimum float16 headroom (default 2)")
    sub = command("norm", _norm_command, "rescale norms to fit measured float16 bounds", ["src", "dst"])
    inputs(sub)
    sub.add_argument("--check-inputs", nargs="+", default=[], help="held cases for checking float32 and simulated float16 outputs")
    sub.add_argument("--margin", type=_nonnegative_number, default=2, metavar="BITS",
                     help="minimum float16 square headroom (default 2)")
    sub.add_argument("--prefer-overflow", action="store_true", help="keep the margin if the root input is too small")
    sub = command("join", _join_command, "combine exports and share equal buffers", ["dst"])
    sub.add_argument("files", metavar="NAME=FILE[:signature]", nargs="+")
    command("lift", _lift_command, "lift fixed rank-3 matrix products to rank 4", ["src", "dst"])
    command("split", _split_command, "repair batched matrix products that give wrong answers on Apple GPUs", ["src", "dst"])
    sub = command("trim", _trim_command, "compute only the rows that are read", ["src", "dst"])
    inputs(sub, required=False)
    sub.add_argument("--signature", help="limit changes to one entry graph")
    sub.add_argument("--min-db", type=_finite_number, default=60)
    sub = command("layout", _layout_command, "keep channels last between 1-D convolutions", ["src", "dst"])
    inputs(sub, required=False)
    sub.add_argument("--signature", help="limit changes to one entry graph")
    sub.add_argument("--min-db", type=_finite_number, default=60)
    sub = command("deconv", _deconv_command, "replace TRANSPOSE_CONV with CONV_2D for the CPU", ["src", "dst"])
    inputs(sub, required=False)
    sub.add_argument("--min-db", type=_finite_number, default=60, help="minimum output dB (default 60)")
    sub.add_argument("--all", action="store_true", help="also try sites above 1.5 times the multiply-adds")
    command("fc", _fc_command, "replace fixed float32 matrix products with constant RHS", ["src", "dst"])
    command("mean", _mean_command, "take means directly where a sum is scaled by one over its count", ["src", "dst"])
    sub = command("cut", _cut_command, "make a shorter form of a fixed-length model from its file alone", ["src", "dst"])
    sub.add_argument("--mask-output", action="append", default=[], metavar="TENSOR",
                   help="shorten an independent zero-based comparison output by tensor name")
    sub.add_argument("--forms", type=Path, help="JSON mapping new names to simultaneous cuts")
    sub.add_argument("length", nargs="*", metavar="OLD=NEW", help="the length the inputs hold and the shorter one, or several as in 256=128,64")
    sub.add_argument("--signature", help="the signature to cut in a file that has several")
    sub.add_argument("--axis", metavar="INPUT:AXIS", action="extend", nargs="+",
                     help="name every axis to shorten if an input has several axes of the old length")
    inputs(sub, required=False)
    sub.add_argument("--min-db", type=_finite_number, default=60)
    sub = command("fuse", _fuse_command, "pack transformer projections, attention, GLU and LayerNorm", ["src", "dst"])
    sub.add_argument("--merge-lora", action="store_true", help="fold constant gated LoRA weights into linear layers")
    sub.add_argument("--max-keys", type=_positive_number, default=DEFAULT_MAX_KEYS,
                     help="maximum total keys for attention and attention-flash (default %(default)s). "
                          "attention-blocks acts only when a single sum over keys exceeds this limit and can be shortened")
    sub.add_argument("--parts", default=",".join(DEFAULT_PARTS),
                     help="comma-separated parts from qkv, qkv-vnorm, attention, attention-flash, attention-blocks, "
                          "glu and layernorm (default %(default)s). Choose at most one of attention and attention-flash. "
                          "Use attention-blocks alone or with either for GPU FP16 accuracy. "
                          "It keeps query blocks and splits unmasked rank-4 attention "
                          "sums into blocks of about 1024 keys")
    sub.add_argument("--signature", action="extend", nargs="+", help="signatures to rewrite (default all)")
    inputs(sub, required=False)
    sub = command("bundle", _bundle_command, "add shorter forms to a LiteRT-LM bundle", ["src", "dst"])
    sub.add_argument("--lengths", required=True, help="comma-separated lengths smaller than the selected form")
    sub.add_argument("--model-type", help="the model section to rewrite in a bundle that has several")
    sub.add_argument("--signature", help="the fixed-length signature to shorten")
    sub.add_argument("--axis", metavar="INPUT:AXIS", action="extend", nargs="+",
                     help="name each input axis carrying the length when shapes are ambiguous")
    inputs(sub, required=False)
    sub = command("check", check, "compare outputs against a CPU reference", ["base", "fast"])
    sub.add_argument("--unmeasured", action="store_true", help="allow signatures without input cases")
    sub.add_argument("--padding-bias", help="also report scores on rows with zero attention bias")
    sub.add_argument("--energy", action="store_true", help="also report pooled SNR using all samples")
    sub.add_argument("--allow-longer-outputs", action="store_true",
                     help="allow unchanged output lengths when comparing shorter forms")
    sub.add_argument("--zero-pad", action="store_true", help="zero-pad shorter inputs to a compatible reference and compare output prefixes")
    sub.add_argument("--tap-all", action="store_true", help="like --tap with a row for every paired tensor")
    sub.add_argument("--tap", action="store_true", help="compare float intermediates on CPU against cpu16")
    inputs(sub, required=False)
    backend(sub, "comparison backend (default cpu). On x86, cpu16 accuracy is simulated")
    sub.add_argument("--min-db", type=_finite_number, help="the limit (default 60, or 30 with cpu16 and gpu16)")
    sub = command("time", time_models, "measure interleaved model execution", [])
    sub.add_argument("files", metavar="FILE[:signature]", nargs="+")
    inputs(sub, required=False)
    backend(sub, "backend to time (default cpu). Timings use LiteRT without simulation")
    sub.add_argument("--rounds", type=_positive_number, default=12)
    sub.add_argument("--threads", type=_positive_number, default=THREADS, help="CPU worker count")
    sub.add_argument("--share", action="store_true",
                     help="compare LiteRT load time, peak process RSS and calls in separate runs with and "
                          "without GPU constant sharing or a CPU XNNPACK packed-weight cache")
    sub.add_argument("--output", type=Path, help="path for the per-round JSON report")
    sub = command("pick", _pick_command, "select the smallest signature that fits", ["file"])
    sub.add_argument("--lengths", help="the length of each signature in file order, if their names are not numbers")
    sub.add_argument("length", type=_finite_number)
    from . import stream, kvstep
    stream.register(main)
    kvstep.register(main)
    return main


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return args.function(args)
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Error as error:
        print(f"{_single_line(error)}.", file=sys.stderr)
    except (RuntimeError, ValueError, OSError, TypeError, NotImplementedError, zipfile.BadZipFile) as error:
        print(f"Check the model, inputs, and backend for {args.command} ({_single_line(error)}).", file=sys.stderr)
    return 2
