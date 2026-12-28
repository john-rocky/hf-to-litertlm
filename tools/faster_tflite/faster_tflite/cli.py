"""Command line interface for faster_tflite."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shlex
import statistics
import sys
import tempfile
from time import perf_counter
import zipfile

from . import Buckets
from .cut import compare_cut, compare_on_random_inputs, cut, suggestions
from .model import (
    OP, TYPE, TYPE_NAMES, Buffers, Error, Model, code, ensure_destination, fixed, items, name, op_name,
    payload_size, publish, shape, staging,
)
from .norm import MIN_ROOT_INPUT, Matcher, normalize, trace
from .probe import random_values
from .runtime import (
    FP16_MAX, Case, CompiledRunner, CpuRunner, case_selectors, compile_model, delegation, gpu_available,
    input_values, load_cases, matched, output_metrics,
)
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
        print("  Try half for storage or int8 for CPU throughput and verify with check.")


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


def _show_cuts(source):
    src = str(source.path)
    if src.startswith("-"):
        src = "./" + src
    tool = sys.argv[0] if Path(sys.argv[0]).name == "faster.py" else "faster.py"
    number = 0
    for signature, old, new, axes, explicit in suggestions(source):
        while True:
            number += 1
            stem = "short" if number == 1 else f"short-{number}"
            destinations = (Path(stem + suffix) for suffix in (".tflite", ".unchecked.tflite"))
            if not any(path.exists() or path.is_symlink() for path in destinations):
                break
        command = ["uv", "run", tool, "cut", src, f"{stem}.tflite", f"{old}={new}"]
        if len(source.signatures) > 1:
            key = signature.key
            command.extend([f"--signature={key}"] if key.startswith("-") else ["--signature", key])
        labels = [f"{key}:{axis}" for key in axes for axis in axes[key]]
        if explicit:
            if any(label.startswith("-") for label in labels):
                command.extend(f"--axis={label}" for label in labels)
            else:
                command.extend(["--axis", *labels])
        print(f"cut can shorten {old} ({', '.join(labels)}): {shlex.join(command)}")
    if number:
        print("  Change the second number to the length that you need. cut compares the answers of both forms.")


def look(args):
    source = Model(args.file)
    model = source.model
    print(f"{Path(args.file).name} {len(source.data):,} bytes, {len(model.subgraphs)} subgraph(s)")
    for key, signature in source.signatures.items():
        graph = model.subgraphs[signature.graph]
        print(f"Signature {key if signature.named else key + ' (unnamed)'}")
        for heading, mapping in (("Input", signature.inputs), ("Output", signature.outputs)):
            for label, index in mapping.items():
                print(f"  {heading} {_row(label, graph.tensors[index])}")
    ops = Counter(op_name(model, op) for graph in model.subgraphs for op in graph.operators)
    print(f"Operators {_operator_counts(ops)}")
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

    rank3 = sum(len(list(rank3_sites(model, graph))) for graph in model.subgraphs)
    if rank3:
        print(f"Rank-3 runtime BATCH_MATMUL ×{rank3}.")
        print("  If your GPU leaves them to the CPU, try lift, then check and time.")

    _tell_split(model)

    scaled_sums = {}
    matchers = [Matcher(model, graph) for graph in model.subgraphs]
    for gi, graph in enumerate(model.subgraphs):
        for oi, op in constant_matmuls(model, graph):
            output = op.outputs[0]
            label = name(graph.tensors[output].name) or f"#{output}"
            print(f"Graph {gi} node {oi} BATCH_MATMUL {label} has a constant RHS and can fail with CPU FORCE_FP16. Use fc.")
        scaled_sums[gi] = {graph.operators[i].outputs[0] for i, _ in sum_means(model, graph)}
        if scaled_sums[gi]:
            print(f"Graph {gi} takes {len(scaled_sums[gi])} mean(s) as SUM times one over the count. "
                  "The sum can pass float16. Use mean.")

    evidence = set().union(*(_decoder_evidence(model, matcher.graph, matcher) for matcher in matchers))
    if evidence:
        print(f"Possible whole-sequence work before an indexed step on {', '.join(sorted(evidence))}.")
        print("  Profile successive decoder steps and export a step graph if the same frames are recomputed.")

    if gpu_available():
        try:
            compiled, log = compile_model(source.path, "gpu16")
            with compiled:
                _gpu_summary(delegation(compiled, log))
        except (Error, RuntimeError, ValueError) as error:
            print(f"Run look on a device where LiteRT can compile the GPU graph ({_single_line(error)}).")
    else:
        print("Run look on the target GPU for LiteRT's delegation report.")

    if not args.inputs:
        print("Run look with --inputs to measure float16 overflow on CPU intermediates.")
        return 0
    cases = load_cases(args.inputs)
    measured = trace(source, matched(source, cases))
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


def check(args):
    base, left_keys = _source_signatures(args.base)
    candidate, right_keys = _source_signatures(args.fast)
    if set(left_keys) == set(right_keys):
        pairs = [(key, key) for key in left_keys]
    elif len(left_keys) == 1:
        pairs = [(left_keys[0], key) for key in right_keys]
    elif len(right_keys) == 1:
        pairs = [(key, right_keys[0]) for key in left_keys]
    else:
        raise Error("Use models with matching signature names or select FILE:signature on each side")
    cases = load_cases(args.inputs) if args.inputs else []
    if not cases:
        print("Random inputs. Real ones (--inputs) tell more, above all after int8.")
    coverage = set()
    problems = defaultdict(list)
    norm_graphs = set()
    for gi in {candidate.signatures[key].graph for key in right_keys}:
        matcher = Matcher(candidate.model, candidate.model.subgraphs[gi])
        if any(matcher.was_scaled(site) for site in matcher.norms()):
            norm_graphs.add(gi)
    range_cases = defaultdict(dict)
    passed = True
    # In 16-bit floats, right answers measured 37 to 55 dB on a GPU and wrong ones less than 20.
    limit = args.min_db if args.min_db is not None else 30 if args.backend.endswith("16") else 60
    compiled = compile_model(candidate.path, args.backend) if args.backend != "cpu" else None
    for left_key, right_key in pairs:
        left, right = base.signatures[left_key], candidate.signatures[right_key]
        if not left.outputs or set(left.outputs) != set(right.outputs) or set(left.inputs) != set(right.inputs):
            if len(pairs) == 1:
                raise Error("Supply models whose selected signatures have matching input and output names")
            problems[left_key, right_key].append("input or output names differ")
            continue
        runners = None
        pair_cases = cases or [Case(Path(f"random inputs {seed + 1}"), random_values(base, left, seed=seed))
                               for seed in range(2)]
        for index, case in enumerate(pair_cases):
            selectors = case_selectors(case, base.signatures.keys() | candidate.signatures.keys()) if cases else set()
            if selectors and not selectors & {left_key, right_key}:
                continue
            try:
                expected, actual = _case_pair(base, candidate, left, right, case)
            except Error as error:
                problems[left_key, right_key].append(str(error))
                continue
            if runners is None:
                fast = (CpuRunner(candidate, right) if compiled is None
                        else CompiledRunner(candidate, right, args.backend, compiled))
                if isinstance(fast, CompiledRunner) and fast.delegation is not None:
                    _gpu_summary(fast.delegation)
                runners = CpuRunner(base, left, reference=True), fast
            reference, optimized = runners
            if isinstance(optimized, CompiledRunner):
                optimized.prepare(actual)
            base_answers, answers = reference.call(expected), optimized.call(actual)
            coverage.add(index)
            if right.graph in norm_graphs:
                range_cases[right_key][index] = (case, actual)
            for label, truth in base_answers.items():
                db, difference, base_bad, fast_bad, share = output_metrics(truth, answers[label])
                good = db >= limit
                passed &= good
                argmax = "n/a" if share is None else f"{share:.2%}"
                print(f"{left_key}/{right_key} {case.path.name} {label}  {db:.2f} dB  "
                      f"max_abs={difference:.7g}  nonfinite={base_bad}/{fast_bad}  argmax={argmax}  "
                      f"{'PASS' if good else 'FAIL'}")
        if runners is None:
            detail = problems[left_key, right_key]
            first = f" ({detail[0]})" if detail else ""
            raise Error(f"Supply a matching case for {left_key}/{right_key}{first}")
    if len(coverage) < len(cases):
        label = ", ".join(case.path.name for index, case in enumerate(cases) if index not in coverage)
        raise Error(f"Supply matching model inputs for {label}")
    measured = trace(candidate, {key: selected.values() for key, selected in range_cases.items()})
    for gi, stats in sorted(measured.items()):
        print(f"CPU normalization ranges for the candidate on the supplied cases in graph {gi}")
        matcher = Matcher(candidate.model, candidate.model.subgraphs[gi])
        _norm_ranges(matcher, matcher.norms(), gi, stats, warn=True)
    if passed:
        print(f"All compared outputs met the {limit:g} dB threshold.")
        return 0
    print(f"At least one output missed the {limit:g} dB threshold.")
    return 1


def _timing_report(path, data):
    with staging(path) as temporary:
        temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if json.loads(temporary.read_text(encoding="utf-8")) != data:
            raise Error("Retry the timing run because its round report did not verify")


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
    for argument, source, keys in specifications:
        compiled = compile_model(source.path, args.backend)
        for key in keys:
            signature = source.signatures[key]
            usable = []
            for i, case in enumerate(cases):
                selectors = case_selectors(case, source.signatures)
                if selectors and key not in selectors:
                    continue
                try:
                    values = input_values(source, signature, case.values)
                except Error:
                    continue
                usable.append((str(case.path), values))
                covered.add(i)
            if not args.inputs:
                usable.append(("random inputs", random_values(source, signature)))
            if not usable:
                raise Error(f"Supply matching timing inputs for {argument} signature {key}")
            runner = CompiledRunner(source, signature, args.backend, compiled)
            runner.prepare(usable[0][1])
            row = {"file": str(source.path), "signature": key, "samples_ms": [], "cases": []}
            if runner.delegation is not None:
                row["delegation"] = runner.delegation
            graphs.append((runner, usable, row))
    if len(covered) != len(cases):
        raise Error("Supply timing cases that match at least one requested signature")

    report = {"backend": args.backend, "rounds": 0, "rows": [row for _, _, row in graphs]}
    with tempfile.TemporaryDirectory(prefix=".timing-", dir=output.parent) as directory:
        previous = None
        try:
            for round_index in range(args.rounds):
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
    result = convert_weights(args.src, args.dst, args.command, requested)
    print(f"{_operator_counts(result['operators'])} converted to {'FLOAT16' if args.command == 'half' else 'INT8'}.")
    print(f"Wrote and verified {Path(args.dst).name} ({result['bytes']:,} bytes).")
    print("Run check on representative inputs and time on the target device.")
    return 0


def _norm_command(args):
    result = normalize(args.src, args.dst, load_cases(args.inputs), args.margin, args.prefer_overflow)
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


def _cut_command(args):
    try:
        old, new = map(int, args.length.split("="))
        axes = _parse_axes(args.axis)
    except ValueError as error:
        raise Error("Write the length as OLD=NEW and an axis as INPUT:AXIS") from error
    dst = Path(args.dst)
    unchecked, failed = (dst.with_name(f"{dst.stem}.{mark}{dst.suffix}") for mark in ("unchecked", "failed"))
    ensure_destination(dst, [args.src])
    cases = load_cases(args.inputs) if args.inputs else None
    with tempfile.TemporaryDirectory(prefix=".cut-", dir=dst.parent) as directory:
        candidate = Path(directory) / "short.tflite"
        result = cut(args.src, candidate, old, new, args.signature, axes)
        print(f"Cut signature {result['signature']} from {old} to {new}: {result['operands']} shape operand(s), {result['tables']} table(s).")
        for label, dims in [*result["inputs"].items(), *result["outputs"].items()]:
            print(f"  {label} {list(dims)}")
        if result["notes"]:
            print("Where the length matters, if the answers should differ:")
        for note in result["notes"]:
            print(f"  {note}")
        if cases:
            rows = compare_cut(args.src, candidate, cases, result["signature"])
            good = new if rows and all(row[2][0] >= args.min_db for row in rows) else 0
        else:
            rows, good = compare_on_random_inputs(args.src, candidate, result["signature"], old, axes,
                                                  (new, max(1, new * 3 // 4)), args.min_db)
        for case, label, (db, difference, *_) in rows:
            print(f"{case}  {label}  {db:.2f} dB  max_abs={difference:.7g}  {'PASS' if db >= args.min_db else 'FAIL'}")
        written = dst if good else failed if cases else unchecked
        ensure_destination(written, [args.src])
        publish(candidate, written)
    print(f"Wrote {written.name} ({result['bytes']:,} bytes).")
    _tell_split(Model(written).model)  # a new length can bring a matrix product into the range that needs it
    if cases:
        if not good:
            print("Keep the full length: the shorter form gives other answers on these cases.")
    elif not good:
        print("Random inputs did not show that its answers are right. Compare it on real cases with --inputs before using it.")
    elif good < new:
        print(f"USE IT UP TO {good} REAL ENTRIES. At {good + 1}, the answers to the random inputs differ.")
        print("Try real cases with --inputs too.")
    else:
        print("The answers agree on random inputs. Try real cases with --inputs too.")
    return 0 if good else 1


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
        raise argparse.ArgumentTypeError("use at least one round")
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


def parser():
    main = argparse.ArgumentParser(prog="faster.py", description="Make a finished .tflite file faster.")
    commands = main.add_subparsers(dest="command", required=True)

    def command(label, fn, help_text, arguments):
        sub = commands.add_parser(label, help=help_text)
        sub.set_defaults(function=fn)
        for argument in arguments:
            sub.add_argument(argument)
        return sub

    def inputs(sub, required=True):
        sub.add_argument("--inputs", metavar="NPZ_OR_DIR", action="extend", nargs="+", required=required,
                         help="NPZ files or directories of NPZ files with named arrays, optionally prefixed by SIGNATURE/")

    def backend(sub):
        sub.add_argument("--backend", choices=("cpu", "cpu16", "gpu16", "gpu32"), default="cpu")

    inputs(command("look", look, "inspect a model and diagnose bottlenecks", ["file"]), required=False)
    command("half", _weight_command, "store weights in FLOAT16 with float compute", ["src", "dst"])
    sub = command("int8", _weight_command, "quantize weights for CPU execution", ["src", "dst"])
    sub.add_argument("--ops", action="extend", nargs="+",
                     help="FULLY_CONNECTED (default), CONV_2D, separated by commas or spaces")
    sub = command("norm", _norm_command, "rescale norms to fit measured float16 bounds", ["src", "dst"])
    inputs(sub)
    sub.add_argument("--margin", type=_nonnegative_number, default=2, metavar="BITS",
                     help="minimum float16 square headroom (default 2)")
    sub.add_argument("--prefer-overflow", action="store_true", help="keep the margin if the root input is too small")
    sub = command("join", _join_command, "combine exports and share equal buffers", ["dst"])
    sub.add_argument("files", metavar="NAME=FILE[:signature]", nargs="+")
    command("lift", _lift_command, "lift fixed rank-3 matrix products to rank 4", ["src", "dst"])
    command("split", _split_command, "repair batched matrix products that give wrong answers on Apple GPUs", ["src", "dst"])
    command("fc", _fc_command, "replace fixed float32 matrix products with constant RHS", ["src", "dst"])
    command("mean", _mean_command, "take means directly where a sum is scaled by one over its count", ["src", "dst"])
    sub = command("cut", _cut_command, "make a shorter form of a fixed-length model from its file alone", ["src", "dst"])
    sub.add_argument("length", metavar="OLD=NEW", help="the length the inputs hold and the shorter one")
    sub.add_argument("--signature", help="the signature to cut in a file that has several")
    sub.add_argument("--axis", metavar="INPUT:AXIS", action="extend", nargs="+",
                     help="name every axis to shorten if an input has several axes of the old length")
    inputs(sub, required=False)
    sub.add_argument("--min-db", type=_finite_number, default=60)
    sub = command("bundle", _bundle_command, "add shorter forms to a LiteRT-LM bundle", ["src", "dst"])
    sub.add_argument("--lengths", required=True, help="comma-separated lengths smaller than the selected form")
    sub.add_argument("--model-type", help="the model section to rewrite in a bundle that has several")
    sub.add_argument("--signature", help="the fixed-length signature to shorten")
    sub.add_argument("--axis", metavar="INPUT:AXIS", action="extend", nargs="+",
                     help="name each input axis carrying the length when shapes are ambiguous")
    inputs(sub, required=False)
    sub = command("check", check, "compare outputs against a CPU reference", ["base", "fast"])
    inputs(sub, required=False)
    backend(sub)
    sub.add_argument("--min-db", type=_finite_number, help="the limit (default 60, or 30 with cpu16 and gpu16)")
    sub = command("time", time_models, "measure interleaved model execution", [])
    sub.add_argument("files", metavar="FILE[:signature]", nargs="+")
    inputs(sub, required=False)
    backend(sub)
    sub.add_argument("--rounds", type=_positive_number, default=12)
    sub.add_argument("--output", type=Path, help="path for the per-round JSON report")
    sub = command("pick", _pick_command, "select the smallest signature that fits", ["file"])
    sub.add_argument("--lengths", help="the length of each signature in file order, if their names are not numbers")
    sub.add_argument("length", type=_finite_number)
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
