"""Plan power-of-two interfaces and verify a linked sequence of models."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from .fit16 import HALF_FALLBACK, Plan, Program, _lower, _measure, _peaks
from .half_cpu import runner as simulated
from .model import (
    Error, Model, TYPE, ensure_destination, items, name, publish, shape, small_weights, write_verified,
)
from .runtime import Case, CpuRunner, case_files, input_values, load_cases, output_metrics
from .weights import execution_model, weight_session


@dataclass
class Stage:
    source: Model
    incoming: dict
    outgoing: set

    @property
    def sig(self):
        return next(iter(self.source.signatures.values()))

    @property
    def file(self):
        return self.source.path.name

    @property
    def graph(self):
        return self.source.model.subgraphs[self.sig.graph]


def stages(files, links):
    stages = {}
    for path in files:
        stage = Stage(Model(path), defaultdict(list), set())
        if stage.file in stages or len(stage.source.signatures) != 1:
            raise Error("Supply distinct filenames with a single signature per pipeline stage")
        stages[stage.file] = stage
    if not isinstance(links, list):
        raise Error("Supply a list of links")
    for link in links:
        if not isinstance(link, list) or len(link) != 4 or not all(isinstance(s, str) for s in link):
            raise Error("Each link needs source file, output name, destination file and input name")
        src, out, dst, arg = link
        if src not in stages or dst not in stages or list(stages).index(src) >= list(stages).index(dst):
            raise Error(f"Supply files in forward link order for {src} to {dst}")
        left, right = stages[src], stages[dst]
        if out not in left.sig.outputs or arg not in right.sig.inputs:
            raise Error(f"Unknown link from {src}/{out} to {dst}/{arg}")
        left.outgoing.add(out)
        right.incoming[arg].append((src, out))
    return stages


def _combine(parts, target):
    if len(parts) == 1:
        return parts[0]
    if any(a.ndim != len(target) for a in parts):
        raise Error("Link outputs with the same rank as the input before concatenating them")
    axes = [i for i, size in enumerate(target) if sum(a.shape[i] for a in parts) == size
            and all(a.shape[:i]+a.shape[i+1:] == target[:i]+target[i+1:] for a in parts)]
    if len(axes) != 1:
        raise Error("Linked outputs must concatenate along one input dimension in link order")
    return np.concatenate(parts, axis=axes[0])


def _inputs(stage, case, previous, scales=None, *, forwarded=False):
    values = {}
    for key, i in stage.sig.inputs.items():
        tensor = stage.graph.tensors[i]
        if key in stage.incoming:
            parts = [previous[file, case.path.name][label] for file, label in stage.incoming[key]]
            values[key] = _combine(parts, shape(tensor))
        else:
            for label in (key, name(tensor.name)):
                for prefix in (stage.file, stage.source.path.stem, stage.sig.key, ''):
                    alias = f"{prefix}/{label}" if prefix else label
                    if alias in case.values:
                        values[key] = case.values[alias]
                        break
                if key in values:
                    break
        if key in values and scales and scales.get(i) and not (forwarded and key in stage.incoming):
            values[key] = np.ldexp(values[key], -scales[i])
    return input_values(stage.source, stage.sig, values)


def _paths(directory, stage):
    root = Path(directory)
    for folder in (root / stage.source.path.stem, root / stage.file, root):
        paths = {p.name: p for p in case_files(folder)}
        if paths:
            return paths
    return {}


def _cases(stage, paths):
    if set(stage.incoming) == stage.sig.inputs.keys():
        return [Case(Path(key), {}) for key in paths]
    return load_cases(paths.values())


@weight_session()
def measure(stage, train, held, previous):
    source, sig = stage.source, stage.sig
    ref = execution_model(source, "cpu16")
    selected = [(case, _inputs(stage, case, previous)) for case in _cases(stage, train)]
    measured, refs, roots = _measure(ref, {sig.key: selected})
    answers = {path.name: values for (_, path), values in refs.items()}
    if held:
        runner = CpuRunner(ref, sig, reference=True)
        for case in _cases(stage, held):
            answers[case.path.name] = runner.call(_inputs(stage, case, previous))
    return measured[sig.graph], roots, answers


def calibrate(chain, directory, check_inputs=()):
    refs = {}
    for stage in chain.values():
        paths = _paths(directory, stage)
        held = {n: p for n, p in paths.items() if re.search(r"(^|[.])held", p.stem)}
        train = {n: p for n, p in paths.items() if n not in held}
        if check_inputs and set(stage.incoming) != stage.sig.inputs.keys():
            for path in map(Path, check_inputs):
                checks = _paths(path, stage) if path.is_dir() else {path.name: path}
                if not checks:
                    raise Error(f"Supply NPZ cases for {stage.file} in {path}")
                for n, p in checks.items():
                    previous = held.get(n, train.get(n))
                    if previous is not None and previous.resolve() != p.resolve():
                        raise Error(f"Use distinct case filenames for {previous} and {p}")
                    held[n] = p
            train = {n: p for n, p in train.items() if n not in held}
        if stage is next(iter(chain.values())):
            cal_names, held_names = set(train), set(held)
            if not train:
                raise Error("Supply calibration NPZ files for the first stage")
        elif set(stage.incoming) == stage.sig.inputs.keys():
            train = dict.fromkeys(sorted(cal_names))
            held = dict.fromkeys(sorted(held_names))
        if set(train) != cal_names or set(held) != held_names:
            raise Error(f"Supply matching calibration and held case names for {stage.file}")
        stage.train, stage.held = train, held
        print(f"Measuring {stage.file} on {len(train)} calibration and {len(held)} held cases.", flush=True)
        stage.stats, stage.roots, outputs = measure(stage, train, held, refs)
        refs.update({(stage.file, k): values for k, values in outputs.items()})
        peak = max(_peaks(stage.source.model, stage.graph, stage.stats).values(), default=0.)
        print(f"{stage.file} peak {peak:.7g}", flush=True)
    return refs


def _interfaces(chain, margin, print_scales):
    """Build equivalence classes, including fanout and host concatenation."""
    groups = {}
    for stage in chain.values():
        model = stage.source.model
        uses = Counter(t.buffer for g in model.subgraphs for t in g.tensors)
        uses.update(m.buffer for m in items(model.metadata))
        uses.update(items(model.metadataBuffer))
        stage.plan = Plan(model, stage.sig.graph, stage.stats, stage.roots, margin,
                          {i for i, count in uses.items() if count > 1})
        stage.boundary = {}
        for ports, linked in [(stage.sig.inputs, stage.incoming), (stage.sig.outputs, stage.outgoing)]:
            for label, i in ports.items():
                if stage.graph.tensors[i].type != TYPE.FLOAT32 or not (print_scales or label in linked):
                    continue
                groups[stage.file, i] = {(stage.file, i)}
                stage.boundary[i] = None
    for stage in chain.values():
        for arg, links in stage.incoming.items():
            dest = stage.file, stage.sig.inputs[arg]
            for file, label in links:
                src = file, chain[file].sig.outputs[label]
                if (src in groups) != (dest in groups):
                    raise Error("Link compatible tensor types")
                if src in groups:
                    group = groups[src] | groups[dest]
                    for port in group:
                        groups[port] = group
    return set(map(frozenset, groups.values()))


def _variable(stage, i):
    plan = stage.plan
    return plan.external.get(i, plan.values[i])


def _solve(chain, groups, margin):
    def joint(relaxed):
        program = Program(margin)
        for stage in chain.values():
            stage.plan.build(relaxed, program=program, interfaces=stage.boundary)
        for group in groups:
            variables = [_variable(chain[file], i) for file, i in group]
            for v in variables[1:]:
                program.equal(variables[0], v)
        answer = program.solve("pipeline")
        for stage in chain.values():
            stage.plan.answer = answer

    try:
        try:
            joint(False)
        except Error as exc:
            if "Use gpu32" not in str(exc):
                raise
            joint(True)
    except Error as exc:
        if "Time limit" not in str(exc):
            raise
        # The optimizer has its own per-component timeout. Avoid a second
        # global search by fixing each port group to the measured minimum.
        print("Joint solver reached its time limit. Fixing links from measured peaks.", flush=True)
        for group in groups:
            peak = max(chain[file].stats.ranges[i].maximum for file, i in group)
            for file, i in group:
                chain[file].boundary[i] = max(0, _lower(peak, margin))
        for stage in chain.values():
            plan = stage.plan
            plan.build(interfaces=stage.boundary)
            try:
                plan.answer = plan.program.solve(stage.file)
            except Error:
                plan.build(True, interfaces=stage.boundary)
                plan.answer = plan.program.solve(stage.file)
    for stage in chain.values():
        stage.scales = {i: stage.plan.answer[_variable(stage, i)] for i in stage.boundary}


def _host_scales(stage):
    for ports, linked, sign in ((stage.sig.inputs, stage.incoming, -1), (stage.sig.outputs, stage.outgoing, 1)):
        for label, i in ports.items():
            if label not in linked and stage.scales.get(i):
                factor = 2. ** (sign * stage.scales[i])
                when = "before passing the input" if sign < 0 else "after reading the output"
                print(f"In your app, multiply {stage.file}/{label} by {factor:.12g} {when}")


def _score(stage, key, values, refs):
    scores = {}
    for label, i in stage.sig.outputs.items():
        value = values[label]
        if stage.scales.get(i):
            value = np.ldexp(value, stage.scales[i])
        scores[label] = output_metrics(refs[stage.file, key][label], value)[0]
    return scores


@weight_session()
def verify(stage, candidate, refs, forwarded32, margin):
    ref = execution_model(candidate, "cpu16")
    sig = stage.sig
    selected = [(case, _inputs(stage, case, refs, stage.scales)) for case in _cases(stage, stage.train)]
    measured, answers, _ = _measure(ref, {sig.key: selected})
    stats = measured[sig.graph]
    peak = max(_peaks(ref.model, ref.model.subgraphs[sig.graph], stats).values(), default=0.)
    if _lower(peak, margin) > 0 or any(r.nonfinite for r in stats.ranges.values()):
        raise Error(f"{stage.file} missed the float16 bounds after fitting (peak {peak:g})")
    exact = min(min(_score(stage, path.name, values, refs).values()) for (_, path), values in answers.items())
    if exact < (60 if stage.plan.masks else 100):
        raise Error(f"{stage.file} changed the 32-bit answers ({exact:.2f} dB)")
    # Keep the stage-local calibration check above. Also check the composed
    # float32 answers, since later stages can amplify a small mask change.
    checks = stage.held
    if stage.incoming:
        checks = stage.train | stage.held
    else:
        forwarded32.update({(stage.file, path.name): value for (_, path), value in answers.items()})
    if checks:
        runner = CpuRunner(ref, sig, reference=True)
        for case in _cases(stage, checks):
            inputs = _inputs(stage, case, forwarded32, stage.scales, forwarded=True)
            answer = runner.call(inputs)
            forwarded32[stage.file, case.path.name] = answer
            for label, db in _score(stage, case.path.name, answer, refs).items():
                exact = min(exact, db)
                if db < 60:
                    raise Error(f"Float32 output {stage.file}/{label} reached {db:.2f} dB "
                                f"on {case.path.name}, below 60 dB. No files written")
        del runner
    return peak, exact


@weight_session()
def _forward(stage, path, refs, previous, arm):
    ref = execution_model(Model(path), "cpu16")
    runner = simulated(ref, stage.sig, arm=arm)
    worst = terminal = math.inf
    for case in _cases(stage, stage.train | stage.held):
        answer = runner.call(_inputs(stage, case, previous, stage.scales, forwarded=True))
        previous[stage.file, case.path.name] = answer
        for label, db in _score(stage, case.path.name, answer, refs).items():
            worst = min(worst, db)
            if label not in stage.outgoing:
                terminal = min(terminal, db)
            elif db < 30 and answer[label].dtype.kind in "iub":
                raise Error(f"Linked integer output {stage.file}/{label} changed on {case.path.name}. "
                            "No files written")
            if db < 30 and not arm:
                print(f"Below 30 dB at {stage.file}/{label} on {case.path.name} ({db:.2f} dB).", flush=True)
    return worst, terminal


def pipeline(files, links, out_dir, inputs_dir, *, margin=2, print_scales=False, check_inputs=()):
    if not math.isfinite(margin) or margin < 0:
        raise Error("Supply a finite nonnegative margin")
    chain = stages(files, links)
    refs = calibrate(chain, inputs_dir, check_inputs)
    groups = _interfaces(chain, margin, print_scales)
    start = monotonic()
    _solve(chain, groups, margin)
    elapsed = monotonic() - start
    print(f"Solved the pipeline in {elapsed:.3f} s.", flush=True)
    forwarded32, pending, summaries = {}, {}, {}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pipeline-", dir=out_dir) as work:
        for stage in chain.values():
            plan = stage.plan
            ops = len(stage.graph.operators)
            constants, added = plan.apply()
            if plan.masks:
                print(f"{stage.file} changed {len(plan.masks)} softmax mask constants. "
                      "These changes are approximate. Check all mask patterns your app uses.")
            if constants or added:
                dst = out_dir / stage.file
                ensure_destination(dst, files)
                path = pending[dst] = Path(work) / stage.file
                candidate = write_verified(path, stage.source.model, stage.source.archive())
            else:
                candidate = stage.source
            if print_scales:
                _host_scales(stage)
            peak, exact = verify(stage, candidate, refs, forwarded32, margin)
            summaries[stage.file] = (f"{stage.file} peak {plan.before:.7g} -> {peak:.7g}, {ops} -> {ops+added} ops, "
                                     f"{constants} constants, float32 {exact:.2f} dB")
            del candidate
        # A later stage can force a retry. Recheck every earlier output in the same mode.
        for arm in (True, False):
            previous, scores, terminal = {}, {}, math.inf
            try:
                for stage in chain.values():
                    path = pending.get(out_dir / stage.file, stage.source.path)
                    worst, external = _forward(stage, path, refs, previous, arm)
                    scores[stage.file] = worst
                    terminal = min(terminal, external)
                    if terminal < 30:
                        raise Error(f"Pipeline output reached only {terminal:.2f} dB. No files written")
                break
            except (ValueError, RuntimeError):
                if not arm:
                    raise
        for file, summary in summaries.items():
            print(f"{summary}, 16-bit floats {scores[file]:.2f} dB.", flush=True)
        for dst, path in pending.items():
            publish(path, dst)
    if not arm:
        print(HALF_FALLBACK + ("" if any(small_weights(stage.source.model) for stage in chain.values()) else
              " For an ARM CPU, run cpu16 on the new file of each changed stage and on the original "
              "of each other one, with --inputs for that stage. Then check the whole pipeline again."))
    print(f"Wrote {len(pending)} changed files. Use the originals for unchanged stages.")
    return terminal
