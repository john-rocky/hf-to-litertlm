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
from .accept import Gate, check_chain, compatible, fitted_peak, publish_all, worst_db
from .runtime import Case, CpuRunner, case_files, input_values, load_cases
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


def _run(stage, previous, arm):
    with weight_session():
        candidate = execution_model(Model(stage.path), "cpu16")
        sig = candidate.signatures[stage.sig.key]
        cases = _cases(stage, stage.train | stage.held)
        inputs = [(case, _inputs(stage, case, previous, stage.scales, forwarded=True)) for case in cases]
        if arm is None:
            measured, answers, _ = _measure(candidate, {sig.key: inputs})
            stats = measured[sig.graph]
            peaks = _peaks(candidate.model, candidate.model.subgraphs[sig.graph], stats)
            # Finish the handoff checks so the diagnostic identifies the failing case and output.
            stage.range_error = None
            try:
                fitted_peak(candidate.model, sig.graph, stats, peaks, 0)
            except Error as exc:
                stage.range_error = str(exc)
            for case, _ in inputs:
                yield case.path.name, answers[sig.key, case.path]
            return
        runner = simulated(candidate, sig, arm=arm)
        for case, values in inputs:
            yield case.path.name, runner.call(values)


def pipeline(files, links, out_dir, inputs_dir, *, margin=2, print_scales=False, check_inputs=(), allowed=()):
    if not math.isfinite(margin) or margin < 0:
        raise Error("Supply a finite nonnegative margin")
    chain = stages(files, links)
    choices = {f"{s.file}/{key}" for s in chain.values() for key in s.outgoing
               if s.graph.tensors[s.sig.outputs[key]].type in (TYPE.INT8, TYPE.INT16, TYPE.INT32, TYPE.INT64,
                                                                TYPE.UINT8, TYPE.UINT16, TYPE.UINT32, TYPE.UINT64, TYPE.BOOL)}
    if set(allowed) - choices:
        raise Error("Name a linked integer as FILE/OUTPUT with --allow-linked-difference")
    for stage in chain.values():
        compatible(stage.source.model)
        stage.allowed = {key for key in stage.outgoing if f"{stage.file}/{key}" in allowed}
    refs = calibrate(chain, inputs_dir, check_inputs)
    groups = _interfaces(chain, margin, print_scales)
    start = monotonic()
    _solve(chain, groups, margin)
    elapsed = monotonic() - start
    print(f"Solved the pipeline in {elapsed:.3f} s.", flush=True)
    pending, summaries = {}, {}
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
            stage.path = candidate.path
            with weight_session():
                ref = execution_model(candidate, "cpu16")
                selected = [(c, _inputs(stage, c, refs, stage.scales)) for c in _cases(stage, stage.train)]
                measured, answers, _ = _measure(ref, {stage.sig.key: selected})
                stats = measured[stage.sig.graph]
                peaks = _peaks(ref.model, ref.model.subgraphs[stage.sig.graph], stats)
                peak = fitted_peak(ref.model, stage.sig.graph, stats, peaks, margin)
                local = Gate(60 if plan.masks else 100)
                for (_, path), values in answers.items():
                    local.handoff(stage, path.name, refs, values)
                local.require(stage.file)
            summaries[stage.file] = (f"{stage.file} peak {plan.before:.7g} -> {peak:.7g}, {ops} -> {ops+added} ops, "
                                     f"{constants} constants")
        exact = check_chain(chain, refs, _run, None)
        try:
            scores = check_chain(chain, refs, _run, True)
            arm = True
        except (ValueError, RuntimeError):
            scores = check_chain(chain, refs, _run, False)
            arm = False
        for stage in chain.values():
            if stage.range_error:
                raise Error(f"{stage.file} {stage.range_error}. No files written")
        for file, summary in summaries.items():
            print(f"{summary}, float32 {exact[file]:.2f} dB, 16-bit floats {scores[file]:.2f} dB.", flush=True)
        publish_all(pending, publish)
    if not arm:
        print(HALF_FALLBACK + ("" if any(small_weights(stage.source.model) for stage in chain.values()) else
              " For an ARM CPU, run cpu16 on the new file of each changed stage and on the original "
              "of each other one, with --inputs for that stage. Then check the whole pipeline again."))
    print(f"Wrote {len(pending)} changed files. Use the originals for unchanged stages.")
    return worst_db(scores.values())
