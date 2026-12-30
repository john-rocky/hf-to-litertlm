"""Try rewrites, checking every candidate against the original CPU answers."""

from dataclasses import dataclass, field, replace
from functools import partial
from hashlib import blake2b
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import pickle
import platform
import re
import shlex
import shutil
from statistics import median
import sys
import tempfile
from time import monotonic, perf_counter

import numpy as np

from .accept import CutComparison, Gate, fast_failure, publish_all, require_copy, settled
from .cut import (
    compare_on_random_inputs, cut, finish_forms, fitting, masked_lengths, proven_length, real_entries, same_on_cpu, shortest_forms, suggestions,
)
from .deconv import deconv
from .fuse import ATTENTION_BLOCKS, fuse
from .model import (
    NO_PAIR, OP, Error, Model, publish, code, ensure_destination, fused_attention, has_cpu16, mark_cpu16, shape,
    small_weights, staging,
)
from .norm import normalize
from .probe import random_values
from .weights import execution_model, weight_session
from .worker import isolated
from .runtime import (THREADS, Case, CompiledRunner, CpuRunner, compile_model, input_values, split_cases,
                      matched, worst_db)
from .trim import SELECTORS, WORTH, trim
from .transforms import constant, convert_weights, fully_connect, join, lift, mean, split


SPEED_PARTS = ("layernorm", "attention", "attention-flash", "qkv", "glu")
PARTS = (*SPEED_PARTS, ATTENTION_BLOCKS)
SPEED = ("trim", "lift", "fc", *SPEED_PARTS, "half", "int8")
STEP_ERRORS = (ValueError, RuntimeError, OSError, TypeError, KeyError, IndexError)


def tool_command(*args):
    tool = sys.argv[0] if Path(sys.argv[0]).name == "faster.py" else "faster.py"
    return shlex.join(["uv", "run", tool, *map(str, args)])


def _faster(step, before, after, noise):
    return after <= before * (0.85 if step == "cut" else 0.98) and before - after > noise


def _noise(a, b, c, d):
    """Largest deviation from the midpoint of either pair of repeated timings."""
    return max(abs(a - d), abs(b - c)) / 2


def decide(step, db, minimum, before, after, old_bytes, new_bytes, noise=0):
    """before and after are the best old and worst new medians."""
    if step == "int8":
        return "preview"
    if not db >= minimum:
        return "answers differ"
    if _faster(step, before, after, noise):
        return "faster"
    if step not in ("cut", "deconv") and new_bytes * 10 <= old_bytes * 9 and after <= before * 1.02:
        return "smaller"
    return "too little gain"


def closeness(row, limit):
    """How close all outputs are together, so that a repair which mends some of the cases counts."""
    values = [o["db"] for o in row["outputs"]] or [row["db"]]
    return sum(float(np.clip(db, -20, limit)) if db == db else -20 for db in values) / len(values)


@dataclass
class Form:
    key: str                         # signature in the original
    target: str                      # signature in the file being tested
    cases: list                      # (case name, full inputs, real length or None)
    old: int = 0
    new: int = 0
    random: bool = False
    limit: int = 0                    # usable entries, excluding required padding
    work: Path = None
    joint: tuple = ()                 # sequences cut together
    masked: bool = False
    linked: tuple = ()                # rates of the same sequence
    counts: dict = field(default_factory=dict)  # (case name, length) to its real entries, under None for `valid` alone


def full_forms(source, cases, work):
    selected = matched(source, cases) if cases else {}
    forms = []
    for key, sig in source.signatures.items():
        samples, counts = [], {}
        if cases:
            samples = [(str(case.path), values, real_entries(sig, case)) for case, values in selected[key]]
            for case, _ in selected[key]:
                own = {int(k[6:]) for k in case.values if re.fullmatch(r"valid_[1-9]\d*", k) and k not in sig.inputs}
                counts.update({(str(case.path), old): real_entries(sig, case, old) for old in (None, *own)})
        random = not samples
        if random:
            samples = [(f"random {seed + 1}", random_values(source, sig, seed=seed), None)
                       for seed in range(2)]
        forms.append(Form(key, key, samples, random=random, work=work, counts=counts))
    return forms


def lengths(old, new, shortest, backend, fit=lambda n: n):
    floor = shortest or max(8, (old + 15) // 16)
    while new >= floor:
        length = fit(new)
        if length >= floor and not (backend.startswith("gpu") and 37 <= length <= 40):
            yield length
        new //= 2


def disagreement(row):
    return "inconclusive" if row.get("reason") or not row.get("exercised", True) else "answers differ"


def _inputs(model, sig, values, shorten):
    if shorten:
        graph = model.model.subgraphs[sig.graph]
        values = {k: values[k][tuple(map(slice, shape(graph.tensors[i])))] for k, i in sig.inputs.items()}
    return input_values(model, sig, values)


def references(base, form, dual=False):
    """Only the private work directory is shared between checks. Probe names can repeat."""
    runner = fast = None
    for name, values, valid in form.cases:
        key = blake2b(pickle.dumps((base.path, form.key, values), protocol=5)).hexdigest()
        path = form.work / (f"reference-pair-{key}" if dual else f"reference-{key}")
        if not path.exists():
            runner = runner or CpuRunner(base, base.signatures[form.key], reference=True)
            answers = runner.call(values)
            if dual:
                fast = fast or CpuRunner(base, base.signatures[form.key])
                answers = answers, fast.call(values)
            with staging(path) as temp, temp.open("wb") as stream:
                pickle.dump(answers, stream, protocol=5)
            del answers
        with path.open("rb") as stream:
            yield name, values, valid, pickle.load(stream)


def compare(original, candidate, forms, backend, minimum=60):
    base = Model(original)
    model = base if original == candidate else Model(candidate)
    compiled = compile_model(candidate, backend) if backend != "cpu" else None
    dual = backend == "cpu" and small_weights(base.model)
    outputs, gate = [], Gate(minimum if dual else None)
    reason = None
    for form in forms:
        left, right = base.signatures[form.key], model.signatures[form.target]
        if not form.cases:
            raise Error(f"Supply cases for {form.key}")
        if (left.inputs.keys() != right.inputs.keys() or not left.outputs
                or left.outputs.keys() != right.outputs.keys()):
            raise Error("The input or output names changed")
        runner = (CompiledRunner(model, right, backend, compiled) if compiled else CpuRunner(model, right, reference=dual))
        fast = CpuRunner(model, right) if dual else None
        comparison = CutComparison(base, left, model, right, form.old, form.linked, form.random) if form.new else None
        first = {}
        for name, values, valid, truth in references(base, form, dual):
            actual = _inputs(model, right, values, form.new)
            prefix, extra = comparison.prefix if comparison else None, None
            if dual:
                truth, old_fast = truth
                extra = old_fast, fast.call(actual)
            if extra and settled(*extra, prefix, valid):
                (truth, answers), extra = extra, None
            else:
                if compiled:
                    runner.prepare(actual)
                answers = runner.call(actual)
            metrics = gate.compare(left, name, truth, answers, prefix=prefix, valid=valid, fast=extra)
            for label, i in left.outputs.items():
                db, _, bad, _, _ = metrics[label][:5]
                if bad:
                    reason = "non-finite reference"
                outputs.append(dict(signature=form.target, case=name, output=label, db=db, reference_bad=bad))
                if dual and (failure := fast_failure(metrics[label], minimum)):
                    outputs[-1]["fast_failure"] = failure
                if form.new and form.random:
                    graph = base.model.subgraphs[left.graph]
                    if i in graph.inputs or not constant(base.model, graph.tensors[i]):
                        # The second probe is shorter. Remember just the shared prefix's digest.
                        common, _ = comparison.prefix(label, truth[label], answers[label], form.cases[-1][2])
                        if common.dtype.kind in "fc":
                            common = common + 0  # Signed zeros compare equal.
                        data = pickle.dumps(common.tolist()) if common.dtype.hasobject else common.tobytes()
                        digest = blake2b(data).digest()
                        if first.get(label) == digest:
                            reason = reason or f"{label} unchanged"
                        first[label] = digest
                        del common, data
            del truth
        if form.new and form.random and not first:
            reason = reason or "no computed outputs"
    result = dict(db=gate.db, outputs=outputs, exercised=not reason, reason=reason)
    if gate.fast_failure and not gate.failures:
        result["fast_failure"] = gate.fast_failure
    return result


TURN_SECONDS = .3  # a dozen calls of a small model take less than a tenth, and one interruption moves their median


def measure(path, forms, backend, rounds, original, seconds=0, *, threads=THREADS):
    """Run each form once per round, rotating cases. Only the time-based extension stops at 500 rounds."""
    model = Model(path)
    compiled = compile_model(path, backend, threads=threads)
    jobs = []
    for form in forms:
        sig = model.signatures[form.key if original else form.target]
        runner = CompiledRunner(model, sig, backend, compiled, timing=True)
        cases = [(name, _inputs(model, sig, values, form.new and not original))
                 for name, values, _ in form.cases]
        runner.prepare(cases[0][1])
        runner.call(cases[0][1])
        jobs.append((runner, cases, dict(signature=sig.key, samples_ms=[], cases=[])))
    samples = []
    begun = perf_counter()
    while len(samples) < rounds or len(samples) < 500 and perf_counter() - begun < seconds:
        i = len(samples)
        total = 0
        for runner, cases, row in jobs:
            name, values = cases[i % len(cases)]
            runner.prepare(values)
            start = perf_counter()
            runner.call(values)
            elapsed = (perf_counter() - start) * 1000
            total += elapsed
            row["samples_ms"].append(elapsed)
            row["cases"].append(name)
        samples.append(total)
    for _, _, row in jobs:
        row["median_ms"] = median(row["samples_ms"])
    return dict(samples_ms=samples, median_ms=median(samples), forms=[row for _, _, row in jobs])


def time_pair(row, old, new, forms, backend, rounds, *, original=False):
    """Time both files twice. If a file disagrees with itself, time again and keep the quieter attempt, whatever it says."""
    threads = row.get("threads", THREADS)
    worker = measure if threads == THREADS else partial(measure, threads=threads)
    unrest, seconds = math.inf, TURN_SECONDS
    for _ in range(2):
        turns = []
        for side in ("old", "new", "new", "old"):
            before = side == "old"
            # The first turn sets the number of rounds, so that every turn runs the same cases equally often.
            result = isolated(worker, old if before else new, forms, backend, rounds, before and original, seconds)
            rounds, seconds = max(rounds, len(result["samples_ms"])), 0
            turns.append(dict(side=side, **result))
        a, b, c, d = (t["median_ms"] for t in turns)
        found = max(abs(a - d) / min(a, d), abs(b - c) / min(b, c))
        if found < unrest:
            unrest = found
            row.update(turns=turns, before=min(a, d), after=max(b, c), noise_ms=_noise(a, b, c, d))
        if unrest <= .1:
            break


def rewrite(step, src, dst, cases):
    if step == "trim":
        message, _, _ = trim(src, dst, cases=cases, least=WORTH)
        return message
    if step == "layout":
        from .layout import layout
        count, _, _ = layout(src, dst, cases=cases)
        return f"{count} inverse transposes replaced" if count else None
    if step == "deconv":
        changed, _, _, _ = deconv(src, dst, cases=cases)
        return f"{len(changed)} TRANSPOSE_CONV replaced" if changed else None
    if step in ("half", "int8"):
        result = convert_weights(src, dst, step)
        return f"{step} weights, {result['bytes']:,} bytes"
    if step == "norm":
        result = normalize(src, dst, cases)
        return f"{sum(bool(n['exponent']) for n in result['norms'])} norms scaled"
    if step == "fit16":
        from .fit16 import fit16
        result = fit16(src, dst, cases, unmeasured=True)
        kept = f", no inputs for {', '.join(result['unmeasured'])}" if result["unmeasured"] else ""
        return f"{result['constants']} constants scaled, {result['added']} MULs added{kept}"
    function, key, change = {
        "split": (split, "split", "products split"),
        "mean": (mean, "means", "sums replaced"),
        "lift": (lift, "lifted", "products lifted"),
        "fc": (fully_connect, "matmuls", "products replaced"),
    }[step]
    return f"{function(src, dst)[key]} {change}"


def _table(rows):
    lines = ["| Step | Change | ms before | ms after | dB | Result |", "|---|---|---:|---:|---:|---|"]
    skipped = []
    for row in rows:
        if row["result"] == "inapplicable" and row["step"] != "fit16":
            skipped.append(row["step"])
            continue
        times = [f"{row[k]:.3g}" if k in row else "–" for k in ("before", "after")]
        db = f"{row['db']:.2f}" if "db" in row and not row.get("reason") else "–"
        result = row["result"]
        if row.get("reason"):
            result += f" ({row['reason']})"
        if row.get("fast_failure"):
            result += f" ({row['fast_failure']})"
        cells = (row["step"], row["change"], *times, db, result)
        lines.append("| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |")
    if skipped:
        lines.extend(["", "Nothing to do for: " + ", ".join(skipped) + "."])
    return "\n".join(lines)


def _json(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, list):
        return [_json(v) for v in value]
    if isinstance(value, dict):
        return {k: _json(v) for k, v in value.items()}
    return value


class Expired(Exception):
    pass


class Run:
    def __init__(self, args, work):
        self.args = args
        self.cpu16_limit = args.min_db if args.min_db is not None else 30
        if args.min_db is None:
            args.min_db = 30 if args.backend.endswith("16") else 60
        self.exact = max(60, args.min_db)
        if not args.backend.endswith("16"):
            args.min_db = self.exact
        self.deadline = monotonic() + args.minutes * 60
        self.work, self.out = work, args.out.absolute()
        self.delivery = work / "delivery"
        self.delivery.mkdir()
        self.original = self.best = Path(args.file).absolute()
        self.inputs = [str(Path(p).absolute()) for p in args.inputs or ()]
        self.held = []
        self.source = None
        self.rows, self.kept, self.cuts = [], [], []
        self.first = {}  # by signature, the length that `valid` alone counts
        self.notes = []
        self.replay = self.out / "replay"
        if self.replay.exists() or self.replay.is_symlink():
            self.replay = self.out / f"replay-{work.name.removeprefix('.auto-')}"
        self.status = ""
        self.unchanged = f"The original is already the best of the files tried on {args.backend}."
        self.remaining = ["original"]
        self.file = None
        self.join_command = None
        self.timings = ""

    def path(self, path):
        return path if path == self.original or path.parent == self.out else self.replay / path.name

    def start(self, name, change="–"):
        if monotonic() >= self.deadline:
            raise Expired
        print(f"Trying {name}.", flush=True)
        row = dict(step=name, change=change, result="interrupted")
        self.rows.append(row)
        return row

    def check(self, row, candidate, forms, backend=None):
        backend = backend or self.args.backend
        low = backend.endswith("16")
        rounded = low and bool(self.kept) and self.kept[-1]["step"] == "half"
        # A cut or join must still preserve the CPU answers of the rounded file.
        base = self.best if rounded and row["step"] != "int8" else self.original
        reference = execution_model(self.source, backend).path
        checked = exact_candidate = candidate
        if reference != self.original or low and row["step"] == "int8":
            proposed = Model(candidate)
            checked = execution_model(proposed, backend, candidate=True).path
            if low:
                base = reference if base == self.original else execution_model(Model(base), backend).path
                exact_candidate = execution_model(proposed, backend).path
        if low and exact_candidate != base and row["step"] != "half":
            result = isolated(compare, base, exact_candidate, forms, "cpu")
            row["cpu_db"] = result["db"]
            if not result["exercised"] or not result["db"] >= self.exact:
                row.update(result, changed_on_cpu=True)
                return False
        limits = (self.exact,) if backend == "cpu" and self.exact != 60 and small_weights(self.source.model) else ()
        result = isolated(compare, reference, checked, forms, backend, *limits)
        row.pop("fast_failure", None)
        row.update(result)
        if result.get("fast_failure"):
            return False
        if low and (row["step"] == "half" or rounded and row["step"] in ("final check", "best check")):
            row["change"] += f" ({backend}, at most 1 dB loss)"
            # Full forms come first in the join, in the same case and output order.
            before = self.before_rounding["outputs"]
            if any(b["db"] < a["db"] - 1 for a, b in zip(before, row["outputs"][:len(before)], strict=True)):
                return False
        return result["exercised"] and result["db"] >= (self.args.min_db if low else self.exact)

    def time(self, row, old, new, forms, *, original=False):
        row["threads"] = self.args.threads
        time_pair(row, old, new, forms, self.args.backend, self.args.rounds, original=original)

    def uncalibrated(self):
        """Signatures that no calibration case reaches."""
        return [form.key for form in self.full if form.random or all(name in self.held for name, *_ in form.cases)]

    def held_check(self, src, dst, inputs, limit, partial):
        """Check the cases that the cpu16 command does not see."""
        flags = ["--unmeasured"] if partial else []
        if limit != 30:
            flags.extend(["--min-db", limit])
        command = tool_command("check", src, dst, "--backend", "cpu16", "--inputs", *inputs, *flags)
        self.notes.append(f"Check the held inputs separately. {command}")
        return command

    def rewrite_command(self, step, src, dst, *, max_keys=None):
        flags = ["--parts", step] if step in PARTS else []
        if max_keys is not None:
            flags.extend(["--max-keys", max_keys])
        if self.inputs and (step in PARTS or step in ("norm", "fit16", "deconv", "layout", "trim")):
            flags.extend(["--inputs", *self.inputs])
        if step == "fit16" and self.uncalibrated():
            flags.append("--unmeasured")
        return tool_command("fuse" if step in PARTS else step, self.path(src), self.path(dst), *flags)

    def apply_step(self, step, src, dst):
        if step not in PARTS:
            return rewrite(step, src, dst, self.cases)
        result = fuse(src, dst, [step], cases=self.cases)
        rows = {id(row): row for row in result["signatures"].values()}
        count = sum(row["parts"][step][0] for row in rows.values())
        for (keys, reason), skipped in result["key_skips"].items():
            retry = self.out / f"{step}-{keys}.tflite"
            command = self.rewrite_command(step, src, retry, max_keys=keys)
            self.notes.append(f"{step} skipped {skipped} for {reason} To try it anyway, run {command}")
        if count:
            return f"{count} attention groups split" if step == ATTENTION_BLOCKS else f"{count} patterns fused"

    def trial(self, step, *, repair=False):
        row = self.start(step)
        if step == "attention-flash" and any(r["step"] == "attention" for r in self.kept):
            row["result"] = "excluded"
            return
        if step in ("int8", "attention", "attention-flash") and self.args.backend == "cpu16":
            row["result"] = "excluded"
            return
        dst = self.work / f"{step}.tflite"
        # Avoid a second rounding if half won. Time int8 against the current best.
        src = self.before_half if step == "int8" else self.best
        row["command"] = self.rewrite_command(step, src, dst)
        try:
            change = self.apply_step(step, src, dst)
            if not change:
                row["result"] = "inapplicable"
                return
            row.update(change=change, old_bytes=self.best.stat().st_size, new_bytes=dst.stat().st_size)
            good = self.check(row, dst, self.full)
            if not row["exercised"]:
                row["result"] = disagreement(row)
                return
            if repair:
                # Two faults can hide each other, so an exact rewrite stays unless it makes the answers worse.
                gain = closeness(row, self.args.min_db) - closeness(self.last, self.args.min_db)
                if row.get("changed_on_cpu") or gain < 0 and not good:
                    row["result"] = "answers differ" if row.get("changed_on_cpu") else "worse"
                    return
                row["result"] = "agrees" if good else "closer" if gain > 1 else "no closer, kept"
            else:
                if not good and step != "int8":
                    row["result"] = disagreement(row)
                    return
                self.time(row, self.best, dst, self.full)
                row["result"] = decide(step, row["db"], self.args.min_db, row["before"], row["after"],
                                       row["old_bytes"], row["new_bytes"], row.get("noise_ms", 0))
                if step == "deconv" and self.args.keep_deconv and row["result"] == "too little gain":
                    row["result"] = "requested"
                elif row["result"] not in ("faster", "smaller"):
                    return
            self.best, self.last = dst, row
            self.kept.append(row)
        except STEP_ERRORS as exc:
            # These commands signal an empty match by refusing to write a file.
            empty = ("Choose a model with ", "Export decomposed LayerNorm or RMSNorm because norm found no",
                     "Supply representative cases that require rescaling")
            row["result"] = "inapplicable" if str(exc).startswith(empty) else _reason(exc)
        finally:
            if dst != self.best:
                dst.unlink(missing_ok=True)

    def prune(self):
        for omit in self.kept.copy():
            if len(self.kept) == 1:
                break
            row = self.start("without " + omit["step"])
            folder = self.work / omit["step"]
            src, commands = self.original, []
            try:
                folder.mkdir()
                for kept in self.kept:
                    if kept is omit:
                        continue
                    step = kept["step"]
                    dst = folder / f"{step}.tflite"
                    self.apply_step(step, src, dst)
                    commands.append(self.rewrite_command(step, src, dst))
                    src = dst
                if not self.check(row, src, self.full):
                    row["result"] = disagreement(row)
                    continue
                row["result"], omit["result"] = "agrees", "not needed"
                self.kept.remove(omit)
                for kept, replay in zip(self.kept, commands):
                    kept["command"] = replay
                self.best, self.last = src, row
            except STEP_ERRORS as exc:
                row["result"] = _reason(exc)

    def repair(self, repairs):
        first = self.start("original", self.args.backend)
        try:
            passed = self.check(first, self.original, self.full)
            self.last = first
            first["result"] = "agrees" if passed else disagreement(first)
        except (Error, OSError) as exc:
            first["result"] = _reason(exc)
        self.remaining.pop(0)
        if first.get("exercised"):
            while self.last["db"] < self.args.min_db and self.remaining[0] in repairs:
                self.trial(self.remaining[0], repair=True)
                self.remaining.pop(0)
            if self.last["db"] >= self.args.min_db and not self.last.get("fast_failure"):
                self.prune()
                return True
        if first.get("reason") == "non-finite reference":
            self.status = "The original CPU answers were non-finite. Try different inputs before tuning."
            return False
        self.status = f"Could not confirm the answers on {self.args.backend}. Stopped before tuning."
        self.remaining = [b for b in ("gpu32", "cpu") if b != self.args.backend]
        while self.remaining:
            backend = self.remaining[0]
            row = self.start(backend, "original")
            try:
                if self.check(row, self.original, self.full, backend):
                    row["result"] = "agrees"
                    self.status += f" The original agrees on {backend}."
                    break
                row["result"] = disagreement(row)
            except (Error, OSError) as exc:
                row["result"] = _reason(exc)
            self.remaining.pop(0)
        return False

    def probe(self, row, dst, form, plan):
        details = {}
        new = form.new
        rows, limit = compare_on_random_inputs(self.best, dst, form.key, form.old, plan.axes,
                                               (new, max(1, new * 3 // 4)), self.exact, details=details,
                                               lengths=plan.lengths, linked=form.linked)
        row["probes"] = [dict(case=name, output=label, db=m[0], reference_bad=m[2], candidate_bad=m[3])
                         for name, label, m in rows]
        for skipped in details.get("skipped", []):
            self.notes.append(f"{row['step']} skipped the {skipped}.")
        if not limit:
            row["reason"] = details["reason"]
            if rows:
                row["db"] = worst_db(p["db"] for p in row["probes"])
                if row["db"] >= self.exact:
                    for name, label, metrics in rows:
                        if failure := fast_failure(metrics, self.exact):
                            row["fast_failure"] = f"{form.key}/{label} on {name}: {failure}"
                            break
            return
        sig = self.source.signatures[form.key]
        form.limit = limit
        form.cases = [(str(c.path), input_values(self.source, sig, c.values), int(c.values["valid"]))
                      for c in details["cases"]]

    def save_case(self, tag, key, values):
        # Qualify every input, including a model input literally named "valid".
        path = self.out / "cases" / f"{tag}.npz"
        local = self.delivery / "cases" / path.name
        local.parent.mkdir(exist_ok=True)
        with staging(local) as temp, temp.open("wb") as stream:
            np.savez(stream, **{f"{key}/{k}": value for k, value in values.items()})
        return path

    def check_short(self, row, dst, form, plan):
        """Discard failures and longer cases, then recheck the retained cases on the app backend."""
        def agrees(*case):
            # Keep a probe local to this comparison, out of the report and timing set.
            return self.check({"step": row["step"], "change": ""}, dst, [replace(form, cases=[case])])

        cpu = same_on_cpu(self.best, dst, self.source.signatures[form.key], self.exact, primary=form.old, linked=form.linked)
        passed = bool(form.cases) and self.check(row, dst, [form])
        while form.cases and not (form.random or form.masked or row.get("reason")):
            floor = self.exact if row.get("changed_on_cpu") else self.args.min_db
            wrong = {o["case"] for o in row["outputs"] if not o["db"] >= floor or o.get("fast_failure")}
            agreed = [name not in wrong for name, _, _ in form.cases]
            if not passed and all(agreed):
                return False
            form.limit, form.cases = proven_length(
                self.best, form.key, form.old, form.new, plan.axes, form.cases, agreed, cpu, agrees,
                lengths=plan.lengths, linked=form.linked)
            if not form.cases:
                return False
            if passed:
                break
            # CPU failure can hide a second, shorter failure on the backend.
            row.pop("changed_on_cpu", None)
            passed = self.check(row, dst, [form])
            if passed:
                break
        return passed

    def real(self, full, name, old):
        """`valid` alone counts the first length that `look` names. Any other one needs a number of its own."""
        alone = full.counts.get((name, None)) if self.first.get(full.key, old) == old else None
        return full.counts.get((name, old), alone)

    def shorten(self, full, old, new, axes, longer, *, joint=None, masked=False):
        labels = [f"{a}={b}" for a, b in (joint or {old: new}).items()]
        label = " ".join(labels)
        row = self.start("cut " + label, full.key)
        dst = self.work / f"cut-{len(self.rows)}.tflite"
        flags = [f"--signature={full.key}", "--min-db", self.exact]
        if axes:
            flags.extend(f"--axis={key}:{i}" for key, positions in axes.items() for i in positions)
        counted = [(name, values, self.real(full, name, old)) for name, values, _ in full.cases]
        cases = [] if full.random else [case for case in counted if case[2] is None or case[2] <= new]
        if masked:
            # A scalar valid can refer to a different stream. Check every
            # retained output, including padding, on all the supplied cases.
            cases = [(name, values, None) for name, values, _ in full.cases]
        form = replace(full, old=old, new=new, limit=new, cases=cases, random=not cases,
                       joint=tuple(joint.items()) if joint else (), masked=masked)
        if cases:
            # `cut` must not take a number that belongs to another length.
            told = {name for (name, _), count in full.counts.items() if count}
            paths = [self.save_case(f"{dst.stem}-{i}", full.key, values) if valid is None and name in told else name
                     for i, (name, values, valid) in enumerate(cases)]
            flags.extend(["--inputs", *paths])
        elif self.inputs:
            row["change"] += " (random)"
        row["command"] = tool_command("cut", self.path(self.best), self.path(dst), *labels, *flags)
        try:
            result = cut(self.best, dst, old, new, full.key, axes, lengths=joint)
            row["notes"] = result["notes"]
            plan = result["plan"]
            form.linked = plan.linked
            if form.random:
                self.probe(row, dst, form, plan)
                if form.cases:
                    row["limit"] = form.limit
                    row["change"] += f", up to {form.limit}"
                    if form.limit * 2 < new:
                        row["result"] = "below half"
                        return None
            if not self.check_short(row, dst, form, plan):
                row["result"] = disagreement(row)
                if row["result"] == "answers differ" and any(word in note for note in result["notes"]
                       for word in ("mean along", "sum along", "normalizes over")):
                    row["show"] = True
                    if self.best == self.original:
                        row["command"] = tool_command("cut", self.best, self.out / dst.name, *labels, *flags)
                return None
            if not form.random:
                row["limit"] = form.limit
                row["change"] += ", masked inputs" if masked else f", up to {form.limit}"
                if form.limit * 2 < new:
                    row["result"] = "not filled"
                    return longer
            self.time(row, longer, dst, [form])
            row["result"] = decide("cut", row["db"], self.args.min_db, row["before"], row["after"],
                                   longer.stat().st_size, dst.stat().st_size, row.get("noise_ms", 0))
            if row["result"] == "faster":
                self.cuts.append((dst, form, row))
                return dst
            if form.linked and row["after"] >= row["before"]:
                return None
            return longer  # A further halving may clear the time threshold.
        except STEP_ERRORS as exc:
            row["result"] = _reason(exc)
            return None
        finally:
            if row["result"] != "faster":
                dst.unlink(missing_ok=True)

    def lengths(self):
        full = {form.key: form for form in self.full}
        proposed = set()
        for form in self.full:
            if form.random:
                continue
            samples = [values for name, values, _ in form.cases if name not in self.held]
            sig = self.source.signatures[form.key]
            masks = list(masked_lengths(self.source, sig, samples))
            empty = [label for label, _, used, _ in masks if not used]
            if not empty and len({old for _, old, _, _ in masks}) < 2:
                continue
            joint, selected = {}, {}
            for label, old, used, axes in masks:
                # For a nonempty mask, retain a power-of-two bucket large
                # enough for all training cases, including holes in the mask.
                floor = self.args.shortest or (8 if used else 1)
                target = max(floor, 1 << (used - 1).bit_length()) if used else floor
                if target < old:
                    joint[old] = max(target, joint.get(old, 1))
                    selected.update(axes)
            if joint and (empty or len(joint) > 1):
                old, new = next(iter(joint.items()))
                self.shorten(form, old, new, selected, self.best, joint=joint, masked=True)
                graph = self.source.model.subgraphs[sig.graph]
                every = {k: axes for k, i in sig.inputs.items()
                         if (axes := [a for a, n in enumerate(shape(graph.tensors[i])) if n in joint])}
                if self.rows[-1].get("db") is None and every != selected:
                    # No file came out. An input without a mask can hold the same sequence. Drop this try and its cases.
                    for path in (self.delivery / "cases").glob(f"cut-{len(self.rows)}-*.npz"):
                        path.unlink()
                    self.rows.pop()
                    self.shorten(form, old, new, every, self.best, joint=joint, masked=True)
                proposed.add(form.key)
        # Without a mask hint, try the first legal size of each independent
        # length together. Keep the individual searches and their thresholds.
        choices = list(self.choices())
        for sig, old, *_ in choices:
            first, counts = self.first.setdefault(sig.key, old), full[sig.key].counts
            if first != old and any(counts.values()) and not any(length == old for _, length in counts):
                self.notes.append(f"{sig.key} has several lengths, and valid counts the entries of {first}. "
                                  f"Add valid_{old} to the inputs to compare forms shorter than {old} only up to their real entries.")
        for key, form in full.items():
            if key in proposed:
                continue
            joint, selected = {}, {}
            for sig, old, steps, axes, linked in choices:
                if sig.key != key or linked:
                    continue
                if steps:
                    joint[old] = steps[0]
                    if axes:
                        for label, positions in axes.items():
                            selected.setdefault(label, []).extend(positions)
            if len(joint) > 1:
                old, new = next(iter(joint.items()))
                self.shorten(form, old, new, selected or None, self.best, joint=joint)
        for sig, old, steps, axes, _ in choices:
            longer = self.best
            for new in steps:
                self.remaining[0] = f"cut {sig.key} {old}={new} and further lengths"
                longer = self.shorten(full[sig.key], old, new, axes, longer)
                if longer is None:
                    break

    def choices(self):
        """The lengths that can be cut, each with the sizes to try. Halving alone can leave part of a group."""
        source = Model(self.best)
        for sig, old, first, axes, linked in suggestions(source):
            fit = partial(fitting, source, old, signature=sig.key, axes=axes)
            yield sig, old, list(lengths(old, first, self.args.shortest, self.args.backend, fit)), axes, linked

    def assemble(self):
        self.cuts = shortest_forms(
            ((path, form, row), (form.key, form.masked), form.joint or ((form.old, form.new),), form.limit)
            for path, form, row in self.cuts)
        if not self.cuts:
            return self.best, self.full
        single = (len(self.full) == 1 and len({form.old for _, form, _ in self.cuts}) == 1
                  and not any(form.joint for _, form, _ in self.cuts))
        forms, specs, commands = [], [], []
        names = set(self.source.signatures)
        for path, form in ([(self.best, f) for f in self.full] + [(p, f) for p, f, _ in self.cuts]):
            if form.joint:
                suffix = "masked" if form.masked else "joint"
                name = f"{form.key}-{suffix}-" + "-".join(
                    f"{a}to{form.limit if a == form.old else b}" for a, b in form.joint)
            elif single:
                name = str(form.limit or self.cuts[0][1].old)
            else:
                name = f"{form.key}-{form.old}-{form.limit}" if form.new else form.key
            while form.new and not single and name in names:
                name += "-new"
            names.add(name)
            forms.append(replace(form, target=name))
            suffix, checked = f":{form.key}" if len(self.full) > 1 else "", path
            if form.new and suffix:  # the printed `cut` renames a signature whose number is above its limit
                staged, renamed = finish_forms(path, self.work / f"{path.stem}-named.tflite",
                                               {form.key: (form.key, {form.old: form.new})}, {form.key: form.limit})
                if staged:
                    checked, suffix = staged.path, f":{renamed[form.key]}"
            specs.append(f"{name}={checked}{suffix}")
            commands.append(f"{name}={self.path(path)}{suffix}")
        dst = self.work / "joined.tflite"
        if not self.join_command:
            join(dst, specs)
        self.join_command = tool_command("join", self.path(dst), *commands)
        return dst, forms

    def save(self, path):
        name = f"{self.original.stem}.new.tflite"
        destination = self.delivery / name
        self.copy = shlex.join(["cp", "-n", str(self.path(path)), str(self.replay / name)])
        copied = None
        try:
            with staging(destination, [self.original]) as temporary:
                shutil.copyfile(path, temporary)
                require_copy(path, temporary)
                copied = temporary.stat()
            self.file = name
        except KeyboardInterrupt:
            # The interrupt can arrive after the atomic link but before staging returns.
            if copied and destination.exists() and os.path.samestat(destination.stat(), copied):
                self.file = name
            raise

    def offer_cpu16(self, path, forms):
        if self.args.backend != "cpu" or monotonic() >= self.deadline:
            return
        if not self.inputs:
            self.notes.append("cpu16 needs --inputs. Skipped the optional check.")
            return
        source = Model(path)
        if has_cpu16(source.model) or small_weights(source.model) or fused_attention(source.model):
            return
        row = self.start("cpu16", f"16-bit check at {self.cpu16_limit:g} dB")
        try:
            from .roots import protect
            measured = [form for form in forms if not form.random]
            picked = {key: [] for key in source.signatures}
            held = set(self.held)
            checks = {}
            for form in measured:
                sig = source.signatures[form.target]
                train, test = picked[form.target], []
                for name, values, _ in form.cases:
                    actual = _inputs(source, sig, values, form.new)
                    samples = test if name in held else train
                    samples.append((Case(Path(name), actual), actual))
                if test:
                    checks[form.target] = test
            missing = {key for key, samples in picked.items() if not samples}
            protect(source, picked, self.args.unmeasured or missing <= checks.keys(), report=self.notes.append)
            marked = mark_cpu16(source, self.work / "cpu16.tflite")
            reference = execution_model(self.source, "cpu16")
            candidate = execution_model(marked, "cpu16", candidate=True)
            row.update(isolated(compare, reference.path, candidate.path, measured, "cpu16"))
            if not (row["exercised"] and row["db"] >= self.cpu16_limit):
                row["result"] = disagreement(row)
                return
            src = self.out / self.file if self.file else self.original
            dst = self.out / f"{self.original.stem}.cpu16.tflite"

            def paths(groups):
                if not self.cuts:
                    return list(dict.fromkeys(c.path for samples in groups.values() for c, _ in samples))
                return [self.save_case(f"{'held-' if str(c.path) in held else ''}cpu16-{i}-{j}", key, actual)
                        for i, key in enumerate(source.signatures)
                        for j, (c, actual) in enumerate(groups.get(key, ()))]

            inputs = paths(picked) if held or self.cuts else self.inputs
            flags = ["--unmeasured"] if missing else []
            row.update(result="optional", command=tool_command("cpu16", src, dst, *flags,
                       "--min-db", self.cpu16_limit, "--inputs", *inputs))
            self.notes.append(f"Test for a cpu16 speed gain on an ARM CPU with FP16. {row['command']}")
            if checks:
                row["check"] = self.held_check(src, dst, paths(checks), self.cpu16_limit, len(checks) < len(picked))
        except STEP_ERRORS as exc:
            row["result"] = _reason(exc)

    def search(self):
        self.source = Model(self.original)
        if (self.args.backend == "cpu16" or has_cpu16(self.source.model)) and small_weights(self.source.model):
            raise Error(f"{NO_PAIR}. Choose --backend cpu, or start from a file without 8-bit weights")
        self.cases, held = split_cases(self.inputs, [Path(p).absolute() for p in self.args.check_inputs])
        if held:
            self.inputs = [str(c.path.absolute()) for c in self.cases]
            self.notes.append(f"Using {len(self.cases)} calibration cases and {len(held)} held cases.")
        self.held = [str(c.path.absolute()) for c in held]
        self.full = full_forms(self.source, self.cases + held, self.work)
        if self.inputs:
            for form in self.full:
                if form.random:
                    self.notes.append(f"No real inputs matched {form.key}. Using random inputs for this signature.")
        repairs = ["fit16"] if self.args.backend.endswith("16") and self.inputs else []
        repairs.extend(["split", "mean"])
        if self.inputs:
            repairs.append("norm")
        if self.args.backend == "gpu16" and any(code(op) == OP.SOFTMAX for op in self.source.model.operatorCodes):
            repairs.append(ATTENTION_BLOCKS)
        kinds = {code(op) for op in self.source.model.operatorCodes}
        speed = [step for step in SPEED if step != "trim" or kinds & SELECTORS]
        if self.args.backend.startswith("cpu"):
            if OP.TRANSPOSE in kinds:
                speed.insert(0, "layout")
            if OP.TRANSPOSE_CONV in kinds:
                speed.insert(0, "deconv")
        self.remaining.extend([*repairs, *speed, "lengths", "final check"])
        if not self.repair(repairs):
            return 1
        repaired = bool(self.kept)
        self.remaining = [*speed, "lengths", "final check"]
        for step in speed:
            if step == "half":
                self.before_half, self.before_rounding = self.best, self.last
            self.trial(step)
            self.remaining.pop(0)
        if monotonic() >= self.deadline:
            raise Expired
        self.lengths()
        self.remaining.pop(0)
        if not self.kept and not self.cuts:
            self.status = self.unchanged
            self.offer_cpu16(self.original, self.full)
            return 0
        row = self.start("final check")
        try:
            path, forms = self.assemble()
            row["change"] = f"{len(forms)} form(s)"
            if not self.check(row, path, forms):
                row["result"] = disagreement(row)
                self.status = "The last comparison failed. No final file was written."
                return 1
            self.time(row, self.original, path, forms, original=True)
            faster, summary = self.summary(row, forms)
            smaller = path.stat().st_size < self.original.stat().st_size
            requested = any(r["result"] == "requested" for r in self.kept)
            if not (repaired or self.cuts or smaller or faster or requested):
                row["result"] = "no gain"
                self.status = self.unchanged
                self.offer_cpu16(self.original, self.full)
                return 0
            self.save(path)
            row["result"] = "verified"
            gains = [text for ok, text in ((repaired, "repaired"), (faster, "faster"), (smaller, "smaller"),
                     (self.cuts, "with shorter forms")) if ok]
            detail = " (" + ", ".join(gains) + ")" if gains else ""
            self.status = f"Wrote {self.file}{detail}." + summary
        except STEP_ERRORS as exc:
            row["result"] = _reason(exc)
            self.status = "The last check failed. No final file was written."
            return 1
        self.offer_cpu16(path, forms)
        return 0

    def summary(self, row, forms):
        turns = row.get("turns", [])
        lines = ["| form | original ms | new ms |", "|---|---:|---:|"]
        times = []
        faster = False
        for i, form in enumerate(forms):
            if turns and all("forms" in t for t in turns):
                a, b, c, d = (t["forms"][i]["median_ms"] for t in turns)
                old, new = min(a, d), max(b, c)
                noise = _noise(a, b, c, d)
            else:
                old, new = row["before"], row["after"]
                noise = row.get("noise_ms", 0)
            faster |= _faster("cut" if form.new else "full", old, new, noise)
            times.append((old, new))
            label = form.target.replace("|", r"\|")
            if form.random:
                label += " (random)"
            lines.append(f"| {label} | {old:.4g} | {new:.4g} |")
        self.timings = "\n".join(lines)
        if not self.inputs:
            return faster, ""

        # A real case can appear under every longer form. Count it once at
        # the shortest usable form, including any padding needed for lookahead.
        counts = [0] * len(forms)
        for full in self.full:
            if full.random:
                continue
            for name, *_ in full.cases:
                if name in self.held:
                    continue
                eligible = [i for i, f in enumerate(forms) if f.key == full.key and not f.random
                            and (not f.new or f.masked or (self.real(full, name, f.old) or math.inf) <= f.limit
                                 and any(case == name for case, _, _ in f.cases))]
                i = min(eligible, key=lambda j: forms[j].limit or math.inf)
                counts[i] += 1
        i = counts.index(max(counts))
        old, new = times[i]
        return faster, (f" Form {forms[i].target} was used most often ({counts[i]} case(s)), "
                        f"at {old/new:.3g}× the original speed on {self.args.backend}.")

    def run(self):
        try:
            code = self.search()
        except (KeyboardInterrupt, Expired) as exc:
            interrupted = isinstance(exc, KeyboardInterrupt)
            self.status = "Interrupted." if interrupted else "Time ran out."
            if self.remaining and not self.file:
                self.status += " Steps left to try include " + ", ".join(self.remaining) + "."
            code = 130 if interrupted else 0
            if self.file:
                self.status += f" Already wrote {self.file}."
            elif self.kept or self.cuts:
                row = dict(step="best check", change="–", result="interrupted")
                self.rows.append(row)
                try:
                    path, forms = self.assemble()
                    row["change"] = f"{len(forms)} form(s)"
                    if self.check(row, path, forms):
                        self.save(path)
                        row["result"] = "verified"
                        self.status += f" Saved {self.file} after checking the answers."
                    else:
                        row["result"] = disagreement(row)
                        self.status += " The answers did not pass. No file was saved."
                except STEP_ERRORS as error:
                    row["result"] = _reason(error)
                    self.status += " Could not verify and save a file."
                except KeyboardInterrupt:
                    code = 130
                    self.status += f" Already wrote {self.file}." if self.file else " Stopped without saving."
            else:
                self.status += " No change was kept."
        self.report()
        return code

    def report(self):
        commands = [shlex.join(["mkdir", str(self.replay)])]
        commands.extend(row["command"] for row in self.kept)
        if self.join_command:
            commands.extend(row["command"] for _, _, row in self.cuts)
            commands.append(self.join_command)
        if self.file:
            commands.append(self.copy)
        cuts = [r["command"] for r in self.rows if r.get("show")]
        extras = [r["command"] for r in self.rows if r["step"] == "int8" and "command" in r
                  and r["result"] != "inapplicable"]
        table = _table(self.rows)
        if self.timings:
            table += "\n\n" + self.timings
        if (self.args.backend == "cpu16" and self.source and not has_cpu16(self.source.model)
                and (self.file or self.status == self.unchanged)):
            path = self.out / self.file if self.file else self.original
            # The cases do not fit the shorter forms. Their answers were checked above.
            inputs = (["--min-db", self.args.min_db, "--inputs", *self.inputs]
                      if self.inputs and not self.cuts else [])
            if inputs and self.uncalibrated():
                if any(form.random for form in self.full):
                    self.notes.append("The mark holds for the whole file, but the command checks only the signatures that have real inputs. "
                                      "Supply cases for the others and remove --unmeasured to check them too.")
                inputs.insert(0, "--unmeasured")
            elif self.cuts:
                self.notes.append("This command tries random numbers. For a checked cpu16 repair, add --inputs "
                                  "with cases sliced for each form using SIGNATURE/NAME keys "
                                  f"and --min-db {self.args.min_db:g}.")
            marked = self.out / f"{self.original.stem}.cpu16.tflite"
            self.notes.append("By default, an ARM CPU uses 16-bit floats only for a file with the mark. Add it with "
                              + tool_command("cpu16", path, marked, *inputs))
            if inputs and self.held:
                self.held_check(path, marked, self.held, self.args.min_db, any(
                    not any(name in self.held for name, *_ in form.cases) for form in self.full))
        tail = "Check the answers in your app. Time each form on the device you use."
        if not self.inputs:
            tail += " Real inputs have not been tried."
        md = [f"# {self.original.name} on {self.args.backend}"]
        warnings = []
        if cuts:
            warning = ("The model may average over padding. Shorter forms may be right. "
                       "Compare each with the original model.")
            if self.kept:
                warning += " Run the replay commands in report.md first."
            md.extend([warning, "    " + "\n    ".join(cuts)])
            warnings.append(warning + " " + "  •  ".join(cuts))
        md.extend([table, self.status, *self.notes])
        if self.cuts and any(r["step"] == "final check" and "after" in r for r in self.rows):
            md.append("The last timing counts one call per form, with the same inputs padded for the original.")
        if self.file or len(commands) > 1 or extras:
            md.extend(["Run these commands once to rebuild the file in a new directory." if self.file else
                       "These steps did not produce a verified file.", "    " + "\n    ".join(commands)])
        else:
            commands = []
        if extras:
            md.extend(["Other commands to try separately.", "    " + "\n    ".join(extras)])
        md.append(tail)
        versions = dict(python=platform.python_version(), numpy=np.__version__, litert=version("ai-edge-litert"))
        report = dict(original=str(self.original), file=self.file, backend=self.args.backend,
                      machine={k: v for k, v in platform.uname()._asdict().items() if k != "node"}, versions=versions, rounds=self.args.rounds,
                      threads=self.args.threads, minutes=self.args.minutes, shortest=self.args.shortest, min_db=self.args.min_db, inputs=self.inputs,
                      check_inputs=self.held, steps=self.rows, commands=commands, status=self.status, notes=warnings + self.notes)
        with staging(self.delivery / "report.json") as temp:
            temp.write_text(json.dumps(_json(report), allow_nan=False, indent=2) + "\n", encoding="utf-8")
        with staging(self.delivery / "report.md") as temp:
            temp.write_text("\n\n".join(md) + "\n", encoding="utf-8")
        pending = {self.out / path.relative_to(self.delivery): path
                   for path in self.delivery.rglob("*") if path.is_file()}
        for dst in pending:
            dst.parent.mkdir(exist_ok=True)
            ensure_destination(dst, [self.original])
        publish_all(pending, publish)
        print(table, *self.notes, tail, *warnings, self.status, sep="\n")


def _reason(exc):
    return " ".join(str(exc).split()).rstrip(".") or type(exc).__name__


@weight_session()
def auto(args):
    if args.minutes < 0:
        raise Error("Choose a non-negative number of minutes")
    args.out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.file).stem
    for name in ("report.md", "report.json", f"{stem}.new.tflite"):
        ensure_destination(args.out / name, [args.file])
    with tempfile.TemporaryDirectory(dir=args.out.absolute(), prefix=".auto-") as work:
        previous = tempfile.tempdir
        try:
            tempfile.tempdir = work  # fc and weight conversion use the default temporary directory.
            return Run(args, Path(work)).run()
        finally:
            tempfile.tempdir = previous
