"""The one change of weights that file can make, and only by name.

Make a reference with the operators of OLD and the new matrix. Both writers
and both graph comparisons can then keep their usual rules. Only the answer
tasks compare different weights.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import progress
from .check_embedder import check_embedder, is_embedder
from .container import Container
from .embedder import EMBEDDER, equal, same_numbers
from .errors import Refused, Unusable
from .find_model import find_model
from .inplace import find_decoder
from .old_graph import constant
from .pack import need_room, packed_scales, scale_layout
from .quantize import Rounded
from .read_hf import read_head
from .report import scheme
from .stored import StoredMatrix
from .weight_map import opened

FORM = "head.int4"
MARGIN = 0.00001  # less than two float32 steps at 127, for division at a rounding tie
MISSING = "The decoder has no stored output matrix of its own to replace."
WARNING = "The output weights change and answers can change. The runtime must support blockwise INT4 products and any shared INT4 token lookup."


def projection(signature):
    """Follow the score output back through changes of shape and scalar arithmetic."""
    graph = signature.graph
    made = {t: op for op in graph.operators for t in op.outputs}
    scores = signature.outputs.get("logits")
    t = scores
    seen = set()
    while t in made and t not in seen:
        seen.add(t)
        op = made[t]
        if op.kind == "FULLY_CONNECTED":
            w = op.inputs[1]
            if constant(graph, w) and len(w.shape) == 2 and w.shape[0] == scores.shape[-1]:
                return StoredMatrix(graph, w)
            break
        if op.kind not in ("RESHAPE", "CAST", "MUL", "ADD", "DIV", "TANH", "SUB", "SQUEEZE", "SLICE", "STRIDED_SLICE"):
            break
        inputs = [x for x in op.inputs if x in made and x.type.startswith("FLOAT")]
        if len(inputs) != 1:
            break
        t = inputs[0]
    return None


def tables(signature, shape):
    """Lookups by token, excluding tables indexed by position."""
    graph = signature.graph
    tokens = {signature.inputs.get("tokens")} - {None}
    for op in graph.operators:
        if op.kind == "EMBEDDING_LOOKUP" and op.inputs[0] in tokens:
            t = op.inputs[1]
            if t.shape == shape and constant(graph, t):
                yield StoredMatrix(graph, t)
        # A multimodal graph can clamp a placeholder to zero before the lookup.
        if any(t in tokens for t in op.inputs):
            tokens.update(t for t in op.outputs if t.type in ("INT32", "INT64"))


def locate(container):
    """The output matrix and every use of it or the token table, keyed by section, subgraph and tensor number."""
    decoder = find_decoder(container)
    model = opened(container, decoder)
    head = projection(model.signature("decode")) if "decode" in model.signature_names else None
    if head is None:
        raise Refused(MISSING)
    products, lookups = {}, {}
    for s in container.sections:
        if s is decoder:
            graph = model
        elif s.kind == "TFLiteModel" and s.model_type == EMBEDDER:
            graph = opened(container, s)
        else:
            continue
        for name, tab in zip(graph.signature_names, graph.table.tables(7)):
            sig, index = graph.signature(name), tab.number(4, "I")
            if s is decoder and (m := projection(sig)):
                products[s, index, m.tensor.index] = m
            for m in tables(sig, head.shape):
                lookups[s, index, m.tensor.index] = m
    return head, products, lookups


def matches(a, b):
    return same_numbers(a, b) or equal(a, b)


def verify_old(head, weight):
    """Count all misses, even when the first row already rules out this revision."""
    wrong = 0
    for start in range(0, head.shape[0], 256):
        count = min(256, head.shape[0] - start)
        x = weight.rows(start, count)
        data = head.codes(start, count)
        if head.bits > 8:
            codes = np.frombuffer(data, f"<f{head.bits // 8}").reshape(x.shape)
            fits = np.isfinite(x) & (x == codes)
        else:
            scale = np.frombuffer(head.scales(start, count), f"<f{head.scale_bits // 8}").astype("f8").reshape(count, -1, 1)
            codes = np.frombuffer(data, "i1").reshape(count, scale.shape[1], -1)
            with np.errstate(invalid="ignore", divide="ignore"):
                fits = (scale > 0) & np.isfinite(scale) & (np.abs(x.reshape(codes.shape) / scale - codes) <= 0.5 + MARGIN)
        wrong += x.size - int(fits.sum())
    if wrong:
        tolerance = "an exact match is required" if head.bits > 8 else "half a scale step is allowed, with a margin for ties"
        raise Refused(f"{wrong:,} of {head.shape[0] * head.shape[1]:,} output weights disagree with the checkpoint ({tolerance}). Use --original with the checkpoint revision that produced OLD.")


def verify_new(matrix, rounded):
    """Read back both nibbles independently and compare every scale, even in an all-zero block."""
    if matrix.shape != rounded.shape or (matrix.bits, matrix.block, matrix.scale_bits) != (4, *scale_layout(rounded)):
        if not scale_layout(rounded)[0]:
            raise Refused("The output matrix needs four bits and one FLOAT32 scale per row.")
        raise Refused("The output matrix needs four bits and one FLOAT16 scale for every 32 numbers.")
    worst = 0.0
    for run in rounded.runs(0, matrix.shape[0]):
        data = matrix.codes(*run)
        if matrix.scales(*run) != packed_scales(rounded, *run):
            raise Refused(f"The output matrix has a wrong scale in the rows starting at {run[0]}.")
        if data != rounded.round_run(run):
            raise Refused(f"The output matrix has a wrong code in the rows starting at {run[0]}.")
        pairs = np.frombuffer(data, "i1")
        codes = np.stack(((pairs << 4) >> 4, pairs >> 4), axis=1).reshape(-1, 32)
        scales = np.frombuffer(matrix.scales(*run), "<f2" if matrix.block else "<f4").astype("f8").reshape(-1, 1)
        steps = np.abs(rounded.weights.rows(*run).reshape(-1, 32) / scales - codes)
        if not steps.max() <= 0.5:
            raise Refused("A number of the new matrix differs from the original by more than half a step.")
        worst = max(worst, float(steps.max()))
    return worst


class Change:
    def __init__(self, old, original, pool, keep=False):
        """`keep` leaves a token table with the same numbers as it is, and gives the products a matrix of their own."""
        from .int2 import in_container

        progress.step("reading the old file")
        self.container = Container(old)
        head, products, lookups = locate(self.container)
        if head.bits == 4:
            raise Refused("The output matrix is already INT4. Omit --form head.int4 and --original to retune the graph with these weights.")
        if in_container(self.container):
            raise Refused("--form head.int4 cannot use an input with INT2 tensors. Use a finished file without INT2 tensors or omit both --form head.int4 and --original.")
        self.original = original
        progress.step("finding the original model")
        self.source = find_model(original, head=True)
        progress.step("reading the checkpoint")
        weight = read_head(self.source, head.shape)
        self.rounded = Rounded(weight, 4, pool, 32, "bounded")
        progress.step("checking the output matrix and token table")
        verify_old(head, weight)
        # Several signatures may give a single range of bytes different tensor numbers.
        seen = {}

        def shared(m):
            key = m.at, getattr(m, "scales_at", None), m.shape, m.bits, m.block, m.scale_bits
            if key not in seen:
                seen[key] = matches(head, m)
            return seen[key]

        self.targets = {k: m for k, m in products.items() if shared(m)}
        tied = {k: m for k, m in lookups.items() if shared(m)}
        if tied and len(tied) != len(lookups):
            raise Refused("The graphs disagree about whether the token table and output matrix hold the same numbers.")
        self.kept = tied if keep else {}
        self.tied = bool(tied) and not keep
        if self.tied:
            self.targets.update(tied)
        self.embedder_tables = {k: m for k, m in tied.items() if self.tied and is_embedder(k[0])}
        block, scale_bits = scale_layout(self.rounded)
        self.details = {"original": self.source.as_dict(), "tensor": weight.name, "shape": list(head.shape), "tied": self.tied, "table_kept": bool(self.kept),
                        "old_margin_in_steps": MARGIN, "bits": 4, "block": block, "scale_bits": scale_bits}
        self.reference = None

    def write_reference(self, folder):
        from .head_graph import write_reference

        self.reference = Path(folder) / "reference.litertlm"
        need_room(self.reference, self.container.source.size)
        progress.step("checking the old file hashes")
        self.hashes = self.container.check_hashes()
        progress.step("writing the reference file")
        write_reference(self.reference, self.container, self.targets, self.rounded, self.kept.values())

    def check(self, path):
        container = Container(path)
        head, products, lookups = locate(container)
        if self.tied and not lookups:
            raise Refused("The new file has lost the shared token table.")
        if self.kept and not (lookups and all(matches(next(iter(self.kept.values())), m) for m in lookups.values())):
            raise Refused("The token table is not the one of the old file.")
        for m in [*products.values(), *(lookups.values() if self.tied else ())]:
            if not matches(head, m):
                raise Refused("The new graphs do not read one INT4 output matrix with the same scales.")
            q = m.tensor.quantization
            if not self.details["block"]:
                if not q or m.block or q.number(4, "B") or q.vector(3)[1] != m.shape[0]:
                    raise Refused("The INT4 output matrix needs row scales and zero points of zero.")
            elif not q or not m.block or q.table(5).number(1) != -1:
                raise Refused("The INT4 output matrix must have block scales without zero points.")
        for (section, i, _), m in (products | (lookups if self.tied else {})).items():
            if not m.block:
                continue
            index = m.tensor.quantization.table(5).number(0)
            if m.tensor.model.graph(i).tensors[index].shape != (head.shape[0], head.shape[1] // 32):
                raise Refused("The output matrix has the wrong shape for its scales.")
        worst = verify_new(head, self.rounded)
        if self.embedder_tables:
            check_embedder(self.container, container, self.embedder_tables, lookups)
        return self.details | {"furthest_in_steps": worst}

    def where(self, path, plan):
        """The map must give positions in the input, never those of the temporary reference."""
        from .read_lm import read
        from .weight_map import by_content, by_matrix, stored, whole_map

        old, new = self.container, Container(path)
        section = find_decoder(old)
        if hasattr(plan, "old"):
            taken = {"head", "embed"} if self.tied else {"head"}
            rest = {k: m for k, m in read(old.source.name).matrices.items() if k not in taken}
            entries = by_matrix(rest, read(path).matrices)
        else:
            entries = by_content(opened(old, section), opened(new, find_decoder(new)))
        found = whole_map(old, new, entries, section)
        found["head"] = {"input": stored(locate(old)[0]), "output": stored(locate(new)[0])}
        return found

    def describe(self, report):
        report |= {"changed": True, "why_not": None, "head": self.details}
        report["asked_for"] = [*report["asked_for"], FORM]
        report["warnings"] = [*report["warnings"], WARNING if self.details["block"] else WARNING.replace("blockwise ", "")]
        report["needs"]["reference_bytes"] = self.container.source.size
        matrices = "the output matrix and its tied token table" if self.tied else "the output matrix"
        table = " The token table keeps its numbers, so the file holds both." if self.kept else ""
        what = f"Write {matrices} in INT4 from the original weights.{table}"
        for name in ("head", "embed") if self.tied else ("head",):
            report.setdefault("bits", {})[name] = 4
            report.setdefault("weights", {})[name] = scheme(self.rounded)
        if report["taken"]:
            report["rewrite"] = "whole"
            report["form"] = {name: parts | {"head": "int4"} for name, parts in report["form"].items()}
            report["reasons"].append(f"{FORM} writes {matrices} in INT4 from the original weights.{table}")
            report["slow"].append("the output matrix takes more than four bits per weight")
        else:
            report["edits"] = [*report["edits"], {"name": FORM, "what": what}]
            report["in_place"]["edits"] = report["edits"]
        return report


def table_kept(new):
    """The token table of a finished file says by itself whether it was left alone."""
    try:
        return any(m.bits != 4 for m in locate(Container(new))[2].values())
    except (Refused, Unusable):
        return False  # the test names the fault of that file in its own words


def prepared(a):
    """Validate the pair of options before opening any output, including the report."""
    original = getattr(a, "original", None)
    named = FORM in a.form
    if named and a.command == "model":
        raise Unusable("Use --form head.int4 with file, look or test on a finished file.")
    if named and not original:
        raise Unusable("--form head.int4 needs --original PATH.")
    if original is not None and not named:
        raise Unusable("--original needs --form head.int4.")
    if getattr(a, "keep_table", False) and not named:
        raise Unusable("--keep-table needs --form head.int4.")
    if a.command == "file" and a.old.startswith("https://"):
        raise Unusable("The command file needs a local copy of the old file.")
    a.form = [name for name in a.form if name != FORM]
    return _prepare(a, original)


@contextmanager
def _prepare(a, original):
    with ThreadPoolExecutor(getattr(a, "threads", 8)) as pool:
        keep = table_kept(a.new) if a.command == "test" else a.keep_table
        a.change = Change(a.file if a.command == "look" else a.old, original, pool, keep)
        if a.command == "look":
            yield
        else:
            with TemporaryDirectory(prefix="fast-head-") as folder:
                a.change.write_reference(folder)
                yield


def checks_for(change, original, reference, new):
    """Use the usual proofs against the adjusted reference. Ask the actual old file every answer task too."""
    from .check import _lines
    from .check_answers import compare_answers
    from .check_file import Line
    from .check_pair import edited_pair

    try:
        details = change.check(new.path)
    except (Refused, Unusable) as why:
        failure = Line(False, str(why))
        return (lambda gpu, threads, *, no_gpu=False: [("weights", failure)]), False
    checked_embedder = bool(change.embedder_tables)
    pair = edited_pair(reference.path, new.path, head=True, checked_embedder=checked_embedder, original=original)
    changed = "output matrix and its tied token table" if details["tied"] else "output matrix"

    def lines(gpu, threads, *, no_gpu=False):
        checks = pair[0](gpu, threads, no_gpu=no_gpu) if pair else _lines(reference, new, gpu, threads, original, checked_embedder=checked_embedder, no_gpu=no_gpu)
        for name, line in checks:
            if name in ("numbers", "weights"):
                name = "weights"
                if line.passed:
                    text = f"For the INT4 {changed}, the largest checkpoint error is {details['furthest_in_steps']:.9g} scale steps"
                    text += f" and all other weights match the input file. Against the adjusted old graph, {line.sentence}"
                    line = Line(True, text, line.details | {"head": details, "furthest_in_steps": details["furthest_in_steps"]})
            elif name in ("logits", "states"):
                line = line._replace(sentence=f"Against the old graph with the new {changed}, " + line.sentence)
            elif pair and name == "answers":
                name = "runtime"
            yield name, line
        if pair:
            slots = min(reference.decoder.slots(), new.decoder.slots())
            for backend in ("cpu", "gpu") if gpu else ("cpu",):
                progress.step("checking answers against the old file")
                yield "answers", compare_answers(original, new.path, slots, backend, threads, changed=True)

    return lines, new.only_on_a_gpu or bool(pair and pair[1])
