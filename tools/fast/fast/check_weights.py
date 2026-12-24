"""The first line of the test: does the new file hold the old file's weights, every row with its scales, in the same layer?
Its tokenizer and its settings have to be the same as well.

A faster graph stacks matrices: q, k and v become one matrix, gate and up another. So the comparison goes by the place where a
matrix works (see check_file.matrices): the matrices of a place in one file are cut out of those in the other. Where that does not
work, because a file has stacked them head by head, every row is looked for by itself. Whether the graph takes the rows in the right
order is then left to the line logits."""
import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata

from .check_file import KIND, TYPE, Line, Refused, matrices, tables

TABLE = "table", 0
OLDEST = "min_runtime_version"  # the only setting that a new graph may change, and only upwards
STEPS = {1: "the matrix behind the attention", 2: "gate and up", 3: "down", 4: "q, k and v"}


def compare_weights(old, new, threads):
    for file in (old, new):
        _refuse_other_matrices(file.decoder)
    reference, decode = _by_place(old.decoder, "decode"), _by_place(new.decoder, "decode")
    jobs = [(_words(place, reference), reference.get(place, []), decode.get(place, []), True) for place in sorted({*reference, *decode} - {TABLE})]
    jobs.append(("the tables of the token vectors", tables(old), tables(new), None))
    main = len(jobs)
    for signature in new.decoder.signatures:
        for place, stack in _by_place(new.decoder, signature).items():
            known = {m.identity for m in decode.get(place, [])}
            if place != TABLE and (more := [m for m in stack if m.identity not in known]):
                # Usually a prompt graph reads the very matrices of decode. It may also leave out those that it does not need.
                jobs.append((f"{signature}, {_words(place, reference)}", reference.get(place, []), more, False))
    with ThreadPoolExecutor(threads) as pool:
        results = list(pool.map(lambda job: _tables(*job[1:3]) if job[3] is None else _match(*job[1:]), jobs))
        wrong = [f"{name}: {reason}" for (name, *_), (reason, _) in zip(jobs, results) if reason]
        changed = _changed_settings(old, new)
        wrong += _other_graphs(old, new) + _tokenizer(old, new) + [f"the settings: {name} is not the old file's" for name in changed if name != OLDEST]
        if wrong:
            return Line(False, wrong[0] + (f" (and {len(wrong) - 1} more)" if len(wrong) > 1 else ""), {"faults": wrong})
        pairs = [pair for _, found in results[:main] for pair in found]
        before, after = pool.map(_digest, zip(*pairs))
    rows = sum(m.rows for whole, _ in pairs for m, *_ in whole)
    reordered = sum(len(parts) > 1 and any(stop - start < m.rows for m, start, stop in parts) for _, parts in pairs)
    note = f"; {reordered} of them with the rows in another order" if reordered else ""
    note += f"; changed settings: {', '.join(changed)}" if changed else ""
    return Line(
        True,
        f"all {len(pairs)} matrices of the old file are in the new one, {rows:,} rows with their scales{note}",
        {"matrices": len(pairs), "rows": rows, "sha256_of_the_weights": {"old": before, "new": after}, "reordered": reordered, "changed_settings": changed},
    )


def _digest(wholes):
    """One sha256 over the matrices in the order of the old file. Each is given by its parts, (matrix, first row, row behind the last)."""
    digest = hashlib.sha256()
    for parts in wholes:
        for kind in ("codes", "scales", "bias"):
            for matrix, start, stop in parts:
                if (numbers := getattr(matrix, kind)) is not None:
                    digest.update(numbers[start:stop].reshape(-1))
    return digest.hexdigest()


def _by_place(graph, signature):
    places = {}
    for place, matrix in matrices(graph, signature):
        places.setdefault(place, []).append(matrix)
    return places


def _words(place, reference):
    layer, step = place
    last = max(p for p in reference if p != TABLE)
    if place == last:
        return "the matrix that gives the scores"
    if layer == 0:
        step = 4
    return f"layer {layer - 1 if step < 4 else layer}, {STEPS.get(step, f'product {step} behind the attention')}"


def _match(old, new, whole):
    """Whole matrices first, single rows if that does not work. Returns what _cut returns."""
    reason, found = _cut(old, new, whole)
    if reason and old and new and (rows := _by_rows(old, new, whole)):
        return None, rows
    return reason, found


def _by_rows(old, new, whole):
    """For each old matrix itself and the rows of the new ones that are the same, or None if a row has no partner."""
    if len({(m.columns, m.bits, m.scales is None, m.bias is None) for m in [*old, *new]}) > 1:
        return None

    def row(m, i):
        return b"".join(x[i].tobytes() for x in (m.codes, m.scales, m.bias) if x is not None)

    places, found = {}, []
    for m in new:
        for i in range(m.rows):
            places.setdefault(row(m, i), []).append((m, i))
    for m in old:
        parts = []
        for i in range(m.rows):
            if not (same := places.get(row(m, i))):
                return None
            other, n = same.pop(0)
            if parts and parts[-1][0] is other and parts[-1][2] == n:
                parts[-1] = other, parts[-1][1], n + 1
            else:
                parts.append((other, n, n + 1))
        found.append(([(m, 0, m.rows)], parts))
    return None if whole and any(places.values()) else found


def _cut(old, new, whole):
    """Cuts the larger matrices into the smaller ones. `whole`: nothing may be left over.

    Returns (what does not fit, or None; for each old matrix its own parts and the same parts in the new file)."""
    if not old or not new:
        return f"{len(old)} matrices in the old file, {len(new)} in the new one", []
    old_is_small = len(old) >= len(new)
    small, large = (old, new) if old_is_small else (new, old)
    left, found = list(small), []
    for big in large:
        row, parts = 0, []
        while row < big.rows:
            candidates = [m for m in left if m.rows <= big.rows - row]
            fit = next((m for m in candidates if _difference(m, big, row) is None), None)
            if fit is None:
                return _difference(candidates[0], big, row) if candidates else f"{big.rows - row} rows too many", []
            left.remove(fit)
            parts.append((fit, row, row + fit.rows))
            row += fit.rows
        if old_is_small:
            found += [([(m, 0, m.rows)], [(big, start, stop)]) for m, start, stop in parts]
        else:
            found.append(([(big, 0, big.rows)], [(m, 0, m.rows) for m, _, _ in parts]))
    if left and whole:
        return f"{sum(m.rows for m in left)} rows are missing", []
    order = {id(m): n for n, m in enumerate(old)}
    return None, sorted(found, key=lambda pair: order[id(pair[0][0][0])])


def _tables(old, new):
    """Each file may hold its table more than once. None may be another one, and none may be missing."""
    found = [([(m, 0, m.rows)], [(n, 0, n.rows)]) for m in old for n in [next((n for n in new if _same_table(m, n)), None)] if n]
    if len(found) < len(old) or any(not any(_same_table(m, n) for m in old) for n in new):
        return "they are not those of the old file", []
    return None, found


def _same_table(m, n):
    return m.rows == n.rows and _difference(m, n, 0) is None


def _difference(m, big, row):
    """How `m` differs from the rows of `big` that begin at `row`."""
    if (m.columns, m.bits) != (big.columns, big.bits):
        return f"{big.columns} columns in {big.bits} bits, not {m.columns} in {m.bits}"
    for what, a, b in (("numbers", m.codes, big.codes), ("scales", m.scales, big.scales), ("bias", m.bias, big.bias)):
        if a is None and b is None:
            continue
        if a is None or b is None or a.shape[1] != b.shape[1]:
            return f"another kind of {what}"
        if n := _unequal_rows(a, b[row : row + m.rows]):
            return f"{n:,} of {m.rows:,} rows have other {what}"
    return None


def _unequal_rows(a, b, at_once=1 << 24):
    step = max(1, at_once // (a.shape[1] * a.itemsize))
    return sum(int(np.any(a[i : i + step] != b[i : i + step], axis=1).sum()) for i in range(0, len(a), step))


def _refuse_other_matrices(graph):
    """A stored matrix that some other operator reads, or one that a graph computes first, would pass without a comparison."""
    products = [(sub, op) for sub in map(graph.subgraph, graph.signatures) for op in sub.operators if graph.name(op) == "FULLY_CONNECTED"]
    if computed := [sub.tensors[op.outputs[0]].name.decode() for sub, op in products if graph.stored(graph.source(sub, op.inputs[1])) is None]:
        raise Refused(f"{graph.file.path}: {len(computed)} products multiply with a matrix that is not stored as it is (the first gives {computed[0]}); these checks compare stored ones.")
    for sub in graph.model.subgraphs:
        for op in sub.operators:
            for i in op.inputs if op.inputs is not None else []:
                tensor = sub.tensors[i]
                if i >= 0 and tensor.type in (TYPE.INT8, TYPE.INT4) and graph.name(op) not in ("FULLY_CONNECTED", "EMBEDDING_LOOKUP"):
                    raise Refused(f"{graph.file.path}: the operator {graph.name(op)} works on 8-bit or 4-bit numbers; these checks compare products and tables.")


def _other_graphs(old, new):
    """The graphs beside the decoder, such as one that turns a picture into vectors, go into the new file as they are. Only one that
    looks up tokens may be missing: the decoder can do that itself, and its table is compared like all the others."""

    def content(file, graph):
        kinds = KIND.TFLiteModel, KIND.TFLiteWeights
        return [memoryview(file.bytes[begin:end]) for kind, name, begin, end in file.sections if kind in kinds and name == graph.model_type]

    faults, there = [], {graph.model_type: graph for graph in new.helpers}
    for graph in old.helpers:
        name = f"the graph {graph.model_type or 'without a name'}"
        if graph.model_type not in there:
            if not any(place == TABLE for signature in graph.signatures for place, _ in matrices(graph, signature)):
                faults.append(f"{name}: it is missing")
        elif content(old, graph) != content(new, there[graph.model_type]):
            faults.append(f"{name}: it is not the old file's")
    return faults


def _tokenizer(old, new):
    pick = lambda file: [data.tobytes() for (kind, _), data in file.others().items() if "Tokenizer" in kind]
    return [] if pick(old) == pick(new) else ["the tokenizer: it is not the old file's"]


def _changed_settings(old, new):
    """The names of the settings that differ: the chat template, the tokens that end an answer, the length of the context and more."""
    a, b = (LlmMetadata.FromString(b"".join(data.tobytes() for (kind, _), data in file.others().items() if kind == "LlmMetadataProto")) for file in (old, new))
    names = sorted({field.name for settings in (a, b) for field, _ in settings.ListFields()})
    changed = [name for name in names if getattr(a, name) != getattr(b, name)]
    if OLDEST in changed and _version(b) < _version(a):
        changed[changed.index(OLDEST)] = f"{OLDEST} (it is lower)"
    if not changed and a.SerializeToString(deterministic=True) != b.SerializeToString(deterministic=True):
        return ["one that this test does not know"]
    return changed


def _version(settings):
    return [int(part) for part in settings.min_runtime_version.split(".") if part.isdigit()]
