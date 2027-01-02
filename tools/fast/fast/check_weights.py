"""The first line of the test: does the new file hold the old file's weights, every row with its scales, in the same layer?
Its tokenizer may gain the line end step. Its settings may ask for a later runtime and put bare end tokens last.

A faster graph stacks matrices: q, k and v become one matrix, gate and up another. So the comparison goes by the place where a
matrix works (see check_file.matrices): the matrices of a place in one file are cut out of those in the other. Where that does not
work, because a file has stacked them head by head, every row is looked for by itself. Whether the graph takes the rows in the right
order is then left to the line logits."""
import copy
import hashlib
import mmap
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from litert_lm_builder.runtime.proto.llm_metadata_pb2 import LlmMetadata

from .check_file import KIND, TYPE, Line, Refused, changes_of_basis, last_for_the_caches, matrices, tables
from .embedder import EMBEDDER

TABLE = "table", 0
OLDEST = "min_runtime_version"  # may change only upwards
STEPS = {1: "the matrix behind the attention", 2: "gate and up", 3: "down", 4: "q, k and v"}


def compare_weights(old, new, threads, *, checked_embedder=False, related=True):
    """`related`: one file was made from the other. Two files of one model that two programs have written are compared by their weights alone: their states may
    have other names, their settings may differ, and one may keep rows in floats that the other holds rounded. The line tells the last two. Such a file has
    prompt graphs of its own: each has to hold the matrices of its decode, all of them up to the last cache."""
    from .container import Container
    from .thought_marks import matches
    from .check_lift import for_weights, without_lift
    from .check_half import fault, for_cpu

    if related and getattr(new, "tuned", False) and not getattr(old, "tuned", False):
        return Line(False, "tuning changed the weights. Use test MODEL NEW with the original checkpoint folder")
    for file in (old, new):
        if problem := fault(file):
            return problem
    old, new = for_cpu(old), for_cpu(new)
    if getattr(old, "kv_scales", {}) != getattr(new, "kv_scales", {}):
        return Line(False, "the files have different types or scales for the keys and values")

    named = lambda found: found if related else {name.rpartition("_")[2]: data for name, data in found.items()}

    try:  # two programs may ask a GPU for other floats, and either may have lifted small scales for that
        old, new = (old, for_weights(old, new)) if related else (without_lift(old), without_lift(new))
    except Refused as why:
        return Line(False, str(why))
    from .check_experts import fingerprints

    seen = {old: set(), new: set()}
    expert_inputs = {file: set() for file in seen}
    try:
        experts = fingerprints(old.decoder, expert_inputs[old])
        from .bias_proof import match

        shifted = match(old, new, experts, fingerprints(new.decoder, expert_inputs[new]))
        if shifted is None:
            return Line(False, "the routers, expert codes, scales, options or factors differ", {"different_weights": True})
    except Refused as why:
        return Line(False, str(why))
    if experts and hasattr(mmap, "MADV_DONTNEED"):
        # The next check opens its own mappings. Release the pages brought
        # in by hashing the banks of experts before that process starts.
        for file in seen:
            if hasattr(file.map, "madvise"):
                file.map.madvise(mmap.MADV_DONTNEED)
    signs = set(changes_of_basis(old.decoder, "decode").values())
    if signs != set(changes_of_basis(new.decoder, "decode").values()):
        return Line(False, "the signs of the changes of basis differ", {"different_weights": True})
    filters = named(_filters(old.decoder, "decode", seen[old]))
    if filters != named(_filters(new.decoder, "decode", seen[new])):
        return Line(False, "the convolution filters of decode differ in their bytes or their layers", {"different_weights": True})
    books = _codebooks(old.decoder, "decode")
    bare = 0
    for file in (old, new):
        for signature in file.decoder.signatures:
            if books is None or _codebooks(file.decoder, signature) != books:
                return Line(False, f"the Sage-NCP codebooks of {signature} differ from the old decode", {"different_weights": True})
        if signs and any(set(changes_of_basis(file.decoder, name).values()) - signs for name in file.decoder.signatures):
            return Line(False, "a prompt graph changes the signs of a projection")
        if filters and (file is new or seen[file] or not related):
            for signature in file.decoder.signatures:
                if signature == "decode":
                    continue
                found = named(_filters(file.decoder, signature, seen[file]))
                bare += not found
                for port, data in found.items():
                    if data != filters.get(port):
                        return Line(False, f"the convolution filter for {port} of {signature} differs from that of decode")
        _refuse_other_matrices(file.decoder, seen[file] | expert_inputs[file])
    reference, decode = _by_place(old.decoder, "decode"), _by_place(new.decoder, "decode")
    jobs = [(_words(place, reference), reference.get(place, []), decode.get(place, []), True) for place in sorted({*reference, *decode} - {TABLE})]
    try:
        jobs.append(("the tables of the token vectors", tables(old), tables(new), None))
    except Refused as why:
        return Line(False, str(why))
    main = len(jobs)
    lacks = []
    for file, own, whose in ((new, decode, ""), (old, reference, " of the old file")):
        last = None if related else last_for_the_caches(file.decoder, "decode")
        for signature in file.decoder.signatures:
            places = _by_place(file.decoder, signature)
            if not related:
                lacks += [f"{signature}{whose}, {_words(place, reference)}: {n:,} rows of decode are missing" for place, n in _left_out(places, own, last)]
            for place, stack in places.items():
                known = Counter(m.identity for m in own.get(place, []))
                if place != TABLE and Counter(m.identity for m in stack) - known:
                    # Usually a prompt graph reads the very matrices of decode. It may also leave out those that it does not need.
                    jobs.append((f"{signature}{whose}, {_words(place, reference)}", own.get(place, []), stack, False))
    with ThreadPoolExecutor(threads) as pool:
        results = list(pool.map(lambda job: _tables(*job[1:3]) if job[3] is None else _match(*job[1:], related), jobs))
        wrong = [f"{name}: {reason}" for (name, *_), (reason, *_) in zip(jobs, results) if reason] + lacks
        changed = _changed_settings(old, new)
        if related and "per_layer_embeddings" in old.decoder.ports("decode")[0]:
            for name in new.decoder.signatures:
                source = name if name in old.decoder.signatures else "decode"
                short = "logits" in old.decoder.ports(source)[1] and "logits" not in new.decoder.ports(name)[1]
                if _layer_constants(old.decoder, source, short) != _layer_constants(new.decoder, name):
                    wrong.append(f"{name} has different gains or layer scalars")
        if related and old.spread != new.spread:
            wrong.append("the note model_spread is not the old file's")
        wrong += _other_graphs(old, new, checked_embedder or not related)  # two programs make this graph for other prompts; its table is compared above
        if related:
            tokenizer = _tokenizer(old, new)
            if "channels" in changed and matches(Container(memoryview(old.map)), Container(memoryview(new.map)), "0"):
                changed, tokenizer = [key for key in changed if key not in ("channels", "stop_tokens")], []
            wrong += tokenizer + [f"the settings: {name} is not the old file's" for name in changed if name != OLDEST]
        if wrong:
            details = {"faults": wrong}
            if related and any(reason for reason, *_ in results):
                details["different_weights"] = True
            if related and results[main - 1][0] and not tokenizer:
                details["different_token_tables"] = True
            return Line(False, wrong[0] + (f" (and {len(wrong) - 1} more)" if len(wrong) > 1 else ""), details)
        pairs = [pair for _, found, *_ in results[:main] for pair in found]
        before, after = pool.map(_digest, zip(*pairs))
    rows, there = sum(stop - start for whole, _ in pairs for _, start, stop in whole), sum(m.rows for _, stack, *_ in jobs[:main] for m in stack)
    rounded = Counter(words for _, _, *told in results[:main] for words in told)
    apart = Counter(words for _, _, *told in results[main:] for words in told)
    reordered = sum(len(parts) > 1 and any(stop - start < m.rows for m, start, stop in parts) for _, parts in pairs)
    note = f"; {reordered} of them with the rows in another order" if reordered else ""
    note += "".join(f"; in {n} places {words}" for words, n in rounded.items())
    note += "".join(f"; in {n} places of the prompt graphs {words}" for words, n in apart.items())
    note += f"; all {len(experts)} sets of routers and experts byte for byte" if experts else ""
    if shifted:
        note += f" except for {shifted} exact ranking offsets"
    note += f"; all {len(filters)} convolution filters byte for byte" if filters else ""
    note += f" in decode, none compared in {bare} prompt graphs of the two files" if filters and bare and not related else ""
    note += f"; changed settings: {', '.join(changed)}" if changed else ""
    note += "; another tokenizer" if not related and _tokenizer(old, new) else ""
    return Line(
        True,
        f"{'all ' if rows == there else ''}{len(pairs)} matrices of the old file are in the new one, {rows:,} rows with their scales{note}",
        {"expert_bias_shifts": shifted, "matrices": len(pairs), "rows": rows, "sha256_of_the_weights": {"old": before, "new": after}, "reordered": reordered, "rounded": dict(rounded), "changed_settings": changed},
    )


def _left_out(places, decode, last):
    """[(place, rows)]: what a prompt graph lacks of the matrices of decode. It writes every cache, so it needs everything up to `last`, the last product that
    a cache takes in. If it goes on behind that, it has to hold everything up to its own last place. Of the last place itself a part is enough: the keys and values."""
    rows = lambda stack: sum({m.identity: m.rows for m in stack}.values())
    order = lambda place: (place[0], place[1] if place[1] > 0 else -place[1] - 0.5)  # a change of basis stands in front of the matrix that it belongs to
    seen, own = (sorted((place for place in side if place != TABLE), key=order) for side in (places, decode))
    if not seen:
        return []
    end = max(order(place) for place in (seen[-1], last) if place)
    found = [(place, rows(decode[place]) - rows(places.get(place, []))) for place in own if order(place) <= end]
    return [(place, n) for place, n in found if n > 0 and (order(place) < end or place not in places)]


def _channels(graph, tensor, expanded=None):
    """Keep both bytes and scales. Check the kernel's float copy against their product."""
    data, q = graph.stored(tensor), tensor.quantization
    if (tensor.type != TYPE.INT8 or data is None or q is None or q.quantizedDimension != 3
            or q.scale is None or len(q.scale) != tensor.shape[-1] or data.size != 4 * len(q.scale)
            or not (np.isfinite(q.scale) & (q.scale > 0)).all() or np.any(q.zeroPoint)):
        raise Refused("The convolution needs four signed bytes per channel with one positive scale.")
    if expanded is not None and (data.view("i1").reshape(4, -1) * q.scale).tobytes() != expanded.tobytes():
        raise Refused("The convolution filter of the body and its copy for a GPU differ.")
    return data.tobytes(), q.scale.tobytes()


def _codebooks(graph, signature):
    """Sage multiplies the prediction scores by a stored table for each head."""
    inputs, outputs = graph.ports(signature)
    if "kv_cache_c_pool" not in inputs:
        return []
    sub = graph.subgraph(signature)
    source = {(graph.name(op), i): op.inputs for op in sub.operators for i in op.outputs}
    # Follow the concept history past its extra row and the summaries, in head order.
    try:
        delayed = source["odml.short_conv_step", outputs["kv_cache_c_concept"]][0]
        rows = source["CONCATENATION", delayed][0]
        concept = source["CONCATENATION", rows][0]
        parts = source.get(("CONCATENATION", concept), [concept])
        tables = [graph.source(sub, source["BATCH_MATMUL", part][1]) for part in parts]
    except (KeyError, IndexError):
        return None
    result = []
    for t in tables:
        if (data := graph.stored(t)) is None:
            return None
        result.append((t.type, tuple(t.shape), data.tobytes()))
    return result


def _filters(graph, signature, seen):
    """The bytes for each state in time order. Decode uses one filter, even when a prompt uses separate rows."""
    sub, result = graph.subgraph(signature), {}
    ports = {i: name for name, i in graph.ports(signature)[0].items() if name.startswith(("kv_cache_c_", "kv_cache_lc_", "kv_cache_mc_"))}
    if not ports:
        return result
    for op in sub.operators:
        if graph.name(op) == "SELECT_V2" and op.inputs[2] in ports:  # some graphs empty the state themselves in front of the first token
            zeros = graph.stored(sub.tensors[op.inputs[1]])
            if zeros is not None and not zeros.any():
                ports[op.outputs[0]] = ports[op.inputs[2]]
        if graph.name(op) == "odml.short_conv_step":
            name, tensor = ports.get(op.inputs[1]), sub.tensors[op.inputs[2]]
            data = graph.stored(tensor)
            if name is None or name in result or data is None or tensor.type != TYPE.FLOAT32:
                raise Refused(f"The short convolutions of {signature} need one constant filter per state.")
            if tensor.shape[0] > 1:  # files for LiteRT-LM 0.19 keep the numbers of a channel side by side
                data = np.ascontiguousarray(data.view("f4").reshape(int(tensor.shape[0]), -1).T).reshape(-1).view("u1")
            body = graph.model.subgraphs[op.builtinOptions2.decompositionSubgraphIndex]
            widened = {p.outputs[0]: p for p in body.operators if graph.name(p) == "DEQUANTIZE"}
            for part in body.operators:
                if graph.name(part) == "DEPTHWISE_CONV_2D":
                    if part.inputs[1] in widened:
                        expand = widened[part.inputs[1]]
                        result[name] = _channels(graph, body.tensors[expand.inputs[0]], data)
                        seen.add((id(expand), 0))
                    inside = graph.stored(body.tensors[part.inputs[1]])
                    if inside is not None and inside.tobytes() != data.tobytes():
                        raise Refused(f"The body for {name} has a different filter from the one a GPU reads.")
            if tensor.shape[1] == 5:
                first = 4 * int(tensor.shape[-1])
                if data[:first].any():
                    raise Refused(f"The oldest row of the extended filter of {name} has to be zero.")
                data = data[first:]
            result.setdefault(name, data.tobytes())
        elif (signature == "decode" or seen) and graph.name(op) == "CONCATENATION" and op.inputs[0] in ports:
            # Follow the history through changes of shape to the filter product.
            uses = {op.outputs[0]}
            for part in sub.operators:
                if not len(part.inputs) or part.inputs[0] not in uses:
                    continue
                kind = graph.name(part)
                if kind in ("RESHAPE", "TRANSPOSE") or ports[op.inputs[0]].startswith("kv_cache_mc_") and kind in ("SLICE", "PAD"):
                    uses.add(part.outputs[0])
                if kind in ("DEPTHWISE_CONV_2D", "MUL"):
                    tensor = sub.tensors[part.inputs[1]]
                    if tensor.type == TYPE.INT8 and kind == "DEPTHWISE_CONV_2D":
                        result[ports[op.inputs[0]]] = _channels(graph, tensor)
                        seen.add((id(part), 1))
                        continue
                    rows = graph.constant(tensor).reshape(tensor.shape)
                    result[ports[op.inputs[0]]] = (rows[0].T if kind == "MUL" else rows).tobytes()
    if (signature == "decode" or result) and set(result) != set(ports.values()):
        raise Refused(f"The convolution filters of {signature} do not match its states.")
    return result


def _digest(wholes):
    """One sha256 over the matrices in the order of the old file. Each is given by its parts, (matrix, first row, row behind the last)."""
    digest = hashlib.sha256()
    for parts in wholes:
        added = any(_added(matrix, start, stop).any() for matrix, start, stop in parts)
        for kind in ("codes", "scales"):
            for matrix, start, stop in parts:
                field = "raw_scales" if kind == "scales" and matrix.bits == 2 else kind
                if (numbers := getattr(matrix, field)) is not None:
                    digest.update(numbers[start:stop].reshape(-1))
        for matrix, start, stop in parts if added else ():
            digest.update(_added(matrix, start, stop).reshape(-1))
    return digest.hexdigest()


def _added(m, start, stop):
    """What is added to the results of these rows: nothing and zeros are the same."""
    return np.zeros((stop - start, 1), "<f4") if m.bias is None else (m.bias[start:stop] + 0).astype("<f4")


def _by_place(graph, signature):
    places = {}
    gates = _gates(graph, signature)
    for place, matrix in matrices(graph, signature):
        places.setdefault(place, []).extend(gates.get(matrix, [matrix]))
    return places


def _gates(graph, signature):
    """Put the kernel's time bias back with its projection, where the open graph stores it.
    Split a stack into views so that all three sets of rows and scales are checked separately."""
    sub = graph.subgraph(signature)
    made = {i: op for op in sub.operators for i in op.outputs}
    found = {}
    for op in sub.operators:
        if graph.name(op) != "odml.gated_delta_block":
            continue
        gate = made[op.inputs[1]]
        if graph.name(gate) == "CONCATENATION":
            gate = made[gate.inputs[-1]]
        if graph.name(gate) != "FULLY_CONNECTED":
            raise Refused("The gate of a linear layer needs a matrix product.")
        matrix = graph.matrix(sub, gate)
        bias = graph.constant(sub.tensors[op.inputs[3]])
        if matrix.bias is not None:
            if bias.any():
                raise Refused("The time bias stands in both the projection and the linear layer.")
            continue
        h = len(bias)
        if matrix.rows not in (h, 2 * h, h * (2 + int(sub.tensors[op.inputs[5]].shape[-1]))):
            raise Refused("The rows of the gates do not fit the time bias.")
        parts = found[matrix] = []
        at = 0
        for end in (matrix.rows - 2 * h, matrix.rows - h, matrix.rows):
            if end <= 0:
                continue
            part = copy.copy(matrix)
            part.rows, part.codes = end - at, matrix.codes[at:end]
            if matrix.scales is not None:
                part.scales = matrix.scales[at:end]
                if matrix.bits == 2:
                    part.raw_scales = matrix.raw_scales[at:end]
            if end == matrix.rows:
                part.bias = bias.reshape(h, 1)
            part.identity = matrix.identity, at, end, bias.tobytes()
            parts.append(part)
            at = end
    for matrix, bias in _added_behind(graph, sub):
        if matrix not in found:
            part = copy.copy(matrix)
            part.bias, part.identity = bias.reshape(-1, 1), (matrix.identity, bias.tobytes())
            found[matrix] = [part]
    return found


def _added_behind(graph, sub):
    """[(matrix, bias)] of the products that get a bias from operators of their own, by itself or after the padding has gone out of the result.
    An exporter writes prompt graphs with the mask in between, and the graph for one token with the bias in the product or right behind it.
    Everything that is added counts, also what the product adds itself. A matrix that gets different vectors, or a vector in one product only, is left as it is."""
    plain = lambda op: not getattr(op.builtinOptions, "fusedActivationFunction", 0)
    readers, found = {}, {}
    for op in sub.operators:
        for i in op.inputs if op.inputs is not None else []:
            readers.setdefault(i, []).append(op)
    for op in sub.operators:
        if graph.name(op) != "FULLY_CONNECTED":
            continue
        matrix, before, added, mask = graph.matrix(sub, op), op, [], ["MUL", "ADD"]
        while True:
            here = before.outputs[0]
            after = readers.get(here, [])
            if not plain(before) or here in sub.outputs or len(after) != 1 or len(after[0].inputs) != 2:
                break
            before, = after
            kind, other = graph.name(before), sub.tensors[next((i for i in before.inputs if i != here), here)]
            if other.shape is None or not len(other.shape):
                break
            if graph.stored(other) is not None:
                if kind != "ADD" or other.type != TYPE.FLOAT32 or not int(np.prod(other.shape)) == other.shape[-1] == matrix.rows:
                    break
                added.append(graph.constant(other).reshape(-1))
            elif added or not mask or kind != mask.pop(0) or other.shape[-1] != 1:
                break
        if added and matrix.bias is not None:
            added.insert(0, matrix.bias.reshape(-1))
        found.setdefault(matrix, []).append(sum(added[1:], added[0]) if added else None)
    return [(matrix, first) for matrix, (first, *rest) in found.items() if first is not None and all(x is not None and np.array_equal(x, first) for x in rest)]


def _words(place, reference):
    layer, step = place
    if step < 0:
        return "a change of basis"
    last = max(p for p in reference if p != TABLE)
    if place == last:
        return "the matrix that gives the scores"
    if last[1] == 5 and place == (last[0], 4):
        return "the matrix in front of the output matrix"  # of a model with a spread hidden state
    if layer < last[0] and (layer, 5) in reference:
        if step == 4:
            return f"the correction of the last norm before layer {layer}"
        if step == 5:
            return f"layer {layer}, q, k and v"
    if layer == 0:
        step = 4
    return f"layer {layer - 1 if step < 4 else layer}, {STEPS.get(step, f'product {step} behind the attention')}"


def _match(old, new, whole, related=True):
    """Whole matrices first, single rows if that does not work. Returns what _cut returns."""
    reason, found = _cut(old, new, whole)
    if reason and old and new and (rows := _by_rows(old, new, whole)):
        return None, rows
    if related or not (reason and old and new):
        return reason, found
    for old, new, told in ((old, new, []), (_idle(old), _idle(new), ["blocks that hold zeros alone have another scale, which changes no number"])):
        if told and (rows := _by_rows(old, new, whole)):
            return None, rows, *told
        if whole and (rounded := _rounded(old, new)):
            return None, *rounded, *told
        if not whole:  # a prompt graph may cut its rows in another way, and add a bias by an operator of its own
            bare, some = (any(_added(m, 0, m.rows).any() for m in side) for side in (new, old))
            bare = some and not bare
            old = [copy.copy(m) for m in old]
            for m in old:
                m.bias = None if bare else m.bias
            rows = _by_rows(old, new, False, alone := ([], []))
            if not alone[1]:
                return None, rows, *told, *["the products add no bias, and whether another operator adds it is not checked"] * bare
    return reason, found


def _idle(stack):
    """These matrices with 0 for each scale whose block holds zeros alone. One that is not finite stays: zeros times it are no numbers."""
    found = []
    for m in stack:
        if m.bits in (4, 8) and m.scales is not None:
            m = copy.copy(m)
            m.scales = np.where(m.codes.reshape(m.rows, m.scales.shape[1], -1).any(2) | ~np.isfinite(m.scales), m.scales, 0)
        found.append(m)
    return found


def _by_rows(old, new, whole, alone=None):
    """For each old matrix its rows and those of the new ones that are the same, or None if a row has no partner.
    `alone`, two empty lists, takes the rows of the old and of the new matrices without a partner instead."""
    if whole and alone is None and len({(m.columns, m.bits, layout(m)) for m in [*old, *new]}) > 1:
        return None
    added = {id(m): _added(m, 0, m.rows) for m in [*old, *new]}

    def row(m, i):
        scales = m.raw_scales if m.bits == 2 else m.scales
        return m.columns, m.bits, layout(m), b"".join(x[i].tobytes() for x in (m.codes, scales, added[id(m)]) if x is not None)

    def add(runs, m, i):
        if runs and runs[-1][0] is m and runs[-1][2] == i:
            runs[-1] = m, runs[-1][1], i + 1
        else:
            runs.append((m, i, i + 1))

    places, found = {}, []
    for m in new:
        for i in range(m.rows):
            places.setdefault(row(m, i), []).append((m, i))
    for m in old:
        own, parts = [], []
        for i in range(m.rows):
            if same := places.get(row(m, i)):
                add(own, m, i)
                add(parts, *same.pop(0))
            elif alone is not None:
                add(alone[0], m, i)
            elif whole:
                return None
        if own:
            found.append((own, parts))
    left = {(id(m), i) for same in places.values() for m, i in same}
    if alone is None:
        return None if left else found
    for m in new:
        for i in range(m.rows):
            if (id(m), i) in left:
                add(alone[1], m, i)
    return found


def _rounded(old, new):
    """What _by_rows returns and words for the other rows, if one file keeps those in floats and the other holds the same numbers rounded. Else None."""
    found = _by_rows(old, new, True, alone := ([], []))
    rough, fine = sorted((0, 1), key=lambda side: max((m.bits for m, _, _ in alone[side]), default=0))
    rows = [[(m.columns, x.tobytes()) for m, start, stop in runs for x in _added(m, start, stop)] for runs in alone]
    if not rows[0] or rows[0] != rows[1] or len({columns for columns, _ in rows[0]}) > 1:
        return None
    if any(m.bits > 8 for m, _, _ in alone[rough]) or any(m.bits < 16 for m, _, _ in alone[fine]):
        return None
    a, b = (np.concatenate([m.floats(start, stop) for m, start, stop in alone[side]]) for side in (rough, fine))
    steps = np.concatenate([np.repeat(m.scales[start:stop], m.columns // m.scales.shape[1], axis=1) for m, start, stop in alone[rough]])
    if not (np.abs(a.astype("f8") - b) <= 0.5001 * steps).all():  # also where one is no number
        return None
    bits = " or ".join(str(n) for n in sorted({m.bits for m, _, _ in alone[rough]}))
    return found, f"{len(rows[0]):,} rows are floats in the {('old', 'new')[fine]} file and the same numbers rounded to {bits} bits in the {('old', 'new')[rough]} one"


def _cut(old, new, whole):
    """Cuts the larger matrices into the smaller ones. `whole`: nothing may be left over.

    Returns (what does not fit, or None; for each old matrix its own parts and the same parts in the new file)."""
    if not whole and not new:
        return None, []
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
    if left and not old_is_small and not whole:
        return f"{sum(m.rows for m in left)} prompt rows have no match in decode", []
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


def layout(m):
    return (m.block, m.raw_scales.dtype) if m.bits == 2 else m.scales is None


def _difference(m, big, row):
    """How `m` differs from the rows of `big` that begin at `row`."""
    if (m.columns, m.bits) != (big.columns, big.bits):
        return f"{big.columns} columns in {big.bits} bits, not {m.columns} in {m.bits}"
    if m.bits == 2 and layout(m) != layout(big):
        layouts = []
        for matrix in (m, big):
            block, dtype = layout(matrix)
            width = f"one scale per {block}-column block" if block else "one scale per row"
            layouts.append(f"{width}, {dtype.name}")
        return f"INT2 scale layouts differ ({layouts[0]} versus {layouts[1]})"
    added = [None, None] if m.bias is None and big.bias is None else [_added(m, 0, m.rows), _added(big, 0, big.rows)]
    for what, a, b in (("numbers", m.codes, big.codes), ("scales", m.scales, big.scales), ("bias", *added)):
        if a is None and b is None:
            continue
        if a is None or b is None or a.shape[1] != b.shape[1]:
            return f"another kind of {what}"
        if what == "scales" and m.bits == 2:
            a, b = m.raw_scales.view("u1"), big.raw_scales.view("u1")
        if n := _unequal_rows(a, b[row : row + m.rows]):
            return f"{n:,} of {m.rows:,} rows have other {what}"
    return None


def _unequal_rows(a, b, at_once=1 << 24):
    step = max(1, at_once // (a.shape[1] * a.itemsize))
    return sum(int(np.any(a[i : i + step] != b[i : i + step], axis=1).sum()) for i in range(0, len(a), step))


def _refuse_other_matrices(graph, filters):
    """A stored matrix that some other operator reads, or one that a graph computes first, would pass without a comparison."""
    products = [(sub, op) for sub in map(graph.subgraph, graph.signatures) for op in sub.operators if graph.name(op) == "FULLY_CONNECTED"]
    if computed := [graph.label(sub.tensors[op.outputs[0]]) for sub, op in products if graph.stored(graph.source(sub, op.inputs[1])) is None]:
        raise Refused(f"{graph.file.path}: {len(computed)} products multiply with a matrix that is not stored as it is (the first gives {computed[0]}); these checks compare stored ones.")
    for sub in graph.model.subgraphs:
        for op in sub.operators:
            for position, i in enumerate(op.inputs if op.inputs is not None else []):
                tensor = sub.tensors[i]
                if i >= 0 and tensor.type in (TYPE.INT8, TYPE.INT4, TYPE.INT2) and graph.name(op) not in ("FULLY_CONNECTED", "EMBEDDING_LOOKUP"):
                    if (tensor.type == TYPE.INT8 and graph.file.kv_scales and graph.stored(tensor) is None and
                            graph.name(op) in ("odml.cache_update", "odml.sdpa_transposed", "odml.runtime_bmm", "DYNAMIC_UPDATE_SLICE", "SELECT_V2", "DEQUANTIZE")):
                        continue
                    if (id(op), position) in filters:  # exactly the filters compared above, including the scales
                        continue
                    raise Refused(f"{graph.file.path}: the operator {graph.name(op)} works on quantized numbers; these checks compare products and tables.")


def _other_graphs(old, new, checked_embedder=False):
    """Check copied helpers, the token table and any Pixtral projector moved into the encoder."""
    from . import outside_weights
    from .check_picture_pair import moved

    def content(file, graph):
        kinds = KIND.TFLiteModel, KIND.TFLiteWeights
        return [memoryview(file.bytes[begin:end]) for kind, name, begin, end in file.sections if kind in kinds and name == graph.model_type]

    faults, there = [], {graph.model_type: graph for graph in new.helpers}
    joined = moved(old, new)
    for graph in old.helpers:
        if graph.model_type in joined:
            continue
        if checked_embedder and graph.model_type == EMBEDDER:
            continue  # head.int4 already compared this graph against the original file
        name = f"the graph {graph.model_type or 'without a name'}"
        if graph.model_type not in there:
            if not any(place == TABLE for signature in graph.signatures for place, _ in matrices(graph, signature)):
                faults.append(f"{name}: it is missing")
        elif content(old, graph) != content(new, there[graph.model_type]) and not any(outside_weights.moved(*pair, graph.model_type) for pair in ((old.path, new.path), (new.path, old.path))):
            faults.append(f"{name}: it is not the old file's")
    return faults


def _tokenizer(old, new):
    from .line_ends import KIND, only_line_ends

    pick = lambda file: [(kind, data.tobytes()) for (kind, _), data in file.others().items() if "Tokenizer" in kind]
    before, after = pick(old), pick(new)
    if before == after:
        return []
    if len(before) == len(after) == 1 and before[0][0] == after[0][0] == KIND and only_line_ends(before[0][1], after[0][1]):
        return []
    return ["the tokenizer: it is not the old file's"]


def _layer_constants(graph, name, short=False):
    """Expand the gains in a joined projection, including the unit gain on values."""
    sub = graph.subgraph(name)
    gains, factors = [], []
    ops = sub.operators
    last = next((o for o in reversed(ops) if graph.name(o) == "odml.cache_update"), None) if short else None
    if [graph.name(o) for o in ops[-3:]] == ["MUL", "TANH", "MUL"]:
        ops = ops[:-3]
    for op in ops:
        kind = graph.name(op)
        if op is last:
            return gains[:-3] + gains[-2:], factors  # The last cache needs k and v but no query.
        if kind == "odml.rms_norm":
            gains.append(graph.stored(sub.tensors[op.inputs[1]]).tobytes())
        elif kind == "odml.qkv_norm_rope":
            gains.extend(graph.stored(sub.tensors[i]).tobytes() for i in op.inputs[2:])
            if len(op.outputs) == 3:
                gains.append(np.ones(sub.tensors[op.outputs[2]].shape[-1], "<f4").tobytes())
        elif kind == "MUL":
            stored = graph.stored(sub.tensors[op.inputs[1]])
            if stored is not None:
                factors.append(stored.tobytes())
    return gains, factors


def _only_message_text(data, new):
    """The settings with the template that takes the parts of a message, where the new file has exactly that one."""
    from .message_text import mended

    settings = LlmMetadata.FromString(data)
    if settings.jinja_prompt_template != new.jinja_prompt_template and mended(settings.jinja_prompt_template) == new.jinja_prompt_template:
        settings.jinja_prompt_template = new.jinja_prompt_template
        return settings.SerializeToString(deterministic=True)
    return data


def _only_stop_list(old, before, after, new):
    """Allow just the predicted order and, as for any graph change, a later runtime."""
    from .stop_list import change

    tokens = [(kind, data) for (kind, _), data in old.others().items() if "Tokenizer" in kind]
    if len(tokens) != 1 or len(before) != 1 or len(after) != 1:
        return False
    kind, data = tokens[0]
    fixed, _, _ = change(before[0], kind, data.tobytes)
    if not fixed:
        return False
    expected = LlmMetadata.FromString(fixed)
    if expected.min_runtime_version != new.min_runtime_version:
        expected.min_runtime_version = new.min_runtime_version
    return expected.ByteSize() == len(after[0]) and expected.SerializeToString(deterministic=True) == new.SerializeToString(deterministic=True)


def _changed_settings(old, new):
    """The names of the settings that differ: the chat template, the tokens that end an answer, the length of the context and more."""
    notes = lambda file: [data.tobytes() for (kind, _), data in file.others().items() if kind == "LlmMetadataProto"]
    before, after = notes(old), notes(new)
    a, b = (LlmMetadata.FromString(b"".join(parts)) for parts in (before, after))
    if len(before) == 1:
        before = [_only_message_text(before[0], b)]
        a = LlmMetadata.FromString(before[0])
    names = sorted({field.name for settings in (a, b) for field, _ in settings.ListFields()})
    changed = [name for name in names if getattr(a, name) != getattr(b, name)]
    if OLDEST in changed and _version(b) < _version(a):
        changed[changed.index(OLDEST)] = f"{OLDEST} (it is lower)"
    if OLDEST in changed:
        a.min_runtime_version = b.min_runtime_version
    if not set(changed) - {OLDEST} and a.SerializeToString(deterministic=True) != b.SerializeToString(deterministic=True):
        return ["one that this test does not know"]
    if "stop_tokens" in changed and _only_stop_list(old, before, after, b):
        changed.remove("stop_tokens")
    return changed


def _version(settings):
    return [int(part) for part in settings.min_runtime_version.split(".") if part.isdigit()]
