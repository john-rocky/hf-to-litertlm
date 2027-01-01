"""Byte ranges for matched weights or constants, with hashes for file sections.

Read and join each entry's ranges in order to compare its hashes across the two files.
In-place maps match constants of at least 1,024 bytes. A head.int4 report lists the replaced head's ranges separately.

    sections      each section of both files with its hashes and whether the hashes match
    weights       ranges in both files for matched numbers and scales, with entries labeled by weight or constant name
    not_carried   large constants of the old graph outside the copied sections and matched weight ranges
"""
import hashlib
import re

import numpy as np

from .errors import Refused
from .old_graph import BITS, OUTSIDE, Model
from .stored import BLOCKWISE, JoinedRows, StoredRow

LARGE = 1024  # bytes; smaller constants are sizes, places and single numbers
FRONT = 64  # so many bytes find the place of a constant; then all of it is compared


def ranges(m, at, size):
    """[[position in the file, bytes]] for the rows of a weight, `size` bytes each; neighbours become one range."""
    out = []
    for first, count in m.runs:
        begin = at + first * size
        if out and out[-1][0] + out[-1][1] == begin:
            out[-1][1] += count * size
        else:
            out.append([begin, count * size])
    return [r for r in out if r[1]]


def stored(m):
    """{"numbers" or "scales": ranges} of one weight."""
    if isinstance(m, JoinedRows):
        items = [stored(x) for x in m.pieces]
        return {key: [place for item in items for place in item[key]] for key in items[0]}
    if isinstance(m, StoredRow):
        return {"numbers": ranges(m, m.at, 4)}
    found = {"numbers": ranges(m, m.at, m.shape[1] * m.bits // 8)}
    if m.scale_bits:
        found["scales"] = ranges(m, m.scales_at, (m.shape[1] // m.block if m.block else 1) * m.scale_bits // 8)
    return found


def digest(source, places):
    out = hashlib.sha256()
    for at, count in places:
        for start in range(at, at + count, 1 << 26):
            out.update(source.read(start, min(1 << 26, at + count - start)))
    return out.hexdigest()


def by_matrix(old, new):
    """The entries for a graph that was written anew: `old` and `new` are the matrices of both files by name."""
    entries = {}
    for name in sorted(old):
        after = stored(new[name])
        for what, places in stored(old[name]).items():
            if what == "scales" and old[name].scale_bits != new[name].scale_bits:
                continue  # Widened scales are no longer a copied byte range.
            key = str((places, after[what]))
            if key in entries:  # a table and a head that are one matrix
                entries[key]["names"].append(name)
                continue
            entries[key] = {"names": [name], "what": what, "bits": old[name].bits if what == "numbers" else old[name].scale_bits} | {
                "bytes": sum(n for _, n in places), "sha256": digest(old[name].source, places), "input": places, "output": after[what]
            }
    return list(entries.values())


def joined(places):
    """[(begin, end)] of everything that these ranges cover together."""
    out = []
    for at, count in sorted(places):
        if out and at <= out[-1][1]:
            out[-1] = out[-1][0], max(out[-1][1], at + count)
        else:
            out.append((at, at + count))
    return out


def opened(container, section):
    """The graph in a section, with the outside weights that belong to it."""

    def outside(group):
        name, _, other = group.partition(":")
        return container.weights_of(other.lower() or section.model_type) if name == OUTSIDE else None

    return Model(container.source, section.begin, outside)


def constants(model):
    """{position: (bytes, tensor)} of the larger constants of all graphs."""
    found = {}
    for name in model.signature_names:
        for t in model.signature(name).graph.tensors:
            if t.place is not None and t.place[1] >= LARGE:
                found.setdefault(t.place[0], (t.place[1], t))
    return found


def row_scales(tensor):
    """(position, number) of the scales that a tensor has for its rows; (None, 0) where it has none, or a tensor of their own for blocks."""
    q = tensor.quantization
    return (None, 0) if q is None or q.number(4, "B") == BLOCKWISE else q.vector(2)


def by_content(old, new):
    """The entries for a graph in which only parts were edited: every larger constant of the old graph is looked for in those of the new one,
    whole or as a part of one that was put together from several."""
    entries, there = [], constants(new)

    def add(t, what, bits, data, begin, place):
        size, sha = len(data), hashlib.sha256(data).hexdigest()
        entries.append({"names": [t.name], "what": what, "bits": bits, "bytes": size, "sha256": sha, "input": [[begin, size]], "output": [[place, size]]})

    front = {}
    for at, (count, _) in there.items():
        front.setdefault(bytes(new.source.read(at, FRONT)), []).append((at, count))
    for at, (count, tensor) in sorted(constants(old).items()):
        data = old.source.read(at, count)
        same = lambda place: np.array_equal(np.frombuffer(new.source.read(place, count), "u1"), np.frombuffer(data, "u1"))
        place = next((p for p, n in front.get(bytes(data[:FRONT]), ()) if n >= count and same(p)), None)
        if place is None:
            larger = [(p, n) for p, (n, _) in there.items() if n > count]
            hits = (p + hit.start() for p, n in larger for hit in re.finditer(re.escape(bytes(data[:FRONT])), new.source.read(p, n)) if hit.start() + count <= n)
            place = next((p for p in hits if same(p)), None)
        if place is None:
            continue
        scales_at, rows = row_scales(tensor)
        first, holder = next((p, t) for p, (n, t) in there.items() if p <= place < p + n)
        add(tensor, "numbers", BITS.get(tensor.type, 0) if scales_at else 0, data, at, place)
        if scales_at:
            scales, other = old.source.read(scales_at, 4 * rows), row_scales(holder)[0]
            begin = other and other + 4 * ((place - first) // (count // rows))
            if begin and bytes(new.source.read(begin, 4 * rows)) == bytes(scales):
                add(tensor, "scales", 32, scales, scales_at, begin)
    return entries


def section_list(old, new):
    """Every section of both files; those that belong together have the same kind and the same type of model, in the same order."""
    left, out = list(new.sections), []
    line = lambda s: {"kind": s.kind, "model_type": s.model_type or None}
    for a in old.sections:
        b = next((s for s in left if (s.number, s.model_type) == (a.number, a.model_type)), None)
        before = digest(old.source, [[a.begin, a.end - a.begin]])
        after = digest(new.source, [[b.begin, b.end - b.begin]]) if b else None
        if b:
            left.remove(b)
        out.append(line(a) | {"copied": before == after, "input": [a.begin, a.end - a.begin], "output": b and [b.begin, b.end - b.begin], "sha256": {"before": before, "after": after}})
    for b in left:
        place = [b.begin, b.end - b.begin]
        out.append(line(b) | {"copied": False, "input": None, "output": place, "sha256": {"before": None, "after": digest(new.source, [place])}})
    return out


def whole_map(old, new, entries, section):
    """The parts of the report. `old` and `new` are open containers, `section` that of the old graph."""
    sections = section_list(old, new)
    copied = [s["input"] for s in sections if s["copied"]]
    covered = joined([*copied, *(place for e in entries for place in e["input"])])
    held = lambda at, end: any(a <= at and end <= b for a, b in covered)
    rest = [{"name": t.name, "bytes": count, "input": [at, count]} for at, (count, t) in sorted(constants(opened(old, section)).items()) if not held(at, at + count)]
    return {"sections": sections, "weights": entries, "not_carried": rest}


def no_other_reader(old, kept, gone):
    """The weights change their order, and sometimes the values in the cache too, so no other graph of the file may read them."""
    own = old.section
    exchanged = any(old.model.signature(name).graph.ports for name in old.model.signature_names)
    replaced = {s.model_type for s in old.container.sections if s.begin in gone}
    for s in kept:
        if s.kind == "TFLiteModel":
            other_model = Model(old.container.source, s.begin)
            if (exchanged or old.config.conv_layers) and any(port.startswith("kv_cache_") for name in other_model.signature_names for port in other_model.signature(name).inputs):
                raise Refused(f"Another graph of the file, {s.model_type or 'without a name'}, reads the cache, and the new file would keep the values in another order.")
            for group in other_model.table.tables(8):
                name, _, other = group.text(0).partition(":")
                if name == OUTSIDE and (other.lower() or s.model_type) in replaced:
                    which = "decoder" if (other.lower() or s.model_type) == own.model_type else "token embedder"
                    raise Refused(f"Another graph of the file, {s.model_type or 'without a name'}, reads the weights of the {which}.")


def named_rows(path, names):
    from .condition import Row
    from .container import Container
    from .read_lm import OldFile

    container = Container(path)
    file = OldFile.__new__(OldFile)
    file.container = container
    _, model = file._decoder()
    graph = model.signature("decode").graph
    rows = {t.name: StoredRow(graph, t) for t in graph.tensors if t.name in names}
    for t in graph.tensors:  # kimi_norm.joined stores the rates of Ling with the other sign
        name = (t.name or "").replace(".positive_rate", ".rate")
        if name != t.name and name in names:
            rows[name] = Row(-np.frombuffer(StoredRow(graph, t).codes(0, 1), "<f4"))
    if missing := set(names) - set(rows):
        raise Refused(f"The file holds no row with the name {min(missing)}. Only a file of this tool has these names.")
    return rows
