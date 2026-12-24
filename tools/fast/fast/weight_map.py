"""Where every stored number of the old file lies in the new one.

The map names ranges of bytes in both files. A program that knows nothing about graphs can check it: read the ranges of an entry from both
files, put them together in their order, and compare the hashes. With the list of sections it can also show that nothing else was changed:

    sections      every section of the old and of the new file, and whether it was copied byte for byte
    weights       every matrix, row of gains and list of scales that the new graph reads, with its ranges in both files. `bits` says how wide a
                  number is; numbers of 4 and 8 bits have an entry "scales" under the same name (0: these have none, or a constant of their own)
    not_carried   larger constants of the old graph that the new file does not hold as they were, such as a table of angles or a mask

Every byte in a section of weights of the new file lies in a range of `weights` or is a zero between two of them.
"""
import hashlib
import re

import numpy as np

from .old_graph import BITS, OUTSIDE, Model
from .stored import BLOCKWISE, StoredRow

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
