"""Put the learned numbers in every graph and check every byte against the plan."""
import hashlib
from dataclasses import replace

import numpy as np

from . import pack
from .container import HEADER_AT
from .errors import Refused
from .experts import Inside
from .graph import WEIGHT
from .reading import numbers_of
from .stored import BLOCKWISE, StoredMatrix, StoredRow


def settings(old, original):
    """The settings of a file's decoder. How its experts are chosen stands in the original's."""
    return replace(old.config, mixture=original.config.mixture) if getattr(old.config, "expert_layers", ()) else old.config


def values(m):
    if isinstance(m, StoredRow):
        return np.frombuffer(m.codes(0, 1), "<f4")
    return np.frombuffer(m.scales(0, m.shape[0]), f"<f{m.scale_bits // 8}").reshape(m.shape[0], -1)


def learns(name, m):
    """The 4-bit matrices of the layers, the scales of experts and the gains of all norms. The whole numbers of experts, biases, filters, rates, the
    token table and the output matrix rest."""
    if ".expert_" in name:
        return name.endswith("_scales")
    return "." in name and m.bits == 4 or isinstance(m, StoredRow) and name.rpartition(".")[2].endswith(("norm", "qn", "kn"))


def codes(m):
    """Signed nibbles, low one first."""
    packed = np.frombuffer(m.codes(0, m.shape[0]), "i1").reshape(m.shape[0], -1)
    result = np.empty(m.shape, "i1")
    result[:, ::2], result[:, 1::2] = (packed << 4) >> 4, packed >> 4
    return result


def packed(x):
    return ((x[:, ::2] & 15) | (x[:, 1::2] << 4)).tobytes()


def rows(m):
    for at in range(0, m.shape[0], 4096):
        yield at, numbers_of(m, at, min(4096, m.shape[0] - at))


def places(old, changes):
    """{byte position: bytes}. Joined matrices and graphs that share codes but have scales of their own."""
    patches, seen = {}, set()
    frozen = set()

    def add(at, size, names, which):
        start = at
        for name in names:
            data = changes[name][which]
            if patches.setdefault(at, data) != data:
                raise Refused(f"Two different weights share the bytes of {name}.")
            at += len(data)
        if at - start != size:
            raise Refused(f"The new numbers do not fit {names[0]}.")

    for signature in old.model.signature_names:
        graph = old.model.signature(signature).graph
        for t in graph.tensors:
            if t.type == "INT8" and t.place:
                frozen.add(t.place[:2])
                if q := t.quantization:
                    if q.number(4, "B") == BLOCKWISE:
                        frozen.add(graph.tensors[q.table(5).number(0)].place[:2])
                    for field, width in ((2, 4), (3, 8)):
                        at, count = q.vector(field)
                        if count:
                            frozen.add((at, count * width))
            layer, _, role = (own := t.name.removeprefix(WEIGHT)).rpartition(".")
            names = [f"{layer}.{part}" for part in pack.JOINED[role]] if role in pack.JOINED else [own]
            if not any(n in changes for n in names):
                continue
            seen.update(names)
            at, size, _ = t.place
            add(at, size, names, 0)
            if not isinstance(old.matrices[names[0]], (Inside, StoredRow)):
                m = StoredMatrix(graph, t)
                add(m.scales_at, values(m).nbytes, names, 1)
    if seen != set(changes):
        raise Refused("The graph lacks a weight that was tuned.")
    ordered = sorted(patches.items())
    i = 0
    for at, size in sorted(frozen):
        while i < len(ordered) and ordered[i][0] + len(ordered[i][1]) <= at:
            i += 1
        for j in range(i, len(ordered)):
            start, data = ordered[j]
            if start >= at + size:
                break
            lo, hi = max(start, at), min(start + len(data), at + size)
            if data[lo - start:hi - start] != old.container.source.read(lo, hi - lo):
                raise Refused("Tuning would change the codes or scales of an 8-bit weight.")
    return ordered


def fingerprint(changes):
    """Bind each learned scale to its row, even when a later writer renews section hashes."""
    digest = hashlib.sha256()
    for name, (numbers, scales) in sorted(changes.items()):
        digest.update(f"{name} {len(numbers)} {len(scales)} ".encode())
        digest.update(numbers)
        digest.update(scales)
    return digest.hexdigest()


def check_trained(path, wanted):
    """Reconstruct the learned parts by role, then require every copy to agree with decode."""
    from .read_lm import read

    old = read(path)
    changes = {name: (m.codes(0, m.shape[0]), m.scales(0, m.shape[0])) for name, m in old.matrices.items() if learns(name, m)}
    if fingerprint(changes) != wanted:
        raise Refused("The trained codes, scales or norms no longer match their places.")
    for begin, data in places(old, changes):
        if old.container.source.read(begin, len(data)) != data:
            raise Refused("A prompt graph has other trained numbers than decode.")


def write(path, old, changes, notes):
    box, patches = old.container, places(old, changes)

    def pieces(section):
        at = section.begin
        for begin, data in patches:
            if section.begin <= begin < section.end:
                if begin < at or begin + len(data) > section.end:
                    raise Refused("Two weights overlap or run past their section.")
                yield box.source.read(at, begin - at)
                yield data
                at = begin + len(data)
        yield box.source.read(at, section.end - at)

    parts = [(s.number, s.items, lambda s=s: pieces(s)) for s in box.sections]
    return pack.write_sections(path, parts, box.system | notes, box.version)


def verify(path, old, changes, notes):
    """Read the graphs anew and compare the patches, intervening bytes, padding and header."""
    from .read_lm import read

    new = read(path)
    a, b = old.container, new.container
    patches = places(new, changes)
    if a.source.size != b.source.size or a.version != b.version or patches != places(old, changes):
        raise Refused("The layout of the file changed.")
    at = pack.PAGE
    for begin, data in [*patches, (b.source.size, b"")]:
        if a.source.read(at, begin - at) != b.source.read(at, begin - at):
            raise Refused("A byte outside the tuned weights changed.")
        if b.source.read(begin, len(data)) != data:
            raise Refused("A graph does not hold the tuned scales, codes or norms.")
        at = begin + len(data)
    for name, wanted in changes.items():
        m = new.matrices[name]
        if m.codes(0, m.shape[0]) != wanted[0] or m.scales(0, m.shape[0]) != wanted[1]:
            raise Refused(f"The new file has other numbers for {name}.")
    if b.check_hashes() != len(a.sections):
        raise Refused("A section has no hash.")
    table = [(s.number, s.items | {"sha256": t.items["sha256"]}, s.begin, s.end) for s, t in zip(a.sections, b.sections)]
    header = pack.head(pack.stamped(a.system | notes, table), table)
    data = b.source.read(HEADER_AT, pack.PAGE - HEADER_AT)
    if a.source.read(0, HEADER_AT) != b.source.read(0, HEADER_AT) or data != header.ljust(pack.PAGE - HEADER_AT, b"\0"):
        raise Refused("The new header has other notes or sections.")
