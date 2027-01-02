"""Write a schedule without renumbering a single original tensor or weight."""
from copy import copy
from struct import pack_into

import numpy as np
from litert_lm_builder import tflite_schema_py_generated as tfl

from . import order_runtime, pack
from .container import Container, Source
from .errors import Refused
from .kinds import for_edit
from .old_graph import Model
from .order import arrange
from .order_check import compare, fields, read
from .steps import graphs, steps


class Builder(pack.Builder):
    """Share names. The runtime needs separate shapes and operator lists."""

    def __init__(self):
        super().__init__()
        self.strings = {}

    def CreateString(self, value, *args):
        if value not in self.strings:
            self.strings[value] = super().CreateString(value, *args)
        return self.strings[value]


class Shared:
    """One serialized instance of an immutable options or quantization table."""
    def __init__(self, value):
        self.value = value
        self.offset = None

    def Pack(self, builder):
        if self.offset is None:
            self.offset = self.value.Pack(builder)
        return self.offset


def share(model):
    seen = {}
    for g in model.subgraphs:
        for objects, attr in ((g.tensors, 'quantization'), (g.operators, 'builtinOptions')):
            for item in objects:
                value = getattr(item, attr)
                if value is not None:
                    setattr(item, attr, seen.setdefault(fields(value), Shared(value)))
                    yield item, attr, value


def serialize(model):
    b = Builder()
    restore = list(share(model))
    try:
        b.Finish(model.Pack(b), b"TFL3")
    finally:
        for item, attr, old in restore:
            setattr(item, attr, old)
    return bytes(b.Output())


def apply(sub, new):
    operators = []
    original = len(sub.tensors)
    additions = {}
    indices = lambda ts: np.array([t.index if t is not None else -1 for t in ts], '<i4')
    for op in new.operators:
        src = sub.operators[op.at]
        dst = copy(src)
        dst.inputs, dst.outputs = indices(op.inputs), indices(op.outputs)
        for t, old in zip(op.outputs, src.outputs, strict=True):
            if t.index >= original:
                second = copy(sub.tensors[old])
                second.name = (second.name or b'') + f'_again_{t.index}'.encode()
                additions[t.index] = second
        operators.append(dst)
    sub.tensors.extend(additions[i] for i in range(original, len(new.tensors)))
    sub.operators = operators


def check_options(model):
    for sub in model._subgraphs:
        for i, op in enumerate(sub.tables(3)):
            if op.number(9, "Q") > 1 or op.number(10, "Q"):
                raise Refused(f"Operator {i} has large custom options outside the graph tables.")


def transform(raw, *, fixed=False, choose=arrange, verify=True, headers_only=False):
    """Order the header. Move trailing buffers together only if the new header needs more room."""
    m = Model(Source(raw))
    check_options(m)
    changes, counts = [], {}
    for graph in graphs(m):
        if graph.problem:
            print(f"order     {', '.join(graph.names)} stays as it is because {graph.problem}.")
            return raw, {name: (score, score) for g in graphs(m) for score in [steps(g)[0]] for name in g.names}
        new = choose(graph)
        pair = steps(graph)[0], steps(new)[0]
        counts.update(dict.fromkeys(graph.names, pair))
        if pair[1] < pair[0]:
            changes.append(new)
    if not changes:
        return raw, counts
    obj = read(raw)
    for graph in changes:
        apply(obj.subgraphs[graph.index], graph)
    head = serialize(obj)
    room = min((int(b.offset) for b in obj.buffers if b.offset > 1), default=None)
    if fixed or room is not None:
        size = min(len(raw), room) if room is not None else len(raw)
        if len(head) > size:
            if fixed:
                raise Refused(f"The ordered graph needs {len(head)} bytes and only {size} are available.")
            # Keep the trailing constants in order, at the same alignment.
            extra = pack.next_page(len(head) - size)
            head = move_buffers(head, extra)
            head = head.ljust(size + extra, b'\0') + raw[size:]
        else:
            head = head.ljust(size, b'\0') + raw[size:]
    if verify:
        compare(raw, head, headers_only=headers_only)
        # Packed files are checked with their outside weights after writing.
        if not headers_only and not obj.externalBuffers:
            order_runtime.gpu(Model(Source(head)))
    return head, counts


def move_buffers(raw, extra):
    data = bytearray(raw)
    root = tfl.Model.GetRootAs(data, 0)
    for i in range(root.BuffersLength()):
        buffer = root.Buffers(i)
        if buffer.Offset() > 1:
            table = buffer._tab
            pack_into("<Q", data, table.Pos + table.Offset(6), buffer.Offset() + extra)
    return bytes(data)


class Order:
    """The last pass on a new graph, including one edited in place."""

    def __init__(self, report):
        self.steps = report["steps"] = {}
        self.before = self.trailing = None

    def arrange(self, raw, *, headers_only=False):
        after, counts = transform(raw, headers_only=headers_only)
        self.steps.update(counts)
        for name, (old, new) in counts.items():
            print(f"steps     {name} {old} -> {new}", flush=True)
        return after

    def sections(self, parts):
        from .regraph import Pieces

        for kind, notes, pieces in parts:
            if kind not in ("TFLiteModel", pack.KIND.TFLiteModel):
                yield kind, notes, pieces
                continue
            data = Pieces(list(pieces()))
            if "decode" not in Model(data).signature_names:
                yield kind, notes, lambda data=data: data.pieces
                continue
            raw = tables(data, 0, data.size, headers_only=True)
            head = self.arrange(raw, headers_only=True)
            if head != raw:
                self.before = raw
                if data.size > len(raw):
                    self.trailing = data, len(raw)

            def ordered(head=head, raw=raw, data=data):
                yield head
                for i in range(len(raw), data.size, pack.RUN):
                    yield data.read(i, min(pack.RUN, data.size - i))

            yield kind, notes, ordered

    def check_written(self, container, config):
        order_runtime.finished(container, config)
        if self.trailing is not None:
            from .inplace import find_decoder
            data, first = self.trailing
            section = find_decoder(container)
            actual = container.data(section)
            start = len(tables(container.source, section.begin, len(actual), headers_only=True))
            if len(actual) - start != data.size - first:
                raise Refused("The ordered decoder changed the length of its trailing buffers.")
            for at in range(0, data.size - first, pack.RUN):
                count = min(pack.RUN, data.size - first - at)
                if actual[start + at:start + at + count] != data.read(first + at, count):
                    raise Refused(f"The ordered decoder changed a trailing buffer near byte {first + at}.")

    def original_order(self, graph):
        """Prove the file's order. Match numbered edits in their original order, with the file's buffers."""
        if self.before is not None:
            head = tables(graph.source, graph.begin, graph.size, headers_only=True)
            compare(self.before, head, headers_only=True)
            graph.tables = memoryview(move_buffers(self.before, len(head) - len(self.before)) if self.trailing else self.before)
            graph.model = tfl.Model.GetRootAs(graph.tables, 0)


def tables(source, start, size, *, headers_only=False):
    """Keep buffers available to the proof. Stream them separately when writing."""
    if not headers_only:
        return source.read(start, size)
    model = Model(source, start)
    ends = [t.number(1, 'Q') for t in model.table.tables(4)]
    size = min([size] + [e for e in ends if e > 1])
    return bytes(source.read(start, size))


def parts(container, report, runtime=None):
    source = container.source
    for s in container.sections:
        head = b''
        start = s.begin
        if s.kind == 'TFLiteModel':
            order_runtime.runtime(Model(source, start), runtime)
            raw = tables(source, start, s.end - start, headers_only=True)
            start += len(raw)
            head, counts = transform(raw, headers_only=True)
            report.update(counts)

        def pieces(start=start, end=s.end, head=head):
            yield head
            for i in range(start, end, pack.RUN):
                yield source.read(i, min(pack.RUN, end - i))

        yield s.number, s.items, pieces


def preview(path, planned=None, runtime=None):
    import sys

    def models():
        if planned is not None:
            yield planned
            return
        container = for_edit(path)
        for section in container.sections:
            if section.kind == "TFLiteModel":
                yield Model(container.source, section.begin)

    for model in models():
        check_options(model)
        order_runtime.runtime(model, runtime)
        for graph in graphs(model):
            if "decode" in graph.names:
                if graph.problem:
                    print(f"Decode stays as it is because {graph.problem}.", file=sys.stderr)
                return steps(graph)[0], steps(arrange(graph))[0]
    raise Refused("The file has no decode graph.")


def write(a, report):
    from .names import waiting_name
    from .new_file import named_by_result
    from .check_answers import answers
    from .order_check import files
    from .origin import graph_words, of_a_file
    from .message_text import told
    from .stop_list import StopList, returned

    container = for_edit(a.old)
    container.check_hashes()
    counts = report['steps'] = {}
    ready = list(parts(container, counts, a.runtime))
    if not counts:
        raise Refused("The file has no callable graph.")
    for name, (old, new) in counts.items():
        print(f"steps     {name} {old} -> {new}")
    stops = StopList(container, only=None)
    report.update(stops.report())
    if marks := report.get("thought_marks"):
        print(f"thoughts  {marks}")
    if stops.section:
        ready = stops.parts(ready)
    for line in told(report):
        print(line)
    if "stop_list" in report:
        print(f"stops     {report['stop_list']['what']}")
    waiting = waiting_name(a.new)
    report.update(changed=True, rewrite="order")
    origin = of_a_file(a, pack.digest_of(a.old))
    if words := graph_words(container.system):
        origin[pack.GRAPH] = words
    output = report['output'] = pack.write_sections(waiting, ready, container.system | origin, container.version)
    with named_by_result(a.new, output):
        written = Container(waiting)
        files(container, written)
        order_runtime.finished(written)
        if not a.no_test:
            old = answers(a.old, threads=a.threads)
            new = answers(waiting, threads=a.threads)
            from .coverage import ordered_answers
            same = returned(a.old, waiting)
            passed = old[1:3] == new[1:3] and [x[::2] for x in old[0]] == [x[::2] for x in new[0]] and all(same(x[1], y[1]) for x, y in zip(old[0], new[0]))
            report["test"] = ordered_answers(old, new, passed)
            if not passed:
                raise Refused("The CPU answers changed after arranging the graph.")
        output['passed'] = True
    from .coverage import finish
    finish(report, a, True)
    print(f"written   {a.new}")
    return 0
