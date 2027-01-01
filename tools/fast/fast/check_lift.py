"""Prove the reciprocal factors from the file, then remove them for the ordinary comparisons.

Names identify candidates only. Each intermediate must be private, each scalar constant, and the recovered scales must
need exactly the power that was taken out. The existing checks then compare those scales and the untouched integer bytes.
"""
import copy
from collections import Counter

import numpy as np
from litert_lm_builder import tflite_schema_py_generated as tfl

from . import lift, precision
from .errors import Refused
from .fields import Graph, open_graph
from .lift import LINE, LOOKUP, PREFIX, PRODUCT, TYPE
from .regraph import Pieces, Stretch, listed, read_tables, scale_tensors, written


def require(condition, what):
    if not condition:
        raise Refused(f"The change of scales is wrong in {what}.")


def draft_source(container, section, model):
    """Only the lifted decoder is special. Leave token embedders and other sections in place."""
    if not lift.already_lifted(model):
        return None
    require(section.items.get(precision.NOTE) in precision.NOTES.values(), "the decoder's 16-bit activation setting")
    restored = Restored(open_graph(container, section))
    require(restored.rows, "the decoder's factors")
    return restored


def token_table(container, model, logical=None):
    """Verify every decoder use against the untouched processor table. Return the
    original scales to logical readers, leaving the graph itself intact for logits."""
    from . import embedder, table_lift

    decode = model.signature("decode").graph
    if not any(t.name.startswith(table_lift.PREFIX) for t in decode.tensors):
        return (), logical
    from types import SimpleNamespace
    from .accounted import lookup_factor, prompt_factors
    from .flow import Flow
    from .pack import scale_layout
    from .stored import StoredMatrix

    marked = [o for o in decode.operators if o.kind == LOOKUP and o.outputs[0].name.startswith(table_lift.PREFIX)]
    require(marked and len(marked[0].inputs) == 2 and marked[0].inputs[1] and marked[0].inputs[1].name == "embed", "the decoder token lookup")
    table = StoredMatrix(decode, marked[0].inputs[1])
    if logical is not None:
        require(embedder.same_numbers(table, logical), "the decoder token table")
    vocab, hidden = table.shape
    widths = {port.shape[-1] for name in model.signature_names if (port := model.signature(name).inputs.get("embeddings"))}
    require(len(widths) <= 1, "the width of prompt vectors")
    padding = next(iter(widths), hidden) - hidden
    require(padding >= 0, "the width of the processor table")
    original = embedder.table_of(container, SimpleNamespace(vocab=vocab, hidden=hidden), padding=padding)
    require(table.bits == original.bits in (4, 8) and (table.block, table.scale_bits) == scale_layout(original), "the token table layout")
    claims, prompts = {}, []
    for name in model.signature_names:
        call = model.signature(name)
        flow = Flow(call)
        if "embeddings" in flow.inputs:
            prompts.append(prompt_factors(flow, hidden))
        uses = []
        for i in flow.fixed:
            t = flow.tensors[i]
            if t.place[0] != table.at and t.name != "embed":
                continue
            require(embedder.same_numbers(table, StoredMatrix(call.graph, t)), "different scales on the token buffer")
            for step in flow.readers[i]:
                require(step.kind == LOOKUP and len(step.inputs) == 2 and step.inputs[1] == i, "another reader of the token buffer")
                uses.append(step)
        require(("tokens" in call.inputs) == bool(uses), "the token input")
        # The target runs first. Any subsequent lookup feeds the draft in the original units.
        if uses:
            first, *drafts = sorted(uses, key=lambda step: step.index)
            claims[name] = lookup_factor(flow, first)
            for step in drafts:
                require(lookup_factor(flow, step) == (claims[name][0], 1.), "the draft lookup factor")
    require("decode" in claims, "the decoder token input")
    power, gain = claims["decode"]
    require(all(pair == (power, gain) for pair in claims.values()), "different target lookup factors")
    if gain != 1:
        require(prompts and all(gain in factors for factors in prompts), "the embedding factor on prompt vectors")
    s = table_lift.scales(original, 0, vocab)
    made = table_lift.scales(table, 0, vocab)
    require(np.array_equal(made, np.minimum(np.ldexp(s.astype("f8"), power), precision.LARGEST)), "the power applied to every token scale")
    if table.at != original.at:
        for start in range(0, vocab, 1024):
            n = min(1024, vocab - start)
            require(table.codes(start, n) == original.codes(start, n), "the codes of the token table")
    least = table_lift.least_scale(original)
    require(LINE <= least * 2**power < 2 * LINE, "the smallest power needed for the token table")
    fold = table_lift.exact(original, power, gain)
    require(fold == (gain != 1), "the combined embedding factor")
    table.scales_at, table.block, table.scale_bits = original.scales_at, original.block, original.scale_bits
    table.lookup_power = power
    return (power, fold), table


def processor_table(file):
    """The weights and checkpoint checks need the original units. Never change a live graph matrix."""
    from . import table_lift
    from .container import Container
    from .weight_map import opened

    if not any((t.name or b"").startswith(table_lift.PREFIX.encode()) for t in file.decoder.subgraph("decode").tensors):
        return None
    container = Container(file.path)
    section = next(s for s in container.sections if s.begin == file.decoder.begin)
    return token_table(container, opened(container, section))[1]


class Restored:
    def __init__(self, graph):
        self.graph, self.model = graph, read_tables(graph)
        self.buffers, self.codes = set(), set()
        self.rows, self.kinds, self.powers = 0, {}, {}
        try:
            for sub in self.model.subgraphs:
                self._subgraph(sub)
            self._trim()
        except (IndexError, ValueError, TypeError, AttributeError, KeyError) as why:
            raise Refused("The graph has a broken link or a damaged number in the change of scales.") from why

    def _subgraph(self, sub):
        def intermediate(i):
            if not 0 <= i < len(sub.tensors):
                return False
            name = sub.tensors[i].name or b""
            return name.startswith(PREFIX + b"result_") or name.endswith((b"_lifted0", b"_lifted1", b"_lifted2"))

        def same_shape(i, original):
            t = sub.tensors[i]
            require(t.type == original.type == TYPE.FLOAT32 and not (t.buffer or t.externalBuffer or t.isVariable or t.sparsity or t.quantization)
                    and np.array_equal(t.shape, original.shape) and np.array_equal(t.shapeSignature, original.shapeSignature),
                    "the intermediate result of a lifted matrix")

        uses = Counter(i for op in sub.operators or () for i in listed(op.inputs))
        private, keep, powers, inputs = set(), [], {}, {}
        made = {i: n for n, op in enumerate(sub.operators or ()) for i in listed(op.outputs)}
        ops = iter(sub.operators or ())
        for op in ops:
            kind = self.graph.codes[op.opcodeIndex]
            out = int(op.outputs[0]) if len(listed(op.outputs)) == 1 else -1
            if kind == "MUL" and intermediate(out):
                require(len(listed(op.inputs)) == 2 and uses[out] and out not in private, "the multiplication before a product")
                x, scalar = map(int, op.inputs)
                require(0 <= x < len(sub.tensors) and not intermediate(x) and 0 <= scalar < len(sub.tensors), "the input of a product")
                require(made.get(x, -1) < made[out], "a multiplication before its input is ready")
                same_shape(out, sub.tensors[x])
                step = self._step(op, sub.tensors[scalar])
                k = -int(np.log2(step[1]))
                require(step[0] == "MUL" and 1 <= k <= lift.MAX_PRODUCT_POWER, "the power before a product")
                inputs[out] = x, k, step
                private.update((out, scalar))
                continue
            keep.append(op)
            if kind == PRODUCT and intermediate(op.inputs[0]):
                source, i = map(int, op.inputs[:2])
                require(source in inputs, "a missing multiplication before a product")
                x, k, step = inputs[source]
                powers.setdefault(i, {})[op] = k, [step]
                op.inputs = op.inputs.copy()
                op.inputs[0] = x
            if not intermediate(out):
                continue
            rows = kind == PRODUCT
            require(rows or kind == LOOKUP and len(op.inputs) == 2, "a factor behind an unknown operator")
            i = int(op.inputs[1])
            if rows:
                require(op not in powers.get(i, {}), "two lifts of one product")
                width = int(sub.tensors[i].shape[0])
                require(width > 0 and sub.tensors[out].shape[-1] == width, "the width of a product")
            steps, chain = [], []
            while intermediate(out):
                require(uses[out] == 1 and out not in private and len(steps) < 3, "the use of a lifted result")
                private.add(out)
                chain.append(out)
                step = next(ops, None)
                pick = kind == LOOKUP and step is not None and self.graph.codes[step.opcodeIndex] == LOOKUP
                if pick:
                    # The verifier's output matrix has one reciprocal per row.
                    # Look up exactly those for the selected candidate tokens.
                    require(not steps and i in powers and not step.builtinOptions and not step.builtinOptionsType
                            and len(listed(step.inputs)) == 2 and step.inputs[0] == op.inputs[0] and len(listed(step.outputs)) == 1,
                            "the lookup of row factors")
                    self._operator(step)
                    scalar, selected = int(step.inputs[1]), int(step.outputs[0])
                    width, rows = int(sub.tensors[i].shape[0]), True
                    require(intermediate(selected) and uses[selected] == 1 and selected not in private, "the selected row factors")
                    expected = copy.copy(sub.tensors[out])
                    expected.shape = [*sub.tensors[op.inputs[0]].shape, 1]
                    same_shape(selected, expected)
                    private.add(selected)
                    step = next(ops, None)
                require(step and len(listed(step.inputs)) == 2 and step.inputs[0] == out and len(listed(step.outputs)) == 1,
                        "the multiplication behind a lifted matrix")
                if pick:
                    require(step.inputs[1] == selected, "the selected row factors")
                else:
                    scalar = int(step.inputs[1])
                require(0 <= scalar < len(sub.tensors), "the factor of a lifted result")
                private.add(scalar)
                steps.append(self._step(step, sub.tensors[scalar], width if rows else None, pick))
                out = int(step.outputs[0])
            require(0 <= out < len(sub.tensors), "the end of a lifted product")
            for t in chain:
                same_shape(t, sub.tensors[out])
            require([name for name, _ in steps] in (["MUL"], ["MUL", "MINIMUM", "MUL"]), "the steps behind a lifted matrix")
            if rows:
                require(len(steps) == 1, "the row factors")
                k = -np.log2(steps[0][1]).astype(int)[:, None]
            else:
                k = sum(-int(np.log2(x)) for name, x in steps if name == "MUL")
                require((k > 14) == (len(steps) == 3), "the split of the power of two")
            powers.setdefault(i, {})[op] = k, steps
            op.outputs = np.array([out], "<i4")

        sub.operators = keep
        for i, t in lift.matrices(self.graph, sub):
            s, block = lift.scales(self.graph, sub, t)
            p = lift.place(self.graph, t)
            power = next(iter(powers[i].values()))[0] if i in powers else 0
            require(np.array_equal(self.powers.setdefault(p, power), power), "different factors for one stored matrix")
            if i not in powers:
                rows = np.flatnonzero((s < LINE).any(1))
                if len(rows):
                    require(not ((s[rows] < LINE) & (lift.peaks(self.graph, t, s.shape, rows) > 0)).any(), "a row still below 2^-14")
                continue
            uses_of_matrix = powers.pop(i)
            readers = lift.readers(self.graph, sub, i)
            require({op for _, op in readers} == set(uses_of_matrix), "a missing multiplication")
            k, _ = next(iter(uses_of_matrix.values()))
            require(self.kinds.setdefault(p, readers[0][0]) == readers[0][0], "two kinds of readers of one matrix")
            top = lift.peaks(self.graph, t, s.shape, np.arange(len(s)))
            live = top > 0
            require(live.any() and LINE <= s[live].min() < 2 * LINE, "the smallest power needed by this matrix")
            largest = float((s.astype("f8") * top).max())
            require(largest <= precision.LARGEST and s.max() <= precision.LARGEST, "the range of 16 bits")
            if isinstance(k, np.ndarray):
                require(block is None and k.max() == lift.ROW_POWER and np.all((k == 0) | (live & (s < 2 * LINE))),
                        "the smallest power needed by each row")
            for power, steps in uses_of_matrix.values():
                require(np.array_equal(power, k), "different factors for one matrix")
                if len(steps) == 3:
                    require(largest * steps[0][1] < steps[1][1] / 2, "a MINIMUM that a value can reach")
            if block is None:
                original = np.where(live, np.ldexp(s, -k), s)
                require(np.array_equal(np.ldexp(original.astype("f8"), k)[live], s[live]), "the power applied to every row")
                t.quantization.scale = original.ravel()
            else:
                require(block.name.startswith(PREFIX + b"blocks_") and not block.externalBuffer, "the block scales")
                d = t.quantization.details
                private.add(d.scales)
                self.buffers.add(block.buffer)
                d.scales = int(block.name.removeprefix(PREFIX + b"blocks_"))
                require(0 <= d.scales < len(sub.tensors), "the original block scales")
                original, before = lift.scales(self.graph, sub, t)
                require(before.type == block.type and np.array_equal(before.shape, block.shape)
                        and np.array_equal(np.ldexp(original.astype("f8"), k), s), "the power applied to every block")
            self.rows += int(live.any(1).sum())
        require(not powers, "the input of a lifted operator")
        if not private:
            return
        n = len(sub.tensors) - len(private)
        require(private == set(range(n, len(sub.tensors))), "the added tensors")
        sub.tensors = sub.tensors[:n]
        links = [*listed(sub.inputs), *listed(sub.outputs)]
        for op in keep:
            links.extend([*listed(op.inputs), *listed(op.outputs), *listed(op.intermediates)])
        for t in sub.tensors:
            links.extend(i for _, _, i in scale_tensors(t))
        require(all(-1 <= i < n for i in links), "another use of an intermediate result")

    def _operator(self, step):
        code = self.model.operatorCodes[step.opcodeIndex]
        require(code.version == 1 and not code.customCode and not step.builtinOptions2 and not len(listed(step.customOptions))
                and not len(listed(step.intermediates)) and not len(listed(step.mutatingVariableInputs)), "the added operator")
        self.codes.add(step.opcodeIndex)

    def _step(self, step, scalar, width=None, pick=False):
        self._operator(step)
        name = self.graph.codes[step.opcodeIndex]
        shape = list(listed(scalar.shape))
        expected = [width, 1] if pick else [width]
        require(scalar.type == TYPE.FLOAT32 and not (scalar.externalBuffer or scalar.isVariable or scalar.sparsity or scalar.quantization)
                and (shape == expected if width else all(n == 1 for n in shape)) and scalar.buffer, "a constant factor")
        self.buffers.add(scalar.buffer)
        p = lift.place(self.graph, scalar)
        require(p and p.count == 4 * (width or 1), "a constant factor")
        if width:
            values = np.frombuffer(p.source.read(p.at, p.count), "<f4")
            require(name == "MUL" and isinstance(step.builtinOptions, tfl.MulOptionsT) and not step.builtinOptions.fusedActivationFunction
                    and np.all((values >= 2.**-lift.ROW_POWER) & (values <= 1) & (np.frexp(values)[0] == .5)), "the row factors")
            return name, values
        value = float(np.frombuffer(p.source.read(p.at, 4), "<f4")[0])
        if name == "MUL":
            require(isinstance(step.builtinOptions, tfl.MulOptionsT) and not step.builtinOptions.fusedActivationFunction
                    and LINE <= value < 1 and np.frexp(value)[0] == 0.5, "a multiplication by a power of two")
        else:
            require(name == "MINIMUM" and isinstance(step.builtinOptions, tfl.MaximumMinimumOptionsT)
                    and LINE <= value <= precision.LARGEST and float(np.float16(value)) == value, "the MINIMUM")
        return name, value

    def _trim(self):
        self.codes -= {op.opcodeIndex for sub in self.model.subgraphs for op in sub.operators or ()}
        for items, added in ((self.model.buffers, self.buffers), (self.model.operatorCodes, self.codes)):
            n = len(items) - len(added)
            require(added == set(range(n, len(items))), "the constants or operator codes")
            del items[n:]
        for sub in self.model.subgraphs:
            require(not any((t.name or b"").startswith(PREFIX) for t in sub.tensors), "an unused factor or intermediate")
            require(all(t.buffer < len(self.model.buffers) for t in sub.tensors)
                    and all(op.opcodeIndex < len(self.model.operatorCodes) for op in sub.operators or ()), "a shared constant or operator")
        for sig in self.model.signatureDefs or ():
            size = len(self.model.subgraphs[sig.subgraphIndex].tensors)
            require(all(p.tensorIndex < size for p in [*sig.inputs, *sig.outputs]), "a port of the graph")

    def tables(self):
        if not self.rows:
            return self.graph
        pieces = written(self.model, self.graph.inside[:len(self.model.buffers)])
        result = Graph(Pieces(pieces), 0, sum(map(len, pieces)))
        result.outside = self.graph.outside
        return result

    def decoder(self):
        """Append only the restored graph to a virtual file. Outside weights keep their original addresses and sections."""
        source = self.graph.source
        pieces = written(self.model, self.graph.inside[:len(self.model.buffers)])
        data = Pieces([Stretch(source, 0, source.size), *pieces])
        return Graph(data, source.size, data.size - source.size, self.graph.places.sections)


def for_weights(old, new):
    """A private view for the weights comparison. The line logits still runs the actual operators and scales."""
    from .container import Container

    before, after = Container(old.path), Container(new.path)
    section = next(s for s in after.sections if s.begin == new.decoder.begin)
    original = next(s for s in before.sections if s.begin == old.decoder.begin)
    form = precision.changed_form(original.items.get(precision.NOTE), section.items.get(precision.NOTE))
    if not form or (form == precision.FORM and not precision.fact(original)):
        return new
    return _view(new, Restored(open_graph(after, section)))


def without_lift(file):
    """The same view of any file: when names in its graph speak of lifted scales, every factor has to be undone, and is taken out."""
    from .container import Container

    names = (t.name or b"" for sub in file.decoder.model.subgraphs for t in sub.tensors)
    if not any(n.startswith(PREFIX) or n.endswith((b"_lifted0", b"_lifted1", b"_lifted2")) for n in names):
        return file
    here = Container(file.path)
    graph = open_graph(here, next(s for s in here.sections if s.begin == file.decoder.begin))
    return _view(file, Restored(graph))


def _view(new, restored):
    if not restored.rows:
        return new
    view = copy.copy(new)
    view.decoder = copy.copy(new.decoder)
    view.decoder.model, view.decoder.matrices, view.decoder.widened = restored.model, {}, {}
    view.decoder.check_awake()
    return view
