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
from .regraph import Pieces, listed, read_tables, scale_tensors, written


def require(condition, what):
    if not condition:
        raise Refused(f"The change of scales is wrong in {what}.")


class Restored:
    def __init__(self, graph):
        self.graph, self.model = graph, read_tables(graph)
        self.buffers, self.codes = set(), set()
        self.rows, self.kinds = 0, {}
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
                require(k <= lift.MAX_PRODUCT_POWER, "the power before a product")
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
                require(step and len(listed(step.inputs)) == 2 and step.inputs[0] == out and len(listed(step.outputs)) == 1,
                        "the multiplication behind a lifted matrix")
                scalar = int(step.inputs[1])
                require(0 <= scalar < len(sub.tensors), "the factor of a lifted result")
                private.add(scalar)
                steps.append(self._step(step, sub.tensors[scalar], width if rows else None))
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
            if i not in powers:
                rows = np.flatnonzero((s < LINE).any(1))
                if len(rows):
                    require(not ((s[rows] < LINE) & (lift.peaks(self.graph, t, s.shape, rows) > 0)).any(), "a row still below 2^-14")
                continue
            uses_of_matrix = powers.pop(i)
            readers = lift.readers(self.graph, sub, i)
            require({op for _, op in readers} == set(uses_of_matrix), "a missing multiplication")
            k, _ = next(iter(uses_of_matrix.values()))
            p = lift.place(self.graph, t)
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
                t.quantization.scale = np.where(live, np.ldexp(s, -k), s).ravel()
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

    def _step(self, step, scalar, width=None):
        name = self.graph.codes[step.opcodeIndex]
        code = self.model.operatorCodes[step.opcodeIndex]
        require(code.version == 1 and not code.customCode and not step.builtinOptions2 and not len(listed(step.customOptions))
                and not len(listed(step.intermediates)) and not len(listed(step.mutatingVariableInputs)), "the added operator")
        self.codes.add(step.opcodeIndex)
        shape = list(listed(scalar.shape))
        require(scalar.type == TYPE.FLOAT32 and not (scalar.externalBuffer or scalar.isVariable or scalar.sparsity or scalar.quantization)
                and (shape == [width] if width else all(n == 1 for n in shape)) and scalar.buffer, "a constant factor")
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

    here = Container(file.path)
    graph = open_graph(here, next(s for s in here.sections if s.begin == file.decoder.begin))
    names = (t.name or b"" for sub in read_tables(graph).subgraphs for t in sub.tensors)
    return _view(file, Restored(graph)) if any(n.startswith(PREFIX) or n.endswith((b"_lifted0", b"_lifted1", b"_lifted2")) for n in names) else file


def _view(new, restored):
    if not restored.rows:
        return new
    view = copy.copy(new)
    view.decoder = copy.copy(new.decoder)
    view.decoder.model, view.decoder.matrices, view.decoder.widened = restored.model, {}, {}
    return view
