"""Reads a finished .litertlm for the checks: its sections, its graphs, and the stored numbers behind a tensor.

This is written apart from the code that writes files, on purpose: a mistake in one of the two shows as a difference.
"""
import mmap
import os
import re
from copy import copy
from functools import cached_property
from typing import NamedTuple

import numpy as np
from litert_lm_builder import litertlm_header_schema_py_generated as container
from litert_lm_builder import tflite_schema_py_generated as tfl

from . import gate, precision, spread
from .errors import Refused, Unusable

container.VDataCreator = container.VdataCreator  # the generated code calls its own function by another spelling
KIND = container.AnySectionDataType
TYPE = tfl.TensorType
OPERATORS = {number: name for name, number in vars(tfl.BuiltinOperator).items() if isinstance(number, int)}
BITS = {TYPE.FLOAT32: 32, TYPE.FLOAT16: 16, TYPE.INT8: 8, TYPE.INT4: 4, TYPE.INT2: 2}
NUMPY = {TYPE.FLOAT32: "<f4", TYPE.FLOAT16: "<f2", TYPE.INT32: "<i4", TYPE.INT64: "<i8", TYPE.BOOL: "?", TYPE.INT8: "i1"}


class Line(NamedTuple):
    """One line of the test: a sentence for the reader, and its numbers for a program."""

    passed: bool
    sentence: str
    details: dict = {}


class File:
    """One .litertlm. `decoder` is the graph with the signature decode; `helpers` are the other graphs."""

    def __init__(self, path, *, check_gates=False):
        self.path = path
        if not os.path.isfile(path):
            raise Unusable(f"there is no file {path}")
        if not str(path).endswith(".litertlm"):
            raise Unusable(f"the name {path} has to end with .litertlm: the runtime goes by it")
        with open(path, "rb") as f:
            if f.read(8) != b"LITERTLM":
                raise Unusable(f"{path} does not hold what a .litertlm file holds. Copy or download it again.")
            f.seek(0)
            self.map = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        self.bytes = np.frombuffer(self.map, "u1")
        try:
            header = container.LiteRTLMMetaDataT.InitFromPackedBuf(self.map, 32)
            sections = header.sectionMetadata.objects
            entries = (header.systemMetadata.entries if header.systemMetadata else None) or ()
            maker = next((item.value.value for item in entries if item.key == b"made_by"), None)
            self.made_here = isinstance(maker, bytes) and bool(re.fullmatch(rb"hf-to-litertlm/tools/fast [^, ]+, sha256 [0-9a-f]{12}", maker))
            self.tuned = any(item.key in (b"model_tuned", b"made_with") and isinstance(item.value.value, bytes)
                             and item.value.value.startswith(b"tune ") for item in entries)
        except Exception as error:
            raise Unusable(f"{path}: the list of its sections can not be read.") from error
        end = max(s.endOffset for s in sections)
        if end > len(self.bytes):
            raise Unusable(f"{path} is cut short: it should have {end:,} bytes and has {len(self.bytes):,}. Copy or download it again.")
        self.sections = [(s.dataType, _model_type(s), s.beginOffset, s.endOffset) for s in sections]
        self.drafts = next((x for s in sections if (x := _item(s, b"model_drafts"))), "")
        graphs = [Graph(self, *s) for s in self.sections if s[0] == KIND.TFLiteModel]
        decoders = [g for g in graphs if "decode" in g.signatures]
        if len(decoders) != 1:
            raise Refused(f"{path} has {len(decoders)} graphs with a signature named decode; these checks need exactly one.")
        self.decoder = decoders[0]
        if check_gates:
            for name in self.decoder.signatures:
                dense_gates(self.decoder, self.decoder.subgraph(name))
        self.kv_scales = {}
        from .kv_cache import PORTS
        prefixes = tuple(name.encode() for name in PORTS)
        if any(self.decoder.subgraph(n).tensors[p.tensorIndex].type == TYPE.INT8 for n, signature in self.decoder.signatures.items()
               for ports in (signature.inputs, signature.outputs) for p in ports if p.name.startswith(prefixes)):
            from .kv_cache import scales
            from .old_graph import Model
            from .container import Source
            self.kv_scales = scales(Model(Source(path), self.decoder.begin))
            from .metadata import check_cache_ports
            check_cache_ports(self)
        section = next(s for s in sections if s.beginOffset == self.decoder.begin)
        self.draft_note = _item(section, b"model_drafts")
        backends = _item(section, b"backend_constraint").lower()
        self.added_cap = _item(section, b"final_logit_softcapping") == "30"
        note = next((item.value.value for item in section.items or [] if item.key == precision.NOTE.encode()), None)
        self.activation_note = note.decode("utf-8", "replace") if isinstance(note, bytes) else note
        self.copied = self.draft_note.startswith("copy ") and "verify" in self.decoder.signatures
        self.blocks = _item(section, b"nemotron_h")
        self.half_products = _item(section, b"products") == "fp16"
        self.casts_in_place = self.half_products and _item(section, b"product_casts") == "in_place"
        self.kimi_products = _item(section, b"kimi_products")
        if self.blocks and self.activation_note not in precision.FULL:
            raise Refused("Nemotron-H needs 32-bit activations. Rebuild the file with the original settings.")
        self.rounding = _item(section, b"model_rounding") or "plain"
        self.model_experts = _item(section, b"model_experts")
        # Each pass ends with one projection of the state, even in a layer without a cache.
        self.passes = sum((t.name or b"").endswith(b".update") for t in self.decoder.subgraph("decode").tensors) or None
        if _item(section, b"model_passes") != str(self.passes or ""):
            raise Refused("The number of passes in the header disagrees with the decoder.")
        self.spread = _item(section, b"model_spread")
        if self.spread not in ("", spread.KIND):
            raise Refused(f"The hidden state of {path} was spread in a way that this tool does not know ({self.spread}).")
        self.only_on_a_gpu = precision.gpu_only(backends)
        self.helpers = [g for g in graphs if g is not self.decoder]

    @cached_property
    def model_command(self):
        from .container import Container
        from .origin import graph_words

        return graph_words(Container(memoryview(self.map)).system)

    def mamba_fault(self):
        """Check both ends of each state before scheduling the graph by depth."""
        graph = self.decoder
        if self.passes:
            # pass_checks compares each visit with the checkpoint, including the layers without states.
            return
        layers = [i for i, block in enumerate(self.blocks) if block == "M"]
        if not self.blocks:
            layers = sorted(int(n[12:]) for n in graph.ports("decode")[0] if n.startswith("kv_cache_mr_") and n[12:].isdigit())
        wanted = {f"kv_cache_m{k}_{i}" for i in layers for k in "cr"}
        for name in graph.signatures:
            sub = graph.subgraph(name)
            inputs, outputs = graph.ports(name)
            for ports, indices in ((inputs, sub.inputs), (outputs, sub.outputs)):
                states = {n for n in ports if n.startswith(("kv_cache_mc_", "kv_cache_mr_"))}
                if states != wanted or any(indices is None or ports[n] not in indices for n in states):
                    return f"The Mamba states of {name} are missing or do not match the layers."
            if not layers:
                continue
            conv = [o for o in sub.operators if graph.name(o) == "odml.short_conv_step"]
            updates = [o for o in sub.operators if graph.name(o) == "gated_delta_update"
                       or graph.model.operatorCodes[o.opcodeIndex].customCode == b"gated_delta_update"]
            if not self.blocks and not (conv or updates):
                read = {i for op in sub.operators if op.inputs is not None for i in op.inputs}
                if any(inputs[n] not in read for n in wanted):
                    return f"A Mamba state of {name} is not read."
                continue
            if "verify" in graph.signatures:  # with drafts there are queues of rows and a second recurrence too, so go by the state that each one reads
                reads = lambda ops, index, port: next((op for op in ops if op.inputs is not None and len(op.inputs) > index and op.inputs[index] == inputs[port]), None)
                conv = [reads(conv, 1, f"kv_cache_mc_{i}") for i in layers]
                updates = [next((op for op in updates if reads([op], 5, f"kv_cache_mr_{i}") and op.outputs is not None
                                 and len(op.outputs) > 1 and op.outputs[1] == outputs[f"kv_cache_mr_{i}"]), None) for i in layers]
                if None in (*conv, *updates):
                    return f"A Mamba layer of {name} has no convolution or no state update for its own state."
            if len(conv) != len(layers) or len(updates) != len(layers):
                return f"Each Mamba layer of {name} needs one convolution and one state update."
            for i, step, update in zip(layers, conv, updates):
                for kind, op, index in (("c", step, 1), ("r", update, 5)):
                    port = f"kv_cache_m{kind}_{i}"
                    if (op.inputs is None or op.outputs is None or len(op.inputs) <= index or op.inputs[index] != inputs[port]
                            or len(op.outputs) < 2 or op.outputs[1] != outputs[port]):
                        return f"Mamba layer {i} of {name} does not read and write its own state {port}."

    def release(self, *arrays):
        """Let the OS reclaim whole pages of a finished bank while the file stays mapped."""
        if not hasattr(self.map, "madvise"):
            return
        for data in arrays:
            if data.nbytes >= 1 << 20:
                offset = data.ctypes.data - self.bytes.ctypes.data
                start = -(-offset // mmap.PAGESIZE) * mmap.PAGESIZE
                end = (offset + data.nbytes) // mmap.PAGESIZE * mmap.PAGESIZE
                if 0 <= start < end <= len(self.bytes):
                    self.map.madvise(mmap.MADV_DONTNEED, start, end - start)

    def others(self):
        """The sections that hold no graph and no weights, by kind: the tokenizer and the settings."""
        names = {number: name for name, number in vars(KIND).items() if isinstance(number, int)}
        return {
            (names[kind], n): self.bytes[begin:end]
            for n, (kind, _, begin, end) in enumerate(s for s in self.sections if s[0] not in (KIND.TFLiteModel, KIND.TFLiteWeights))
        }

    @cached_property
    def processor_table(self):
        from .check_lift import processor_table
        return processor_table(self)


def _item(section, key):
    return next((item.value.value.decode() for item in section.items or [] if item.key == key and isinstance(item.value.value, bytes)), "")


def _model_type(section):
    return _item(section, b"model_type")


class Graph:
    """One graph section. Its large numbers lie in a weights section, behind the graph, or inside it."""

    def __init__(self, file, kind, model_type, begin, end):
        self.file, self.model_type, self.begin = file, model_type, begin
        self.model = tfl.ModelT.InitFromPackedBuf(memoryview(file.map)[begin:end], 0)
        self.signatures = {s.signatureKey.decode(): s for s in self.model.signatureDefs or []}
        self.external = {x.id: x for x in self.model.externalBuffers or []}
        weights = {name: at for section, name, at, _ in file.sections if section == KIND.TFLiteWeights}
        self.groups, self.matrices, self.widened = {}, {}, {}
        for i, group in enumerate(self.model.externalBufferGroups or []):
            # "tflite_weights" are the weights of the graph itself, "tflite_weights:NAME" those of another graph.
            name, _, other = (group.name or b"").decode().partition(":")
            if name == "tflite_weights":
                self.groups[i] = weights.get(other or model_type)

        self.check_awake()

    def check_awake(self):
        if any(code.customCode == b"moe" for code in self.model.operatorCodes or []):
            from .awake import layers
            for name in self.signatures:
                sub = self.subgraph(name)
                original = layers(self, name, sub)
                if original is not sub.operators:
                    sub.execution, sub.operators = sub.operators, original

    def awake_lines(self):
        names = [name for name in self.signatures if hasattr(self.subgraph(name), "execution")]
        if names:
            yield "awake", Line(True, f"Each chain reads exactly the preceding expert tables and adds zero only to the next mixture in {', '.join(names)}.")

    def subgraph(self, signature):
        return self.model.subgraphs[self.signatures[signature].subgraphIndex]

    def ports(self, signature):
        """{name: tensor number} of the inputs, and of the outputs."""
        s = self.signatures[signature]
        return tuple({p.name.decode(): p.tensorIndex for p in ports} for ports in (s.inputs, s.outputs))

    def counter(self, signature):
        """The names of the ports of a cache with one head of four numbers. It holds picture offsets or the token digits for copy.
        Neither cache belongs to a decoder layer."""
        shapes = lambda ports: {name: tuple(self.subgraph(signature).tensors[i].shape) for name, i in ports.items() if name.startswith(("kv_cache_k_", "kv_cache_v_"))}
        found = [{n for n, s in shapes(ports).items() if len(s) == 4 and s[:2] == (1, 1) and 4 in s[2:]} for ports in self.ports(signature)]
        if found[0] != found[1] or len({n.rsplit("_", 1)[1] for n in found[0]}) != len(found[0]) // 2:
            raise Refused(f"{self.file.path}: the cache that counts the tokens of pictures is not whole in the graph {signature}.")
        return found[0]

    def slots(self):
        """How many tokens the cache holds, as the file spells it. The runtime may replace the number, see check_logits."""
        return int(self.subgraph("decode").tensors[self.ports("decode")[0]["mask"]].shape[-1])

    @cached_property
    def cache_layout(self):
        from .cache_layout import layout

        return layout(self)

    def name(self, op):
        if op.builtinOptions2Type == tfl.BuiltinOptions2.StableHLOCompositeOptions:
            return op.builtinOptions2.name.decode()
        code = self.model.operatorCodes[op.opcodeIndex]
        return OPERATORS[max(code.builtinCode, code.deprecatedBuiltinCode)]

    def place(self, tensor):
        """What tells the numbers of two tensors apart: the same place means the same numbers."""
        if tensor.externalBuffer:
            x = self.external[tensor.externalBuffer]
            return x.group, x.offset
        return "buffer", tensor.buffer

    def label(self, tensor):
        if tensor.name:
            return tensor.name.decode("utf-8", "replace")
        return next(f"tensor {i}" for sub in self.model.subgraphs for i, t in enumerate(sub.tensors) if t is tensor)

    def stored(self, tensor):
        """The bytes of a constant as they lie in the file, or None for a tensor that is computed."""
        if tensor.externalBuffer:
            x = self.external[tensor.externalBuffer]
            if self.groups.get(x.group) is None:
                raise Refused(f"{self.label(tensor)}: the file does not say in which section its numbers lie.")
            at = self.groups[x.group] + x.offset
            return self.file.bytes[at : at + x.length]
        buffer = self.model.buffers[tensor.buffer]
        if buffer.offset > 1:
            return self.file.bytes[self.begin + buffer.offset :][: buffer.size]
        if buffer.data is None:  # a constant without numbers, such as the shape of a scalar, may come without data
            return np.empty(0, "u1") if tensor.shape is not None and 0 in tensor.shape else None
        return np.asarray(buffer.data, "u1")

    def constant(self, tensor):
        return self.stored(tensor).view(NUMPY[tensor.type])

    def source(self, sub, i):
        """Tensor `i`, or the stored one of 16 bits that a DEQUANTIZE widens to it. A CPU has no product with 16 bits, so a file holds such a matrix so."""
        if id(sub) not in self.widened:
            half = lambda op: self.name(op) == "DEQUANTIZE" and sub.tensors[op.inputs[0]].type == TYPE.FLOAT16
            self.widened[id(sub)] = {int(op.outputs[0]): int(op.inputs[0]) for op in sub.operators if half(op)}
        return sub.tensors[self.widened[id(sub)].get(int(i), i)]

    def repeated(self, signature):
        """Results of verified second uses of the same matrix and bias with a fused RELU."""
        if not hasattr(self, "_repeated"):
            self._repeated = {}
        if signature not in self._repeated:
            self._repeated[signature] = self._find_repeated(signature)
        return self._repeated[signature]

    def _find_repeated(self, signature):
        from . import linear_counts
        from .container import Container
        from .old_graph import Model

        sub = self.subgraph(signature)
        if not any(self.name(op) == "FULLY_CONNECTED" and getattr(op.builtinOptions, "fusedActivationFunction", 0) for op in sub.operators):
            return set()
        if self.file.passes:
            from .pass_checks import relus
            return relus(self, sub)
        source = Container(self.file.path)
        model = Model(source.source, self.begin, lambda group: source.weights_of(group.partition(":")[2].lower() or self.model_type))
        call = model.signature(signature)
        made = {t: op for op in sub.operators for t in op.outputs}
        repeated = set()
        for layer in linear_counts.layers(call).values():
            if layer.above < 0:
                continue
            result = call.graph.operators[layer.above].outputs[0].index
            plain, above = made[layer.parts[2]], made[result]
            a, b = (self.matrix(sub, op) for op in (plain, above))
            if a.identity != b.identity or a.bits != b.bits or plain.inputs[0] != above.inputs[0]:
                raise Refused("The repeated gate projection does not use the same numbers.")
            repeated.add(result)
        return repeated

    def matrix(self, sub, op):
        """The matrix of a product or a table. The graphs of a file share most of them, and get the same object then."""
        tensor, bias = self.source(sub, op.inputs[1]), op.inputs[2] if len(op.inputs) > 2 else -1
        if tensor.type == TYPE.INT2:
            int2_scales(self, sub, tensor)
        key = self._numbers(tensor), self._scaling(sub, tensor.quantization), None if bias < 0 else self._numbers(self.source(sub, bias))
        if key not in self.matrices:
            self.matrices[key] = Matrix(self, sub, op)
        return self.matrices[key]

    def _numbers(self, tensor):
        return self.place(tensor), tensor.type, tuple(tensor.shape)

    def _scaling(self, sub, q):
        """Everything that the scales of a matrix consist of."""
        if q is None:
            return None
        if isinstance(q.details, tfl.BlockwiseQuantizationT):
            return self._numbers(sub.tensors[q.details.scales]), q.details.zeroPoints, q.details.blockSize
        return q.detailsType, q.quantizedDimension, *(None if x is None else np.asarray(x).tobytes() for x in (q.scale, q.zeroPoint))


def int2_scales(graph, sub, tensor):
    """Check the storage independently of the writer and keep the original bytes for comparison."""
    if tensor.shape is None or len(tensor.shape) != 2 or min(tensor.shape) <= 0 or tensor.shape[1] % 4:
        raise Refused("An INT2 matrix must be nonempty and two-dimensional, with a column count divisible by four.")
    rows, width = map(int, tensor.shape)
    q = tensor.quantization
    if not q or q.quantizedDimension or q.zeroPoint is not None and (len(q.zeroPoint) != rows or np.any(q.zeroPoint)):
        raise Refused("An INT2 matrix needs row scales or block scales and zero points of zero.")
    if not q.detailsType and q.scale is not None and len(q.scale) == rows:
        return np.asarray(q.scale, "<f4").reshape(rows, 1), 0
    d = q.details
    if (isinstance(d, tfl.BlockwiseQuantizationT) and d.blockSize == 128 and width % 128 == 0 and d.zeroPoints == -1
            and q.scale is None and q.zeroPoint is None and 0 <= d.scales < len(sub.tensors)):
        scale = sub.tensors[d.scales]
        if (d.blockShape is not None and len(d.blockShape) or scale.shape is None
                or tuple(scale.shape) != (rows, width // 128) or scale.isVariable):
            raise Refused("INT2 block scales must be a constant table of shape [rows, columns / 128].")
        if scale.type in (TYPE.FLOAT16, TYPE.FLOAT32) and graph.stored(scale) is not None:
            data = graph.constant(scale)
            if data.size == rows * (width // 128):
                if width == 128:
                    return data.reshape(rows, 1).astype("<f4"), 0
                return data.reshape(rows, -1), 128
    raise Refused("An INT2 matrix needs one scale per row or per block of 128 columns.")


class Matrix:
    """A stored matrix, row by row: its codes, the scales of each row and, where there is one, the bias of each row."""

    def __init__(self, graph, sub, op):
        tensor = graph.source(sub, op.inputs[1])
        self.label = graph.label(tensor)
        if tensor.type not in BITS:
            raise Refused(f"{self.label}: a matrix of a kind that these checks do not know (type {tensor.type}).")
        self.bits, (self.rows, self.columns) = BITS[tensor.type], (int(n) for n in tensor.shape)
        codes = graph.stored(tensor)
        if codes.size * 8 != self.rows * self.columns * self.bits:
            raise Unusable(f"{graph.file.path}: a matrix of {self.rows} x {self.columns} has {codes.size:,} bytes.")
        if self.columns * self.bits % 8:
            raise Refused(f"{self.label}: its rows do not end at whole bytes.")
        self.codes = codes.reshape(self.rows, -1)
        self.scales = self._scales(graph, sub, tensor)
        bias = op.inputs[2] if len(op.inputs) > 2 else -1
        self.bias = None if bias < 0 else graph.constant(graph.source(sub, bias)).reshape(self.rows, -1)
        # Two matrices with the same identity are the same numbers in the same place of the file.
        layout = None if self.scales is None else (self.block, self.scales.shape, self.raw_scales.dtype)
        self.identity = (self.codes.ctypes.data, self.bits, self.rows, self.columns, layout,
                         *(None if x is None else hash(x.tobytes()) for x in (self.scales, self.bias)))
        if self.bits == 2:
            self.identity += (self.raw_scales.tobytes(),)

    def _scales(self, graph, sub, tensor):
        """[rows, blocks] in 32 bits, or None for a matrix that is stored as floats."""
        q = tensor.quantization
        self.block = 0
        if self.bits > 8:
            return None
        if self.bits == 2:
            self.raw_scales, self.block = int2_scales(graph, sub, tensor)
            return self.raw_scales.astype("f4")
        if q is not None and q.details is not None:
            if q.detailsType != tfl.QuantizationDetails.BlockwiseQuantization or q.details.zeroPoints >= 0:
                raise Refused(f"{self.label}: a kind of scales that these checks do not know.")
            self.block = q.details.blockSize
            scale = sub.tensors[q.details.scales]
            self.raw_scales = graph.constant(scale)
            scales = self.raw_scales.astype("f4")
            if self.bits == 4 and (self.block <= 0 or self.columns % self.block or scales.size != self.rows * (self.columns // self.block)):
                raise Refused(f"{self.label}: its scales do not fit its blocks of {self.block}.")
        elif q is not None and q.scale is not None:
            if q.quantizedDimension != 0 or q.zeroPoint is not None and np.any(q.zeroPoint):
                raise Refused(f"{self.label}: its scales belong to columns, or its zero is not at 0.")
            scales = np.asarray(q.scale, "f4")
            self.raw_scales = scales
            if self.bits == 4 and scales.size != self.rows:
                raise Refused(f"{self.label}: it needs one scale a row.")
        else:
            raise Refused(f"{self.label}: it has {self.bits} bits and no scales.")
        if scales.size % self.rows:
            raise Unusable(f"{graph.file.path}: {scales.size} scales for a matrix of {self.rows} rows.")
        return scales.reshape(self.rows, -1)

    def floats(self, start, stop):
        """Rows start to stop as 32-bit numbers."""
        codes = self.codes[start:stop]
        if self.bits > 8:
            return codes.reshape(-1).view(NUMPY[TYPE.FLOAT32 if self.bits == 32 else TYPE.FLOAT16]).astype("f4").reshape(len(codes), -1)
        if self.bits == 2:
            wide = np.empty((len(codes), self.columns), "i1")
            for i in range(4):
                wide[:, i::4] = (codes << (6 - 2 * i)).view("i1") >> 6
        elif self.bits == 4:  # two values a byte, the first one in the low half
            wide = np.empty((len(codes), self.columns), "i1")
            wide[:, 0::2], wide[:, 1::2] = (codes << 4).view("i1") >> 4, codes.view("i1") >> 4
        else:
            wide = codes.view("i1")
        scales = self.scales[start:stop]
        blocks = wide.reshape(len(codes), scales.shape[1], -1).astype("f4")
        blocks *= scales[:, :, None]
        return blocks.reshape(len(codes), -1)


def changes_of_basis(graph, signature):
    """The square products after a multiplication by signs. They belong with the following projection."""
    sub = graph.subgraph(signature)
    if not any(n.startswith(("kv_cache_r_", "kv_cache_lr_")) for n in graph.ports(signature)[0]):
        return {}
    made = {i: op for op in sub.operators for i in op.outputs}
    found = {}
    for op in sub.operators:
        if graph.name(op) != "FULLY_CONNECTED":
            continue
        w = sub.tensors[op.inputs[1]]
        if w.type != TYPE.FLOAT32 or w.shape[0] != w.shape[1]:
            continue
        shape = made.get(op.inputs[0])
        times = made.get(shape.inputs[0]) if shape and graph.name(shape) == "RESHAPE" else None
        if times and graph.name(times) == "MUL":
            for value in times.inputs:
                row = sub.tensors[value]
                if row.type == TYPE.FLOAT32 and np.prod(row.shape) >= w.shape[0] and graph.stored(row) is not None:
                    found[op.outputs[0]] = graph.stored(row).tobytes()
    return found


def matrices(graph, signature):
    """[(place, matrix)] of every product with a stored matrix and every table that is looked up, in the order of the graph.

    The place says where in the model a matrix works, without its name. It is ("table", 0) for a table. For a product it is
    (layer, step): how many layers have written their cache before it, and how many products lie behind each other since then.
    So the q, k and v of a layer share one place, whether they are one matrix or three. A table of angles, which is looked up by position,
    is no weight and is left out."""
    return _in_order(graph, signature)[0]


def last_for_the_caches(graph, signature):
    """The place of the last product that goes into a cache, or None without caches. What stands behind it only the answer needs."""
    here, outputs = _in_order(graph, signature)[1], _caches(graph.ports(signature)[1], graph.counter(signature))
    made = {i: op for op in graph.subgraph(signature).operators for i in op.outputs}
    todo, seen, last = [i for i, layer in outputs.items() if layer == max(outputs.values())], set(), (0, 0)
    while todo:  # back from the caches of the last layer
        tensor = todo.pop()
        if here.get(tensor, last)[1]:
            last = max(last, here.get(tensor, last))
        elif tensor in made and tensor not in seen:  # a cache that was written or got another shape
            seen.add(tensor)
            todo.extend(made[tensor].inputs)
    return last if last[1] else None


def _caches(ports, beside):
    """{tensor: layer} of the caches and other states among the inputs or the outputs of a graph. `beside`: the ports that belong to no layer."""
    ends = {i: name.rsplit("_", 1)[1] for name, i in ports.items() if name.startswith("kv_cache") and name not in beside}
    return {i: int(end) for i, end in ends.items() if end.isdigit()}


def follows_positions(graph, sub, op, positions):
    """Whether a step only gives positions another shape or type, or moves them by whole numbers, as pictures do."""
    if not len(op.inputs) or op.inputs[0] not in positions:
        return False
    name = graph.name(op)
    return name in ("RESHAPE", "CAST", "SQUEEZE", "EXPAND_DIMS") or name in ("SUB", "ADD", "CONCATENATION") and all(sub.tensors[i].type == TYPE.INT32 for i in op.inputs)


def is_moe(graph, op):
    return graph.model.operatorCodes[op.opcodeIndex].customCode == b"moe"


def dense_gates(graph, sub, *, check_input=True, joined=False):
    mixtures = [op for op in sub.operators if graph.name(op) == "CUSTOM" and is_moe(graph, op)]
    if not mixtures:
        return {}
    name = next(n for n in graph.signatures if graph.subgraph(n) is sub)
    return gate.paths(sub.operators, mixtures, name, graph.ports(name)[1], graph, sub, check_input=check_input, joined=joined)


def _in_order(graph, signature, gates=None, *, count_experts=False):
    sub, (inputs, _) = graph.subgraph(signature), graph.ports(signature)
    found, positions = [], {inputs.get("input_pos")}
    tokens = {inputs.get("tokens")}
    turns = changes_of_basis(graph, signature)
    if gates is None:
        gates = dense_gates(graph, sub, check_input=False)
    here = {tensor: (layer + 1, 0) for tensor, layer in _caches(inputs, graph.counter(signature)).items()}
    # In a parallel layer the projection into GELU reads the layer input.
    # Number it beside the corresponding attention output, as in a serial layer.
    gelu = {op.inputs[0] for op in sub.operators if graph.name(op) == "GELU"}
    for op in reversed(sub.operators) if gelu else ():
        if graph.name(op) == "CAST" and op.outputs[0] in gelu:
            gelu.add(op.inputs[0])
    latest = 0
    for op in sub.operators:
        before = [here[i] for i in op.inputs if i in here]
        layer, step = max(before, default=(0, 0))
        name = graph.name(op)
        if follows_positions(graph, sub, op, positions):
            positions.add(op.outputs[0])
        if name in ("RESHAPE", "CAST", "SQUEEZE", "EXPAND_DIMS") and op.inputs[0] in tokens:
            tokens.add(op.outputs[0])
        if (name == "GATHER" and op.inputs[1] in tokens and not (op.builtinOptions.axis or op.builtinOptions.batchDims)
                and len(sub.tensors[op.inputs[0]].shape) == 2):
            op = copy(op)
            op.inputs, name = op.inputs[::-1], "EMBEDDING_LOOKUP"
        by_position = name == "EMBEDDING_LOOKUP" and op.inputs[0] in positions
        if count_experts and is_moe(graph, op):
            # The expert result occupies the same place as the dense down product.
            step = 3
        if name in ("FULLY_CONNECTED", "EMBEDDING_LOOKUP") and not by_position and graph.stored(graph.source(sub, op.inputs[1])) is not None:
            if op.outputs[0] in turns:
                found.append(((layer, -1 - step), graph.matrix(sub, op)))
            else:
                if op.outputs[0] in gelu and layer < latest:
                    layer, step = latest, 1
                latest = max(layer, latest)
                step += name == "FULLY_CONNECTED"
                if op.outputs[0] not in graph.repeated(signature):
                    matrix = graph.matrix(sub, op)
                    found.append(((layer, step) if name == "FULLY_CONNECTED" else ("table", 0), gate.first_row(matrix) if id(op) in gates else matrix))
        for i in op.outputs:
            here[i] = layer, step
    return found, here


def source_of_angles(graph):
    """Where decode gets cosine and sine from: "COS" where it computes them, "table" where it looks them up by the position, None where an operator of the
    runtime takes care of both."""
    sub, positions, table = graph.subgraph("decode"), {graph.ports("decode")[0].get("input_pos")}, False
    for op in sub.operators:
        if follows_positions(graph, sub, op, positions):
            positions.add(op.outputs[0])
        table |= graph.name(op) == "EMBEDDING_LOOKUP" and op.inputs[0] in positions
    return "COS" if any(graph.name(op) == "COS" for op in sub.operators) else "table" if table else None


def layers(graph):
    """How many layers the cache of a graph has, counting each pair of linear states once."""
    if graph.file.passes:
        raise Refused("Use test CHECKPOINT FILE for a looped decoder because its feed-forward layers have no cache to count.")
    names = {n for n in graph.ports("decode")[0] if n.startswith("kv_cache")} - graph.counter("decode")
    histories = {"kv_cache_c_pool", "kv_cache_c_concept"}
    if histories <= names:
        names -= histories
    indices = {n for n in names if n.startswith(("kv_cache_k_idx_", "kv_cache_v_idx_"))}
    if indices:
        count = len(indices)//2
        if indices != {f"kv_cache_{part}_idx_{i}" for i in range(count) for part in "kv"} or len(names) != 4*count:
            raise Refused("Each DASH layer needs both layouts of its router keys.")
        names -= indices
    if blocks := getattr(graph.file, "blocks", ""):
        pairs = {"M": ("mc", "mr"), "*": ("k", "v"), "-": (), "E": ()}
        if not names or set(blocks) - pairs.keys() or names != {f"kv_cache_{part}_{i}" for i, block in enumerate(blocks) for part in pairs[block]}:
            raise Refused("Check the states and block numbers in the Nemotron-H schedule.")
        return len(blocks)
    if any(n.startswith("kv_cache_mr_") for n in names):
        keys = {i for i in range(len(names)) if f"kv_cache_k_{i}" in names}
        layers = {i for i in range(len(names)) if f"kv_cache_mc_{i}" in names}
        count = len(keys | layers)
        pairs = {f"kv_cache_{p}_{i}" for i in keys for p in "kv"}
        pairs.update(f"kv_cache_m{p}_{i}" for i in layers for p in "cr")
        if keys and keys | layers == set(range(count)) and names == pairs:
            return count
    if any(n.startswith(("kv_cache_lr_", "kv_cache_r_")) for n in names):
        prefix = "l" if any(n.startswith("kv_cache_lr_") for n in names) else ""
        count = len(names) // 2
        kinds = ["kv" if f"kv_cache_k_{i}" in names else "cr" for i in range(count)]
        if "kv" in kinds and names == {f"kv_cache_{prefix if parts == 'cr' else ''}{p}_{i}" for i, parts in enumerate(kinds) for p in parts}:
            return count
    states = {n for n in names if n.startswith("kv_cache_c_") and n[11:].isdigit()}
    count = len(states) + (len(names) - len(states)) // 2
    keys = {i for i in range(count) if f"kv_cache_c_{i}" not in states}
    if not keys or len(keys) + len(states) != count or names != states | {f"kv_cache_{part}_{layer}" for part in "kv" for layer in keys}:
        raise Refused(f"{graph.file.path}: not all of its layers work with a cache of keys and values. The test takes such a file only beside the one that it was edited from.")
    return count


def tables(file):
    """All tables that turn tokens into vectors: decode may have one, and the graph that prepares a prompt."""
    found = {}
    for graph in [file.decoder, *file.helpers]:
        for signature in graph.signatures:
            for (place, _), m in matrices(graph, signature):
                if place != "table":
                    continue
                if graph is file.decoder and m.label == "embed" and file.processor_table is not None:
                    from .table_lift import raised, scales
                    m = copy(m)
                    m.raw_scales = scales(file.processor_table, 0, m.rows)
                    if not np.array_equal(m.scales, raised(m.raw_scales, file.processor_table.lookup_power)):
                        raise Refused("The decoder lookup scales differ from the verified token lift.")
                    m.scales = m.raw_scales.astype("f4")
                found[m.identity] = m
    if not found:
        raise Refused(f"{file.path}: these checks do not find the table that turns tokens into vectors.")
    return list(found.values())
