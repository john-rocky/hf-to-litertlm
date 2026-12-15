"""Convert short-convolution states in a .litertlm file to channels-last.

Generate the bindings with bash tools/conv_state/generate.sh DIR and install
flatbuffers==26.12.11 and numpy==2.5.5 in a Python 3.12 environment. Run

    PYTHONPATH=DIR python -s -P tools/conv_state/reexport.py INPUT OUTPUT \\
        --direct-state --expect-sha256 HEX --expect-size BYTES --report REPORT.json

Supply the digest and size of INPUT. Use --check-only for a dry run.
With --direct-state, the signature tensors connect directly to the composite.
Without it, transposes preserve the original signature layout. Both modes
fold the weight layout into the constants, adapt the CPU decompositions,
and check the graph and the other sections before replacing OUTPUT.
"""
import argparse
from collections import Counter
from copy import copy
import hashlib
import inspect
import json
from mmap import ACCESS_READ, mmap
from pathlib import Path
import re
from struct import pack_into

import flatbuffers
from flatbuffers import flexbuffers
from flatbuffers.number_types import SOffsetTFlags, VOffsetTFlags
import numpy as np

from litert.lm.schema.AnySectionDataType import AnySectionDataType
from litert.lm.schema.LiteRTLMMetaData import LiteRTLMMetaData
from litert.lm.schema.StringValue import StringValue
from tflite.Buffer import BufferT
from tflite.BuiltinOperator import BuiltinOperator
from tflite.BuiltinOptions import BuiltinOptions
from tflite.BuiltinOptions2 import BuiltinOptions2
from tflite.Model import Model, ModelT
from tflite.Operator import OperatorT
from tflite.QuantizationDetails import QuantizationDetails
from tflite.StableHLOCompositeOptions import StableHLOCompositeOptions
from tflite.TensorType import TensorType
from tflite.TransposeOptions import TransposeOptionsT
from tflite.Tensor import TensorT

BLOCK = 16 * 1024
HEADER_START = 32
SHORT_CONV = b"odml.short_conv_step"
CONV_STATE_PREFIX = b"kv_cache_c_"
# The composite operands this edit changes: inputs 1 (state) and 2 (weight) of (x, state, weight[, ...]) and output 1 of
# (y, next state). Inputs past the third (most prefill calls of the Qwen3.5 exports carry a fourth runtime
# tensor) pass through untouched; a call whose decomposition has another operand count stops the rewrite.
SHORT_CONV_MIN_INPUTS = 3
SHORT_CONV_OUTPUTS = 2


def channels_last(shape):
    """[batch, channels, taps - 1] -> [batch, taps - 1, channels]."""
    batch, channels, steps = shape
    return [batch, steps, channels]


def section_objects(data):
    assert data[:8] == b"LITERTLM"
    sections = LiteRTLMMetaData.GetRootAs(data, HEADER_START).SectionMetadata()
    return [sections.Objects(i) for i in range(sections.ObjectsLength())]


def code_name(name_class, value):
    return next(k for k, v in vars(name_class).items() if v == value)


def report_litertlm(data):
    with memoryview(data) as view:
        report = {
            "byte_size": len(data),
            "sha256": hashlib.sha256(view).hexdigest(),
            "sections": [],
        }
        for section in section_objects(data):
            start, end = section.BeginOffset(), section.EndOffset()
            report["sections"].append(
                {
                    "type": code_name(AnySectionDataType, section.DataType()),
                    "size_bytes": end - start,
                    "sha256": hashlib.sha256(view[start:end]).hexdigest(),
                }
            )
            if section.DataType() == AnySectionDataType.TFLiteModel:
                assert "tflite" not in report, "more than one TFLiteModel section"
                report["tflite"] = inspect_tflite(Model.GetRootAs(data, start))
    return report


def inspect_tflite(model):
    operators = [model.OperatorCodes(i) for i in range(model.OperatorCodesLength())]
    composite_counts = Counter()
    custom_counts = Counter()
    short_conv_shapes = Counter()
    signatures = {}

    def shape(graph, index):
        return graph.Tensors(index).ShapeAsNumpy().tolist()

    def mapped_shape(graph, mapping):
        return mapping.Name().decode(), shape(graph, mapping.TensorIndex())

    for index in range(model.SignatureDefsLength()):
        sig = model.SignatureDefs(index)
        graph = model.Subgraphs(sig.SubgraphIndex())
        signatures[sig.SignatureKey().decode()] = {
            "inputs": dict(mapped_shape(graph, sig.Inputs(i)) for i in range(sig.InputsLength())),
            "outputs": dict(mapped_shape(graph, sig.Outputs(i)) for i in range(sig.OutputsLength())),
        }
    for index in range(model.SubgraphsLength()):
        graph = model.Subgraphs(index)
        for op_index in range(graph.OperatorsLength()):
            op = graph.Operators(op_index)
            code = operators[op.OpcodeIndex()]
            if code.BuiltinCode() == BuiltinOperator.CUSTOM:
                custom_counts[f"{code.CustomCode().decode()} ({op.InputsLength()} inputs)"] += 1
            if code.BuiltinCode() != BuiltinOperator.STABLEHLO_COMPOSITE:
                continue
            opts = op.BuiltinOptions2()
            composite = StableHLOCompositeOptions()
            composite.Init(opts.Bytes, opts.Pos)
            name = composite.Name()
            composite_counts[name.decode()] += 1
            if name != SHORT_CONV:
                continue
            state, weight, next_state = (shape(graph, i) for i in (op.Inputs(1), op.Inputs(2), op.Outputs(1)))
            impl = model.Subgraphs(composite.DecompositionSubgraphIndex())
            assert state == shape(impl, impl.Inputs(1))
            assert weight == shape(impl, impl.Inputs(2))
            assert next_state == shape(impl, impl.Outputs(1))
            short_conv_shapes[f"{state} × {weight} → {next_state}"] += 1

    return {
        "signatures": signatures,
        "composites": dict(sorted(composite_counts.items())),
        "custom_ops": dict(sorted(custom_counts.items())),
        "short_conv_shapes": dict(short_conv_shapes),
        "external_buffer_count": model.ExternalBuffersLength(),
    }


def conv_state_layout(model):
    """The conv-state names of each signature of the input (read before the edit): {signature: {name: shape}}, inputs
    and outputs must name the same states with the same shapes."""
    layout = {}
    for sig in model.signatureDefs:
        graph = model.subgraphs[sig.subgraphIndex]
        ins = {m.name: graph.tensors[m.tensorIndex].shape.tolist() for m in sig.inputs if m.name.startswith(CONV_STATE_PREFIX)}
        outs = {m.name: graph.tensors[m.tensorIndex].shape.tolist() for m in sig.outputs if m.name.startswith(CONV_STATE_PREFIX)}
        assert ins == outs, (sig.signatureKey, "conv-state inputs and outputs differ")
        layout[sig.signatureKey.decode()] = {n.decode(): s for n, s in ins.items()}
    return layout


def new_tensor(graph, like, shape, suffix):
    assert like.type == TensorType.FLOAT32 and not like.isVariable
    assert like.quantization is None or like.quantization.scale is None
    assert like.sparsity is None and not like.externalBuffer
    assert like.shapeSignature is None
    tensor = copy(like)
    tensor.shape = np.array(shape, dtype=np.int32)
    tensor.name = like.name + suffix
    tensor.buffer = 0
    graph.tensors.append(tensor)
    return len(graph.tensors) - 1


def transpose(opcode, source, perm, dest):
    op = OperatorT()
    op.opcodeIndex = opcode
    op.inputs = np.array([source, perm], dtype=np.int32)
    op.outputs = np.array([dest], dtype=np.int32)
    op.builtinOptionsType = BuiltinOptions.TransposeOptions
    op.builtinOptions = TransposeOptionsT()
    return op


def add_perm(model, values):
    buffer = BufferT()
    buffer.data = np.array(values, dtype="<i4").view(np.uint8)
    model.buffers.append(buffer)
    return len(model.buffers) - 1


def perm_tensor(graph, buffer, name):
    tensor = TensorT()
    tensor.name = name
    tensor.buffer = buffer
    tensor.shape = np.array([3], dtype=np.int32)
    tensor.type = TensorType.INT32
    tensor.hasRank = True
    graph.tensors.append(tensor)
    return len(graph.tensors) - 1


def rewrite(model, direct_state=False):
    assert all(b.offset == 0 for b in model.buffers)
    transpose_code, = [i for i, c in enumerate(model.operatorCodes) if c.builtinCode == BuiltinOperator.TRANSPOSE]
    composite_code, = [i for i, c in enumerate(model.operatorCodes) if c.builtinCode == BuiltinOperator.STABLEHLO_COMPOSITE]
    original_graphs = {s.subgraphIndex for s in model.signatureDefs}
    assert len(original_graphs) == len(model.signatureDefs), "two signatures share a subgraph"
    state_layout = conv_state_layout(model)
    # The counts the edit must reach, read from the file: one call per conv state of each signature, one conv weight
    # buffer per conv state name.
    expected_calls = sum(len(states) for states in state_layout.values())
    state_names = sorted({n for states in state_layout.values() for n in states})
    assert expected_calls > 0, "no conv-state signature tensors"
    original_buf_count = len(model.buffers)
    state_perm_buffer = add_perm(model, (0, 2, 1))
    weight_perm_buffer = add_perm(model, (2, 0, 1))
    weight_refs = Counter()
    weight_dims = {}
    changed_decompositions = set()
    changed_calls = 0
    attrs_seen = None
    call_shapes = Counter()
    call_arity = Counter()

    for graph_index in sorted(original_graphs):
        graph = model.subgraphs[graph_index]
        if not direct_state:
            state_perm = perm_tensor(graph, state_perm_buffer, b"short_conv_state_permutation")
        rewritten_ops = []
        for op in graph.operators:
            if op.opcodeIndex != composite_code or op.builtinOptions2.name != SHORT_CONV:
                rewritten_ops.append(op)
                continue
            opts = op.builtinOptions2
            attrs = flexbuffers.Loads(bytes(opts.compositeAttributes))
            # Every call of the file carries the same attributes (the first call's), the state is ungated.
            if attrs_seen is None:
                assert set(attrs) == {"conv_L_cache", "is_gated", "use_silu"}, attrs
                assert attrs["is_gated"] is False, attrs
                attrs_seen = attrs
            assert attrs == attrs_seen, (attrs, attrs_seen)
            assert len(op.inputs) >= SHORT_CONV_MIN_INPUTS and len(op.outputs) == SHORT_CONV_OUTPUTS
            call_arity[len(op.inputs)] += 1
            x, state, weight = (graph.tensors[i] for i in op.inputs[:3])
            out_state = graph.tensors[op.outputs[1]]
            batch, _, channels = x.shape.tolist()
            taps = weight.shape.tolist()[-1] if weight_refs[weight.buffer] == 0 else weight_dims[weight.buffer][1]
            assert taps == attrs["conv_L_cache"], (taps, attrs)
            old_state, new_state = [batch, channels, taps - 1], channels_last([batch, channels, taps - 1])
            old_weight, new_weight = [channels, 1, taps], [1, taps, channels]
            assert state.shape.tolist() == out_state.shape.tolist() == old_state
            assert weight.shape.tolist() == old_weight or weight_refs[weight.buffer] and weight.shape.tolist() == new_weight
            assert weight.buffer not in weight_dims or weight_dims[weight.buffer] == (channels, taps)
            assert weight.type == TensorType.FLOAT32 and weight.externalBuffer == 0 and weight.buffer > 0
            assert weight.quantization is None or weight.quantization.scale is None
            assert weight.shapeSignature is None
            if direct_state:
                # Keep the signature tensors themselves as operands for delegate in-place updates.
                for tensor in (state, out_state):
                    assert tensor.type == TensorType.FLOAT32 and tensor.shapeSignature is None
                    assert tensor.buffer == 0 and not tensor.externalBuffer and not tensor.isVariable
                    tensor.shape = np.array(new_state, dtype=np.int32)
                rewritten_ops.append(op)
            else:
                new_in = new_tensor(graph, state, new_state, b"_channels_last")
                new_out = new_tensor(graph, out_state, new_state, b"_channels_last")
                rewritten_ops.append(transpose(transpose_code, op.inputs[1], state_perm, new_in))
                old_out = op.outputs[1]
                op.inputs = op.inputs.copy()
                op.outputs = op.outputs.copy()
                op.inputs[1] = new_in
                op.outputs[1] = new_out
                rewritten_ops.extend((op, transpose(transpose_code, new_out, state_perm, old_out)))
            impl_index = opts.decompositionSubgraphIndex
            assert impl_index not in original_graphs and impl_index not in changed_decompositions
            adapt_decomposition(
                model.subgraphs[impl_index], transpose_code, state_perm_buffer, weight_perm_buffer,
                old_state, new_state, old_weight, new_weight, len(op.inputs),
            )
            changed_decompositions.add(impl_index)
            weight_refs[weight.buffer] += 1
            weight_dims[weight.buffer] = (channels, taps)
            weight.shape = np.array(new_weight, dtype=np.int32)
            call_shapes[(tuple(old_state), tuple(old_weight))] += 1
            changed_calls += 1
        graph.operators = rewritten_ops

    # The only callers of these constants are the short-convolution operands above.
    all_uses = Counter(
        graph.tensors[i].buffer
        for graph in model.subgraphs
        for op in graph.operators
        for i in op.inputs
        if i >= 0 and graph.tensors[i].buffer in weight_refs
    )
    assert all_uses == weight_refs
    for buffer_index in weight_refs:
        channels, taps = weight_dims[buffer_index]
        buffer = model.buffers[buffer_index]
        data = buffer.data.view("<f4").reshape(channels, 1, taps)
        assert np.isfinite(data).all()
        folded = np.ascontiguousarray(data.transpose(1, 2, 0))
        assert np.array_equal(folded.transpose(2, 0, 1).view("<u4"), data.view("<u4"))
        buffer.data = folded.reshape(-1).view(np.uint8)

    assert changed_calls == len(changed_decompositions) == expected_calls, (changed_calls, expected_calls)
    assert len(weight_refs) == len(state_names), (len(weight_refs), len(state_names))
    assert set(weight_refs.values()) == {len(state_layout)}, "a conv weight is not used once per signature"
    return {
        "rewritten_calls": changed_calls,
        "rewritten_fallbacks": len(changed_decompositions),
        "folded_conv_constants": len(weight_refs),
        "fp32_conv_weights_checked_bitwise": sum(c * t for c, t in weight_dims.values()),
        "signature_state_transposes_per_call": 0 if direct_state else 2,
        "fallback_transposes_per_call": 3,
        "original_buffer_count": original_buf_count,
        "folded_buffer_ids": sorted(weight_refs),
        "folded_buffer_dims": [list(weight_dims[i]) for i in sorted(weight_refs)],
        "short_conv_attributes": attrs_seen,
        "signatures": len(state_layout),
        "conv_state_names": len(state_names),
        "conv_state_layout": state_layout,
        "call_shapes": [[list(s), list(w), n] for (s, w), n in sorted(call_shapes.items())],
        "call_input_counts": {str(k): v for k, v in sorted(call_arity.items())},
    }


def adapt_decomposition(graph, opcode, state_perm_buffer, weight_perm_buffer,
                        old_state, new_state, old_weight, new_weight, call_inputs):
    # Retain the CPU fallback's original arithmetic and rounding via a layout adapter.
    old_in, old_kernel, old_out = graph.inputs[1], graph.inputs[2], graph.outputs[1]
    state, kernel, next_state = (graph.tensors[i] for i in (old_in, old_kernel, old_out))
    assert len(graph.inputs) == call_inputs and len(graph.outputs) == SHORT_CONV_OUTPUTS
    assert state.shape.tolist() == next_state.shape.tolist() == old_state
    assert kernel.shape.tolist() == old_weight
    state_perm = perm_tensor(graph, state_perm_buffer, b"short_conv_state_permutation")
    weight_perm = perm_tensor(graph, weight_perm_buffer, b"short_conv_weight_permutation")
    new_in = new_tensor(graph, state, new_state, b"_channels_last")
    new_kernel = new_tensor(graph, kernel, new_weight, b"_channels_last")
    new_out = new_tensor(graph, next_state, new_state, b"_channels_last")
    graph.inputs = graph.inputs.copy()
    graph.inputs[1:3] = [new_in, new_kernel]
    graph.outputs = graph.outputs.copy()
    graph.outputs[1] = new_out
    graph.operators = [
        transpose(opcode, new_in, state_perm, old_in),
        transpose(opcode, new_kernel, weight_perm, old_kernel),
        *graph.operators,
        transpose(opcode, old_out, state_perm, new_out),
    ]


def write_litertlm(data, graph, output):
    sections = section_objects(data)
    header = bytearray(data[:sections[0].BeginOffset()])
    with output.open("wb") as dest, memoryview(data) as view:
        current = sections[0].BeginOffset()
        for section in sections:
            start, end = section.BeginOffset(), section.EndOffset()
            is_graph = section.DataType() == AnySectionDataType.TFLiteModel
            payload = graph if is_graph else view[start:end]
            dest.seek(current)
            dest.write(payload)
            field = section._tab
            pack_into("<Q", header, field.Pos + field.Offset(6), current)
            pack_into("<Q", header, field.Pos + field.Offset(8), current + len(payload))
            if is_graph:
                for i in range(section.ItemsLength()):
                    item = section.Items(i)
                    if item.Key() == b"sha256":
                        value_tab = item.Value()
                        item_value = StringValue()
                        item_value.Init(value_tab.Bytes, value_tab.Pos)
                        assert len(item_value.Value()) == 64
                        value_offset = value_tab.Pos + value_tab.Offset(4)
                        length_offset = value_offset + int.from_bytes(header[value_offset:value_offset + 4], "little")
                        header[length_offset + 4:length_offset + 68] = hashlib.sha256(graph).hexdigest().encode()
            current = (current + len(payload) + BLOCK - 1) & -BLOCK
        dest.seek(0)
        dest.write(header)


def verify_untouched_buffers(old, new, rewrite_info):
    flipped = dict(zip(rewrite_info["folded_buffer_ids"], rewrite_info["folded_buffer_dims"]))
    for i in range(rewrite_info["original_buffer_count"]):
        a, b = old.Buffers(i), new.Buffers(i)
        if i in flipped:
            channels, taps = flipped[i]
            assert np.array_equal(
                a.DataAsNumpy().view("<u4").reshape(channels, 1, taps),
                b.DataAsNumpy().view("<u4").reshape(1, taps, channels).transpose(2, 0, 1),
            )
        else:
            assert a.DataIsNone() == b.DataIsNone()
            assert np.array_equal(a.DataAsNumpy(), b.DataAsNumpy())
        assert (a.Offset(), a.Size()) == (b.Offset(), b.Size())
    for i in range(old.ExternalBuffersLength()):
        a, b = old.ExternalBuffers(i), new.ExternalBuffers(i)
        assert (a.Id(), a.Group(), a.Offset(), a.Length(), a.Packing()) == (
            b.Id(), b.Group(), b.Offset(), b.Length(), b.Packing()
        )
    assert old.ExternalBufferGroupsLength() == new.ExternalBufferGroupsLength()
    for i in range(old.ExternalBufferGroupsLength()):
        assert old.ExternalBufferGroups(i).Name() == new.ExternalBufferGroups(i).Name()


def verify_signature_shapes(reference, rewritten, direct_state, rewrite_info):
    assert reference.keys() == rewritten.keys()
    layout = rewrite_info["conv_state_layout"]
    for signature, entries in reference.items():
        for direction, tensors in entries.items():
            observed = rewritten[signature][direction]
            assert tensors.keys() == observed.keys(), (signature, direction)
            for name, shape in tensors.items():
                if direct_state and name.encode().startswith(CONV_STATE_PREFIX):
                    assert shape == layout[signature][name]
                    shape = channels_last(shape)
                assert observed[name] == shape, (signature, direction, name)


def verify_direct_state_edges(model, rewrite_info):
    """Match each named state signature tensor to its composite by serialized tensor ID."""
    layout = rewrite_info["conv_state_layout"]
    assert model.SignatureDefsLength() == len(layout)
    evidence = {}
    for sig_index in range(model.SignatureDefsLength()):
        signature = model.SignatureDefs(sig_index)
        graph = model.Subgraphs(signature.SubgraphIndex())
        sig_name = signature.SignatureKey().decode()
        state_inputs = {}
        state_outputs = {}
        for direction, mappings, length, subgraph_tensors in (
            (state_inputs, signature.Inputs, signature.InputsLength(), graph.InputsAsNumpy()),
            (state_outputs, signature.Outputs, signature.OutputsLength(), graph.OutputsAsNumpy()),
        ):
            for index in range(length):
                mapping = mappings(index)
                if mapping.Name().startswith(CONV_STATE_PREFIX):
                    tensor_id = mapping.TensorIndex()
                    assert tensor_id in subgraph_tensors, (sig_name, mapping.Name())
                    expected = channels_last(layout[sig_name][mapping.Name().decode()])
                    assert graph.Tensors(tensor_id).ShapeAsNumpy().tolist() == expected
                    direction[mapping.Name().decode()] = tensor_id
        assert state_inputs.keys() == state_outputs.keys() == layout[sig_name].keys()
        assert len(state_inputs) == len(set(state_inputs.values())) == len(set(state_outputs.values())) == len(layout[sig_name])

        consumers = Counter()
        producers = Counter()
        short_calls = {}
        for index in range(graph.OperatorsLength()):
            op = graph.Operators(index)
            consumers.update(op.Inputs(i) for i in range(op.InputsLength()))
            producers.update(op.Outputs(i) for i in range(op.OutputsLength()))
            if model.OperatorCodes(op.OpcodeIndex()).BuiltinCode() != BuiltinOperator.STABLEHLO_COMPOSITE:
                continue
            table = op.BuiltinOptions2()
            composite = StableHLOCompositeOptions()
            composite.Init(table.Bytes, table.Pos)
            if composite.Name() == SHORT_CONV:
                pair = (op.Inputs(1), op.Outputs(1))
                assert pair not in short_calls
                short_calls[pair] = index
        assert short_calls.keys() == {(state_inputs[n], state_outputs[n]) for n in state_inputs}
        evidence[sig_name] = {}
        for name, input_id in state_inputs.items():
            output_id = state_outputs[name]
            assert consumers[input_id] == producers[output_id] == 1, (sig_name, name)
            assert producers[input_id] == consumers[output_id] == 0, (sig_name, name)
            evidence[sig_name][name] = {
                "signature_input_equals_composite_input_1": input_id,
                "signature_output_equals_composite_output_1": output_id,
                "composite_operator_index": short_calls[(input_id, output_id)],
            }
    assert len(evidence) == len(layout)
    return {
        "signatures": evidence,
        "direct_state_pairs": sum(map(len, evidence.values())),
        "boundary_layout_ops": 0,
    }


def expected_short_conv_shapes(rewrite_info, new):
    """inspect_tflite's short_conv_shapes of the input (new=False) or the output (new=True), from the rewritten calls."""
    shapes = Counter()
    for state, weight, count in rewrite_info["call_shapes"]:
        if new:
            state, weight = channels_last(state), [1, weight[2], weight[0]]
        shapes[f"{state} × {weight} → {state}"] += count
    return dict(shapes)


# --- the object-API round trip must not drop a field it does not know --------------------------------------------
_KNOWN_SLOTS = {}


def known_slots(cls):
    """The vtable slots the generated reader class reads (its highest `Offset(N)`)."""
    if cls not in _KNOWN_SLOTS:
        offsets = [int(n) for n in re.findall(r"\.Offset\((\d+)\)", inspect.getsource(cls))]
        _KNOWN_SLOTS[cls] = (max(offsets) - 4) // 2 + 1 if offsets else 0
    return _KNOWN_SLOTS[cls]


def unknown_slots(tab, cls):
    """Slots of this table instance past the ones `cls` knows that hold a value (a field newer than the schema)."""
    vtable = tab.Pos - tab.Get(SOffsetTFlags, tab.Pos)
    slots = (tab.Get(VOffsetTFlags, vtable) - 4) // 2
    known = known_slots(cls)
    return [k for k in range(known, slots) if tab.Get(VOffsetTFlags, vtable + 4 + 2 * k)]


def union_class(enum_cls, value):
    name = code_name(enum_cls, value)
    module = __import__(f"tflite.{name}", fromlist=[name])
    return getattr(module, name)


def scan_unknown_fields(model):
    """Walk every table the object API unpacks (model, operator codes, subgraphs, tensors, quantization and its
    details, operators and both option unions, buffers, metadata, signatures, external buffers) and count the tables
    that hold a field the generated schema does not know. Such a field would be dropped by the re-pack."""
    from tflite.Buffer import Buffer
    from tflite.Metadata import Metadata
    from tflite.Operator import Operator
    from tflite.OperatorCode import OperatorCode
    from tflite.QuantizationParameters import QuantizationParameters
    from tflite.SignatureDef import SignatureDef
    from tflite.SubGraph import SubGraph
    from tflite.Tensor import Tensor
    from tflite.TensorMap import TensorMap
    from tflite.ExternalBuffer import ExternalBuffer
    from tflite.ExternalBufferGroup import ExternalBufferGroup

    visited = Counter()
    unknown = Counter()

    def check(tab, cls):
        visited[cls.__name__] += 1
        if unknown_slots(tab, cls):
            unknown[cls.__name__] += 1

    check(model._tab, Model)
    for i in range(model.OperatorCodesLength()):
        check(model.OperatorCodes(i)._tab, OperatorCode)
    for i in range(model.BuffersLength()):
        check(model.Buffers(i)._tab, Buffer)
    for i in range(model.MetadataLength()):
        check(model.Metadata(i)._tab, Metadata)
    for i in range(model.ExternalBufferGroupsLength()):
        check(model.ExternalBufferGroups(i)._tab, ExternalBufferGroup)
    for i in range(model.ExternalBuffersLength()):
        check(model.ExternalBuffers(i)._tab, ExternalBuffer)
    for i in range(model.SignatureDefsLength()):
        sig = model.SignatureDefs(i)
        check(sig._tab, SignatureDef)
        for j in range(sig.InputsLength()):
            check(sig.Inputs(j)._tab, TensorMap)
        for j in range(sig.OutputsLength()):
            check(sig.Outputs(j)._tab, TensorMap)
    for g in range(model.SubgraphsLength()):
        graph = model.Subgraphs(g)
        check(graph._tab, SubGraph)
        for t in range(graph.TensorsLength()):
            tensor = graph.Tensors(t)
            check(tensor._tab, Tensor)
            assert tensor.Sparsity() is None, "sparse tensors are not walked"
            assert tensor.VariantTensorsLength() == 0, "variant tensors are not walked"
            quant = tensor.Quantization()
            if quant is not None:
                check(quant._tab, QuantizationParameters)
                if quant.DetailsType() != QuantizationDetails.NONE:
                    table = quant.Details()
                    check(table, union_class(QuantizationDetails, quant.DetailsType()))
        for o in range(graph.OperatorsLength()):
            op = graph.Operators(o)
            check(op._tab, Operator)
            if op.BuiltinOptionsType() != BuiltinOptions.NONE:
                check(op.BuiltinOptions(), union_class(BuiltinOptions, op.BuiltinOptionsType()))
            if op.BuiltinOptions2Type() != BuiltinOptions2.NONE:
                check(op.BuiltinOptions2(), union_class(BuiltinOptions2, op.BuiltinOptions2Type()))
    return {"tables_visited": dict(sorted(visited.items())), "tables_with_unknown_fields": dict(sorted(unknown.items()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--direct-state", action="store_true")
    parser.add_argument("--expect-sha256", required=True, help="sha256 of INPUT")
    parser.add_argument("--expect-size", required=True, type=int, help="byte size of INPUT")
    parser.add_argument("--report", type=Path, help="the comparison JSON (default: OUTPUT + .report.json)")
    parser.add_argument("--check-only", action="store_true",
                        help="read and check the input, run the edit in memory, print the plan; write nothing")
    args = parser.parse_args()
    temporary = args.output.with_suffix(".pending")
    report_path = args.report or args.output.with_name(args.output.name + ".report.json")
    with args.reference.open("rb") as src, mmap(src.fileno(), 0, access=ACCESS_READ) as source:
        reference = report_litertlm(source)
        assert reference["sha256"] == args.expect_sha256.lower() and reference["byte_size"] == args.expect_size, (
            reference["sha256"], reference["byte_size"])
        sections = section_objects(source)
        graph_section, = [s for s in sections if s.DataType() == AnySectionDataType.TFLiteModel]
        original = Model.GetRootAs(source, graph_section.BeginOffset())
        unknown = scan_unknown_fields(original)
        print(json.dumps({"reference_tables": unknown}), flush=True)
        assert not unknown["tables_with_unknown_fields"], "the input holds fields the schema does not know"
        print("Reference verified. Unpacking the TFLite graph.", flush=True)
        model = ModelT.InitFromObj(original)
        rewrite_info = rewrite(model, direct_state=args.direct_state)
        printable = {k: v for k, v in rewrite_info.items() if k != "conv_state_layout"}
        print(json.dumps(printable), flush=True)
        assert reference["tflite"]["short_conv_shapes"] == expected_short_conv_shapes(rewrite_info, new=False)
        if args.check_only:
            del model  # its numpy views hold the input's mmap open
            print(f"CHECK-ONLY {args.reference} {reference['byte_size']} bytes SHA-256 {reference['sha256']}: "
                  f"{rewrite_info['rewritten_calls']} calls, {rewrite_info['signatures']} signatures, "
                  f"{rewrite_info['conv_state_names']} conv states, dims {rewrite_info['folded_buffer_dims'][:1]}; "
                  "nothing written", flush=True)
        else:
            builder = flatbuffers.Builder(160 * 1024 * 1024)
            builder.Finish(model.Pack(builder), file_identifier=b"TFL3")
            graph_data = builder.Output()
            del model, builder
            verify_untouched_buffers(original, Model.GetRootAs(graph_data, 0), rewrite_info)
            print("TFLite graph packed and all existing buffer contents verified.", flush=True)
            write_litertlm(source, graph_data, temporary)
    if args.check_only:
        return
    with temporary.open("rb") as dest, mmap(dest.fileno(), 0, access=ACCESS_READ) as output:
        rewritten = report_litertlm(output)
        graph_section, = [s for s in section_objects(output) if s.DataType() == AnySectionDataType.TFLiteModel]
        out_model = Model.GetRootAs(output, graph_section.BeginOffset())
        out_unknown = scan_unknown_fields(out_model)
        assert not out_unknown["tables_with_unknown_fields"]
        rewrite_info["output_tables"] = out_unknown
        if args.direct_state:
            direct_edges = verify_direct_state_edges(out_model, rewrite_info)
            rewrite_info["direct_state_connectivity"] = direct_edges
            print(f"Verified {direct_edges['direct_state_pairs']} direct conv state pairs.", flush=True)
    for a, b in zip(reference["sections"], rewritten["sections"], strict=True):
        assert a["type"] == b["type"]
        if a["type"] != "TFLiteModel":
            assert a == b
    old, new = reference["tflite"], rewritten["tflite"]
    verify_signature_shapes(old["signatures"], new["signatures"], args.direct_state, rewrite_info)
    for key in ("composites", "custom_ops", "external_buffer_count"):
        assert old[key] == new[key], key
    assert old["short_conv_shapes"] == expected_short_conv_shapes(rewrite_info, new=False)
    assert new["short_conv_shapes"] == expected_short_conv_shapes(rewrite_info, new=True)
    temporary.replace(args.output)
    report = {"reference": reference, "channels_last": rewritten, "rewrite": rewrite_info}
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{args.output} {rewritten['byte_size']} bytes SHA-256 {rewritten['sha256']}", flush=True)


if __name__ == "__main__":
    main()
