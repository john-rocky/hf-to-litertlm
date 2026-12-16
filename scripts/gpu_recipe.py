"""Validate the stock text decoder before installing a --recipe gpu bundle."""
import mmap
from collections import Counter
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ai_edge_litert import schema_py_generated as tfl
from litert_lm_builder import litertlm_core
from litert_lm_builder import litertlm_header_schema_py_generated as header


@contextmanager
def gpu_layer_norm_weights(config):
    """Store LayerNorm vectors at fp16 before the converter can fold LayerNorm into FC."""
    if config.get("model_type") not in {"phi", "gpt_neox"}:
        yield
        return

    from unittest.mock import patch

    import torch
    from litert_converter.mlir import ir
    from litert_converter.mlir.dialects import arith
    from litert_torch.backend import inline_consts
    from litert_torch.backend.lowerings import registry
    from litert_torch.generative.export_hf.core import export_lib

    load_model = export_lib.load_model
    norm_parameters = set()

    def load(*args, **kwargs):
        source = load_model(*args, **kwargs)
        for module in source.model.modules():
            if isinstance(module, torch.nn.LayerNorm):
                norm_parameters.update(id(p) for p in module.parameters())
        return source

    placeholder = inline_consts.tensor_lowering_placeholder
    original = registry.lookup(placeholder)

    def lower(context, tensor):
        if id(tensor) not in norm_parameters or tensor.dtype != torch.float32:
            return original(context, tensor)

        # Preserve the float compute graph. An explicit DEQUANTIZE keeps the
        # prefill optimizer from absorbing the affine into a second set of
        # projection weights. FC biases remain direct float32 constants.
        data = tensor.detach().to(device="cpu", dtype=torch.float16).contiguous().numpy()
        stored = ir.RankedTensorType.get(tensor.shape, ir.F16Type.get())
        compute = ir.RankedTensorType.get(tensor.shape, ir.F32Type.get())
        constant = arith.ConstantOp(stored, ir.DenseElementsAttr.get(data, type=stored))
        return ir.Operation.create("tfl.dequantize", results=[compute], operands=[constant.result]).result

    with (patch.object(export_lib, "load_model", load),
          patch.dict(registry.global_registry.registered_ops, {placeholder: lower})):
        yield


@contextmanager
def ernie_gpu_row_scales():
    from unittest.mock import patch
    import numpy as np
    from litert_quantizer.algorithms.uniform_quantize import octav

    guess = octav._guess_clipping_with_octav

    def positive_bounds(*args, **kwargs):
        bounds = guess(*args, **kwargs)
        # OCTAV clips after the quantizer's 1e-9 minimum bound. An all-zero
        # row (e.g. a padding embedding) would otherwise have a zero scale.
        return np.maximum(bounds, 1e-9, out=bounds)

    with patch.object(octav, "_guess_clipping_with_octav", positive_bounds):
        yield


@contextmanager
def gpu_composite_indices():
    from unittest.mock import patch
    from litert_torch.backend.composite import StableHLOCompositeBuilder

    mark_inputs = StableHLOCompositeBuilder.mark_inputs

    def mark_gpu_inputs(builder, *inputs):
        marked = mark_inputs(builder, *inputs)
        if builder.name in {"odml.cache_update", "odml.runtime_bmm"}:
            # Parameter 2 stays INT32 on the native composite boundary. Only
            # its zero-valued sum in the CPU decomposition needs a float.
            return (*marked[:2], marked[2].float(), *marked[3:])
        return marked

    with patch.object(StableHLOCompositeBuilder, "mark_inputs", mark_gpu_inputs):
        yield


@contextmanager
def gpu_rotary_embedding(config):
    if config.get("model_type") != "ernie4_5":
        yield
        return

    from unittest.mock import patch

    import torch
    from transformers.models.ernie4_5 import modeling_ernie4_5

    def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
        # ERNIE rotates adjacent channels. Use each angle once per pair instead
        # of repeating it and stacking rank-four tensors on a fifth axis.
        head_dim = q.shape[-1]
        if (head_dim % 2 or k.shape[-1] != head_dim
                or cos.shape[-1] != head_dim or sin.shape[-1] != head_dim):
            rope = config.get("rope_parameters") or config.get("rope_scaling") or {}
            raise ValueError(
                f"ERNIE GPU RoPE requires full-width tables and even heads: "
                f"head_dim={head_dim}, key_dim={k.shape[-1]}, cos={cos.shape[-1]}, sin={sin.shape[-1]}, "
                f"rope_type={rope.get('rope_type', rope.get('type', 'default'))}, "
                f"partial_rotary_factor={rope.get('partial_rotary_factor', config.get('partial_rotary_factor', 1.0))}"
            )
        half = head_dim // 2
        cos = cos[..., :half].unsqueeze(unsqueeze_dim)
        sin = sin[..., :half].unsqueeze(unsqueeze_dim)

        def rotate(x):
            even, odd = x[..., ::2].float(), x[..., 1::2].float()
            real = even * cos - odd * sin
            imag = odd * cos + even * sin
            # Fold batch and heads only, keeping the token and channel axes
            # separate even in the longest prefill.
            pairs = torch.stack((real.flatten(0, 1), imag.flatten(0, 1)), dim=-1)
            return pairs.reshape(x.shape).to(q.dtype)

        return rotate(q), rotate(k)

    with patch.object(modeling_ernie4_5, "apply_rotary_pos_emb", apply_rotary_pos_emb):
        yield


def lfm2_state_names(data):
    from litert_lm_builder.runtime.proto.executor_metadata_pb2 import ExecutorMetadata

    sections = header.LiteRTLMMetaData.GetRootAs(data, litertlm_core.HEADER_BEGIN_BYTE_OFFSET).SectionMetadata()
    for i in range(sections.ObjectsLength()):
        section = sections.Objects(i)
        if section.DataType() == header.AnySectionDataType.ExecutorMetadataProto:
            meta = ExecutorMetadata.FromString(data[section.BeginOffset():section.EndOffset()])
            names = set()
            for buf in meta.llm_executor_metadata.state_buffers:
                name = buf.decode_input_name
                if not name or name in names or any(other != name for other in (
                        buf.decode_output_name, buf.prefill_input_name, buf.prefill_output_name)):
                    raise ValueError(f"inconsistent LFM2 executor state binding {name!r}")
                names.add(name)
            if names:
                return {name.encode() for name in names}
    raise ValueError("missing LFM2 executor state bindings")


def check_lfm2_state_bindings(model, sig, expected_names):
    """v0.19.0 skips all global KV and linear state inputs on this GPU path."""
    inputs = {sig.Inputs(i).Name(): sig.Inputs(i).TensorIndex() for i in range(sig.InputsLength())}
    outputs = {sig.Outputs(i).Name(): sig.Outputs(i).TensorIndex() for i in range(sig.OutputsLength())}
    if b"param_tensor" not in inputs:
        raise ValueError(f"{sig.SignatureKey()!r}: missing GPU runtime parameter")
    # The native parsers omit these operands and read/write the paired outputs.
    slots = {b"k": (b"odml.cache_update", 3, 0), b"v": (b"odml.cache_update", 4, 1),
             b"c": (b"odml.short_conv_step", 1, 1)}
    pending = {index: name for name, index in inputs.items() if name.startswith(b"kv_cache_")}
    for bindings in (inputs, outputs):
        actual = {name for name in bindings if name.startswith(b"kv_cache_")}
        if actual != expected_names:
            raise ValueError(f"{sig.SignatureKey()!r}: LFM2 state names differ from executor metadata: "
                             f"{sorted(actual ^ expected_names)}")
    covered = set()
    graph = model.Subgraphs(sig.SubgraphIndex())
    for i in range(graph.OperatorsLength()):
        op = graph.Operators(i)
        for slot, tensor in enumerate(op.InputsAsNumpy()):
            name = pending.get(tensor)
            if name is None:
                continue
            kind = name.split(b"_")[2]
            expected, operand, result = slots[kind]
            if (model.OperatorCodes(op.OpcodeIndex()).BuiltinCode() == tfl.BuiltinOperator.STABLEHLO_COMPOSITE
                    and slot == operand and op.OutputsLength() == 2 and op.Outputs(result) == outputs.get(name)):
                table = op.BuiltinOptions2()
                options = tfl.StableHLOCompositeOptions()
                options.Init(table.Bytes, table.Pos)
                if options.Name() == expected:
                    covered.add(name)
                    continue
            raise ValueError(f"{sig.SignatureKey()!r}: skipped state {name!r} has incompatible consumer at op {i}")
    if covered != set(pending.values()):
        raise ValueError(f"{sig.SignatureKey()!r}: missing in-place update for {set(pending.values()) - covered}")
    return sum(name.startswith(b"kv_cache_c_") for name in covered)


def decode_form(model, signature, *, direct_fp32=False, granite=False, direct_int8=False):
    graph = model.Subgraphs(signature.SubgraphIndex())
    k_lengths = []
    for i in range(signature.InputsLength()):
        arg = signature.Inputs(i)
        if arg.Name().startswith(b"kv_cache_k_"):
            # Stock export_hf uses k_ts_idx=2.
            k_lengths.append(graph.Tensors(arg.TensorIndex()).Shape(2))

    def constant_weight(index, dtype):
        weight = graph.Tensors(index)
        buffer = model.Buffers(weight.Buffer())
        return weight.Type() == dtype and bool(buffer.DataLength() or buffer.Size())

    composites = Counter()
    fp16_sources = set()
    fc_weights = {}
    router_outputs = set()
    for i in range(graph.OperatorsLength()):
        op = graph.Operators(i)
        code = model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()
        if code == tfl.BuiltinOperator.DEQUANTIZE:
            if constant_weight(op.Inputs(0), tfl.TensorType.FLOAT16):
                fp16_sources.add(op.Outputs(0))
        elif code == tfl.BuiltinOperator.FULLY_CONNECTED:
            fc_weights[op.Outputs(0)] = op.Inputs(1)
        elif code == tfl.BuiltinOperator.TOPK_V2:
            router_outputs.add(op.Inputs(0))
        elif code == tfl.BuiltinOperator.STABLEHLO_COMPOSITE:
            table = op.BuiltinOptions2()
            options = tfl.StableHLOCompositeOptions()
            options.Init(table.Bytes, table.Pos)
            composites[options.Name().decode()] += 1

    if granite:
        # Keep the projection that chooses the experts in source precision.
        weight_form = {
            "direct_fp32_router_fc": sum(constant_weight(w, tfl.TensorType.FLOAT32)
                                         for out, w in fc_weights.items() if out in router_outputs),
            "direct_int8_fc": sum(constant_weight(w, tfl.TensorType.INT8)
                                  for out, w in fc_weights.items() if out not in router_outputs),
        }
    elif direct_int8:
        weight_form = {"direct_int8_fc": sum(constant_weight(w, tfl.TensorType.INT8) for w in fc_weights.values())}
    elif direct_fp32:
        weight_form = {"direct_fp32_fc": sum(constant_weight(w, tfl.TensorType.FLOAT32) for w in fc_weights.values())}
    else:
        weight_form = {"fp16_dequantized_fc": sum(w in fp16_sources for w in fc_weights.values())}

    return {
        "k_caches": len(k_lengths),
        "cache_lengths": sorted(set(k_lengths)),
        "cache_update": composites["odml.cache_update"],
        "runtime_bmm": composites["odml.runtime_bmm"],
        "sdpa": composites["odml.sdpa_transposed"],
        "fc": len(fc_weights),
        **weight_form,
    }


def is_decoder_section(section):
    if section.DataType() != header.AnySectionDataType.TFLiteModel:
        return False
    for j in range(section.ItemsLength()):
        item = section.Items(j)
        if item.Key() == b"model_type" and item.ValueType() == header.VData.StringValue:
            value = header.StringValue()
            value.Init(item.Value().Bytes, item.Value().Pos)
            return value.Value() == b"tf_lite_prefill_decode"
    return False


def check_one_hot_outputs(model, section_index):
    codes = set()
    for i in range(model.OperatorCodesLength()):
        code = model.OperatorCodes(i)
        if max(code.BuiltinCode(), code.DeprecatedBuiltinCode()) == tfl.BuiltinOperator.ONE_HOT:
            codes.add(i)
    if not codes:
        return
    for i in range(model.SubgraphsLength()):
        graph = model.Subgraphs(i)
        for j in range(graph.OperatorsLength()):
            op = graph.Operators(j)
            if op.OpcodeIndex() in codes and graph.Tensors(op.Outputs(0)).Type() == tfl.TensorType.BOOL:
                raise ValueError(f"section {section_index} subgraph {i} op {j}: ONE_HOT has BOOL output")


def model_sections(data):
    meta = header.LiteRTLMMetaData.GetRootAs(data, litertlm_core.HEADER_BEGIN_BYTE_OFFSET)
    sections = meta.SectionMetadata()
    for i in range(sections.ObjectsLength()):
        section = sections.Objects(i)
        if section.DataType() == header.AnySectionDataType.TFLiteModel:
            yield i, section, tfl.Model.GetRootAs(data, section.BeginOffset())


# Native composite parsers in LiteRT v2.2.0, ml_drift_delegate/tflite/model_builder.cc
# (NewOperationParser) and delegate/composite/custom_parsers.cc. The recipe targets
# full delegation: a native composite executes as one node in that plan.
_GPU_COMPOSITES = {
    b"odml.cache_update", b"odml.runtime_bmm", b"odml.sdpa_transposed", b"odml.rope", b"moe",
    b"odml.short_conv_step",
    b"odml.rms_norm", b"odml.group_norm", b"odml.scaled_dot_product_attention",
    b"custom_call.rotary_positional_embedding",
}


def gpu_subgraphs(model):
    """Mirror default delegate preparation order, retaining independently callable signatures."""
    entries = {model.SignatureDefs(i).SubgraphIndex() for i in range(model.SignatureDefsLength())}
    skippable = set()
    for i in range(model.SubgraphsLength()):
        graph = model.Subgraphs(i)
        if (i in skippable and i not in entries) or (graph.Name() or b"").startswith(b"VALIDATION:"):
            continue
        yield i, graph
        # BuildModel marks this specific decomposition index delegation-skippable.
        # Unnamed graphs and unrecognized composites still receive normal checks.
        for j in range(graph.OperatorsLength()):
            op = graph.Operators(j)
            if op.BuiltinOptions2Type() == tfl.BuiltinOptions2.StableHLOCompositeOptions:
                table = op.BuiltinOptions2()
                options = tfl.StableHLOCompositeOptions()
                options.Init(table.Bytes, table.Pos)
                if options.Name() in _GPU_COMPOSITES:
                    skippable.add(options.DecompositionSubgraphIndex())


def has_constant_data(model, tensor):
    buffer = model.Buffers(tensor.Buffer())
    return bool(tensor.ExternalBuffer() or buffer.Size() or buffer.DataLength())


def select_v2_error(model, graph, node):
    """Check the GPU delegate's condition type and if/else broadcasting contract."""
    if node.InputsLength() != 3 or node.OutputsLength() != 1:
        return "expected three inputs and one output"
    cond = graph.Tensors(node.Inputs(0))
    if cond.Type() not in (tfl.TensorType.BOOL, tfl.TensorType.FLOAT16, tfl.TensorType.FLOAT32):
        return "condition must be BOOL, FLOAT16 or FLOAT32"

    def shape(tensor):
        return tuple(tensor.Shape(i) for i in range(tensor.ShapeLength()))

    output = shape(graph.Tensors(node.Outputs(0)))
    condition = shape(cond)
    # Legacy SELECT also supports a row selector along the leading dimension.
    code = model.OperatorCodes(node.OpcodeIndex())
    row_select = (max(code.BuiltinCode(), code.DeprecatedBuiltinCode()) == tfl.BuiltinOperator.SELECT
                  and len(condition) == 1 and condition == output[:1])
    if not row_select and (len(condition) > len(output) or any(
            src not in (1, dst) for src, dst in zip(reversed(condition), reversed(output)))):
        return f"condition shape {condition} cannot broadcast to {output}"
    for slot in (1, 2):
        value = graph.Tensors(node.Inputs(slot))
        dims = shape(value)
        # SelectV2OperationParser checks the dimensions in either value slot
        # and calls PreCheckRuntimeOrConstantInput on all three operands.
        if dims != output and dims not in ((), (1,)):
            return f"value input {slot} has shape {dims}, expected {output} or a scalar"
    return None


def has_prefill_tokens(model, length):
    for i in range(model.SignatureDefsLength()):
        sig = model.SignatureDefs(i)
        if sig.SignatureKey() != f"prefill_{length}".encode() or sig.SubgraphIndex() >= model.SubgraphsLength():
            continue
        graph = model.Subgraphs(sig.SubgraphIndex())
        exposed = {graph.Inputs(j) for j in range(graph.InputsLength())}
        for j in range(sig.InputsLength()):
            arg = sig.Inputs(j)
            if arg.Name() == b"tokens" and arg.TensorIndex() in exposed and arg.TensorIndex() < graph.TensorsLength():
                tokens = graph.Tensors(arg.TensorIndex())
                return (tokens.Type() == tfl.TensorType.INT32 and tokens.ShapeLength() == 2
                        and tuple(tokens.ShapeAsNumpy()) == (1, length))
    return False


def has_decode_logits(model, vocab_size=None):
    for j in range(model.SignatureDefsLength()):
        sig = model.SignatureDefs(j)
        if sig.SignatureKey() != b"decode" or sig.SubgraphIndex() >= model.SubgraphsLength():
            continue
        graph = model.Subgraphs(sig.SubgraphIndex())
        inputs = {graph.Inputs(i) for i in range(graph.InputsLength())}
        mapped = {sig.Inputs(i).TensorIndex() for i in range(sig.InputsLength()) if sig.Inputs(i).Name()}
        if not inputs or mapped != inputs or min(inputs) < 0 or max(inputs) >= graph.TensorsLength():
            continue
        outputs = {graph.Outputs(i) for i in range(graph.OutputsLength())}
        logits = [arg.TensorIndex() for i in range(sig.OutputsLength()) if (arg := sig.Outputs(i)).Name() == b"logits"]
        if len(logits) == 1 and logits[0] in outputs and 0 <= logits[0] < graph.TensorsLength():
            t = graph.Tensors(logits[0])
            if t.Type() in (tfl.TensorType.FLOAT16, tfl.TensorType.FLOAT32) and t.ShapeLength() and t.ShapeAsNumpy()[-1] > 0:
                return vocab_size is None or t.ShapeAsNumpy()[-1] == vocab_size
    return False


def check_graph_limits(path, *, model_type=None, require_decode=False, prefill_length=None, vocab_size=None):
    """Check operator instances and their concrete input/output ranks for full GPU delegation."""
    forbidden = {tfl.BuiltinOperator.BROADCAST_TO: "BROADCAST_TO",
                 tfl.BuiltinOperator.GATHER_ND: "GATHER_ND"}
    separate_embedder_forbidden = {
        tfl.BuiltinOperator.EMBEDDING_LOOKUP: "EMBEDDING_LOOKUP",
        tfl.BuiltinOperator.DEQUANTIZE: "DEQUANTIZE",
    }
    has_decode = False
    has_prefill = False
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        states = lfm2_state_names(data) if model_type == "lfm2" else None
        for section, metadata, model in model_sections(data):
            decoder = is_decoder_section(metadata)
            if decoder:
                for n in range(model.SignatureDefsLength()):
                    sig = model.SignatureDefs(n)
                    if states is not None:
                        check_lfm2_state_bindings(model, sig, states)
                    graph = model.Subgraphs(sig.SubgraphIndex())
                    for k in range(sig.OutputsLength()):
                        output = sig.Outputs(k)
                        if output.Name() == b"logits":
                            tensor = graph.Tensors(output.TensorIndex())
                            if (not tensor.ShapeLength() or tensor.ShapeAsNumpy()[-1] <= 0
                                    or tensor.ShapeAsNumpy()[-1] % 4
                                    or (tensor.ShapeSignatureLength() and
                                        tensor.ShapeSignatureAsNumpy()[-1] != tensor.ShapeAsNumpy()[-1])):
                                raise ValueError(f"{sig.SignatureKey()!r}: GPU logits need a static width divisible by 4")
            if decoder and require_decode:
                prefill_ok = prefill_length is None or has_prefill_tokens(model, prefill_length)
                has_prefill |= prefill_ok
                has_decode |= prefill_ok and has_decode_logits(model, vocab_size)
            separate_embedder = decoder and model_type in {"ernie4_5", "granitemoe"}
            for i, graph in gpu_subgraphs(model):
                name = (graph.Name() or b"").decode()
                where = f"section {section} subgraph {i} ({name})"
                tensors = set()
                for j in range(graph.OperatorsLength()):
                    node = graph.Operators(j)
                    code = model.OperatorCodes(node.OpcodeIndex())
                    op = max(code.DeprecatedBuiltinCode(), code.BuiltinCode())
                    if separate_embedder and op in separate_embedder_forbidden:
                        name = separate_embedder_forbidden[op]
                        raise ValueError(f"{where}: op {j} {name} violates the {model_type} GPU decoder recipe")
                    if op in (tfl.BuiltinOperator.FULLY_CONNECTED, tfl.BuiltinOperator.EMBEDDING_LOOKUP):
                        weight = graph.Tensors(node.Inputs(1))
                        q = weight.Quantization()
                        if weight.Type() == tfl.TensorType.INT8 and not (
                                q and q.ScaleLength() and np.isfinite(q.ScaleAsNumpy()).all()
                                and (q.ScaleAsNumpy() > 0).all()):
                            raise ValueError(f"{where}: op {j} needs finite positive direct symmetric rowwise INT8 scales")
                        if model_type in {"phi", "ernie4_5", "qwen2", "lfm2", "gpt_neox", "gpt2"} and not (
                                has_constant_data(model, weight) and weight.Type() == tfl.TensorType.INT8
                                and weight.ShapeLength() == 2 and q and q.QuantizedDimension() == 0
                                and 0 < q.ScaleLength() == q.ZeroPointLength() == weight.Shape(0)
                                and not q.ZeroPointAsNumpy().any()):
                            raise ValueError(f"{where}: op {j} needs a direct symmetric rowwise INT8 weight")
                    if decoder and op in (tfl.BuiltinOperator.SELECT, tfl.BuiltinOperator.SELECT_V2):
                        error = select_v2_error(model, graph, node)
                        if error:
                            kind = "SELECT" if op == tfl.BuiltinOperator.SELECT else "SELECT_V2"
                            raise ValueError(f"{where}: op {j} {kind} {error}")
                    if decoder and op == tfl.BuiltinOperator.CAST:
                        if any(graph.Tensors(k).Type() == tfl.TensorType.INT64
                               for k in (node.Inputs(0), node.Outputs(0))):
                            raise ValueError(f"{where}: op {j} CAST to or from INT64")
                    # Stock attention in Qwen3 and ERNIE compares its float mask
                    # with zero. Granite uses a bool mask and arithmetic routing.
                    if decoder and model_type == "granitemoe" and op == tfl.BuiltinOperator.EQUAL:
                        if any(has_constant_data(model, graph.Tensors(node.Inputs(k)))
                               for k in range(node.InputsLength())):
                            raise ValueError(f"{where}: op {j} EQUAL has a constant input")
                    if op in forbidden:
                        raise ValueError(f"{where}: op {j} {forbidden[op]} is unsupported on GPU")
                    tensors.update(node.Inputs(k) for k in range(node.InputsLength()))
                    tensors.update(node.Outputs(k) for k in range(node.OutputsLength()))
                tensors.discard(-1)  # kTfLiteOptionalTensor
                for j in sorted(tensors):
                    rank = graph.Tensors(j).ShapeLength()
                    if rank > 4:
                        raise ValueError(f"{where}: tensor {j} has rank {rank} (GPU maximum 4)")

    if prefill_length is not None and not has_prefill:
        raise ValueError(f"missing prefill_{prefill_length} with a [1, {prefill_length}] token input")
    if require_decode and not has_decode:
        width = "" if vocab_size is None else f" of width {vocab_size}"
        raise ValueError(f"missing decoder section with a decode logits output{width}")


def inspect_bundle(path, cache_length, prefill_lengths, *, direct_fp32=False, granite=False, direct_int8=False, lfm2=False):
    """Read only FlatBuffer metadata. Check every decode in its own model section."""
    decodes = {}
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        states = lfm2_state_names(data) if lfm2 else None
        for i, section, model in model_sections(data):
            # An external embedder has its own decode_embedder signature.
            if not is_decoder_section(section):
                continue
            check_one_hot_outputs(model, i)
            signatures = [model.SignatureDefs(j) for j in range(model.SignatureDefsLength())]
            keys = {sig.SignatureKey().decode() for sig in signatures}
            if not {f"prefill_{n}" for n in prefill_lengths} <= keys:
                raise ValueError(f"section {i}: missing prefill signatures in {sorted(keys)}")
            if not any(name.startswith("decode") for name in keys):
                raise ValueError(f"section {i}: missing decode signature")
            for sig in signatures:
                name = sig.SignatureKey().decode()
                if not name.startswith("decode") and not (lfm2 and name.startswith("prefill_")):
                    continue
                form = decode_form(model, sig, direct_fp32=direct_fp32, granite=granite, direct_int8=direct_int8)
                if lfm2:
                    form["short_conv_step"] = check_lfm2_state_bindings(model, sig, states)
                if granite:
                    weight_count = form["direct_fp32_router_fc"] + form["direct_int8_fc"]
                    if form["direct_fp32_router_fc"] != form["k_caches"]:
                        raise ValueError(f"{name}: missing direct FP32 router projection {form}")
                elif direct_int8:
                    weight_count = form["direct_int8_fc"]
                else:
                    weight_count = form["direct_fp32_fc" if direct_fp32 else "fp16_dequantized_fc"]
                # One SDPA or the two matmuls (scores and values) per attention layer.
                attention_layers = form["sdpa"] + form["runtime_bmm"] // 2
                # A final attention layer may end at its KV update in a state-only prefill.
                missing = form["k_caches"] - attention_layers
                if not (form["k_caches"] > 0 and form["cache_update"] == form["k_caches"]
                        and form["runtime_bmm"] % 2 == 0
                        and (missing == 0 or (lfm2 and name.startswith("prefill_") and missing == 1))
                        and form["cache_lengths"] == [cache_length]
                        and form["fc"] > 0 and weight_count == form["fc"]):
                    raise ValueError(f"{name}: incomplete GPU form {form}")
                decodes[f"{i}/{name}"] = form
    if not decodes:
        raise ValueError("missing decode signature")
    return decodes


@contextmanager
def gpu_llm_metadata(*, source_vocab_size=None, tokenizer_head_size=None, prepare_graph=None):
    from unittest.mock import patch
    from litert_torch.generative.export_hf.core import litert_lm_builder

    build_metadata = litert_lm_builder.build_llm_metadata

    def build(source_model_artifacts, export_config, chat_templates, exported_model_artifacts,
              litert_lm_model_type_override=None):
        metadata = build_metadata(source_model_artifacts, export_config, chat_templates,
                                  exported_model_artifacts, litert_lm_model_type_override)
        # The phone GPU rejects the input buffer LiteRT-LM adds for the logits mask.
        ids = list(metadata.suppress_tokens.ids)
        if tokenizer_head_size is not None:
            valid_ids = set(source_model_artifacts.tokenizer.get_vocab().values())
            ids.extend(i for i in range(tokenizer_head_size) if i not in valid_ids)
        from suppress_logits import suppress_logits

        graph = Path(exported_model_artifacts.prefill_decode_model_path)
        masked = graph.with_suffix(".suppressed.tflite")
        if suppress_logits(graph, masked, ids, source_vocab_size=source_vocab_size,
                           prepare_graph=prepare_graph) != graph:
            masked.replace(graph)
        metadata.ClearField("suppress_tokens")
        return metadata

    with patch.object(litert_lm_builder, "build_llm_metadata", build):
        yield


def export_checked(export, source, out_dir, kwargs, report, refuse, *, config, granite_exact_topk=None):
    # The exporter uses a fixed filename. Only install a freshly validated bundle.
    with TemporaryDirectory(dir=out_dir) as tmp:
        model_type = config.get("model_type")
        granite = model_type == "granitemoe"
        prepare_graph = None
        vocab_size = config.get("vocab_size")
        if model_type == "gpt2":
            if vocab_size is None:
                from transformers import GPT2Config
                vocab_size = GPT2Config.from_dict(config).vocab_size
            from gpt2_export import prepare_gpu_graph
            prepare_graph = prepare_gpu_graph
        if granite:
            from granite_gpu import granite_gpu_export
        direct_int8 = model_type in {"phi", "ernie4_5", "qwen2", "lfm2", "gpt_neox", "gpt2"}
        if model_type == "qwen2":
            from qwen2_gpu import qwen2_gpu_export
        neox = model_type == "gpt_neox"
        if neox:
            from neox_gpu import neox_gpu_export, vectorize_constants
            prepare_graph = vectorize_constants
        with (neox_gpu_export() if neox else nullcontext(),
              qwen2_gpu_export(report) if model_type == "qwen2" else nullcontext(),
              gpu_composite_indices() if granite or direct_int8 else nullcontext(),
              granite_gpu_export(exact_topk=granite_exact_topk) if granite else nullcontext(),
              ernie_gpu_row_scales() if model_type == "ernie4_5" else nullcontext(),
              gpu_rotary_embedding(config), gpu_layer_norm_weights(config),
              gpu_llm_metadata(prepare_graph=prepare_graph, source_vocab_size=vocab_size,
                               tokenizer_head_size=vocab_size if granite or direct_int8 else None)):
            from bundle_types import export_bundle
            export_bundle(exporter=export, model=str(source), output_dir=tmp, **kwargs)
        bundle = Path(tmp) / "model.litertlm"
        try:
            check_graph_limits(bundle, model_type=model_type)
            form = inspect_bundle(bundle, kwargs["cache_length"], kwargs["prefill_lengths"],
                                  granite=granite, direct_int8=direct_int8, lfm2=model_type == "lfm2")
        except ValueError as exc:
            refuse(report, "gpu_form_incomplete", str(exc),
                   "use the int8 recipe for this source or extend its GPU export")
        report["decisions"]["gpu_form"] = form
        bundle.replace(out_dir / bundle.name)
