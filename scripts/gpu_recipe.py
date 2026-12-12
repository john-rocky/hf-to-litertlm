"""Validate the stock text decoder before installing a --recipe gpu bundle."""
import mmap
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from ai_edge_litert import schema_py_generated as tfl
from litert_lm_builder import litertlm_core
from litert_lm_builder import litertlm_header_schema_py_generated as header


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


def decode_form(model, signature):
    graph = model.Subgraphs(signature.SubgraphIndex())
    k_lengths = []
    for i in range(signature.InputsLength()):
        arg = signature.Inputs(i)
        if arg.Name().startswith(b"kv_cache_k_"):
            # Stock export_hf uses k_ts_idx=2.
            k_lengths.append(graph.Tensors(arg.TensorIndex()).Shape(2))

    composites = Counter()
    fp16_sources = set()
    fc_weights = []
    for i in range(graph.OperatorsLength()):
        op = graph.Operators(i)
        code = model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()
        if code == tfl.BuiltinOperator.DEQUANTIZE:
            weight = graph.Tensors(op.Inputs(0))
            buffer = model.Buffers(weight.Buffer())
            if weight.Type() == tfl.TensorType.FLOAT16 and (buffer.DataLength() or buffer.Size()):
                fp16_sources.add(op.Outputs(0))
        elif code == tfl.BuiltinOperator.FULLY_CONNECTED:
            fc_weights.append(op.Inputs(1))
        elif code == tfl.BuiltinOperator.STABLEHLO_COMPOSITE:
            table = op.BuiltinOptions2()
            options = tfl.StableHLOCompositeOptions()
            options.Init(table.Bytes, table.Pos)
            composites[options.Name().decode()] += 1

    return {
        "k_caches": len(k_lengths),
        "cache_lengths": sorted(set(k_lengths)),
        "cache_update": composites["odml.cache_update"],
        "runtime_bmm": composites["odml.runtime_bmm"],
        "sdpa": composites["odml.sdpa_transposed"],
        "fc": len(fc_weights),
        "fp16_dequantized_fc": sum(w in fp16_sources for w in fc_weights),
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


def check_graph_limits(path):
    """Check actual operator instances and all tensors, including composite bodies."""
    forbidden = {tfl.BuiltinOperator.BROADCAST_TO: "BROADCAST_TO",
                 tfl.BuiltinOperator.GATHER_ND: "GATHER_ND"}
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for section, _, model in model_sections(data):
            for i in range(model.SubgraphsLength()):
                graph = model.Subgraphs(i)
                name = (graph.Name() or b"").decode()
                where = f"section {section} subgraph {i} ({name})"
                for j in range(graph.OperatorsLength()):
                    code = model.OperatorCodes(graph.Operators(j).OpcodeIndex())
                    op = max(code.DeprecatedBuiltinCode(), code.BuiltinCode())
                    if op in forbidden:
                        raise ValueError(f"{where}: op {j} {forbidden[op]} is unsupported on GPU")
                for j in range(graph.TensorsLength()):
                    tensor = graph.Tensors(j)
                    rank = max(tensor.ShapeLength(), tensor.ShapeSignatureLength())
                    if rank > 4:
                        raise ValueError(f"{where}: tensor {j} has rank {rank} (GPU maximum 4)")


def inspect_bundle(path, cache_length, prefill_lengths):
    """Read only FlatBuffer metadata. Check every decode in its own model section."""
    decodes = {}
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for i, section, model in model_sections(data):
            # An external embedder has its own decode_embedder signature.
            if not is_decoder_section(section):
                continue
            check_one_hot_outputs(model, i)
            signatures = [model.SignatureDefs(j) for j in range(model.SignatureDefsLength())]
            keys = {sig.SignatureKey().decode() for sig in signatures}
            for sig in signatures:
                name = sig.SignatureKey().decode()
                if not name.startswith("decode"):
                    continue
                form = decode_form(model, sig)
                if not {f"prefill_{n}" for n in prefill_lengths} <= keys:
                    raise ValueError(f"{name}: missing prefill signatures in {sorted(keys)}")
                # One SDPA or the two matmuls (scores and values) per attention layer.
                attention_layers = form["sdpa"] + form["runtime_bmm"] // 2
                if not (form["k_caches"] > 0 and form["cache_update"] == form["k_caches"]
                        and form["runtime_bmm"] % 2 == 0 and attention_layers == form["k_caches"]
                        and form["cache_lengths"] == [cache_length]
                        and form["fc"] > 0 and form["fp16_dequantized_fc"] == form["fc"]):
                    raise ValueError(f"{name}: incomplete GPU form {form}")
                decodes[f"{i}/{name}"] = form
    if not decodes:
        raise ValueError("missing decode signature")
    return decodes


def export_checked(export, source, out_dir, kwargs, report, refuse):
    # The exporter uses a fixed filename. Only install a freshly validated bundle.
    with TemporaryDirectory(dir=out_dir) as tmp:
        export(model=str(source), output_dir=tmp, **kwargs)
        bundle = Path(tmp) / "model.litertlm"
        try:
            check_graph_limits(bundle)
            form = inspect_bundle(bundle, kwargs["cache_length"], kwargs["prefill_lengths"])
        except ValueError as exc:
            refuse(report, "gpu_form_incomplete", str(exc),
                   "use the int8 recipe for this source or extend its GPU export")
        report["decisions"]["gpu_form"] = form
        bundle.replace(out_dir / bundle.name)
