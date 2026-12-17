"""Int4 expert tables for Olala: blocks of 32 weights with their own scale, read by EMBEDDING_LOOKUP."""
import mmap
from pathlib import Path

# ExpertBank.forward is the only place that looks up expert rows; the token table's scope has no ExpertBank.
EXPERT_LOOKUP = r".*ExpertBank.*"


def check_tables(path, cfg):
    """Each lookup table is an expert table in blockwise int4 or the token table in int8, in a decode and a
    prefill signature. Returns the counts."""
    from ai_edge_litert import schema_py_generated as fb

    e, d, f = (cfg[k] for k in ("moe_num_routed_experts", "moe_routed_input_dim", "moe_routed_intermediate_size"))
    experts = {(e * f, d), (e * d, f)}
    layers = len(cfg["layers_config"])
    counts = {}
    with Path(path).open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        model = fb.Model.GetRootAs(data)
        for i in range(model.SignatureDefsLength()):
            sig = model.SignatureDefs(i)
            graph = model.Subgraphs(sig.SubgraphIndex())
            seen = {"int4": 0, "int8": 0}
            for j in range(graph.OperatorsLength()):
                op = graph.Operators(j)
                code = model.OperatorCodes(op.OpcodeIndex())
                if max(code.BuiltinCode(), code.DeprecatedBuiltinCode()) != fb.BuiltinOperator.EMBEDDING_LOOKUP:
                    continue
                table = graph.Tensors(op.Inputs(1))
                shape = tuple(int(n) for n in table.ShapeAsNumpy())
                q = table.Quantization()
                if shape in experts:
                    if (table.Type() != fb.TensorType.INT4 or not q
                            or q.DetailsType() != fb.QuantizationDetails.BlockwiseQuantization):
                        raise ValueError(f"expected a blockwise int4 expert table: {table.Name()!r} {shape}")
                    details = fb.BlockwiseQuantization()
                    details.Init(q.Details().Bytes, q.Details().Pos)
                    if details.BlockSize() != 32:
                        raise ValueError(f"expected blocks of 32: {table.Name()!r} has {details.BlockSize()}")
                    seen["int4"] += 1
                elif shape == (cfg["vocab_size"], cfg["hidden_size"]):
                    if table.Type() != fb.TensorType.INT8:
                        raise ValueError(f"expected an int8 token table: {table.Name()!r}")
                    seen["int8"] += 1
                else:
                    raise ValueError(f"lookup table {table.Name()!r} {shape} is neither an expert table nor the token table")
            counts[sig.SignatureKey().decode()] = seen
    if "decode" not in counts or len(counts) < 2:
        raise ValueError(f"expected a decode and a prefill signature, found {sorted(counts)}")
    # a prefill graph drops the last layer's MLP: only its states are read
    for name, seen in counts.items():
        want = 2 * (layers if name == "decode" else layers - 1)
        if seen != {"int4": want, "int8": 1}:
            raise ValueError(f"{name}: lookup tables {seen}, expected {want} int4 and 1 int8")
    return counts


def quantize(path, output, cfg):
    from convert import install_int4_scale_floor
    from litert_quantizer import qtyping, quantizer, recipe
    from quant_recipes import legacy_quantization

    from litert_quantizer.algorithms.uniform_quantize import uniform_quantize_tensor as uq

    widths = {cfg["moe_routed_input_dim"], cfg["moe_routed_intermediate_size"]}
    if any(w % 32 for w in widths):
        raise ValueError(f"expert rows of {sorted(widths)} weights do not split into blocks of 32")
    report = {"decisions": {}}
    original = uq.tensor_zp_scale_from_min_max
    install_int4_scale_floor(report)
    try:
        with legacy_quantization():
            qt = quantizer.Quantizer(path, recipe.dynamic_wi8_afp32())
            qt.add_dynamic_config(EXPERT_LOOKUP, qtyping.TFLOperationName.EMBEDDING_LOOKUP, 4,
                                  qtyping.QuantGranularity.BLOCKWISE_32)
            qt.quantize(serialize_to_path=str(output))
    finally:
        uq.tensor_zp_scale_from_min_max = original
    return {"tables": check_tables(output, cfg), "scale_floor": report["decisions"]["int4_scale_floor"]}
