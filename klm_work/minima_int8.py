"""Dynamic int8 for KLM and min-spark, with single-output projections kept in float32."""
import mmap
import re

from ai_edge_litert import schema_py_generated as fb
from quantizer_compat import legacy_quantization, quantizer, recipe

QUANTIZATION = "dynamic_wi8_afp32 with single-output FC weights in float32"


def quantize(graph, output, *, float_lookup_tables=False):
    # A channelwise weight with one output row has just one scale, which selects
    # the scalar FC kernel on OpenCL. Select by weight shape in every signature.
    names = set()
    with open(graph, "rb") as src, mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ) as data:
        model = fb.Model.GetRootAs(data, 0)
        for i in range(model.SubgraphsLength()):
            subgraph = model.Subgraphs(i)
            for j in range(subgraph.OperatorsLength()):
                op = subgraph.Operators(j)
                if model.OperatorCodes(op.OpcodeIndex()).BuiltinCode() != fb.BuiltinOperator.FULLY_CONNECTED:
                    continue
                weight = subgraph.Tensors(op.Inputs(1))
                if weight.ShapeLength() == 2 and weight.Shape(0) == 1:
                    names.add(subgraph.Tensors(op.Outputs(0)).Name().decode())

    rules = recipe.dynamic_wi8_afp32()
    if float_lookup_tables:
        rules.append(dict(regex=".*", operation="EMBEDDING_LOOKUP", algorithm_key="no_quantize"))
    if names:
        # The quantizer matches the output tensor name followed by a semicolon.
        scopes = "|".join(re.escape(name) for name in sorted(names))
        rules.append(dict(regex=f"^(?:{scopes});$", operation="FULLY_CONNECTED", algorithm_key="no_quantize"))
    with legacy_quantization():
        qt = quantizer.Quantizer(graph, rules)
        qt.quantize(serialize_to_path=str(output))
