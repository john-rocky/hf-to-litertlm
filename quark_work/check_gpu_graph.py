"""List operators and tensors and check Quark's GPU graph contract (.tflite or .litertlm)."""
import argparse
from collections import Counter
import mmap
from pathlib import Path
import sys

from ai_edge_litert import schema_py_generated as fb


def enum_names(enum):
    return {v: k for k, v in vars(enum).items() if isinstance(v, int)}


OPS = enum_names(fb.BuiltinOperator)
TYPES = enum_names(fb.TensorType)


def inspect_graph(model):
    errors = 0
    for i in range(model.SubgraphsLength()):
        graph = model.Subgraphs(i)
        print(f"subgraph {i} {(graph.Name() or b'').decode()}")
        types = []
        for j in range(graph.TensorsLength()):
            tensor = graph.Tensors(j)
            shape = [tensor.Shape(k) for k in range(tensor.ShapeLength())]
            dtype = TYPES[tensor.Type()]
            types.append(dtype)
            print(f"tensor {j} {dtype} rank={len(shape)} {shape} {(tensor.Name() or b'').decode()}")
            if max(len(shape), tensor.ShapeSignatureLength()) > 4:
                print(f"ERROR tensor {j} exceeds rank 4")
                errors += 1

        counts = Counter()
        dequantized = set()
        for j in range(graph.OperatorsLength()):
            op = graph.Operators(j)
            code = model.OperatorCodes(op.OpcodeIndex())
            name = OPS[max(code.DeprecatedBuiltinCode(), code.BuiltinCode())]
            inputs = [op.Inputs(k) for k in range(op.InputsLength())]
            outputs = [op.Outputs(k) for k in range(op.OutputsLength())]
            if name == "CUSTOM":
                name = f"CUSTOM/{code.CustomCode().decode()}"
            counts[name] += 1
            # Operators are stored in execution order within each subgraph.
            if name == "DEQUANTIZE":
                dequantized.update(outputs)
            print(f"op {j} {name} {inputs} -> {outputs}")
            if name == "GATHER_ND":
                print(f"ERROR op {j} GATHER_ND")
                errors += 1
            # Quark uses INT32 for all graph indices. Flag any INT64 operand,
            # including comparisons, reductions and either SELECT variant.
            if any(types[t] == "INT64" for t in inputs if t >= 0):
                print(f"ERROR op {j} {name} consumes INT64")
                errors += 1
            if name in ("FULLY_CONNECTED", "EMBEDDING_LOOKUP") and dequantized.intersection(inputs):
                print(f"ERROR op {j} DEQUANTIZE feeds {name}")
                errors += 1
        print("counts", dict(sorted(counts.items())))
    return errors


def model_offsets(path):
    if path.suffix != ".litertlm":
        return [0]
    from litert_lm_builder.litertlm_header_schema_py_generated import AnySectionDataType
    from litert_lm_builder.litertlm_peek import read_litertlm_header
    sections = read_litertlm_header(str(path), sys.stdout).SectionMetadata()
    return [s.BeginOffset() for i in range(sections.ObjectsLength())
            if (s := sections.Objects(i)).DataType() == AnySectionDataType.TFLiteModel]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    path = parser.parse_args().path
    offsets = model_offsets(path)
    if not offsets:
        parser.error("bundle contains no TFLite model")
    errors = 0
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for offset in offsets:
            print(f"model at offset {offset}")
            errors += inspect_graph(fb.Model.GetRootAsModel(data, offset))
    print(f"{errors} violations")
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
