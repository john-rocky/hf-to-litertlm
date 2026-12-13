"""List operators and tensors and check the GPU graph contract (.tflite or .litertlm)."""
import argparse
from collections import Counter
import mmap
from pathlib import Path
import sys

from ai_edge_litert import schema_py_generated as fb

if __package__:
    from .gpu_recipe import gpu_subgraphs, has_constant_data, select_v2_error
else:
    from gpu_recipe import gpu_subgraphs, has_constant_data, select_v2_error


def enum_names(enum):
    return {v: k for k, v in vars(enum).items() if isinstance(v, int)}


OPS = enum_names(fb.BuiltinOperator)
TYPES = enum_names(fb.TensorType)


# Keep arithmetic and comparison constants in the second input on the Olala route.
BINARY = {"ADD", "SUB", "MUL", "DIV", "POW", "MAXIMUM", "MINIMUM", "EQUAL", "NOT_EQUAL",
          "LESS", "LESS_EQUAL", "GREATER", "GREATER_EQUAL"}


def inspect_graph(model, *, olala=False, coatl=False):
    errors = 0
    for i, graph in gpu_subgraphs(model):
        print(f"subgraph {i} {(graph.Name() or b'').decode()}")
        constants = set()
        scalars = set()
        for j in range(graph.TensorsLength()):
            tensor = graph.Tensors(j)
            shape = [tensor.Shape(k) for k in range(tensor.ShapeLength())]
            dtype = TYPES[tensor.Type()]
            if not shape:
                scalars.add(j)
            if has_constant_data(model, tensor):
                constants.add(j)
            if dtype == "INT64":
                print(f"ERROR tensor {j} is INT64")
                errors += 1
            print(f"tensor {j} {dtype} rank={len(shape)} {shape} {(tensor.Name() or b'').decode()}")
            if max(len(shape), tensor.ShapeSignatureLength()) > 4:
                print(f"ERROR tensor {j} exceeds rank 4")
                errors += 1

        counts = Counter()
        dequantized = set()
        fp16_weights = set()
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
                # FP16GraphPartitionHelper remaps read-only FP16 weights to
                # the consumer, bypassing this DEQUANTIZE at delegation time.
                if (inputs[0] in constants and graph.Tensors(inputs[0]).Type() == fb.TensorType.FLOAT16
                        and graph.Tensors(outputs[0]).Type() == fb.TensorType.FLOAT32):
                    fp16_weights.update(outputs)
            print(f"op {j} {name} {inputs} -> {outputs}")
            if coatl:
                for index in inputs + outputs:
                    if index in scalars:
                        print(f"ERROR op {j} {name} tensor {index} has rank 0")
                        errors += 1
            if name == "SUB" and code.Version() > 2:
                print(f"ERROR op {j} SUB version {code.Version()}")
                errors += 1
            if name in ("BROADCAST_TO", "GATHER_ND", "LEFT_SHIFT", "STABLEHLO_SHIFT_LEFT", "RIGHT_SHIFT") or name.startswith("BITWISE_"):
                print(f"ERROR op {j} {name}")
                errors += 1
            if name in ("SELECT", "SELECT_V2"):
                error = select_v2_error(model, graph, op)
                if error:
                    print(f"ERROR op {j} {name} {error}")
                    errors += 1
            if olala and name in ("SELECT_V2", "L2_NORMALIZATION"):
                print(f"ERROR op {j} {name}")
                errors += 1
            if ((olala and name in BINARY) or (coatl and name in BINARY | {
                    "SQUARED_DIFFERENCE", "FLOOR_DIV", "FLOOR_MOD"})) and inputs[0] in constants:
                print(f"ERROR op {j} {name} has constant first operand {inputs[0]}")
                errors += 1
            if olala and name == "EMBEDDING_LOOKUP":
                table = graph.Tensors(inputs[1])
                dtype = TYPES[table.Type()]
                quant = table.Quantization()
                if dtype != "FLOAT32" and not (dtype == "INT8" and quant and quant.ScaleLength()):
                    print(f"ERROR op {j} {name} table must be FLOAT32 or INT8 with scales")
                    errors += 1
            if name in ("FULLY_CONNECTED", "EMBEDDING_LOOKUP") and any(
                    idx in dequantized and (slot != 1 or idx not in fp16_weights or coatl or olala)
                    for slot, idx in enumerate(inputs)):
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
    parser.add_argument("--olala", action="store_true", help="also check forms refused on the Galaxy S26 for Olala")
    parser.add_argument("--coatl", action="store_true", help="also check the Coatl export conventions")
    args = parser.parse_args()
    path = args.path
    offsets = model_offsets(path)
    if not offsets:
        parser.error("bundle contains no TFLite model")
    errors = 0
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for offset in offsets:
            print(f"model at offset {offset}")
            errors += inspect_graph(fb.Model.GetRootAsModel(data, offset), olala=args.olala, coatl=args.coatl)
    print(f"{errors} violations")
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
