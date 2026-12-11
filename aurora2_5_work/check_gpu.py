"""List every operator and tensor in a LiteRT model or bundle and check the Aurora GPU form."""
import argparse
import mmap
from collections import Counter
from pathlib import Path

from ai_edge_litert import schema_py_generated as fb
from litert_lm_builder import litertlm_core
from litert_lm_builder import litertlm_header_schema_py_generated as header


def names(enum):
    return {v: k for k, v in vars(enum).items() if isinstance(v, int)}


OPS = names(fb.BuiltinOperator)
TYPES = names(fb.TensorType)
BINARY = {"ADD", "SUB", "MUL", "DIV", "FLOOR_DIV", "FLOOR_MOD", "LESS", "LESS_EQUAL",
          "GREATER", "GREATER_EQUAL", "EQUAL", "NOT_EQUAL", "MAXIMUM", "MINIMUM", "POW"}


def check_model(model, section, verbose):
    errors = []
    for i in range(model.SubgraphsLength()):
        graph = model.Subgraphs(i)
        where = f"{section}/{i} {(graph.Name() or b'').decode()}"
        counts = Counter()
        constants = set()
        dequantized = set()
        for j in range(graph.TensorsLength()):
            tensor = graph.Tensors(j)
            typ = TYPES[tensor.Type()]
            rank = max(tensor.ShapeLength(), tensor.ShapeSignatureLength())
            buf = model.Buffers(tensor.Buffer())
            if buf.DataLength() or buf.Size():
                constants.add(j)
            label = f"{where} tensor {j} {typ} rank={rank}"
            if verbose:
                print(label, [tensor.Shape(k) for k in range(tensor.ShapeLength())],
                      "const" if j in constants else "runtime", (tensor.Name() or b"").decode())
            if typ == "INT64" or rank > 4:
                errors.append(label)
        ops = []
        for j in range(graph.OperatorsLength()):
            op = graph.Operators(j)
            code = model.OperatorCodes(op.OpcodeIndex())
            name = OPS[max(code.BuiltinCode(), code.DeprecatedBuiltinCode())]
            ins = [op.Inputs(k) for k in range(op.InputsLength())]
            outs = [op.Outputs(k) for k in range(op.OutputsLength())]
            counts[name] += 1
            if name == "DEQUANTIZE":
                dequantized.update(outs)
            ops.append((j, name, ins, outs))
        for j, name, ins, outs in ops:
            label = f"{where} op {j} {name} {ins} -> {outs}"
            if verbose:
                print(label)
            if (name == "GATHER_ND" or name.startswith("BITWISE_")
                    or (name in ("FULLY_CONNECTED", "EMBEDDING_LOOKUP") and dequantized.intersection(ins))
                    or (name in BINARY | {"SLICE"} and ins[0] in constants)):
                errors.append(label)
        print(f"{where}: {sum(counts.values())} ops, {graph.TensorsLength()} tensors", dict(sorted(counts.items())))
    return errors


def inspect(path, verbose=True):
    errors = []
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        if data[4:8] == b"TFL3":
            offsets = [0]
        else:
            if data[:8] != b"LITERTLM":
                raise ValueError(f"unrecognized model file {path}")
            meta = header.LiteRTLMMetaData.GetRootAs(data, litertlm_core.HEADER_BEGIN_BYTE_OFFSET)
            sections = meta.SectionMetadata()
            offsets = [s.BeginOffset() for i in range(sections.ObjectsLength())
                       if (s := sections.Objects(i)).DataType() == header.AnySectionDataType.TFLiteModel]
        if not offsets:
            raise ValueError(f"no TFLite programs in {path}")
        for offset in offsets:
            errors.extend(check_model(fb.Model.GetRootAs(data, offset), offset, verbose))
    return errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, nargs="+")
    args = parser.parse_args()
    errors = [err for path in args.model for err in inspect(path)]
    for error in errors:
        print("FAIL", error)
    raise SystemExit(bool(errors))
