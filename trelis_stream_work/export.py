"""Build and audit one graph per process so only one float32 export is live."""
import mmap
import sys
from pathlib import Path

import litert_torch
import torch
from ai_edge_litert import schema_py_generated as schema
from ai_edge_litert.interpreter import Interpreter
from fixed import prepare
from litert_quantizer import quantizer, recipe


def audit(path, signatures, int8):
    op = schema.BuiltinOperator
    dtype = schema.TensorType.INT8 if int8 else schema.TensorType.FLOAT32
    weighted = (op.FULLY_CONNECTED, op.CONV_2D, op.DEPTHWISE_CONV_2D, op.EMBEDDING_LOOKUP, op.GATHER)
    if set(Interpreter(model_path=str(path)).get_signature_list()) != set(signatures):
        raise ValueError(f"{path.name} signature mismatch")
    count = 0
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        model = schema.Model.GetRootAsModel(buf, 0)
        for i in range(model.SubgraphsLength()):
            graph = model.Subgraphs(i)
            for j in range(graph.OperatorsLength()):
                node = graph.Operators(j)
                code = model.OperatorCodes(node.OpcodeIndex()).BuiltinCode()
                if code == op.CUSTOM:
                    raise ValueError(f"{path.name} unexpected custom op")
                if code in weighted:
                    if graph.Tensors(node.Inputs(0 if code == op.GATHER else 1)).Type() != dtype:
                        raise ValueError(f"{path.name} wrong weight type at {i}/{j}")
                    count += 1
    expected = {"audio": 150, "head": 1, "embed": 1}.get(path.stem, 56)
    if count != expected:
        raise ValueError(f"{path.name} expected {expected} weight uses, found {count}")


def export(snapshot, path, precision):
    torch.set_num_threads(4)
    module, examples = prepare(snapshot, path.stem)
    converter = litert_torch.Converter()
    for key, args in examples.items():
        converter.add_signature(key, module.eval(), args)
    fp = converter.convert().model_content()
    if precision == "int8":
        result = quantizer.Quantizer(fp, recipe.dynamic_wi8_afp32()).quantize(enable_progress_bar=False)
        result.export_model(path)
    else:
        path.write_bytes(fp)
    audit(path, examples, precision == "int8")
    print(path.name, path.stat().st_size, precision, flush=True)


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
