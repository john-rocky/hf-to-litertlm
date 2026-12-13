#!/usr/bin/env python3
"""List each op and tensor in a KLM .litertlm or .tflite and check its GPU form."""
import argparse
from collections import Counter
import mmap
from pathlib import Path
import sys

import numpy as np
from ai_edge_litert import schema_py_generated as tfl
from litert_lm_builder import litertlm_core
from litert_lm_builder import litertlm_header_schema_py_generated as header


def enum_names(enum):
  return {v: k for k, v in vars(enum).items() if isinstance(v, int)}


OPS = enum_names(tfl.BuiltinOperator)
TYPES = enum_names(tfl.TensorType)
BINARY = set("""ADD SUB MUL DIV FLOOR_DIV FLOOR_MOD MAXIMUM MINIMUM POW SQUARED_DIFFERENCE
                EQUAL NOT_EQUAL LESS LESS_EQUAL GREATER GREATER_EQUAL LOGICAL_AND LOGICAL_OR""".split())


def gpu_weight_ok(name, table):
  rows = table.Shape(0)
  q = table.Quantization()
  if name == "EMBEDDING_LOOKUP" or rows < 8:
    return table.Type() == tfl.TensorType.FLOAT32 and not (q and q.ScaleLength())
  return (table.Type() == tfl.TensorType.INT8 and q and q.QuantizedDimension() == 0
          and q.ScaleLength() == rows and q.ZeroPointLength() == rows
          and np.isfinite(q.ScaleAsNumpy()).all() and (q.ScaleAsNumpy() > 0).all()
          and not q.ZeroPointAsNumpy().any())


def inspect(model, listing, gpu_weights=False):
  failed = False
  for gi in range(model.SubgraphsLength()):
    graph = model.Subgraphs(gi)
    print(f"subgraph {gi} {graph.Name()!r}")
    counts, failures = Counter(), Counter()
    const, dequantized, quant_const = set(), set(), set()
    for i in range(graph.TensorsLength()):
      tensor = graph.Tensors(i)
      dtype = TYPES[tensor.Type()]
      shape = [tensor.Shape(j) for j in range(tensor.ShapeLength())]
      rank = len(shape)
      buf = model.Buffers(tensor.Buffer())
      if buf.DataLength() or buf.Size():
        const.add(i)
        q = tensor.Quantization()
        if gpu_weights and q and q.ScaleLength():
          quant_const.add(i)
      flags = []
      if dtype == "INT64":
        flags.append("INT64")
      if max(rank, tensor.ShapeSignatureLength()) > 4:
        flags.append("rank>4")
      failures.update(flags)
      if listing or flags:
        print(f"  tensor {i} {tensor.Name()!r} {dtype} rank={rank} {shape}", *flags)

    for i in range(graph.OperatorsLength()):
      op = graph.Operators(i)
      code = model.OperatorCodes(op.OpcodeIndex())
      name = OPS[max(code.BuiltinCode(), code.DeprecatedBuiltinCode())]
      ins = [op.Inputs(j) for j in range(op.InputsLength())]
      outs = [op.Outputs(j) for j in range(op.OutputsLength())]
      flags = []
      if name in {"GATHER_ND", "RIGHT_SHIFT"} or name.startswith("BITWISE_"):
        flags.append(name)
      if name in {"FULLY_CONNECTED", "EMBEDDING_LOOKUP"} and dequantized.intersection(ins):
        flags.append("DEQUANTIZE->" + name)
      if name in BINARY and ins[0] in const and ins[1] not in const:
        flags.append("constant-first-" + name)
      if gpu_weights:
        if name in {"FULLY_CONNECTED", "EMBEDDING_LOOKUP"}:
          if ins[1] not in const or not gpu_weight_ok(name, graph.Tensors(ins[1])):
            flags.append("gpu-weight-placement")
        if any(t in quant_const and (name != "FULLY_CONNECTED" or j != 1) for j, t in enumerate(ins)):
          flags.append("unexpected-quantized-constant")
      if name == "DEQUANTIZE":
        dequantized.update(outs)
      if name == "EMBEDDING_LOOKUP":
        table = graph.Tensors(ins[1])
        q = table.Quantization()
        if table.Type() != tfl.TensorType.FLOAT32 and not (
            table.Type() == tfl.TensorType.INT8 and q and q.ScaleLength() and q.ZeroPointLength()):
          flags.append("embedding-table-type-or-quantization")
      failures.update(flags)
      counts[name] += 1
      if listing or flags:
        print(f"  op {i} {name} {ins} -> {outs}", *flags)
    print(f"counts {gi} {dict(sorted(counts.items()))}")
    print(f"violations {gi} {dict(sorted(failures.items()))}")
    failed |= bool(failures)
  return failed


def check(path, listing=True, gpu_weights=False):
  with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
    if data[4:8] == b"TFL3":
      offsets = [0]
    else:
      meta = header.LiteRTLMMetaData.GetRootAs(data, litertlm_core.HEADER_BEGIN_BYTE_OFFSET)
      sections = meta.SectionMetadata()
      offsets = [s.BeginOffset() for i in range(sections.ObjectsLength())
                 if (s := sections.Objects(i)).DataType() == header.AnySectionDataType.TFLiteModel]
    if not offsets:
      raise ValueError(f"{path} contains no TFLite programs")
    failed = False
    for offset in offsets:
      print(f"program {path} offset={offset}")
      failed |= inspect(tfl.Model.GetRootAs(data, offset), listing, gpu_weights)
    return failed


if __name__ == "__main__":
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("paths", type=Path, nargs="+")
  ap.add_argument("--gpu-weights", action="store_true", help="check weight placement in a GPU recipe output")
  args = ap.parse_args()
  failed = False
  for path in args.paths:
    failed |= check(path, gpu_weights=args.gpu_weights)
  sys.exit(int(failed))
