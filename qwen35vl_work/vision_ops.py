"""Inspect the serialized vision graph before runtime delegation."""


def op_hist(p):
  # Custom operator names need not contain "custom". Read the FlatBuffer opcode
  # table directly, before a runtime delegate can replace nodes in the graph.
  import mmap
  from ai_edge_litert import schema_py_generated as schema
  with open(p, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
    model = schema.Model.GetRootAsModel(buf, 0)
    custom, gather = set(), set()
    for i in range(model.OperatorCodesLength()):
      op = model.OperatorCodes(i)
      code = max(op.BuiltinCode(), op.DeprecatedBuiltinCode())
      if code == schema.BuiltinOperator.CUSTOM:
        custom.add(op.CustomCode().decode())
      elif code == schema.BuiltinOperator.GATHER:
        gather.add("GATHER")
      elif code == schema.BuiltinOperator.GATHER_ND:
        gather.add("GATHER_ND")
    return {"n": model.OperatorCodesLength(), "custom": sorted(custom),
            "flex": sorted(op for op in custom if op.startswith("Flex")), "gather": sorted(gather)}


def quantize_int8(src, dst):
  import os
  import sys
  from pathlib import Path
  sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
  from quantizer_compat import quantize_dynamic_int8
  quantize_dynamic_int8(src, dst)
  return round(os.path.getsize(dst) / 1e6, 1)


if __name__ == "__main__":
  import argparse
  args = argparse.ArgumentParser(description="Quantize an image graph with dynamic_wi8_afp32")
  args.add_argument("source")
  args.add_argument("output")
  paths = args.parse_args()
  quantize_int8(paths.source, paths.output)
