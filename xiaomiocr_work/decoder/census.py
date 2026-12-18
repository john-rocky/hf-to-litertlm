"""Inspect signature subgraphs without counting their fallback implementations twice."""
import argparse
from collections import Counter
import json
import mmap
from pathlib import Path
import re
import sys

from ai_edge_litert import schema_py_generated as schema

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "qwen35_work"))
from bundle_sections import table


def names(enum):
    return {value: key for key, value in vars(enum).items() if isinstance(value, int)}


def describe(graph, entry):
    tensor = graph.Tensors(entry.TensorIndex())
    return entry.Name().decode(), [tensor.ShapeAsNumpy().tolist(), TYPES[tensor.Type()]]


TYPES = names(schema.TensorType)
BUILTINS = names(schema.BuiltinOperator)


def census(model):
    codes = [model.OperatorCodes(i) for i in range(model.OperatorCodesLength())]
    for i in range(model.SignatureDefsLength()):
        sig = model.SignatureDefs(i)
        graph = model.Subgraphs(sig.SubgraphIndex())
        inputs = dict(describe(graph, sig.Inputs(j)) for j in range(sig.InputsLength()))
        outputs = dict(describe(graph, sig.Outputs(j)) for j in range(sig.OutputsLength()))
        ops, custom, composite, weights, gates, conv = (Counter() for _ in range(6))
        for j in range(graph.OperatorsLength()):
            op = graph.Operators(j)
            code = codes[op.OpcodeIndex()]
            name = BUILTINS[code.BuiltinCode()]
            ops[name] += 1
            if name == "CUSTOM":
                custom[f"{code.CustomCode().decode()} ({op.InputsLength()} inputs)"] += 1
            if name == "STABLEHLO_COMPOSITE":
                raw = op.BuiltinOptions2()
                opts = schema.StableHLOCompositeOptions()
                opts.Init(raw.Bytes, raw.Pos)
                composite[opts.Name().decode()] += 1
                if opts.Name() == b"odml.short_conv_step":
                    state = graph.Tensors(op.Inputs(1))
                    conv[str(state.ShapeAsNumpy().tolist())] += 1
            if name == "FULLY_CONNECTED":
                w = graph.Tensors(op.Inputs(1))
                dtype = TYPES[w.Type()]
                weights[dtype] += 1
                out = graph.Tensors(op.Outputs(0)).Name() or b""
                match = re.search(rb"Linear_in_proj_([ab]);", out)
                if match and w.ShapeAsNumpy().tolist() == [16, 1024]:
                    gates[match[1].decode() + "_" + dtype] += 1
                if w.ShapeAsNumpy().tolist() == [248320, 1024]:
                    gates["lm_head_" + dtype] += 1
        yield dict(signature=sig.SignatureKey().decode(), inputs=inputs, outputs=outputs,
                   ops=ops, custom=custom, composites=composite, fc=weights,
                   projections=gates, conv_operands=conv)


def inspect(path):
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        offset = 0
        if data[:8] == b"LITERTLM":
            section, = [r for r in table(f) if r["type"] == "TFLiteModel"
                        and r.get("model_type", "").endswith("prefill_decode")]
            offset = section["begin"]
            print(section)
        model = schema.Model.GetRootAs(data, offset)
        return list(census(model))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-composites", action="store_true",
                        help="Check recurrence, convolution, cache writes and state layout")
    parser.add_argument("out", type=Path)
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    report = {}
    for path in args.paths:
        rows = inspect(path)
        report[str(path)] = rows
        for row in rows:
            states = Counter(str(v[0]) for k, v in row["inputs"].items()
                             if k.startswith(("kv_cache_c_", "kv_cache_lc_")))
            print(path, row["signature"], row["inputs"].get("embeddings"),
                  dict(states), dict(row["composites"]), dict(row["custom"]),
                  {k: row["ops"][k] for k in ("DYNAMIC_UPDATE_SLICE", "BATCH_MATMUL")},
                  dict(row["fc"]), dict(row["projections"]), dict(row["conv_operands"]))
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    if args.require_composites:
        errors = []
        for path, rows in report.items():
            if not rows:
                errors.append(f"{path} has no signatures")
            for row in rows:
                label = f"{path} {row['signature']}"
                conv, cache = 18, 6
                arity = 6 if row["signature"] in ("prefill_1", "decode") else 7
                if row["custom"][f"gated_delta_update ({arity} inputs)"] != conv:
                    errors.append(f"{label} expected {conv} custom gated_delta_update ops with {arity} inputs")
                for name, count in (("odml.short_conv_step", conv), ("odml.cache_update", cache)):
                    if row["composites"][name] != count:
                        errors.append(f"{label} expected {count} {name}")
                states = [v[0] for k, v in row["inputs"].items()
                          if k.startswith(("kv_cache_c_", "kv_cache_lc_"))]
                if not states or any(s != [1, 3, 6144] for s in states):
                    errors.append(f"{label} has unexpected convolution inputs {states}")
                if row["conv_operands"] != Counter(map(str, states)):
                    errors.append(f"{label} has inconsistent short_conv_step operands")
        if errors:
            raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
