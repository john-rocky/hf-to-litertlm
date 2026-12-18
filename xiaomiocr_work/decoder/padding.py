"""Trace the valid-length arguments to input_pos in the multi-token prefills; decode and prefill_1 have none."""
from collections import Counter
import mmap
from pathlib import Path
import sys

from census import BUILTINS, schema, table


def trace(model, sig):
    graph = model.Subgraphs(sig.SubgraphIndex())
    producers, lengths = {}, Counter()
    inputs = {sig.Inputs(i).TensorIndex(): sig.Inputs(i).Name().decode() for i in range(sig.InputsLength())}
    for i in range(graph.OperatorsLength()):
        op = graph.Operators(i)
        code = model.OperatorCodes(op.OpcodeIndex())
        name = BUILTINS[code.BuiltinCode()]
        if name == "STABLEHLO_COMPOSITE":
            opts = schema.StableHLOCompositeOptions()
            raw = op.BuiltinOptions2()
            opts.Init(raw.Bytes, raw.Pos)
            name = opts.Name().decode()
        elif name == "CUSTOM":
            name = code.CustomCode().decode()
        for j in range(op.OutputsLength()):
            producers[op.Outputs(j)] = (name, [op.Inputs(k) for k in range(op.InputsLength())])
        slot = {"odml.short_conv_step": 3, "gated_delta_update": 6}.get(name)
        if slot is not None:
            lengths[name, op.Inputs(slot) if op.InputsLength() > slot else None] += 1
    print(sig.SignatureKey(), lengths)
    if sig.SignatureKey() in (b"decode", b"prefill_1"):
        assert all(t is None for _, t in lengths)
        return
    assert {t for k, t in lengths if k == "odml.short_conv_step"} == {
        t for k, t in lengths if k == "gated_delta_update"}
    for arg in {t for _, t in lengths}:
        seen, pending, leaves, ops = set(), [arg], set(), set()
        while pending:
            t = pending.pop()
            if t in seen:
                continue
            seen.add(t)
            if t in inputs:
                leaves.add(inputs[t])
            elif t in producers:
                name, deps = producers[t]
                print(" ", t, name, deps)
                ops.add(name)
                pending.extend(deps)
        print("  signature inputs", sorted(leaves))
        assert leaves == {"input_pos"} and {"GREATER", "LOGICAL_OR", "SUM"} <= ops


for source in map(Path, sys.argv[1:]):
    print(source)
    with source.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as raw:
        start = 0
        if raw[:8] == b"LITERTLM":
            start, = [r["begin"] for r in table(f) if r.get("model_type") == "tf_lite_prefill_decode"
                      and r["type"] == "TFLiteModel"]
        model = schema.Model.GetRootAs(raw, start)
        for i in range(model.SignatureDefsLength()):
            trace(model, model.SignatureDefs(i))
