"""positions.py FILE.litertlm...: what each signature derives from input_pos, op by op.

A GPU runs these files with 16-bit activations, and a 16-bit float cannot tell neighbouring whole numbers above 2,048 apart.
So a position may enter a composite, or be the index of a table or of a cache write, but must never become a float in the
graph itself. audit.py refuses a file where it does."""
import collections
import sys

INDEX = {"EMBEDDING_LOOKUP": (0,), "GATHER": (1,), "GATHER_ND": (1,), "DYNAMIC_UPDATE_SLICE": (2,)}  # inputs that are indices


def trace(g, key):
    """({what: count}, [faults]) of one signature of an lmfile.Graph."""
    from ai_edge_litert import schema_py_generated as tfl
    from lmfile import OPS, TYPES, _union
    sig = g.sigs[key]
    sub = g.m.Subgraphs(sig.SubgraphIndex())
    seen = {sig.Inputs(i).TensorIndex() for i in range(sig.InputsLength()) if sig.Inputs(i).Name() == b"input_pos"}
    assert len(seen) == 1, (key, "no input_pos")
    found, faults = collections.Counter(), []
    for i in range(sub.OperatorsLength()):  # operators stand in the order they run
        op = sub.Operators(i)
        at = [j for j in range(op.InputsLength()) if op.Inputs(j) in seen]
        if not at:
            continue
        code = g.m.OperatorCodes(op.OpcodeIndex())
        name = OPS[max(code.BuiltinCode(), code.DeprecatedBuiltinCode())]
        if name == "STABLEHLO_COMPOSITE":
            found["into " + _union(op.BuiltinOptions2(), tfl.StableHLOCompositeOptions).Name().decode()] += 1
            continue
        if set(at) <= set(INDEX.get(name, ())):
            found[f"index of {name}, table {TYPES[sub.Tensors(op.Inputs(1 if name == 'EMBEDDING_LOOKUP' else 0)).Type()]}"] += 1
            continue
        for j in range(op.OutputsLength()):
            t = sub.Tensors(op.Outputs(j))
            seen.add(op.Outputs(j))
            kind = TYPES[t.Type()]
            found[f"{name} to {kind}"] += 1
            if "FLOAT" in kind or name in ("SIN", "COS"):
                faults.append(f"{name} to {kind} {t.ShapeAsNumpy().tolist()} {t.Name().decode()[-90:]}")
    return dict(found), faults


if __name__ == "__main__":
    from lmfile import LmFile
    bad = 0
    for path in sys.argv[1:]:
        graph = LmFile(path).graph()
        for k in graph.sigs:
            what, wrong = trace(graph, k)
            bad += len(wrong)
            print(path.rsplit("/", 1)[-1], k, what, "FAULTS" if wrong else "clean", wrong[:3])
    sys.exit(bool(bad))
