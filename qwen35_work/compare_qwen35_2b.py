"""Compare the published and rebuilt sections. Diagnose graph differences with a channels-first control."""
import json
import mmap
from pathlib import Path
import subprocess
import sys

from ai_edge_litert import schema_py_generated as schema


def graph_info(path, section):
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        graph = schema.Model.GetRootAsModel(data, section["begin"])
        buffers = [graph.ExternalBuffers(i) for i in range(graph.ExternalBuffersLength())]
        layout = [(b.Id(), b.Group(), b.Offset(), b.Length(), b.Packing()) for b in buffers]
        return graph.SubgraphsLength(), layout


def diagnose(ref, result, control, a, b):
    tools = Path(__file__).resolve().parents[1] / "tools/tfl_compare"
    index = str(a["index"])

    def run(tool, left, right, report, *args, expected=0):
        cmd = [sys.executable, "-I", str(tools / tool), left, right, index, report, *args]
        status = subprocess.run(cmd).returncode
        if status != expected:
            raise SystemExit(f"{tool} on {left} and {right} exited {status}, expected {expected}")
        return json.loads(Path(report).read_text())

    run("tfl_diff.py", ref, result, "diff.json")
    run("tfl_swapcheck.py", ref, result, "swap.json")
    count, layout = graph_info(ref, a)
    if graph_info(result, b) != (count, layout):
        raise SystemExit("Subgraph count or external buffer layout differs")
    # Include every decomposition. The pre-rewrite graph must differ.
    pair = run("tfl_struct.py", ref, result, "struct.json", str(count))
    negative = run("tfl_struct.py", control, result, "control.json", str(count), expected=1)
    if pair["structurally_equal"] is not True or negative["structurally_equal"] is not False:
        raise SystemExit("Structural comparison or control failed")


def main(table, control):
    ref, result = json.loads(Path(table).read_text()).values()
    changed = []
    for a, b in zip(ref["sections"], result["sections"], strict=True):
        same = all(a[k] == b[k] for k in ("type", "bytes", "sha256"))
        print("SAME" if same else "DIFF", a["index"], a["type"], a["bytes"], a["sha256"],
              b["type"], b["bytes"], b["sha256"], flush=True)
        if not same:
            changed.append((a, b))
        if a.get("prefer_activation_type") != b.get("prefer_activation_type"):
            raise SystemExit("Activation declaration differs")
    if changed:
        graph, = [(a, b) for a, b in zip(ref["sections"], result["sections"], strict=True)
                  if a["type"] == b["type"] == "TFLiteModel"]
        diagnose(ref["path"], result["path"], control, *graph)
        if changed != [graph]:
            raise SystemExit("A section other than the graph differs")
        print("TFLiteModel differs in bytes. Structural comparison and must-differ control passed.")
    else:
        print("SAME for every section")


if __name__ == "__main__":
    main(*sys.argv[1:])
