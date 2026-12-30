"""Make a local, sparse test file from a section manifest. Missing codes are zero."""
import argparse
import json
import shutil
import struct
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fast import pack
from fast.container import MAGIC, Container
from fast.errors import Refused, Unusable
from fast.old_graph import Model, constant
from fast.stored import BLOCKWISE


def build(manifest, target, *, decoder_only=False):
    manifest = Path(manifest)
    info = json.loads(manifest.read_text())
    pieces = {}
    parts = info["sections"]
    if decoder_only:
        parts = [s for s in parts if not s["notes"].get("model_type", "").endswith(("_audio_encoder_hw", "_vision_encoder"))]
    for part in parts:
        if part["kept"]:
            piece = manifest.with_suffix(f".{part['number']}.{part['kind']}")
            if piece.stat().st_size != part["kept"]:
                raise ValueError(f"Wrong length for section {part['number']}.")
            pieces[part["number"]] = piece
    sections = []
    with open(target, "xb") as out:
        for part in parts:
            kind, start = part["kind"], part["begin"]
            end = start + part["size"]
            if not 0 <= part["kept"] <= part["size"]:
                raise ValueError("Invalid section length.")
            notes = part["notes"].copy()
            if part["kept"] < part["size"]:
                notes.pop("sha256", None)
            sections.append((kind, notes, start, end))
            if part["kept"]:
                piece = pieces[part["number"]]
                out.seek(start)
                with piece.open("rb") as source:
                    shutil.copyfileobj(source, out, 1 << 20)
                if out.tell() != start + part["kept"]:
                    raise ValueError(f"Wrong length for section {part['number']}.")
        out.truncate(max(s[3] for s in sections))
        header = pack.head(info["system"], sections)
        page = min(s[2] for s in sections)
        out.seek(0)
        out.write(MAGIC + struct.pack("<4IQ", *pack.VERSION, 0, page) + header)
        if out.tell() > page:
            raise ValueError("Header too long.")
    return Container(target)


def missing_constants(manifest, container):
    """Report when the holes include more than matrix codes. Inspect the main decode graph."""
    sections = json.loads(Path(manifest).read_text())["sections"]
    holes = [(s["begin"] + s["kept"], s["begin"] + s["size"]) for s in sections if s["kept"] < s["size"]]
    result = Counter()
    for part in container.sections:
        if part.kind != "TFLiteModel" or not part.model_type.endswith("prefill_decode"):
            continue

        def outside(group):
            return container.weights_of(group.partition(":")[2].lower() or part.model_type)

        graph = Model(container.source, part.begin, outside).signature("decode").graph
        scales = {q.table(5).number(0) for t in graph.tensors if (q := t.quantization) and q.number(4, "B") == BLOCKWISE}
        for t in graph.tensors:
            if not constant(graph, t) or (t.type in ("INT2", "INT4", "INT8") and len(t.shape) >= 2):
                continue
            at, size, _ = t.place
            if any(at < end and start < at + size for start, end in holes):
                result["scale table" if t.index in scales else t.type] += 1
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--decoder-only", action="store_true", help="Omit separate vision and audio encoders for a decoder test.")
    parser.add_argument("--prove", action="store_true", help="Run the file planner without writing a second file.")
    args = parser.parse_args()
    try:
        made = build(args.manifest, args.target, decoder_only=args.decoder_only)
        made.check_hashes()
    except (OSError, ValueError, Refused, Unusable) as why:
        parser.error(str(why))
    if missing := missing_constants(args.manifest, made):
        print("Warning: zero-filled decode constants beyond the retained data", dict(missing), file=sys.stderr)
    if args.prove:
        from fast.plans import plan_for

        try:
            plan = plan_for(args.target)
        except (Refused, Unusable) as why:
            parser.exit(3, f"{why}\n")
        print(plan.report()["rewrite"])
        if hasattr(plan, "proved_new"):
            print("Largest differences", plan.proved_old, plan.proved_new)
