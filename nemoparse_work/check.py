"""Greedy document checks against the pinned NVIDIA CPU outputs."""
import json
from pathlib import Path
import sys

from PIL import Image

from .run import document


def iou(a, b):
    def area(x):
        return max(0, x[2] - x[0]) * max(0, x[3] - x[1])

    intersection = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    union = area(a) + area(b) - intersection
    return intersection / union if union > 0 else 0.0


def score(expected, actual):
    from docling_v2_work.compare import edit_distance

    ref, hyp = expected["blocks"], actual["blocks"]
    # Keep line breaks and case. Horizontal whitespace matters for CER, but a
    # missing space within a line does not imply a change in reading order.
    def lines(text):
        return ["".join(line.split()) for line in text.splitlines()]


    # Box pairs are evaluated in generated order. Missing/extra boxes score zero.
    same_classes = [x["label"] for x in ref] == [x["label"] for x in hyp]
    n = max(len(ref), len(hyp), 1)
    overlap = sum(iou(a["box"], b["box"]) for a, b in zip(ref, hyp) if a["label"] == b["label"])
    cer = edit_distance(expected["text"], actual["text"]) / max(len(expected["text"]), 1)
    return dict(cer=cer, classes=same_classes, line_order=lines(expected["text"]) == lines(actual["text"]),
                box_iou=overlap / n, exact_ids=expected["ids"] == actual["ids"], eos=actual["eos"])


def check(folder):
    here = Path(__file__).resolve().parent
    references = json.loads((here / "reference.json").read_text())
    results = {}
    for name, ref in references.items():
        with Image.open(here.parent / "docling_v2_work" / "fixtures" / (name + ".png")) as image:
            actual = document(folder, image)
        metrics = score(ref, actual)
        results[name] = dict(metrics=metrics, output=actual)
        print(name, metrics, flush=True)
    (folder / "comparison.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    return all(m["eos"] and m["classes"] and m["line_order"]
               and m["cer"] <= 0.05 and m["box_iou"] >= 0.9
               for m in (x["metrics"] for x in results.values()))


if __name__ == "__main__":
    sys.exit(0 if check(Path(sys.argv[1])) else 1)
