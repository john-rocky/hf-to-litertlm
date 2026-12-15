"""Eight-page greedy CPU comparison. Keep OCR, geometry and scene tokens separate."""
import hashlib
import json
from pathlib import Path
import sys

from PIL import Image

from .run import Mirage, iou


def score(reference, actual):
    from unlimitedocr2_work.lev_fast import lev_fast

    ref, hyp = reference["lines"], actual["lines"]
    expected, predicted = [[x["string"] for x in lines] for lines in (ref, hyp)]
    a, b = "\n".join(expected), "\n".join(predicted)
    # Pair by overlap alone, largest first. Penalize extra and missing boxes.
    pairs = sorted(((iou(x["box"], y["box"]), i, j) for i, x in enumerate(ref)
                    for j, y in enumerate(hyp)), reverse=True)
    left, right = set(), set()
    overlap = 0.
    for value, i, j in pairs:
        if i not in left and j not in right:
            left.add(i)
            right.add(j)
            overlap += value
    count = max(len(ref), len(hyp))
    return dict(exact=expected == predicted, cer=lev_fast(a, b) / max(1, len(a)),
                box_iou=overlap / count if count else 1., boxes=len(hyp), reference_boxes=len(ref),
                exact_ids=reference["ids"] == actual["ids"], eos=actual["eos"])


def check(folder):
    here = Path(__file__).resolve().parent
    refs = json.loads((here / "reference.json").read_text())
    if len(refs) != 8:
        raise ValueError("Expected eight Mirage references")
    model = Mirage(folder)
    results = {}
    for name, ref in refs.items():
        path = here / "fixtures" / (name + ".png")
        if not path.exists():
            path = here.parent / "docling_v2_work" / "fixtures" / path.name
        if hashlib.sha256(path.read_bytes()).hexdigest() != ref["sha256"]:
            raise ValueError(f"Fixture changed: {name}")
        with Image.open(path) as image:
            output = model.page(image)
        metrics = score(ref, output)
        results[name] = dict(metrics=metrics, output=output)
        print(name, metrics, flush=True)
    (folder / "comparison.json").write_text(json.dumps(results, ensure_ascii=False, indent=1) + "\n")
    return all(m["exact"] and m["box_iou"] >= .99 and m["exact_ids"] and m["eos"]
               for m in (x["metrics"] for x in results.values()))


if __name__ == "__main__":
    sys.exit(0 if check(Path(sys.argv[1])) else 1)
