"""Compare section payloads after a whole-file hash difference."""
from collections import defaultdict
from itertools import zip_longest
import json
from pathlib import Path
import sys


def by_type(bundle):
    sections = defaultdict(list)
    for row in bundle["sections"]:
        sections[row["type"]].append((row["bytes"], row["sha256"]))
    return sections


def compare(report, published, rebuilt):
    left, right = by_type(report[published]), by_type(report[rebuilt])
    changed = set()
    for kind in sorted(left.keys() | right.keys()):
        for index, (expected, actual) in enumerate(zip_longest(left[kind], right[kind]), 1):
            if expected == actual:
                print(f"SAME {kind} [{index}]", *actual)
            else:
                print(f"DIFF {kind} [{index}] published={expected} rebuilt={actual}")
                changed.add(kind)
    if not changed:
        print("All section payloads match. The whole-file difference is outside the section payloads.")
    return int(bool(changed & {"TFLiteModel", "TFLiteWeights"}))


if __name__ == "__main__":
    report, published, rebuilt = sys.argv[1:]
    sys.exit(compare(json.loads(Path(report).read_text()), published, rebuilt))
