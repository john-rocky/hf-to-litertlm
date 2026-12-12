"""Compare all eight raw continuations on fresh and shared CPU engines in both orders."""
import argparse
import json
import sys
from pathlib import Path

from litert_lm import Backend, Engine

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from verify_continuation import NEW_TOKENS, OPENINGS, generate


def check(bundle):
    def engine():
        return Engine(str(bundle), backend=Backend.CPU(thread_count=4), cache_dir=":nocache", enable_benchmark=True)

    def run(model, opening):
        return generate(model, opening, NEW_TOKENS)

    results = {}
    for order, prompts in (("forward", OPENINGS), ("reverse", tuple(reversed(OPENINGS)))):
        fresh = {}
        for opening in prompts:
            with engine() as model:
                fresh[opening] = run(model, opening)
        with engine() as model:
            reused = {opening: run(model, opening) for opening in prompts}
        results[order] = dict(fresh=fresh, reused=reused)
    baseline = results["forward"]["fresh"]
    matches = {order: {kind: sum(rows[p] == baseline[p] for p in OPENINGS)
                       for kind, rows in cases.items()} for order, cases in results.items()}
    return dict(matches=matches, passed=all(n == len(OPENINGS) for m in matches.values() for n in m.values()),
                runs=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--json", required=True, type=Path)
    args = parser.parse_args()
    result = check(args.bundle)
    args.json.write_text(json.dumps(result, indent=2) + "\n")
    print(result["matches"])
    sys.exit(0 if result["passed"] else 1)
