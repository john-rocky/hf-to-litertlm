"""Read each test case in a fresh CPU process and score the available references."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK))
from score_xocr import instrument

ERROR = re.compile(r"Invalid|\b(?:ERROR|FATAL|INTERNAL|INVALID_ARGUMENT)\b|^E\d{4}|^E\s|Traceback|Validation error|Shape mismatch",
                   re.MULTILINE)


def request(model, dataset, name, logs):
    command = [sys.executable, "-I", WORK / "rt_xocr.py", "one", model, "--set", dataset,
               "--label", "rebuilt", "--backend", "cpu", "--vision-backend", "cpu",
               "--threads", "4", "--top-k", "1", "--mode", "p1344x768", "--name", name]
    result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True)
    for ext, data in (("stdout", result.stdout), ("stderr", result.stderr)):
        (logs / f"{name}.{ext}").write_bytes(data)
    rows = [json.loads(line[8:]) for line in result.stdout.splitlines() if line.startswith(b"ROWJSON ")]
    if result.returncode or len(rows) != 1 or ERROR.search(result.stderr.decode(errors="replace")):
        raise SystemExit(f"{name} failed (exit {result.returncode}), see {logs}/{name}.*")
    row, = rows
    if row["name"] != name or row["error"] or row["bench"].get("error") or not row["text"]:
        raise SystemExit(f"Bad response in {logs}/{name}.stdout")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    cases = json.loads(args.dataset.read_text())["cases"]
    if len(cases) != 18 or len({c["name"] for c in cases}) != 18:
        raise SystemExit("Expected 18 distinct cases")
    logs = args.out / "logs"
    logs.mkdir(parents=True)
    with (args.out / "answers.jsonl").open("x") as output:
        for case in cases:
            name = case["name"]
            row = request(args.model, args.dataset, name, logs)
            score = instrument(case, row)
            print(json.dumps(dict(row, **score), ensure_ascii=False), file=output, flush=True)
            print(name, len(row["text"]), "characters", row["stop"], score.get("truth", "no reference"), flush=True)


if __name__ == "__main__":
    main()
