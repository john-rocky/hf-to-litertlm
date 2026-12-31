"""Small children for test_choosing. Each writes only its own output."""
import hashlib
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

kind, *words = sys.argv[1:]
root = Path(os.environ["CHOOSE_TEST"])
case = (root / "case").read_text()
out = Path(words[words.index("--json") + 1] if "--json" in words else words[{"pieces": 0, "ask": 1, "read": 2, "benchmark": 1}[kind]])
key = out.parent.name.rsplit("-", 1)[0]
if os.environ.get("CHOOSE_STOP"):
    unfinished = Path(str(out) + ".part") if kind == "ask" else out
    unfinished.write_text('{"incomplete":true}')
    (out.parent / "running").touch()
    time.sleep(60)
if kind == "ask" and (root / "resuming").exists():
    assert Path(str(out) + ".part").read_text() == '{"incomplete":true}'
with (root / "log").open("a") as stream:
    print(key, file=stream)
code, report = 0, {"ok": True}
if case == "crash" or case == "once" and len((root / "log").read_text().splitlines()) == 1:
    sys.exit(4)
if kind == "model":
    if case == "download" and key == "careful":
        (root / "model" / "model.safetensors").write_bytes((root / "fixture").read_bytes())
    path = Path(words[1])
    if key == "row" and case == "resource":
        report = {"form_refused": False, "why_not": "could not write the file"}
        code = 2
    elif key == "row" and case in ("refused", "unsupported"):
        code = 3 if case == "refused" else 2
        report = {"why_not": "unsupported form"}
    else:
        report["test"] = {"passed": True, "checks": [{"name": "opens", "passed": True, "opened": {"no gpu": False, "not asked": None}.get(case, True),
                                                  "sentence": "unsupported operators"}]}
        if key == "row" and case == "checks":
            path = path.with_suffix(".failed.litertlm")
            code = 1
        if case.startswith("plain") and key == "careful" or case == "plain again" and key == "careful-text":
            path = path.with_suffix(".failed.litertlm")
            code = 1
            report["test"] = {"passed": False, "checks": [
                {"name": "texts", "passed": None, "sentence": "not run"},
                {"name": "weights", "passed": case != "plain weights", "sentence": "weights"},
                {"name": "sums", "passed": False, "sentence": f"{key} lost 28 sums"}]}
        size = 100 if key.startswith("careful") or case in ("speed", "faster", "noise") and key == "row" else 95
        path.write_bytes(key.encode().ljust(size, b"."))
        report["output"] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
elif kind == "benchmark":
    if case == "stop timing" and key == "time-row-1-row":
        sys.exit(130)
    if case == "bad " + key:
        sys.exit(4)
    report = {"prompt": 500, "reply": 100}
    if case in ("faster", "noise") and key.endswith("-row"):
        report["reply"] = 100 if case == "noise" and "-3-" in key else 120
elif kind == "ask" and (root / "day").exists():
    day = (root / "day").read_text()
    report = {"dated": case != "undated", "day": date.today().isoformat() if day == "today" else day}
    part = Path(str(out) + ".part")
    if day != "today" and key == ("ask-row-2" if case == "open" else "ask-row-1"):
        part.write_text(json.dumps(report) + "\n")
        sys.exit(130)
    if report["dated"] and part.exists():
        sys.exit(2)
elif kind == "compare":
    if key.startswith("questions-") and (root / "day").exists() and case != "undated":
        days = {json.loads(Path(p).read_text())["day"] for p in words[:words.index("--json")]}
        assert len(days) == 1
    word = "CLEAR"
    if key == "text-row-1" and case in ("text", "more", "void"):
        word = {"text": "LOST", "more": "OPEN", "void": "VOID"}[case]
        if word == "OPEN":
            report["next_set"] = 2
    if key.startswith("questions-"):
        if key == "questions-row-1" and case in ("open", "twice"):
            word = "OPEN"
            report["next_sets"] = ["sums2", "only2"]
        if key == "questions-row-2" and case == "twice":
            word = "OPEN"
        if key == "questions-row-1" and case == "lost" or case == "none":
            word = "BELOW"
        report["sets"] = {"sums": {"questions": 1000, "new_right": 998, "reference_right": 997,
                                   "new_cut": 1, "reference_cut": 0, "new_broken": 0, "reference_broken": 1}}
    code = {"CLEAR": 0, "OPEN": 3, "BELOW": 1, "LOST": 1, "VOID": 2}[word]
    report["word"] = word
report["exit"] = code
out.write_text(json.dumps(report))
sys.exit(code)
