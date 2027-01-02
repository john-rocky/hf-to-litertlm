"""Small children for test_choosing. Each writes only its own output."""
import hashlib
import json
import os
import shlex
import sys
import time
from datetime import date
from pathlib import Path

kind, *words = sys.argv[1:]
root = Path(os.environ["CHOOSE_TEST"])
case = (root / "case").read_text()
out = Path(words[words.index("--json") + 1] if "--json" in words else words[{"pieces": 0, "ask": 1, "read": 2, "benchmark": 1, "original": 2}[kind]])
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
if case.startswith("pair"):
    import atexit

    if case == "pair timeout" and key == "ask-row-1" and "--against" in words:
        time.sleep(60)

    def event(what):
        with (root / "events").open("a") as stream:
            print(what, key, file=stream)

    event("start")
    atexit.register(event, "end")
    paired = os.environ.get("FAST_CHOICE_STEP")
    if paired:
        assert paired == key and kind in ("ask", "read")
        form = "down" if case == "pair lost" and key.endswith("-long") else "row"
        other = key.replace("careful", form) if "careful" in key else key.replace(form, "careful")
        (root / key).touch()
        deadline = time.monotonic() + 5
        while not (root / other).exists():
            assert time.monotonic() < deadline
            time.sleep(.01)
        if kind == "ask":
            side, reader, writer = os.environ["FAST_ASK_PAIR"].split()
            os.write(int(writer), b"x")
            assert os.read(int(reader), 1) == b"x"
            assert (side == "careful") == ("careful" in key)
        if kind == "ask" and case in ("pair cut", "pair cut " + key):
            Path(str(out) + ".part").write_text(json.dumps({"saved": key}))
            (root / (key + ".saved")).touch()
            time.sleep(60)
        if kind == "ask" and case == "pair timeout":
            time.sleep(60)
        if case == "pair retry" and key == "ask-row-1":
            sys.exit(4)
        if case == "pair fail" and key == "ask-row-1":
            time.sleep(60)
    if kind == "ask" and case == "pair resume" and key.endswith("-1"):
        part = Path(str(out) + ".part")
        assert json.loads(part.read_text()) == {"saved": key}
        part.unlink()
    if case == "pair fail" and key == "ask-careful-1":
        sys.exit(4)
    if case == "pair lost":
        case = "lost"

if case == "grandchild" and kind == "ask":
    import subprocess
    worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    (root / "grandchild").write_text(str(worker.pid))
    os._exit(4)
code, report = 0, {"ok": True}
if key == "ask-eight-1" and case == "eight ask" or key == "ask-eight-long" and case == "eight late":
    sys.exit(4)
if case == "missing " + kind:
    sys.exit(2)
if case == "crash" or case == "once" and len((root / "log").read_text().splitlines()) == 1:
    sys.exit(4)
if kind == "model":
    if key == "eight":
        if case == "eight write":
            sys.exit(4)
        if case == "eight gpu":
            case = "no gpu"
    if case == "download" and key == "careful":
        (root / "model" / "model.safetensors").write_bytes((root / "fixture").read_bytes())
    path = Path(words[1])
    if case == "template":
        assert Path(words[words.index("--template") + 1]).read_text() == "test"
        assert not words[words.index("--template") + 1].startswith("-")
    if case == "measure":
        report.update(seconds=10, seconds_by_part={"graph": 3}, peak_memory_bytes=200, peak_memory_by_part={"graph": 100}, process_peaks_bytes=[200])
    if key == "row" and case == "resource":
        report = {"form_refused": False, "why_not": "could not write the file"}
        code = 2
    elif key == "row" and case in ("refused", "unsupported"):
        code = 3 if case == "refused" else 2
        report = {"why_not": "unsupported form"}
    else:
        report["test"] = {"passed": True, "checks": [{"name": "opens", "passed": True, "opened": {"no gpu": False, "not asked": None, "software": None, "too large": None}.get(case, True),
                                                  "seconds": 0 if case == "too large" else 2.5,
                                                  "software": case == "software",
                                                  "sentence": "unsupported operators"}]}
        if case == "weak":
            report["test"]["checks"][0]["opened"] = False
            report["test"]["checks"].append({"name": "sums", "passed": True, "status": "inconclusive"})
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
        if case == "no memory":
            path, code = path.with_suffix(".unchecked.litertlm"), 1
            retry = f"uv run fast.py test {shlex.quote(words[0])} {shlex.quote(str(path))}"
            report["why_not"] = f"To finish the runtime checks on a larger computer, run {retry}"
            report["test"] = {"passed": False, "finished": False, "verdict": report["why_not"], "checks": [
                {"name": "agreement", "passed": False, "finished": False, "available_bytes": 1, "runtime_bytes": 9, "retry": retry, "sentence": f"run {retry}"}]}
        size = 100 if key.startswith("careful") or case in ("speed", "faster", "noise") and key == "row" else 99 if case == "a little smaller" else 95
        path.write_bytes(key.encode().ljust(size, b"."))
        report["output"] = {"path": str(path), "bytes": size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
elif kind == "original":
    report = dict(word="BELOW", reference_repeated=6, new_repeated=16, questions=40, p=.004, template=words[5] if len(words) > 5 else None)
elif kind == "benchmark":
    if case == "stop timing" and key == "time-row-1-row":
        sys.exit(130)
    if case == "late" and key == "time-down-1-careful":
        sys.exit(4)
    if case == "bad " + key:
        sys.exit(4)
    report = {"prompt": 500, "reply": 100}
    if case == "pairs":
        if key == "time-fit-3-fit":
            report.update(reply=300)  # fit has the highest mean but a lower median
        elif key.startswith("time-down-"):
            report.update(reply=150 if key.endswith("-careful") else 140, prompt=600)
        elif key.endswith("-row"):
            report.update(reply=101, prompt=510)
    if case == "slow turn" and key.endswith("-row"):
        report.update(prompt=50, reply=101)
    if case in ("faster", "noise") and key.endswith("-row"):
        report["reply"] = 100 if case == "noise" and "-3-" in key else 120
    if case in ("slow reply", "slow prompt") and key.endswith("-row"):
        report[case[5:]] *= 0.9
elif key == "ask-careful-1" and case in ("early careful", "eight late") and "--against" in words:
    assert Path(words[words.index("--against") + 1]).parent.name.startswith("ask-eight-1-")
    out.write_text('{"ok": true}\n{"stopped": 40, "of": 2000, "why": "NEW lost 15 answers of the reference in the set problems, and won 4."}\n')
    sys.exit(0)
elif kind == "ask" and case == "joint":
    part = Path(str(out) + ".part")
    if key in ("ask-row-1", "ask-careful-1") and not part.exists():
        assert os.environ.get("FAST_ASK_PAIR")
        out.write_text('{"ok": true}\n{"stopped": 40, "of": 80, "why": "NEW lost 6 answers of the reference in the set problems"}\n')
        sys.exit(0)
    if key == "ask-careful-1":
        assert json.loads(part.read_text().splitlines()[-1])["stopped"] == 40
        part.unlink()
elif kind == "ask" and case == "pinned day":
    assert os.environ["FAST_ASK_DAY"] == "2000-01-01"
    report = {"dated": True, "day": os.environ["FAST_ASK_DAY"]}
elif kind == "ask" and case == "early" and key == "ask-row-1":
    assert Path(words[words.index("--against") + 1]).parent.name.startswith("ask-careful-1-")
    out.write_text('{"ok": true}\n{"stopped": 40, "of": 2000, "why": "NEW lost 6 answers of the reference in the set sums"}\n')
    sys.exit(0)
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
        if key == "questions-row-1" and case in ("lost", "late") or case == "none" and key in ("questions-row-1", "questions-down-1", "questions-fit-1"):
            word = "BELOW"
        report["sets"] = {"sums": {"questions": 1000, "new_right": 998, "reference_right": 997,
                                   "new_cut": 1, "reference_cut": 0, "new_broken": 0, "reference_broken": 1}}
        if key == "questions-row-1" and case == "pooled":
            report["sets"]["sums"].update(only_reference_right=5, only_new_right=0, new_right=992)
            report["sets"]["only"] = report["sets"]["sums"].copy()
        if (root / "forms").is_dir():
            report["sets"]["only"] = report["sets"]["sums"].copy()
        if key == "questions-row-1" and case.startswith("errors"):
            report["sets"]["sums"].update(errors={"NEW": int(case.split()[1]), "REFERENCE": 0})
    if key.endswith("-long"):
        lost = case == "long lost" and key == "questions-row-long"
        word = "BELOW" if lost else "CLEAR"
        report["sets"]["long"] = dict(questions=40, word=word, why="NEW repeated itself on more long replies." if lost else "",
                                      reference_repeated=6, new_repeated=16 if lost else 5, reference_ended=32, new_ended=30,
                                      reference_limit=8, new_limit=10, only_reference_repeated=1, only_new_repeated=11 if lost else 0, p=.004 if lost else 1.)
    if (root / "scores").exists() and key.startswith("questions-"):
        scores = json.loads((root / "scores").read_text())
        if saved := scores.get(key):
            report, word = saved, saved["word"]
        if key == "questions-careful-long" and "questions-careful-1" in scores:
            report["sets"].update(scores["questions-careful-1"]["sets"])
        if key == "questions-careful-1" and "questions-careful-long" in scores:
            report["sets"]["sums"].update(new_right=997, new_cut=0, new_broken=1)
    code = {"CLEAR": 0, "OPEN": 3, "BELOW": 1, "LOST": 1, "VOID": 2}[word]
    report["word"] = word
if key == "ask-careful-2" and case == "none":
    if os.environ.get("FAST_ASK_CANDIDATE") != "1":
        sys.exit(2)
    out.write_text('{"ok": true}\n{"stopped": 21, "of": 2000, "why": "The runtime failed on 21 of 21 replies"}\n')
    sys.exit(0)
if (root / "switch").exists() and key == (root / "switch").read_text():
    if kind == "benchmark":
        print("Selected adapter: Laptop, arch=test, adapterType=GPU", file=sys.stderr)
    else:
        report["gpu"] = {"name": "Laptop", "software": False}
if case == "switch":
    if kind == "ask":
        card = "B" if "ask-down-1" in (root / "log").read_text() else "A"
        report.update(gpu={"name": card, "software": False}, dated=True, day=os.environ["FAST_ASK_DAY"])
    if key in ("questions-down-1", "questions-down-long"):
        report["sets"]["sums"]["reference_right"] = 999
if kind == "ask" and case in ("folder", "none", "faster", "a little smaller"):
    report["gpu"] = {"name": "Server GPU", "software": False}
if case == "software " + kind:
    report["gpu"] = {"name": "llvmpipe", "software": True}
if kind == "compare" and key.startswith("text-") and case == "folder":
    report["coverage"] = {"pieces": 42}
report["exit"] = code
out.write_text(json.dumps(report))
sys.exit(code)
