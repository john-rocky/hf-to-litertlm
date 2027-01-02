"""Time the ways of writing reply attention on the GPU that will run the file."""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from itertools import zip_longest
from pathlib import Path
from statistics import median

from . import __version__, beside, choosing, interrupted, reading
from .check import _own_process, run_lines
from .choose_steps import FAST, OUTSIDE, benchmark_log, flush, program, read_json
from .errors import Refused, Unusable
from .own_folder import is_ours, mark
from .pack import digest_of
from .publish import exclusive_move

PREFIX = ".fast-attention-"
ALONE = 8  # so many first tokens of a reply must be the same
WAYS = "two_products", "one_operator", "rows"
TEXT = Path(__file__).with_name("attention_text.json").absolute()


def options(file):
    from . import contract, precision, rewrite
    from .container import Container

    box = Container(file)
    if any(s.model_type.startswith(("tf_lite_vision_", "tf_lite_audio_")) for s in box.sections):
        raise Refused("The text check cannot test pictures or sound.")
    if any("model_drafts" in s.items for s in box.sections):
        raise Refused("The file holds a draft model.")
    old = rewrite.opened(box, for_check=True)
    c = old.config
    if c.repeats == {1} or c.conv_layers or c.linear_heads or c.mamba_heads or c.sinks or c.latent or c.query_rank or c.window:
        raise Refused("This decoder is not suited to changing reply attention.")
    kinds = set()
    for op in old.decode.graph.operators:
        if op.kind == contract.PRODUCT:
            kinds.add("two_products")
        if op.kind == contract.ATTENTION:
            kinds.add("rows" if op.inputs[0].shape[-2] > 1 else "one_operator")
    current = kinds.pop() if len(kinds) == 1 else "original"
    rows = c.kv_heads > 1 and min(c.repeats) > 1
    ways = [name for name in WAYS if name != current and (name != "rows" or rows)]
    flags = [] if any(contract.opened(n) != n for n in old.lengths) else ["--prompt-lengths", ",".join(map(str, old.lengths))]
    prompt = rewrite.kinds(old.model, f"prefill_{max(old.lengths)}")
    if prompt[contract.PRODUCT]:
        flags += ["--form", "prompt:attention.two_products"]
    if precision.fact(old.section):
        flags += ["--form", "activations.fp32"]
    return current, ways, flags


def child(out, kind, *args):
    words = [*program(kind), kind, *args]
    env = os.environ | {"TMPDIR": str(out.parent)}
    if kind == "file":
        env["FAST_KEEP_PROMPTS"] = "1"
    step = {}
    with benchmark_log(kind, out, step) as log, _own_process(list(map(str, words)), cwd=FAST.parent, stdout=subprocess.DEVNULL, stderr=log, env=env) as process:
        step["exit"] = process.wait()
    code = step["exit"]  # the log can turn a success into a failure
    if code in OUTSIDE:
        raise KeyboardInterrupt
    data = read_json(out) if out.is_file() else {}
    if code or not data:
        raise Unusable(data.get("why_not") or f"{kind} stopped with exit {code}.")
    return data


def rewrite(old, path, threads, flags, row, digest):
    out = path.with_suffix(".json")
    report = child(out, "file", old, path, "--form", f"decode:attention.{row['way']}", *flags, "--no-test", "--threads", threads, "--json", out)
    same = report.get("same_weights", {})
    if (not report.get("changed") or report["graph_checks"].get("passed") is not True or same.get("same") is not True
            or same.get("centred_biases") or same.get("lifted") or report["form"]["decode"]["attention"] != row["way"]):
        raise Unusable(report.get("why_not") or "The rewrite did not prove the graph and weights.")
    row.update(sha256=digest_of(path), bytes=path.stat().st_size)
    output = report["output"]
    if report["input"]["sha256"] != digest or Path(output["path"]) != path or any(output[k] != row[k] for k in ("bytes", "sha256")):
        raise Unusable("The files differ from the rewrite report.")
    row["lost"] = report.get("stop_list", {}).get("lost", "")
    row.update({k: report[k] for k in ("form", "graph_checks", "same_weights", "reasons") if k in report})


def trial(folder, threads, *paths, final=False):
    series = "final" if final is True else final or paths[-1].stem
    runs = [[] for path in paths]
    for i in range(choosing.LAUNCHES):
        for side, path in enumerate(paths):
            out = folder / f"{series}-{i}-{side}.json"
            result = child(out, "benchmark", path, out, "gpu", threads)
            if not all(math.isfinite(result[k]) and result[k] > 0 for k in ("reply", "prompt")):
                raise Unusable("The GPU gave no usable rates.")
            runs[side].append(result)
    if len({(x["prompt_tokens"], x["reply_tokens"]) for group in runs for x in group}) != 1:
        raise Unusable("The GPU timed different token counts.")
    return runs


def rates(runs):
    return {k: median(x[k] for x in runs) for k in ("prompt", "reply")}


def faster(a, b):
    return min(x["reply"] for x in a) > max(x["reply"] for x in b)


def seconds(rates):
    return choosing.PROMPT / rates["prompt"] + choosing.REPLY / rates["reply"]


def gaps(a, b):
    unit = beside.UNIT
    values = [abs(round(x * unit) - round(y * unit)) for x, y in zip(a, b, strict=True)]
    n = len(values)
    good = not (beside.farther(max(values), 1, beside.HEAVY) or beside.farther(sum(values), n, beside.LOWER))
    return dict(largest=max(values) / unit, mean=sum(values) / (n * unit), passed=good)


def differs_at(x, y):
    """The first token of a reply that differs, or None. Where the runtime gives only text, its tokens were cut from the text again, so the letters decide."""
    if not all(isinstance(t, str) for t in (*x, *y)):
        return next((i for i, (a, b) in enumerate(zip_longest(x, y), 1) if a != b), None)
    a, b = "".join(x), "".join(y)
    same = len(os.path.commonprefix([a, b]))
    return None if a == b else next((i for i in range(1, len(x) + 1) if len("".join(x[:i])) > same), len(x) + 1)


def compare(old, new, row, room):
    pairs = beside.comparable(old, new)
    if not pairs or any(r["gpu"].get("software") for r in (old, new)):
        raise Unusable("No hardware GPU comparison.")
    row["gpu"] = old["gpu"]
    replies = {name: (x["reply"], y["reply"]) for name, (x, y) in pairs.items() if "reply" in x and "reply" in y}
    for name, (x, y) in replies.items():  # comparable gives NEW first
        differs = differs_at(x, y)
        if differs and row.get("lost") and all(isinstance(t, str) for t in (*x, *y)):
            after, before = "".join(x), "".join(y)
            if any(after == before + mark for mark in row["lost"]):
                continue  # the mark that the stop list of OLD cuts
        if differs and differs <= ALONE:  # a graph that loses its own tokens goes wrong at once; later, two words of nearly the same score can change places
            raise Unusable(f"The reply for {name} at {room} differs at token {differs}.")
        if differs:
            row.setdefault("reply_differs_at", {})[f"{name}@{room}"] = differs
    if not any(len(x) >= ALONE for x, _ in replies.values()):
        raise Unusable(f"not settled. No reply at {room} had {ALONE} tokens.")
    for name, (x, y) in pairs.items():
        n = len(x["scores"])
        score = row["scores"][f"{name}@{room}"] = dict(front=x["front"][0], tokens=n, **gaps(x["scores"], y["scores"]))
        missed = sorted(set(x["missed"] + y["missed"]))
        score["not_read"] = missed
        note = " (skipped " + ", ".join(missed) + ")" if missed else ""
        print(f"{row['way']} {name} at {room}  compared {n} tokens after {score['front']}{note}")
        if n < 2 or len(x.get("picks", [])) != n or x["picks"] != y.get("picks"):
            raise Unusable(f"Different or missing choices for {name} at {room}.")
        if any(isinstance(p, str) for p in x["picks"]):
            if not all(len(p.get("next", [])) == n for p in (x, y)):
                raise Unusable(f"not settled. Missing next scores for {name} at {room}.")
            score["next"] = gaps(x["next"], y["next"])
            if not score["next"]["passed"]:
                raise Unusable(f"Different next scores for {name} at {room}.")
        if not score["passed"]:
            raise Unusable(f"Different scores for {name} at {room}.")


def choose(old, folder, threads, report):
    current, ways, flags = options(old)
    base = dict(way=current, sha256=digest_of(old), bytes=old.stat().st_size)
    report.update(base=base["sha256"], ways=[base], changed=False, selected=current)
    pieces, rooms = read_json(TEXT), reading.attention_capacities(old)

    @cache
    def read(path, room):
        return reading.read(path, pieces, threads=threads, capacity=room, folder=folder)

    passed, overlaps = [], []
    for way in ways:
        path, row = folder / (way + ".litertlm"), dict(way=way)
        report["ways"].append(row)
        try:
            rewrite(old, path, threads, flags, row, base["sha256"])
            before, after = trial(folder, threads, old, path)
            base.update(rates(before))
            row.update(rates(after), reference=rates(before), launches=dict(careful=before, new=after))
            for item in (base, row):
                print(f"attention {item['way']}  {item['reply']:.1f} reply/s  {item['prompt']:.1f} prompt/s")
            if faster(before, after):
                raise Unusable("OLD was faster.")
            if not faster(after, before):
                overlaps.append((path, row))
                raise Unusable("Reply rates overlapped with OLD.")
            if seconds(row) > 1.03 * seconds(base):
                raise Unusable("The whole turn took over 3% longer.")
            row.update(checks={}, scores={}, capacities=[])
            for name, line in run_lines("fast.check", old, path, threads, "attention"):
                row["checks"][name] = line._asdict()
                if not line.passed:
                    raise Unusable(line.sentence)
            if "limits" not in row["checks"]:
                raise Unusable("The mask check did not finish.")
            if rooms != reading.attention_capacities(path):
                raise Unusable("The files have different capacities.")
            for room in rooms:
                original, other = read(old, room), read(path, room)
                if original["sha256"] != base["sha256"] or other["sha256"] != row["sha256"]:
                    raise Unusable("A model changed before scoring.")
                row["capacities"].append(room)
                compare(original, other, row, room)
            passed.append((path, row))
        except (Refused, Unusable, beside.Void, OSError, ValueError, KeyError) as error:
            if interrupted.asked(error):
                raise
            row["reason"] = str(error)
            print(f"{way}  {error}")
    if not passed:
        if overlaps:
            path, row = max(overlaps, key=lambda pair: pair[1]["reply"])
            a, b = trial(folder, threads, old, path, final=True)
            report["final"] = {current: a, row["way"]: b, "tie": not faster(a, b) and not faster(b, a)}
        report["why_not"] = "OLD was fastest." if all(r.get("reason") == "OLD was faster." for r in report["ways"][1:]) else "No other way qualified."
        print(f"{report['why_not']} Kept {current} in OLD. No new file was written.")
        return
    passed.sort(key=lambda pair: -pair[1]["reply"])
    path, winner = passed[0]
    if len(passed) > 1:
        other, second = passed[1]
        if not faster(winner["launches"]["new"], second["launches"]["new"]):
            before, a, b = trial(folder, threads, old, path, other, final=True)
            first_ok, second_ok = (faster(x, before) and seconds(rates(x)) <= 1.03 * seconds(rates(before)) for x in (a, b))
            tie = first_ok and second_ok and not faster(a, b) and not faster(b, a)
            report["final"] = {current: before, winner["way"]: a, second["way"]: b, "tie": tie}
            base.update(rates(before))
            if not (first_ok or second_ok):
                if len(passed) > 2:
                    path, winner = passed[2]
                    before, a = trial(folder, threads, old, path, final="retry")
                    report["final"]["retry"] = {current: before, winner["way"]: a}
                    base.update(rates(before))
                    first_ok = faster(a, before) and seconds(rates(a)) <= 1.03 * seconds(base)
                if not first_ok:
                    report["why_not"] = "No way beat OLD in the final rounds. Kept OLD."
                    print(report["why_not"])
                    return
            elif second_ok and (not first_ok or faster(b, a) or tie and (second["bytes"], second["way"]) < (winner["bytes"], winner["way"])):
                path, winner, a = other, second, b
            if tie:
                print("Reply rates still overlap. Taking the smaller file.")
            winner = dict(winner, **rates(a), reference=rates(before), launches=dict(careful=before, new=a))
    if digest_of(path) != winner["sha256"] or digest_of(old) != base["sha256"]:
        raise Unusable("A model changed during the comparison.")
    base.update(winner["reference"])
    report.update(winner, selected=winner["way"], changed=True, reason="Faster replies with matching scores.")
    return path


@contextmanager
def reporting(path):
    try:
        yield
    except (OSError, ValueError, Unusable) as error:
        raise Unusable(f"Could not write the report at {path} ({error}).") from None


def run(a):
    if a.old or a.cpu or a.work or a.kv_cache or a.think or a.first or a.kinds is not None or a.hours is not None or a.keep_all or a.forms:
        raise Unusable("Give --same-weights OLD NEW with only --threads or --json.")
    old, new = Path(a.model).absolute(), a.new.absolute()
    if old.suffix != ".litertlm" or not old.is_file() or new.suffix != ".litertlm":
        raise Unusable("Give an existing .litertlm file and a new .litertlm name.")
    try:
        for left in new.parent.glob(PREFIX + "*"):
            if not left.is_symlink() and left.is_dir():
                if (left / "result.json").is_file():
                    print(f"Check the report at {left / 'result.json'} before removing {left}.")
                    continue
                size = sum(p.lstat().st_size for p in left.rglob("*") if not p.is_symlink() and p.is_file())
                print(f"Remove {left} ({size:,} bytes) if its run has stopped.")
        if a.json and a.json.resolve() == new.resolve():
            raise Unusable("Give the report and the model different names.")
        for target in (new, a.json):
            if target and (os.path.lexists(target) or target.parent.stat().st_dev != new.parent.stat().st_dev):
                raise Unusable(f"Give an unused name on the same drive as NEW for {target}.")
        folder = Path(tempfile.mkdtemp(prefix=PREFIX, dir=new.parent))
        mine = mark(folder)
        pending = None
        try:
            report = dict(exit=0, backend="gpu", tool=__version__, runtime=version("litert-lm-api"))
            path, temp = choose(old, folder, a.threads, report), folder / "result.json"
            if path:
                report.update(file=str(new), output=dict(path=str(new), bytes=report["bytes"], sha256=report["sha256"]))
            if a.json:  # a full disk stops the command before the model has its name
                with reporting(a.json), temp.open("x", encoding="utf-8") as out:
                    json.dump(report, out, indent=1, allow_nan=False)
                    flush(out)
            if path:
                if a.json:
                    pending = path.stat()
                exclusive_move(path, new)
                print(f"Written   {new} with {report['selected']}." + ("" if a.json else " No JSON report was requested."))
            if a.json:
                with reporting(a.json):
                    exclusive_move(temp, a.json)
        finally:
            if pending and temp.exists() and new.exists() and os.path.samestat(pending, new.lstat()) and not os.path.lexists(a.json):
                print(f"{new} was written. Its report stays at {temp}.", file=sys.stderr)
            elif is_ours(folder, mine):
                shutil.rmtree(folder)
    except PackageNotFoundError:
        raise Unusable("Install the released runtime to time and test the files.") from None
    except OSError as error:
        raise Unusable(f"Could not finish the comparison ({error}).") from None
    return 0
