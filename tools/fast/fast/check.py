"""The command `test`: is the new file as good as the old one, and would the test notice if it were not?

weights   every matrix of the old file is in the new one, with its scales, in the same layer
pictures  for a model that reads pictures: the operators that place a picture among the tokens are those of the old file
kernels   a GPU can open the operators of the new file, and what they tell it is what they compute on a CPU
logits    both files compute the same on a CPU, with every prompt graph and in every part of the cache
control   a copy of the new graph with one wrong scale is refused by the line above
limits    no score of an attention is so low that a kernel of a GPU takes it for a hidden one
answers   the released runtime opens the new file and answers with it; with --gpu it also takes the kernels for a GPU

A new file that is the old one but for an edit in place gets other lines, see check_pair.py.

The file is refused at the first line that fails, and that line says what to do now. Exit code: 0 passed, 1 refused, or not finished because
the machine stopped a run, 2 a file can not be used, 3 not a model for this test, 4 a fault of the test itself.

What still gets through: a fault that the old file has too, a difference below one ten-thousandth of the largest score, and anything
that a GPU does otherwise than its operators are defined, until --gpu has run on the kind of GPU that the file is for. Nothing here
measures speed or memory, and only single tokens are compared far back in a long cache, not whole answers."""
import argparse
import functools
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

PASSED, FAILED, UNUSABLE, UNSUPPORTED = 0, 1, 2, 3
NEEDS = {"ai_edge_litert": "ai-edge-litert", "jinja2": "jinja2", "litert_lm": "litert-lm"}
NOT_ASKED = "Not every position was asked: one wrong row in a table of the rotation (cosine and sine) can pass here. `file` reads every row of what it writes."


def add_test_command(parsers):
    """Adds `test` to the commands of fast.py. `run(arguments)` returns the exit code."""
    p = parsers.add_parser("test", help="compare a new file with the old one", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("old", type=Path, metavar="OLD")
    p.add_argument("new", type=Path, metavar="NEW")
    p.add_argument("--gpu", action="store_true", help="let the GPU of this machine answer as well; without one the runtime may take a software driver, which is slow, and the test says so")
    p.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1), help="default here: %(default)s")
    p.add_argument("--json", action="store_true", help="print a report for programs")
    p.set_defaults(run=_run)


def _run(arguments):
    from .next_steps import after_a_test

    a = arguments
    report = test_report(a.old, a.new, a.gpu, a.threads, tell=(lambda line: None) if a.json else functools.partial(print, flush=True))
    if a.json:
        print(json.dumps(report, indent=1))
    elif report["passed"]:
        print("\n".join(after_a_test(a.old, a.new, report["checks"][-1].get("gpu"))))
    return report["exit"]


def test_report(old, new, gpu=False, threads=8, tell=print):
    """Compares the files, tells each line as soon as it is known, and returns all of it as data: {"exit", "passed", "finished", "verdict", "gpu", "checks": [{"name", "passed", "sentence", "seconds", numbers}]}.
    "finished" is False when the machine stopped a run: then nothing is known about the new file."""
    report = {"old": str(old), "new": str(new), "gpu": gpu, "checks": []}
    code, verdict = _test(old, new, gpu, threads, tell, report["checks"])
    # A file that was edited in place has no line "weights", and all of it was compared; the line "pictures" may have asked at every position.
    if code == PASSED and report["checks"][0]["name"] == "weights" and not any(check.get("every_position") for check in report["checks"]):
        verdict += f" {NOT_ASKED}"
    tell(verdict)
    return report | {"exit": code, "passed": code == PASSED, "finished": all(check.get("finished", True) for check in report["checks"]), "verdict": verdict}


def _test(old, new, gpu, threads, tell, checks):
    """(exit code, verdict). Every line goes to `tell` and to `checks`."""
    if missing := [package for module, package in NEEDS.items() if importlib.util.find_spec(module) is None]:
        return UNUSABLE, f"The test needs the released runtime: pip install {' '.join(missing)}"
    from .check_advice import advised
    from .check_file import File, Refused, Unusable
    from .check_pair import edited_pair

    try:
        files, begin = (File(old), File(new)), time.monotonic()
        lines, only_a_gpu = edited_pair(old, new) or (functools.partial(_lines, *files), False)
        for name, line in lines(gpu, threads):
            line = line if line.passed is None else advised(name, line)  # None: it could not be run here
            stopped = not line.details.get("finished", True)
            tell(f"{name:9} {'not run' if line.passed is None else 'ok' if line.passed else 'STOPPED' if stopped else 'FAILED':7} {line.sentence}")
            seconds, begin = round(time.monotonic() - begin, 1), time.monotonic()
            checks.append({"name": name, "passed": line.passed, "sentence": line.sentence, "seconds": seconds} | line.details)
            if stopped and not line.details.get("again", True):
                return FAILED, f"Not finished: a CPU found no fault in {new}, but this machine has no GPU that can run the two files. Test it on a machine with a larger one, or without --gpu."
            if stopped:
                return FAILED, f"Not finished, and nothing is known about {new}: start the test again."
            if line.passed is False:
                return FAILED, f'Refused by the line "{name}": do not use {new}{" on a GPU" if name == "limits" or line.sentence.startswith("a GPU ") else ""}.'
    except (OSError, Unusable) as error:
        return UNUSABLE, str(error)
    except Refused as error:
        return UNSUPPORTED, f"Not tested: {error}"
    ran = checks[-1]
    if only_a_gpu and not ran.get("gpu"):
        return FAILED, f"Not finished: a CPU can not show what this edit does. On a machine with the GPU that it is for: python fast.py test {old} {new} --gpu"
    if ran.get("gpu"):
        return PASSED, f"Passed on a CPU and on the GPU of this machine ({ran['adapter']['name']}): {new} can take the place of {old}."
    if gpu:
        return PASSED, f"Passed on a CPU: {new} can take the place of {old} there. The kernels for a GPU gave right answers too, but no GPU has run them."
    return PASSED, f"Passed on a CPU: {new} can take the place of {old} there. No GPU has run this file; --gpu lets the one of this machine answer."


def _lines(old, new, gpu, threads):
    """Yields (name, check_file.Line)."""
    from . import progress
    from .check_advice import KEEP, OLD_ANGLES
    from .check_answers import compare_answers
    from .check_file import layers, source_of_angles
    from .check_weights import compare_weights

    for file in (old, new):
        layers(file.decoder)  # refuses a file that these lines can not run
    progress.step("the check weights")
    yield "weights", compare_weights(old, new, threads)
    if line := _pictures(old.path, new.path):
        yield "pictures", line
    yield from run_lines(__name__, Path(old.path).resolve(), Path(new.path).resolve(), threads)
    slots = min(file.decoder.slots() for file in (old, new))
    for backend in ("cpu", "gpu") if gpu else ("cpu",):
        progress.step(f"the check answers: the released runtime answers with the new file on {'this CPU' if backend == 'cpu' else 'the GPU backend'}, and with the old one where that is needed", progress.BY_SIZE)
        line = compare_answers(old.path, new.path, slots, backend, threads)
        other_angles = [source_of_angles(file.decoder) for file in (old, new)] == ["COS", "table"]  # the same angles, but for the last digits
        if line.passed is False and backend == "cpu" and "now" not in line.details and other_angles:
            line.details["now"] = f"{KEEP}. {OLD_ANGLES}"
        yield "answers", line


def _pictures(old, new):
    """Whether the new file places a picture among the tokens as the old one does. The lines behind this one ask both files about text alone. None for a
    model that has nothing in front of its layers, and for one that the reader does not know."""
    from .check_file import Line, Refused, Unusable
    from .fields import open_graph
    from .read_lm import read

    try:
        front = read(old).front
    except (Refused, Unusable, LookupError, ValueError):
        return None
    if front is None:
        return None
    try:
        other = read(new)
        if set(other.model.signature_names) != set(front.handed):
            raise Refused("the two files have prompt graphs of other lengths")
        front.computed = any(o.kind == "COS" for o in other.model.signature("decode").graph.operators)  # the operators of `--form rotation.computed`, and no table of what they give
        found = front.compare(other.model, open_graph(other.container, other.section))
    except (Refused, Unusable, LookupError, ValueError) as why:
        return Line(False, f"the operators in front of the layers, which place a picture among the tokens, are not those of the old file: {str(why).rstrip('.')}", {})
    said = [f"the {found['decode']} operators in front of the layers, which place a picture among the tokens, are those of the old file, in every graph"] if found["decode"] else []
    said += ["cosine and sine, by which the heads are turned as the place of a picture asks for, are those of the old file at every position, in every graph"] if front.looks_up else []
    return Line(True, "; ".join(said), {"operators": found, "every_position": front.looks_up})


@contextmanager
def _own_process(command, **how):
    """A process that ends with this command: when the command is stopped, nobody waits for its lines any more."""
    with subprocess.Popen(command, **how) as process:
        try:
            yield process
        except BaseException:
            process.kill()
            raise


def run_lines(module, *arguments):
    """The lines kernels, logits, control and limits. They come from a process of their own, which runs this module: a damaged graph can take
    down the process that runs it, and that has to end as a refusal, not as a crash of the test."""
    from . import progress
    from .check_file import Line, Refused
    from .check_stopped import not_finished, raise_own_fault, was_stopped, why_stopped

    # The checks share out the work themselves. Threads of the library that numpy multiplies with would only stand in their way; it reads
    # their number when it is loaded, from one of these names.
    one_thread = {name: "1" for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}
    command = [sys.executable, "-m", module, *map(str, arguments)]
    place = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryFile("w+") as messages:
        with _own_process(command, stdout=subprocess.PIPE, stderr=messages, text=True, env=os.environ | one_thread, cwd=place) as process:
            missing, passed = ["kernels", "logits", "control", "limits"], True
            progress.step("the checks kernels, logits, control and limits: every graph runs on this CPU", progress.BY_SIZE)
            for text in process.stdout:
                if not text.startswith("["):
                    continue
                name, *line = json.loads(text, parse_constant=lambda _: None)  # a number without end is no JSON
                if name == "refused":
                    raise Refused(line[1])
                missing.remove(name)
                passed = line[0]
                yield name, Line(*line)
                progress.step(f"the check {missing[0]}" if missing else "")
        messages.seek(0)
        errors = [line for line in messages if line.strip()] or ["no message"]
    if missing and passed:
        raise_own_fault(process.returncode, "\n".join(errors))
        reason = f"the process that runs the graphs ended with exit {process.returncode}: {errors[-1][:200]}"
        yield missing[0], not_finished(why_stopped(errors[-1], reason)) if was_stopped(process.returncode, errors[-1]) else Line(False, reason)


def tell_lines(make, alone=False):
    """What such a process does: it prints the lines of the Comparison that `make` returns. `alone`: there is no old file."""
    from .check_conditions import compare_conditions
    from .check_file import Line, Refused
    from .check_kernels import compare_kernels
    from .check_short import low_scores

    def tell(name, line):
        print(json.dumps([name, *line]), flush=True)

    try:
        comparison = make()
        conditions = compare_conditions(None if alone else comparison.old, comparison.new)
        if conditions is not None and not conditions.passed:
            kernels = conditions
        else:
            kernels = compare_kernels(comparison.programs[comparison.new].values(), comparison.threads)
            if conditions is not None and kernels.passed:
                kernels = Line(True, f"{kernels.sentence}. {conditions.sentence}", kernels.details | conditions.details)
        tell("kernels", kernels)
        if not kernels.passed:
            return
        for name, line in zip(("logits", "control"), comparison.run()):
            tell(name, line)
            if not line.passed:
                return
        tell("limits", low_scores(comparison, alone))
    except Refused as error:
        tell("refused", Line(False, str(error)))


def _main(old, new, threads):
    from .check_file import File
    from .check_logits import Comparison

    tell_lines(lambda: Comparison(File(old), File(new), int(threads)))


if __name__ == "__main__":
    from .check_stopped import guarded

    guarded(_main, sys.argv[1:])
