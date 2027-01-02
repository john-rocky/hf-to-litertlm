"""The command `test`: is the new file as good as the old one, and would the test notice if it were not?

weights   every matrix of the old file is in the new one, with its scales, in the same layer
pictures  for a model that reads pictures: the operators that place a picture among the tokens are those of the old file
media     for a file whose picture or sound graph got its weights outside: both files answer about a drawn picture or a tone
kernels   a GPU can open the operators of the new file, and what they tell it is what they compute on a CPU
logits    both files compute the same on a CPU, with every prompt graph and in every part of the cache
control   a copy of the new graph with one wrong scale is refused by the line above
limits    no score of an attention is so low that a kernel of a GPU takes it for a hidden one
opens     the released runtime takes the whole new file on its GPU path and answers a short prompt
answers   the released runtime opens the new file and answers with it; with --gpu it also takes the kernels for a GPU
sums      beside the original model, for 4-bit weights: how many of 120 short sums the file loses and wins

A new file that is the old one but for an edit in place gets other lines, see check_pair.py. So does a file that is compared with the
checkpoint it was made from, OLD being the folder with its safetensors files: check_original.py names them.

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
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Lock, local

from .names import gpu_notice, test_command

PASSED, FAILED, UNUSABLE, UNSUPPORTED = 0, 1, 2, 3
NEEDS_GPU = "needs a GPU"  # no check has failed, and only a GPU can tell the rest: a test that is not finished, exit code FAILED
GPU_PENDING = {"needs_gpu": True, "passed": False, "finished": False, "exit": FAILED}
NEEDS = {"ai_edge_litert": "ai-edge-litert", "jinja2": "jinja2", "litert_lm": "litert-lm"}
NOT_ASKED = "Not every position was asked: one wrong row in a table of the rotation (cosine and sine) can pass here. `file` reads every row of what it writes."
ANSWER_CHECK = "the check answers: the released runtime answers with the new file on"
_worker = local()


def add_test_command(parsers):
    """Adds `test` to the commands of fast.py. `run(arguments)` returns the exit code."""
    p = parsers.add_parser("test", aliases=["check"], help="compare a new file with the old file or the original model", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    from .arguments import above_zero, add_original

    p.add_argument("--form", choices=["head.int4"], action="append", default=[], help="compare an INT4 output matrix with the original")
    add_original(p, writes=False)
    p.add_argument("old", type=Path, metavar="OLD", help="old file or original checkpoint folder")
    p.add_argument("new", type=Path, metavar="NEW")
    add_gpu_options(p)
    p.add_argument("--example", type=Path, metavar="FILE", help="use the same UTF-8 message as model when checking a checkpoint folder")
    p.add_argument("--no-sums", action="store_true", help=NO_SUMS)
    p.add_argument("--threads", type=above_zero, default=min(8, os.cpu_count() or 1), help="threads of the processor; default here: %(default)s")
    p.add_argument("--json", action="store_true", help="print a report for programs")
    p.set_defaults(run=_run)


NO_GPU = "do not ask the GPU path of this machine whether it opens the new file"
NO_SUMS = "do not compare greedy answers to 120 short arithmetic questions with the original model's"


def add_gpu_options(parser):
    gpu = parser.add_mutually_exclusive_group()
    gpu.add_argument("--gpu", action="store_true", help="let the GPU of this machine answer the full test as well; the runtime may use a slower software driver")
    gpu.add_argument("--no-gpu", action="store_true", help=NO_GPU)


def _run(arguments):
    from .check_opens import ran_on_gpu
    from .next_steps import after_a_test

    a = arguments
    tell = (lambda line: None) if a.json else functools.partial(print, flush=True)
    report = test_report(a.old, a.new, a.gpu, a.threads, change=a.change, tell=tell, no_gpu=a.no_gpu, no_sums=a.no_sums, example=a.example)
    if a.json:
        print(json.dumps(report, indent=1))
    elif report["passed"] and not report.get("gpu_skipped"):
        checks = report["checks"]
        print("\n".join(after_a_test(a.old, a.new, ran_on_gpu(checks) if a.old.is_dir() else checks[-1].get("gpu"))))
    return report["exit"]


def test_report(old, new, gpu=False, threads=8, tell=print, change=None, *, output_name=None, no_gpu=False, answers_only=False, no_sums=False, example=None):
    """Compares the files, tells each line as soon as it is known, and returns all of it as data: {"exit", "passed", "finished", "verdict", "gpu", "checks": [{"name", "passed", "sentence", "seconds", numbers}]}.
    An unsupported or interrupted comparison has "finished" false. When only a GPU can finish, "needs_gpu" is true,
    "passed" and "finished" are false and "exit" is 1. Other reports omit "needs_gpu".
    When writing, output_name is the requested name before the checks determine the file's actual name."""
    report = {"old": str(old), "new": str(new), "gpu": gpu, "checks": []}

    def named(text):
        return text if output_name is None else text.replace(str(new), str(output_name))

    code, verdict = _test(old, new, gpu, threads, lambda line: tell(named(line)), report["checks"], change, output_name=output_name, no_gpu=no_gpu, answers_only=answers_only, no_sums=no_sums, example=example)
    needs_gpu = code == NEEDS_GPU
    # A file that was edited in place has no line "weights", and all of it was compared; the line "pictures" may have asked at every position.
    if checks := report["checks"]:
        if checks[-1].get("gpu_skipped"):
            report["gpu_skipped"] = True
    if code == PASSED:
        for row in checks:
            if row["name"] == "media" and "backend" in row:
                row["compared"] = "Compared " + " and ".join(row["rounded"]) + " on " + row.get("device", row["backend"].upper())
                verdict += f" {row['compared']}."
    if code == PASSED and not report.get("gpu_skipped") and not Path(old).is_dir() and report["checks"][0]["name"] == "weights" and not any(check.get("every_position") for check in report["checks"]) and output_name is None:
        verdict += f" {NOT_ASKED}"
    from .check_sums import summary

    if (note := summary(report)) and code == PASSED:
        verdict += f" {note}"
    from .coverage import qualify, summarize

    report["verdict"] = verdict
    if needs_gpu:
        report.update(GPU_PENDING)
    else:
        finished = code != UNSUPPORTED and all(check.get("finished", True) for check in report["checks"])
        report.update(exit=code, passed=code == PASSED, finished=finished)
    status = "passed" if report["passed"] else "failed" if report["finished"] else "unfinished"
    report["coverage"] = summarize(report, status=status, no_sums=no_sums)
    # The writer gives the summary once it knows which name the file gets.
    if output_name is None:
        qualify(report)
        # A refusal before the first check already has a specific verdict.
        if checks:
            tell("\n".join(report["coverage"]["lines"]))
    refused_open = code == FAILED and report["checks"] and report["checks"][-1]["name"] == "opens"
    if output_name is None or not (needs_gpu and not answers_only or refused_open):
        if code != PASSED or not verdict.startswith(("Passed", "The file passed")):
            tell(named(verdict) if code == UNSUPPORTED else verdict)
    return report


def _test(old, new, gpu, threads, tell, checks, change=None, *, output_name=None, no_gpu=False, answers_only=False, no_sums=False, example=None):
    """(exit code, verdict). Every line goes to `tell` and to `checks`."""
    if missing := [package for module, package in NEEDS.items() if importlib.util.find_spec(module) is None]:
        return UNUSABLE, f"The test needs the released runtime: pip install {' '.join(missing)}"
    from . import copy_file, draft_file, precision, awake, gate
    from .check_advice import advised, for_test
    from .check_file import File, Refused, Unusable
    from .check_opens import OPENED, now, ran_on_gpu
    from .check_pair import edited_pair
    from .check_stopped import NotFinished, resource_issue
    from .container import Container
    from .pictures import drafted

    name_in_verdict = new if output_name is None else output_name
    files, pending, begin = None, None, time.monotonic()
    try:
        from_checkpoint = change is None and Path(old).is_dir()
        if example is not None and not from_checkpoint:
            raise Unusable("Use --example when comparing a checkpoint folder with a finished file.")
        # A matching edit can copy the very same fault of a gate into both files.
        files = tuple(File(path, check_gates=True) for path in ((new,) if from_checkpoint else (change.reference if change else old, new)))
        from .check_sums import template_of
        from .message_text import fault, way_out
        if why := fault(template_of(files[-1])):
            now = way_out(files[-1].path)
            tell(f"template  FAILED  {why}")
            checks.append({"name": "template", "passed": False, "sentence": why, "seconds": 0, "now": now})
            return FAILED, f'Refused by the line "template". {now}'
        from .pass_file import warning
        if any(f.passes and warning(Container(f.path)) for f in files):
            from .pass_file import LEGACY
            tell("look at   " + LEGACY)
            checks.append(dict(name="padding", passed=None, sentence=LEGACY, seconds=0))
        verify = not (change or answers_only) and "verify" in files[-1].decoder.signatures
        drafts = verify and not from_checkpoint and draft_file.repeat(*files, output_name)
        if not change and not answers_only and any("verify" in f.decoder.signatures and drafted(Container(f.path)) for f in files):
            if not drafts or not files[-1].draft_note.startswith("look_ahead "):
                return UNSUPPORTED, "To check a picture file with drafts, run draft again on its base with a new output name."
        if not drafts and not answers_only and any(file.passes for file in files):
            if any("verify" in file.decoder.signatures for file in files):
                from .prompt_lengths import DORY_DRAFT

                return UNSUPPORTED, "The test command cannot check a dory2 file with drafts. " + DORY_DRAFT
            if not from_checkpoint:
                return UNSUPPORTED, "Use test CHECKPOINT FILE to check a dory2 decoder against its original weights."
        for file in files:
            if fault := file.mamba_fault():
                return FAILED, fault
        if gpu and "verify" in files[-1].decoder.signatures:
            from .contract import draft_layout

            if message := draft_layout(Container(new)):
                checks.append({"name": "kernels", "passed": False, "sentence": message, "seconds": 0})
                return FAILED, message
        if verify and not drafts and (from_checkpoint or "verify" not in files[0].decoder.signatures and not copy_file.description(new)):
            return UNSUPPORTED, (f"{name_in_verdict} has a draft model, and test compares decoders without one. "
                                 "Run draft again on the base file with a new output name to check weights, graphs and replies.")
        try:
            changed_precision = not from_checkpoint and precision.changed_form(files[0].activation_note, files[1].activation_note) is not None
        except Refused as error:
            return FAILED, str(error)
        if from_checkpoint:
            from .check_original import checkpoint_lines

            lines, only_a_gpu = functools.partial(checkpoint_lines, old, files[0], no_sums=no_sums, example=example), files[0].only_on_a_gpu
        elif answers_only:
            # The writer has already compared every copied section, including the graphs.
            lines, only_a_gpu = functools.partial(_answer_lines, *files), files[1].only_on_a_gpu
        elif drafts:
            lines, only_a_gpu = functools.partial(draft_file.again, *files), files[1].only_on_a_gpu
        elif verify and copy_file.description(new):
            lines, only_a_gpu = functools.partial(copy_file.lines, *files), files[1].only_on_a_gpu
        elif not change and any(f.half_products and not f.casts_in_place for f in files):
            lines, only_a_gpu = functools.partial(_lines, *files), False
        elif change:
            from .head4 import checks_for

            lines, only_a_gpu = checks_for(change, old, *files)
        else:
            from .container import Container
            command = str(Container(memoryview(files[1].map)).system.get("made_with", "")).split()
            if command[:3] == ["file", "--form", "order"] and command.count("--form") == 1 and "--prompt-lengths" not in command:
                from .order_check import test
                lines, only_a_gpu = functools.partial(test, *files), files[1].only_on_a_gpu
            else:
                lines, only_a_gpu = edited_pair(old, new) or (functools.partial(_lines, *files), files[1].only_on_a_gpu)
        only_a_gpu |= changed_precision
        restricted = files[-1].only_on_a_gpu
        pending = lines(gpu, threads, no_gpu=no_gpu)
        for name, line in pending:
            if restricted and line.passed is False and (name == "opens" or line.details.get("backend") == "gpu" and not line.details.get("gpu")):
                line = line._replace(passed=None, details=line.details | {"finished": False})
            if answers_only:
                line = line._replace(sentence=line.sentence.replace("; ", ". "))
            elif line.passed is not None and name != "opens" and not from_checkpoint:
                line = advised(name, line, gpu_only=restricted)
            elif from_checkpoint:
                line = for_test(line, gpu_only=restricted)
            stopped = line.passed is not None and not line.details.get("finished", True)
            if name == "look at":
                tell(f"look at   {line.sentence}")
            else:
                word = line.details.get("status") or ("not run" if line.passed is None or line.details.get("shown") is False else "ok" if line.passed else "STOPPED" if stopped else "FAILED")
                tell(f"{name:9} {word:7} {line.sentence}")
            seconds, begin = round(time.monotonic() - begin, 1), time.monotonic()
            checks.append({"name": name, "passed": line.passed, "sentence": line.sentence, "seconds": seconds} | line.details)
            if "runtime_bytes" in line.details or stopped and name == "media":
                return FAILED, f"Not finished. {line.sentence}"
            if stopped and line.details.get("old_range"):
                return FAILED, "Not finished. Compare against an old file that passes the range check."
            if stopped and restricted:
                retry = test_command(old, new, change.original if change else None, gpu=True)
                return FAILED, f"Not finished. On the target GPU, run {retry}"
            if stopped and name == "opens":
                return FAILED, f"Not finished. {line.sentence.rstrip('.')}. Test the file on a machine that can run it on a GPU."
            if stopped and not line.details.get("again", True):
                from .check_answers import BOTH_KERNELS
                from .check_stopped import NO_VERIFY_ROOM, SLOW, TOO_LONG

                if line.sentence == BOTH_KERNELS or any(text in line.sentence for text in (SLOW, TOO_LONG, NO_VERIFY_ROOM)):
                    return FAILED, f"Not finished: {line.sentence}."
                return FAILED, f"Not finished: a CPU found no fault in {name_in_verdict}, but this machine has no GPU that can run the two files. Test it on a machine with a larger one, or without --gpu."
            if stopped:
                return FAILED, f"Not finished, and nothing is known about {name_in_verdict}: start the test again."
            if line.passed is False:
                if name == "opens":
                    return FAILED, f'Refused by the line "opens". {now(line)}'
                return FAILED, f'Refused by the line "{name}": do not use {name_in_verdict}{" on a GPU" if name == "limits" or line.sentence.startswith("a GPU ") else ""}.'
    except BrokenPipeError:
        raise
    except (OSError, Unusable) as error:
        issue = str(error) if isinstance(error, NotFinished) else resource_issue(error)
        if not issue and files and isinstance(error, Unusable):
            issue = resource_issue(str(error))
        if issue:
            checks.append({"name": "test", "passed": False, "finished": False, "sentence": issue, "seconds": 0})
            if isinstance(error, NotFinished) and not error.again:
                checks[-1]["again"] = False
            return FAILED, f"Not finished: {issue}."
        return UNUSABLE, str(error).replace(str(new), str(name_in_verdict))
    except (awake.Fault, gate.Fault) as error:
        name = "awake" if isinstance(error, awake.Fault) else "weights"
        tell(f"{name:9} FAILED  {error}")
        checks.append({"name": name, "passed": False, "sentence": str(error), "seconds": round(time.monotonic() - begin, 1)})
        return FAILED, f'Refused by the line "{name}". Do not use {name_in_verdict}.'
    except Refused as error:
        return UNSUPPORTED, f"Not tested: {error}"
    finally:
        if close := getattr(pending, "close", None):
            close()
    ran = checks[-1]
    if answers_only:
        if only_a_gpu and not ran.get("gpu"):
            if not gpu and ran_on_gpu(checks):
                return PASSED, "The GPU of this machine answered a short prompt."
            skipped = no_gpu is True
            ran.update(finished=skipped, gpu_skipped=skipped)
            if skipped:
                return PASSED, "No GPU has run this file. Run the same command with --gpu and a new output name, on a GPU that can open the file."
            return NEEDS_GPU, "Run this command with --gpu on a GPU that can open the file."
        return PASSED, "The file passed the answer checks."
    if restricted and not changed_precision and not ran.get("gpu"):
        if ran_on_gpu(checks) and not gpu:
            return PASSED, f"The GPU of this machine answered a short prompt. For the full check, run {test_command(old, name_in_verdict, change.original if change else None, gpu=True)}"
        skipped = no_gpu is True
        ran.update(finished=skipped, gpu_skipped=skipped)
        path = name_in_verdict if skipped else new
        verdict = gpu_notice(old, path, change.original if change else None, mixed=files[-1].half_products and not files[-1].casts_in_place)
        return (PASSED if skipped else NEEDS_GPU), verdict
    if only_a_gpu and not ran.get("gpu"):
        return NEEDS_GPU, f"Not finished: CPU checks cannot verify this edit on a GPU. On the target GPU, run {test_command(old, new, change.original if change else None, gpu=True)}"
    if drafts:
        return PASSED, "Language weights, draft layout and replies passed. Only draft checks the draft weights against the checkpoint."
    if "old" in ran.get("replies", {}):
        where = "the GPU" if restricted else "a CPU and the GPU" if ran.get("gpu") else "a CPU"
        return PASSED, f"Passed on {where}. Compared {old} without drafts against {name_in_verdict} with drafts off and on." + (
            " Only draft checks the draft weights against the checkpoint." if files[-1].draft_note.startswith("eagle3 ") else "")
    if restricted:
        return PASSED, f"Passed on the GPU of this machine ({ran['adapter']['name']})."
    if ran.get("gpu"):
        if from_checkpoint:
            return PASSED, f"Passed on a CPU and the GPU of this machine ({ran['adapter']['name']}): {name_in_verdict} agrees with the original model."
        if files[-1].only_on_a_gpu:
            return PASSED, f"Passed on the GPU of this machine ({ran['adapter']['name']}). {name_in_verdict} can take the place of {old}."
        return PASSED, f"Passed on a CPU and on the GPU of this machine ({ran['adapter']['name']}): {name_in_verdict} can take the place of {old}."
    if from_checkpoint:
        return PASSED, f"Passed on a CPU: {name_in_verdict} agrees with the original model." + (" The kernels for a GPU answered too, but no GPU ran them in this test." if gpu else "")
    opened = any(line["name"] == "opens" and line["passed"] for line in checks)
    if ran.get("int2_copies"):
        return PASSED, "Passed with temporary INT4 copies for CPU checks. " + (f"{OPENED}." if opened else "Native INT2 execution was not tested.")
    if gpu:
        return PASSED, f"Passed on a CPU: {name_in_verdict} can take the place of {old} there. The kernels for a GPU gave right answers too, but no GPU ran them in this test."
    where = f"{OPENED}." if opened else f"No GPU has run this file. On a machine with the GPU it is for, run {test_command(old, name_in_verdict, change.original if change else None, gpu=True)}"
    return PASSED, f"Passed on a CPU: {name_in_verdict} can take the place of {old} there. {where}"


def _lines(old, new, gpu, threads, original=None, *, checked_embedder=False, no_gpu=False):
    """Yields (name, check_file.Line)."""
    from . import progress
    from .bias_file import aligned
    from .check_file import Refused, layers
    from .check_weights import compare_weights

    if any("verify" in f.decoder.signatures for f in (old, new)):
        # A verify graph has products of its own. Comparing it as a prompt
        # would report missing weights even for two copies of the same file.
        raise Refused("To check a decoder with drafts, run draft again on its base with a new output name.")
    for file in (old, new):
        layers(file.decoder)  # refuses a file that these lines can not run
    progress.step("the check weights")
    yield "weights", (weights := compare_weights(old, new, threads, checked_embedder=checked_embedder))
    rest = lambda file: _after_weights(file, new, gpu, threads, original, no_gpu)
    yield from aligned(old, new, rest) if weights.details.get("expert_bias_shifts") else rest(old)


def _after_weights(old, new, gpu, threads, original, no_gpu):
    from . import progress
    from .check_advice import KEEP, OLD_ANGLES
    from .check_answers import common_room, cpu_answers
    from .check_file import Graph, source_of_angles
    from .check_opens import check_opens

    if isinstance(new.decoder, Graph):
        yield from new.decoder.awake_lines()
    progress.step("checking the picture inputs")
    if line := _pictures(old.path, new.path):
        yield "pictures", line
    if line := _media(old.path, new.path, threads, gpu=gpu):
        yield "media", line
    paths = Path(old.path).absolute(), Path(new.path).absolute()

    def cpu_advice(line):
        if line.passed is False and "now" not in line.details and [source_of_angles(file.decoder) for file in (old, new)] == ["COS", "table"]:
            line.details["now"] = f"{KEEP}. {OLD_ANGLES}"
        return line

    from .check_memory import thread_split
    if not gpu and original is None and not new.only_on_a_gpu and (split := thread_split(old, new, threads, no_gpu)):
        graphs, opens, cpu = split
        yield from _side_by_side(
            run_lines(__name__, *paths, graphs, beside=True),
            lambda: check_opens(old.path, new.path, gpu, no_gpu, threads=opens),
            lambda: cpu_advice(cpu_answers(old, new, common_room(old, new), cpu)),
        )
        return

    yield from run_lines(__name__, *paths, threads)
    yield from _answer_lines(old, new, gpu, threads, original, no_gpu=no_gpu, cpu_advice=cpu_advice)


def _answer_lines(old, new, gpu, threads, original=None, *, no_gpu=False, cpu_advice=lambda line: line):
    from . import progress
    from .check_answers import common_room, compare_answers, cpu_answers
    from .check_file import Line
    from .check_opens import check_opens

    yield "opens", check_opens(old.path if original is None else original, new.path, gpu, no_gpu)
    slots = common_room(old, new)
    for backend in ("cpu", "gpu") if gpu else ("cpu",):
        if backend == "cpu" and (old.half_products or new.half_products):
            from .check_half import cpu_path

            with cpu_path(old) as a, cpu_path(new) as b:
                line = compare_answers(a, b, slots, backend, threads)
                copies = [role for role, f in (("old", old), ("new", new)) if f.half_products]
                yield "answers", line._replace(details=line.details | {"half_copies": copies})
            continue
        if backend == "cpu" and new.only_on_a_gpu:
            yield "answers", Line(None, "only a GPU may run this file", {"backend": backend})
            continue
        progress.step(f"{ANSWER_CHECK} {'this CPU' if backend == 'cpu' else 'the GPU backend'}, and with the old one where that is needed", progress.BY_SIZE)
        if original is not None:
            if backend == "gpu":
                # Keep the GPU score limits against a graph with identical weights.
                yield "gpu", compare_answers(old.path, new.path, slots, backend, threads)
            line = compare_answers(original, new.path, slots, backend, threads, changed=True)
        elif backend == "cpu":
            line = cpu_answers(old, new, slots, threads)
        else:
            line = compare_answers(old.path, new.path, slots, backend, threads)
        yield "answers", cpu_advice(line) if backend == "cpu" else line


def _side_by_side(graphs, opens, answers):
    from . import progress
    from .check_opens import OPEN_CHECK

    lock, children, stopped = Lock(), [], False

    def start(command, **how):
        with lock:
            if stopped:
                raise InterruptedError
            process = subprocess.Popen(command, **how)
            children.append(process)
            return process

    with ThreadPoolExecutor(2, initializer=lambda: setattr(_worker, "start", start)) as pool:
        try:
            opening, answering = pool.submit(opens), pool.submit(answers)
            yield from graphs
            for name, job, message, takes in (
                ("opens", opening, OPEN_CHECK, ""),
                ("answers", answering, f"{ANSWER_CHECK} this CPU, and with the old one where that is needed", progress.BY_SIZE),
            ):
                if not job.done():
                    progress.step(message, takes)
                line = job.result()
                progress.step("")
                yield name, line
        finally:
            # A probe can retry with the old file. Close the gate before ending any children.
            with lock:
                stopped = True
            _end_processes(*children)
            progress.step("")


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


def _media(old, new, threads, *, gpu=False):
    """For two files of which one holds the matrices of its picture or sound graph outside: do both say the same? None for any other file, where that graph is a copy."""
    from .check_file import Line, Refused
    from .check_media import compare
    from .check_stopped import NotFinished, not_finished
    from .coverage import device
    from .outside_weights import kinds

    moved = kinds(old, new)
    for kind, rounds in kinds(new, old).items():
        moved[kind] = moved.get(kind, False) or rounds
    if not moved:
        return None
    adapters = _worker.media_adapters = []
    try:
        details = {"rounded": moved}
        text = compare(old, new, threads, moved, gpu=gpu, details=details).rstrip(".")
        if details.get("backend") == "gpu":
            before, after = adapters or (None, None)
            details.update(old_adapter=before, adapter=after)
            a, b = [device("gpu", d) + (f" ({d['name']})" if d else "") for d in (before, after)]
            details["device"] = a if a == b else f"{a} for OLD and {b} for NEW"
            text += ". Compared on " + details["device"]
        return Line(True, text, details)
    except NotFinished as why:
        return not_finished(str(why), why.again)
    except Refused as why:
        return Line(False, str(why).rstrip("."), {})
    finally:
        del _worker.media_adapters


@contextmanager
def _own_process(command, **how):
    """A process that ends with this command: when the command is stopped, nobody waits for its lines any more."""
    start = getattr(_worker, "start", subprocess.Popen)
    with start(command, **how) as process:
        try:
            yield process
            process.wait()
        finally:
            _end_processes(process)


def _end_processes(*processes):
    running = [process for process in processes if process.poll() is None]
    for process in running:
        process.terminate()
    for process in running:
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def run_lines(module, *arguments, beside=False):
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
    with tempfile.TemporaryFile("w+", errors="replace") as messages:
        with _own_process(command, stdout=subprocess.PIPE, stderr=messages, env=os.environ | one_thread, cwd=place) as process:
            missing, passed = ["kernels", "logits", "control", "limits"], True
            note = " (other checks run beside it)" if beside else ""
            progress.step("the checks kernels, logits, control and limits: every graph runs on this CPU" + note, progress.BY_SIZE)
            malformed = None
            for text in process.stdout:
                if malformed or not text.startswith(b"[" if isinstance(text, bytes) else "["):
                    continue
                try:
                    name, *line = json.loads(text, parse_constant=lambda _: None)  # a number without end is no JSON
                except (json.JSONDecodeError, UnicodeDecodeError) as error:
                    # A killed worker can leave just the beginning of its last line.
                    malformed = error
                    continue
                if name == "refused":
                    raise Refused(line[1])
                if name != "range":  # a rounded product can overflow before the comparison ends
                    missing.remove(name)
                passed = line[0]
                yield name, Line(*line)
                progress.step(f"the check {missing[0]}" if missing else "")
        messages.seek(0)
        errors = [line for line in messages if line.strip()] or ["no message"]
    if missing and passed:
        log = "\n".join(errors)
        raise_own_fault(process.returncode, log)
        reason = f"the process that runs the graphs ended with exit {process.returncode}: {errors[-1][:200]}"
        if was_stopped(process.returncode, log):
            yield missing[0], not_finished(why_stopped(log, reason))
        elif malformed and process.returncode >= 0:
            raise malformed
        else:
            yield missing[0], Line(False, reason)


def tell_lines(make, alone=False, *, reply=False):
    """What such a process does: it prints the lines of the Comparison that `make` returns. `alone`: there is no old file."""
    from .check_conditions import compare_conditions
    from .check_file import Line, Refused
    from .check_half import OutOfRange
    from .check_kernels import compare_kernels
    from .check_short import low_scores

    copies = []

    def tell(name, line):
        if copies and name in ("kernels", "logits", "control", "limits", "range"):
            line = line._replace(details=line.details | {"half_copies": copies})
        print(json.dumps([name, *line]), flush=True)

    try:
        comparison = make()
        for role in (["new"] if alone else ["old", "new"]):
            if hasattr(getattr(comparison, role), "original_file"):
                copies.append(role)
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
        logits, control = comparison.run()
        tell("logits", logits)
        if not logits.passed:
            return
        if not control.passed and hasattr(comparison.new, "original_file"):
            # A range failure on a short text can explain a failed control.
            low_scores(comparison, alone)
        tell("control", control)
        if control.passed:
            tell("limits", low_scores(comparison, alone, reply=reply))
    except OutOfRange as error:
        if error.old:
            tell("range", Line(False, f"{error} The comparison could not finish.", {"finished": False, "old_range": True}))
        else:
            tell("range", Line(False, str(error), {"now": "rebuild without --form products.fp16"}))
    except Refused as error:
        tell("refused", Line(False, str(error)))


def _main(old, new, threads, mode=None):
    from .check_file import File
    from .check_half import for_cpu
    from .check_logits import Comparison

    tell_lines(lambda: Comparison(for_cpu(File(old), old=True), for_cpu(File(new)), int(threads)), reply=mode == "attention")


if __name__ == "__main__":
    from .check_stopped import guarded

    guarded(_main, sys.argv[1:])
