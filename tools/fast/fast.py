# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = [
#     'numpy==2.5.5',
#     'flatbuffers==26.12.11',
#     'protobuf==7.37.1',
#     'litert-lm-builder==0.21.0',
#     'huggingface-hub==2.8.0',
#     'jinja2==3.1.6',
#     'sentencepiece==0.2.3',
#     'tokenizers==1.0.1',
#     'ai-edge-litert==2.5.0; sys_platform != "darwin" or platform_machine == "arm64"',
#     'litert-lm==0.21.0; sys_platform != "darwin" or platform_machine == "arm64"',
# ]
# ///
"""Faster .litertlm files.

    uv run fast.py look  FILE               what the file is and what would change; writes nothing
    uv run fast.py sixteen FILE             check 16-bit activations on a CPU
    uv run fast.py file  OLD NEW            the faster file, same weights by default
    uv run fast.py pick  OLD NEW            time forms here and check the fastest file
    uv run fast.py file  --form head.int4 --original PATH OLD NEW   round the original output weights to four bits
    uv run fast.py file  OLD NEW --form text.original --original MODEL   update the chat settings and tokenizer
    uv run --with torch --with transformers fast.py describe FOLDER   try to infer a decoder from a local configuration
    uv run fast.py file  OLD NEW --past author    leave the empty thought out of earlier answers in a known file
    uv run fast.py model MODEL NEW --bits 8 a file from the original model
    uv run --with torch fast.py tune OLD NEW --original MODEL   learn whole numbers, scales and norms of a 4-bit file
    Add --form order to model or file to arrange GPU operations last. Use look FILE --form order for the step counts.
    uv run fast.py choose MODEL NEW         choose a checked 4-bit file by speed, size, reading and right answers
    uv run fast.py test  OLD NEW            same weights? same answers?
    uv run fast.py replace OLD NEW OUT      NEW in a form that may take OLD's name: a broken-off download of OLD ends as a whole file (`replace --help` names one exception)
    uv run fast.py pieces, read, compare    has a file lost a language, or the thread in a text?
    uv run fast.py ask MODEL REPLIES        count right answers for a file, folder or repository
    uv run fast.py draft OLD DRAFTER NEW    copy earlier tokens or add a draft model to guess several tokens per pass
    uv run fast.py draft OLD auto [NEW]     list matching drafts or add the first compatible one to NEW

Exit code: 0 done, or nothing to do · 1 a check failed or did not finish · 2 a file, an argument or a download can not be used
3 unsupported model · 4 a fault of this tool
An interrupted or unsuccessful ask can leave REPLIES.part, including after an input or runtime error.
compare: 0 clear · 1 something was lost · 2 the readings can not be compared · 3 open, the last lines say what to read or ask next

The file command uses the requested name when the required checks pass, with answer tests omitted under --no-test.
It uses .failed.litertlm after a failure and .unchecked.litertlm when verification is incomplete.
"""
import argparse
import importlib
import importlib.util
import json
import os
import sys
import time
import traceback
from contextlib import nullcontext

from fast.arguments import MESSAGES, OUTSIDE, STOPS, TEXT, THOUGHTS, add_forms, add_in_place, add_open_context, add_original, add_threads
from fast.errors import Refused, Unusable
from fast.coverage import finish, remember
from fast.line_ends import FORM, WHAT

DONE, FAILED, UNUSABLE, REFUSED, FAULT = 0, 1, 2, 3, 4
PACKAGES = {"numpy": "numpy", "flatbuffers": "flatbuffers", "google.protobuf": "protobuf", "litert_lm_builder": "litert-lm-builder"}
BEFORE = "reading   the old file. A comparison of the whole graph with a plain decoder can take minutes."
CAN_NOT = "This tool can not make this file faster; it stays as it is. "
OTHERS = {
    "pick": ("fast.pick", "add_pick_command", "time forms here and check the fastest file"),
    "describe": ("fast.describe", "add_describe_command", "try to infer a decoder with the installed Transformers library"),
    "choose": ("fast.arguments", "add_choose_command", "choose a checked 4-bit file"),
    "sixteen": ("fast.sixteen", "add_command", "check 16-bit activations on a CPU"),
    "model": ("fast.model", "add_model_command", "write a file from the original model"),
    "tune": ("fast.tune", "add_tune_command", "learn whole numbers, scales and norms of a 4-bit file"),
    "test": ("fast.check", "add_test_command", "compare a new file with the old file or the original model"),
    "replace": ("fast.replace", "add_replace_command", "lay out a new file so that it may take the name of an old one"),
    "pieces": ("fast.pieces", "add_pieces_command", "fetch text for the command read"),
    "read": ("fast.reading", "add_read_command", "how likely a file finds pieces of text"),
    "ask": ("fast.asking", "add_ask_command", "ask a model questions and count right answers"),
    "compare": ("fast.beside", "add_compare_command", "lay readings or replies side by side"),
    "draft": ("fast.drafting", "add_draft_command", "copy earlier text or add a draft model. A pass can give several tokens when the language model accepts proposals"),
}


def not_ready():
    """One sentence when this Python can not run the tool, else None. Nothing that needs a package is imported before."""
    if not (3, 12) <= sys.version_info[:2] <= (3, 14):
        return f"fast.py needs Python 3.12, 3.13 or 3.14; this is {sys.version.split()[0]}."
    if missing := [package for module, package in PACKAGES.items() if not is_here(module)]:
        return f"fast.py needs packages that are not installed here ({', '.join(missing)}): pip install -r requirements.txt"
    return None


def is_here(module):
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:  # not even the package around it is there
        return False


def plan_of(a, path, forms=(), preview=False):
    from fast.plans import plan_for

    lengths, threads = getattr(a, "prompt_lengths", None), getattr(a, "threads", None)
    more = {"open_context": True} if getattr(a, "context", None) else {}
    if more and STOPS in a.form:
        raise Unusable(f"--context open writes the decoder again. Give it without --form {STOPS}.")
    if more and ({TEXT, FORM, THOUGHTS, MESSAGES}.intersection(a.form) or a.past or a.in_place):
        raise Unusable("--context open writes the decoder again. Give it without --in-place, --past and the forms that only change the tokenizer.")
    if TEXT in a.form or a.past:
        if TEXT in a.form and a.keep_table:
            raise Unusable(f"Remove --keep-table because --form {TEXT} always keeps the token table.")
        if TEXT not in a.form and (a.keep_table or getattr(a, "gpu", False)):
            raise Unusable("Give --past author without --keep-table or --gpu. Only the chat metadata changes.")
        return plan_for(path, a.form, a.path, a.runtime, in_place=a.in_place, original=a.original, template=a.template, lengths=lengths, past=a.past, threads=threads)
    names = [name for name in (*a.form, *forms) if name != "order"]
    for form in (THOUGHTS, MESSAGES):
        if form in names and getattr(a, "gpu", False):
            raise Unusable(f"Give --form {form} without --gpu because the graph stays as it is.")
    if OUTSIDE in names and getattr(a, "gpu", False):
        raise Unusable(f"Give --form {OUTSIDE} without --gpu, because it compares the two files on a CPU only.")
    if a.change:
        return plan_for(a.change.reference or path, names, a.path, a.runtime, head=True, in_place=a.in_place, lengths=lengths, threads=threads, **more)
    return plan_for(path, names, a.path, a.runtime, preview=preview, in_place=a.in_place, lengths=lengths, threads=threads, **more)


def reading(a):
    if TEXT in a.form:
        return "reading   the chat settings and tokenizer"
    if a.past or THOUGHTS in a.form:
        return "reading   the chat template and channels"
    if STOPS in a.form:
        return "reading   the stop list and tokenizer"
    if MESSAGES in a.form:
        return "reading   the chat template"
    if OUTSIDE in a.form:
        return "reading   the graphs for pictures and sound"
    return "reading   the tokenizer" if FORM in a.form else BEFORE


def check_decoder(path, args):
    from fast.check_conditions import check_input
    from fast.container import Container

    # Leave a missing path to the command that opens it.
    remote = path.startswith("https://")
    if not remote and not os.path.isfile(path):
        return
    container = Container(path)
    stream = sys.stderr if args.command == "look" and args.json else None
    if args.form not in ([TEXT], [FORM], [STOPS], [THOUGHTS], [MESSAGES], [OUTSIDE]):  # these keep the decoder as it is
        args.texture_notice = check_input(container, args.path, stream=stream)
    if args.command == "file" and not (args.form or args.change or args.prompt_lengths or args.in_place or args.context):
        if any(s.items.get("model_drafts", "").startswith("eagle3 ") for s in container.sections):
            from fast.copy_file import description

            message = "This file already has EAGLE 3. To change the decoder, run file on its base and add the draft again."
            return no_change(message, DONE) | description(path)
    if not remote and any("model_passes" in s.items for s in container.sections):
        from fast.draft_file import section
        from fast.pass_file import warning
        from fast.plans import draft_advice

        if args.command == "file" and args.context:
            return no_change("--context open cannot be used with Dory 2. For another room, run model on the original checkpoint with --context N.", FAILED)
        message = warning(container)
        if args.form in ([TEXT], [FORM], [STOPS], [THOUGHTS], [MESSAGES], [OUTSIDE]) or section(container) and not args.prompt_lengths:
            if message:
                print("look at   " + message, file=sys.stderr)
            return
        if message and not (args.form or args.prompt_lengths or args.in_place or args.change or args.template or args.original or args.keep_table):
            return no_change(message, DONE)
        reason = draft_advice(container) or "This tool can reconstruct a dory2 decoder only from its original checkpoint."
        why = Refused(f"{message} {reason}" if message else reason)
        why.front = ""
        raise why


def full_floats(a, plan):
    """(what a person has to know about a new file that asks a GPU for 32-bit numbers, whether there is something to choose first), or None."""
    from fast import half_places, half_products, precision
    from fast.skim import Skim

    if whole := getattr(plan, "whole", None):  # a mend leaves the numbers of the graph as they are, so this is advice and no question
        way = full_floats(a, whole)
        return way and way._replace(stops=False)
    in_place, old, keep = getattr(plan, "plan", None), getattr(plan, "old", None), getattr(a, "keep_full", False)
    if hasattr(in_place, "skim"):
        way = None if keep else precision.way_out(in_place.section, in_place.skim, a.form, a.path, container=in_place.container, runtime=a.runtime)
    elif hasattr(old, "section"):
        if not precision.fact(old.section):
            comes = str(getattr(plan, "activation_note", None)).lower() in precision.FULL and precision.on_a_gpu(old.section, a.path)
            return precision.WayOut(precision.COMES, True) if comes and "mamba.step" not in {name.rpartition(":")[2] for name in a.form} else None
        if keep or a.prompt_lengths and not (a.form or getattr(a, "context", None)):
            return None
        skim, anew = Skim(old.model), a.prompt_lengths or getattr(a, "context", None)  # an edit in place keeps the old lengths
        products = half_products.refusal(old.config) is None or plan.can_edit and not anew and half_places.possible(skim, old.container, old.section)
        forms = *a.form, *getattr(plan, "kept", ())
        way = precision.way_out(old.section, Skim(plan.new) if getattr(plan, "new", None) else skim, forms, a.path, container=old.container, rewrite=True, products=products, runtime=a.runtime)
    else:
        return None
    return way and way._replace(text=f"{precision.STAYS} {way.text}")


def inherited(a):
    """What to know about a file that draft, tune or pick wrote. They keep the request of their input and do not ask."""
    from fast import precision
    from fast.container import Container
    from fast.errors import Refused, Unusable
    from fast.inplace import find_decoder

    try:
        old, new = (find_decoder(Container(str(path))) for path in (a.old, a.new))
    except (OSError, Refused, Unusable):  # the work is done, and this is a note
        return None
    asks = all(precision.fact(s) and precision.on_a_gpu(s) and s.items.get("products") != precision.HALF for s in (old, new))
    return precision.KEPT if asks else None


def check_proposal(a, plan):
    """A changed decoder can introduce a new product, even with the same encoder."""
    from fast.check_conditions import check_new

    graph = getattr(plan, "graph", None)
    if a.path != "cpu" and isinstance(graph, (bytes, bytearray, memoryview)):
        stream = sys.stderr if a.command == "look" and a.json else None
        check_new(bytes(graph), stream=stream, announced=getattr(a, "texture_notice", None))


def notes(path):
    """What the file itself says about where it comes from."""
    from fast.container import Container
    from fast.origin import ORIGIN

    system = Container(path).system
    return {key: system[key] for key in ORIGIN if key in system}


def look(a):
    if set(a.form) == {"order"} and not a.prompt_lengths and not a.context:
        from fast.container import Container
        from fast.order_file import preview
        from fast.stop_list import StopList

        pair = preview(a.file, runtime=a.runtime)
        report = StopList(Container(a.file), only=None).report()
        print(json.dumps({"decode": pair, **report}) if a.json else f"steps     decode {pair[0]} -> {pair[1]}")
        if not a.json and (marks := report.get("thought_marks")):
            print(f"thoughts  {marks}")
        for key, label in (("stop_list", "stops"), ("message_text", "template")):
            if not a.json and (mend := report.get(key)):
                print(f"{label:9} {mend['what']} {mend['command']}")
        return DONE
    if not a.form and not a.change and not a.prompt_lengths and not a.context and not a.file.startswith("https://"):
        from fast.copy_file import description

        if info := description(a.file, preview=not a.in_place):
            if a.json and "drafts" in info:
                print(json.dumps(info, indent=1))
            elif not a.json:
                drafts = info.get("drafts")
                if drafts and drafts["kind"] == "eagle3":
                    print(f"drafts    EAGLE 3, {drafts['for_each_pass']} tokens per pass, context {info['context']:,}, {drafts['bits']} bits")
                    print(f"          Reads layer outputs {drafts['reads_layers']}. Use ask --drafts to try it.")
                elif drafts:
                    print(f"drafts    {drafts['kind']}, {drafts['for_each_pass']} tokens per pass, context {info['context']:,}")
                    if drafts["kind"] == "copy":
                        print("          Use ask --drafts to try copying from earlier text." + (" GPU only." if info["gpu_only"] else ""))
                if "scales" in info:
                    print("scales    " + info["scales"], flush=True)
            if "drafts" in info:
                return DONE
            a.seen = {"scales": info["scales"]}
            raise Refused("The decoder already asks for 16-bit floats. This tool leaves its scales and operators as they are.")
    if not a.json:
        print(reading(a), flush=True)
    from fast.recurrent import NeedsOriginal

    try:
        plan = plan_of(a, a.file, preview=True)
        check_proposal(a, plan)
    except NeedsOriginal as why:
        if a.form or a.change or a.prompt_lengths or a.in_place or not (made := notes(a.file)):
            raise
        why = str(why)
        if "`model`" not in why:
            why += " To change its graph, run the model command again."
        print(json.dumps(made | no_change(why, DONE), indent=1) if a.json else "\n".join([f"{k.replace('_', ' ')} {v}" for k, v in made.items()] + [f"look at   {why}"]))
        return DONE
    if "order" in a.form:
        plan = getattr(plan, "whole", None) or plan
        if not hasattr(plan, "new"):
            raise Unusable("First edit the file, then order the result.")
    report = a.change.describe(plan.report()) if a.change else plan.report()
    system = (plan.old.container if hasattr(plan, "old") else plan.container).system
    note = system.get("model_tuned", system.get("made_with", ""))
    if isinstance(note, str) and note.startswith("tune "):
        report["made_with"] = note
        if not a.json:
            print(f"made with {note}")
    if "order" in a.form:
        from fast.order_file import preview
        pair = preview(a.file, plan.new, a.runtime)
        if not report["changed"]:
            report.update(changed=True, why_not=None, rewrite="whole")
        report["steps"] = {"decode": pair}
        report["asked_for"] = [*report["asked_for"], "order"]
    if question := full_floats(a, plan):
        report["numbers_in_32_bits"] = question.text
    if a.json:
        print(json.dumps(report, indent=1))
        return DONE
    print("\n".join(plan.words(report, a.why)))
    if (marks := report.get("thought_marks")) and marks != report.get("why_not"):
        print(f"thoughts  {marks}")
    if notice := report.get("tokenizer_notice"):
        print(f"tokenizer {notice}")
    if notice := report.get("message_text_notice"):
        print(f"look at   {notice}")
    for key, label in (("tokenizer", "tokenizer"), ("stop_list", "stops"), ("message_text", "template")):
        if mend := report.get(key):
            print(f"{label:9} {mend['what']} {mend.get('command', '')}".rstrip())
    if "order" in a.form:
        print(f"steps     decode {pair[0]} -> {pair[1]}")
    if report.get("config", {}).get("mamba_heads") and not report["config"].get("blocks") and not a.prompt_lengths:
        print("write     use --form mamba.step to request this graph")
    if question:
        print(f"look at   {question.text}")
    if report["changed"] and report["rewrite"] not in ("tokenizer", "metadata", "text", "past", "weights"):
        from fast.ready import words
        print("\n".join(words(a.file, any(v for k, v in vars(a).items() if k not in ("command", "file", "run", "why", "json", "seen", "threads", "texture_notice")), choose=bool(question and question.stops))))
    return DONE


def file(a, preparation=None):
    """Writes the new file, reads it again and tests it. The report for programs is written whatever the end is."""
    from fast.new_file import check_names, report_path

    if a.old.startswith("https://"):
        raise Unusable("the command file needs the old file on this machine; only look takes an address")
    if not a.old.endswith(".litertlm"):
        raise Unusable(f"the name {a.old} has to end with .litertlm: the runtime goes by it")
    check_names(a.new, a.json)
    out = report_path(a.json, a.new) if a.json else None
    with preparation or nullcontext():
        return _file(a, out)


def _file(a, out):
    from fast import interrupted
    from fast.new_file import save_report

    started, report = time.monotonic(), {} if getattr(a, "no_command", False) is True else {"command": sys.argv}
    try:
        if not a.past and (legacy := check_decoder(a.old, a)):
            report.update(legacy)
            if legacy["exit"] == FAILED:
                print(legacy["why_not"], file=sys.stderr)
            else:
                print(f"look at   {legacy['why_not']} Nothing was written.")
            return legacy["exit"]
        report["exit"] = rewrite(a, report)
    except BrokenPipeError:
        report.update(changed="output" in report, why_not="The output pipe closed.", exit=FAILED)
        raise
    except BaseException as e:
        known = isinstance(e, (Refused, Unusable))
        report |= interrupted.fields(a) if interrupted.asked(e) else no_change(str(e), exit_code(e)) if known else no_change("The tool has a fault of its own.", FAULT)
        report["changed"] = report["changed"] or os.path.exists(report.get("output", {}).get("path", ""))
        if (way := getattr(e, "way_out", None)) and not getattr(a, "keep_full", False):
            report["numbers_in_32_bits"] = way.text
        raise
    finally:
        if out:
            from fast.report import peak_memory

            report |= {"seconds": round(time.monotonic() - started, 1), "peak_memory_bytes": peak_memory()}
            save_report(out, report)
    return report["exit"]


def no_change(why, code):
    return {"changed": False, "rewrite": "none", "why_not": why, "exit": code}


def rewrite(a, report):
    """The work of `file`; what it learns goes into the report at once."""
    if "order" in a.form and a.in_place:
        raise Unusable("First edit the file, then order the result.")
    if set(a.form) == {"order"} and not a.prompt_lengths and not a.change and not a.context:
        from fast.order_file import write
        return write(a, report)
    from fast import lift, progress
    from fast.message_text import told
    from fast.names import gpu_result, test_command
    from fast.new_file import need_runtime
    from fast.next_steps import try_it
    from fast.pack import digest_of
    from fast.plans import low_scores
    from fast.report import FAST_ALREADY

    print(reading(a), flush=True)
    try:
        plan = plan_of(a, a.old)
        check_proposal(a, plan)
    except lift.TokenRange as error:
        report["sixteen"] = dict(passed=False, sentence=str(error), details=dict(operator=error.operator))
        raise
    if "order" in a.form:
        plan = getattr(plan, "whole", None) or plan  # the order changes the graph, so the whole file is written
    a.gpu_only = plan.gpu_only
    if question := full_floats(a, plan):
        report["numbers_in_32_bits"] = question.text
        if question.stops and (a.change.describe(plan.report()) if a.change else plan.report())["changed"]:
            why = Refused(f"{question.text} Nothing was written.")
            why.front = ""
            raise why
        print(f"look at   {question.text}")
    if "order" in a.form and not hasattr(plan, "new"):
        raise Unusable("First edit the file, then order the result.")
    a.prompt_lengths = a.prompt_lengths or getattr(plan, "requested_lengths", None)  # the note of the new file names them again
    report |= a.change.describe(plan.report()) if a.change else plan.report()
    if (marks := report.get("thought_marks")) and marks != report.get("why_not"):
        print(f"thoughts  {marks}")
    if notice := report.get("tokenizer_notice"):
        print(f"tokenizer {notice}", flush=True)
    for line in told(report):
        print(line, flush=True)
    progress.step("hashing the old file")
    report["input"] = {"path": a.old, "bytes": os.path.getsize(a.old), "sha256": digest_of(a.old)}
    if "order" in a.form and not report["changed"]:
        report.update(changed=True, why_not=None, rewrite="whole")
    if not report["changed"]:
        if warning := getattr(plan, "rank_warning", None):
            print(f"warning   {warning}")
        if TEXT in a.form or a.prompt_lengths and a.why:
            print(*plan.words(report, a.why), "Nothing was written.", sep="\n")
        else:
            print(f"{report.get('why_not') or FAST_ALREADY} Nothing was written.")
        return DONE
    if not a.no_test and report["rewrite"] not in ("tokenizer", "metadata", "past"):
        need_runtime()
    print("\n".join(plan.words(report, a.why)), flush=True)
    if report.get("tokenizer"):
        print(f"tokenizer {WHAT}", flush=True)
    if stops := report.get("stop_list"):
        print(f"stops     {stops['what']}", flush=True)
    passed = write_and_test(a, plan, report)
    if passed is False and (line := low_scores(report.get("test", {}).get("checks", []))) and line.get("faults"):
        passed = second_round(a, line, report)
    print("written   {path}, {bytes} bytes, sha256 {sha256}".format(**report["output"]))
    path = report["output"]["path"]
    finish(report, a, passed)
    if report["rewrite"] in ("tokenizer", "metadata", "past", "weights"):
        if report["rewrite"] == "weights" and passed is None and all(c.get("again", True) for c in report["test"]["checks"]):
            gpu = any(c["name"] == "media" for c in report["test"]["checks"])
            print(f"unchecked The test stopped before it finished. Run it again with {test_command(a.old, path, gpu=gpu)}")
        return DONE if passed else FAILED
    if report["rewrite"] == "text":
        if a.no_test:
            report["test"] = "not run"
            if passed:
                print("answers   Answer checks did not run. Repeat the command with a new output name and omit --no-test.")
        if passed is None:
            test = report["test"]
            reason = next((row["sentence"] for row in test["checks"] if not row.get("finished", True)), None)
            if not a.gpu and "--gpu" in test["verdict"]:
                reason = "No GPU has answered yet. Run the same command with --gpu and a new output name."
            report["why_not"] = reason or test["verdict"]
            print("unchecked " + report["why_not"])
        elif not passed:
            report["why_not"] = report.get("why_not") or why_failed(report)
        return DONE if passed else FAILED
    if plan.gpu_only and passed is not False:
        if a.no_test or a.no_gpu or passed is None:
            code = gpu_result(report, a.old, passed, a.original)
            if a.no_test:
                report["test"] = "not run"
            return code
    if a.no_test and passed:
        print(f"answers   Answer checks did not run. Run {test_command(a.old, path, a.original, gpu=a.gpu)}")
    if passed is None:
        from fast.check import UNSUPPORTED

        if a.no_test or report["test"]["passed"]:
            if not a.no_test:
                from fast.check import GPU_PENDING

                report["test"].update(GPU_PENDING)
            why = f"GPU verification is incomplete. On the target GPU, run {test_command(a.old, path, a.original, gpu=True)}"
        elif report["test"].get("needs_gpu"):
            why = report["test"]["verdict"].replace("Not finished", "GPU verification is incomplete", 1)
        elif any(check.get("again") is False for check in report["test"].get("checks", [])):
            why = report["test"]["verdict"]
        elif report["test"].get("exit") == UNSUPPORTED:
            retry = test_command(a.old, path, a.original, gpu=True)
            why = (
                "The comparison could not finish. If the old graph is broken, use a copy that passes the CPU check required even with --gpu, "
                f"or if a CPU kernel is missing, run on the target GPU with {retry}"
            )
        else:
            why = f"The test stopped before it finished. Run it again with {test_command(a.old, path, a.original, gpu=a.gpu)}"
        report["why_not"] = why
        print(f"unchecked {why}")
    elif not passed:
        report["why_not"] = report.get("why_not") or why_failed(report)
        test = report.get("test", {})
        if any(line["name"] in ("opens", "sixteen") and line["passed"] is False for line in test.get("checks", [])):
            print(test["verdict"])
    if passed:
        print("speed     not timed", *try_it(a.new, a.old), sep="\n")
    if a.no_test:
        report["test"] = "not run"
    return DONE if passed else FAILED


def why_failed(report):
    """One sentence about a new file that is there and did not pass."""
    if not report.get("same_weights", {}).get("same"):
        return "The new file does not hold the weights of the old one."
    failed = [f"{c['name']}: {c['sentence']}" for c in report.get("test", {}).get("checks", []) if c["passed"] is False]
    return "The new file did not pass its test. " + (" ".join(failed) or "The test was broken off.")


def write_and_test(a, plan, report):
    """True when all checks have passed, False when one failed, None when nothing is wrong so far: only a GPU can tell the rest, or the test was stopped."""
    from fast import precision, progress
    from fast.new_file import named_by_result, waiting_name
    from fast.origin import of_a_file
    from fast.pack import need_room

    if not a.no_test and (form := precision.requested(a.form)):
        from fast import sixteen
        from fast.report import peak_memory

        container = plan.old.container if hasattr(plan, "old") else plan.container
        started = time.monotonic()
        line = sixteen.check(container, a.threads, plan, precision.NOTES[form])
        report["sixteen"] = line._asdict() | dict(seconds=time.monotonic() - started, peak_memory_bytes=peak_memory())
        print(sixteen.words(line), flush=True)
        # A range fault rules the file out. For a statistical failure keep a
        # .failed candidate for the GPU, after all ordinary comparisons.
        if line.passed is False and ("mean_kl" not in line.details or "failure" in line.details):
            raise Refused(line.sentence)

    size, waiting = plan.output_bytes(), waiting_name(a.new)
    temporary = report["needs"].get("with_test", {}).get("temporary_disk_bytes", max(size, report["input"]["bytes"]))
    need_room(a.new, size, 0 if a.no_test else temporary)
    progress.step("writing the new file")
    source = plan.source if report["rewrite"] == "text" else None
    if "order" in a.form:
        from fast.order_file import Order, check_options
        check_options(plan.old.model)
        plan.schedule = Order(report)
        report["asked_for"] = [*report["asked_for"], "order"]
    report["output"] = plan.write(waiting, of_a_file(a, report["input"]["sha256"], source))
    report["input"]["sections_checked_by_sha256"] = a.change.hashes if a.change else plan.hashes_checked
    with named_by_result(a.new, report["output"]):
        if "order" in a.form:
            from fast.container import Container
            plan.schedule.check_written(Container(waiting), plan.old.config)
        passed = report["output"]["passed"] = is_right(a, plan, waiting, report)
        failed_scores = passed is not False and report.get("sixteen", {}).get("passed") is False
        if failed_scores:
            report["why_not"] = report["sixteen"]["sentence"]
            passed = report["output"]["passed"] = False
    if failed_scores:
        path = report["output"]["path"]
        verdict = f"FAILED    {path} failed the simulated score check. {report['why_not'].rstrip('.')}. Keep the old file."
        test = report["test"]
        test["checks"].append({"name": "sixteen", "passed": False, "sentence": report["why_not"]})
        test.update(passed=False, exit=FAILED, new=path, verdict=verdict)
        test.pop("needs_gpu", None)
    return passed


def second_round(a, line, report):
    """The same file with another attention, for a model whose scores are too low for the kernels of a GPU. The first file goes away."""
    from fast.plans import other_attention
    from fast.rewrite import BLOCK

    remember(report, line, a)
    forms = other_attention(line)
    print(f"again     that form is not for this model, so the file is written once more with {' and '.join(forms)}", flush=True)
    if not a.form and report["form"]["decode"].get("linear_attention") == "block":
        forms.insert(0, BLOCK)
    try:
        plan = plan_of(a, a.old, forms)
    except (Refused, Unusable) as e:
        print(f"FAILED    {e}")
        return False
    os.remove(report["output"]["path"])
    report["first_round"]["removed"] = True
    for key in ("test", "output", "where", "same_weights", "why_not"):
        report.pop(key, None)
    report |= a.change.describe(plan.report()) if a.change else plan.report()
    return write_and_test(a, plan, report)


def is_right(a, plan, path, report):
    """Reads the new file again: are all numbers those of the old file, and are the answers of the released runtime the same? See write_and_test."""
    from fast import progress
    from fast.check_opens import reason_not_to_ask
    from fast.check_stopped import NotFinished, resource_issue
    from fast.plans import answered_on_gpu

    try:
        progress.step("reading the new file again")
        if report.get("tokenizer"):
            from fast.check_line_ends import check

            runtime = not a.no_test and is_here("litert_lm") and is_here("jinja2")
            report["tokenizer"]["checked"] = check(plan.lines, path, runtime, plan.stops and plan.stops.tokenizer)
        head = a.change.check(path) if a.change else None
        comparison = {"checked_embedder": True} if a.change and a.change.embedder_tables and not report["taken"] else {}
        same = report["same_weights"] = plan.compare(path, **comparison)
        if a.change:
            same["head"] = head
            rounded = "output matrix and its tied token table" if same["head"]["tied"] else "output matrix"
            same["compared_with"] = f"the old graph with the original {rounded} rounded to INT4"
            worst = same["head"]["furthest_in_steps"]
            rest = "All other weights match the input file." if same["same"] else "Other weights differ from the input file."
            print(f"numbers   Largest checkpoint error for the INT4 {rounded} is {worst:.8g} scale steps. {rest}", flush=True)
        else:
            what = "every byte of the weights as before" if same["same"] else "the weights are NOT as before"
            if same.get("centred_biases") and same["same"]:
                what = "all weights match after exact shifts of the expert ranking biases"
            if same.get("lifted"):
                what = "the same codes and the same weights after undoing the powers of two"
            if report["rewrite"] == "text":
                print("sections  The two text sections match the plan. Every other section matches OLD.", flush=True)
            else:
                print(f"numbers   the new file, read again: {what}", flush=True)
        if report["rewrite"] == "tokenizer":
            report["test"] = {"passed": same["same"], "tokenizer_only": not (plan.stops and plan.stops.section)}
            return same["same"]
        if report["rewrite"] in ("metadata", "past"):
            report["test"] = {"passed": same["same"], "metadata_only": True}
            print("sections  The chat settings match the plan. Every other section matches OLD.")
            return same["same"]
        if report["rewrite"] == "weights":
            sentence = "No runtime has read the new file."
            if not a.no_test:
                from fast.check_media import compare
                from fast.outside_weights import asks

                progress.step("asking both files about a picture or a sound on a CPU")
                moved = {kind: kind in report["cpu_rounds_more"] for kind in map(asks, report["moved_bytes"])}
                sentence = compare(a.old, path, a.threads, moved)
            report["test"] = {"passed": True, "weights_moved_only": True, "runtime": sentence}
            print("answers   " + sentence, flush=True)
            return True
        if same["same"] and a.json:
            progress.step("listing where every weight lies in both files")
            report["where"] = a.change.where(path, plan) if a.change else plan.where(path)
        if not same["same"] or a.no_test:
            passed = same["same"]
        else:
            progress.step("checking the new file")
            if a.change:
                from fast.plans import test_written

                passed = test_written(a.old, path, a.new, a.gpu, a.threads, report, a.change, no_gpu=reason_not_to_ask(a))
            else:
                passed = plan.test(a.old, path, a.new, a.gpu, a.threads, report, no_gpu=reason_not_to_ask(a))
        if not passed:
            return passed
        return True if plan.gpu_only or answered_on_gpu(report) or not plan.needs_gpu else None
    except (NotFinished, OSError) as e:
        why = str(e) if isinstance(e, NotFinished) else resource_issue(e)
        if not why:
            raise
        name = "tokenizer" if report.get("tokenizer") and "checked" not in report["tokenizer"] else "test"
        if isinstance(e, NotFinished) and e.check:
            name = e.check
        check = {"name": name, "passed": False, "sentence": why, "finished": False}
        if isinstance(e, NotFinished) and not e.again:
            check["again"] = False
        report["test"] = {"passed": False, "finished": False, "checks": [check], "verdict": why, "exit": FAILED}
        report["why_not"] = why
        print(f"{name:9} STOPPED {why}", flush=True)
        return None
    except Refused as e:  # behind the writing this is a failed check, and no model of another kind
        report["why_not"] = str(e)
        print(f"FAILED    {e}")
        return False


def arguments():
    from fast.check import add_gpu_options
    from fast.prompt_lengths import add_to as add_prompt_lengths

    parser = argparse.ArgumentParser(prog="fast.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parsers = parser.add_subparsers(dest="command", required=True)
    p = parsers.add_parser("look", help="what a file is and what would change")
    p.add_argument("file", metavar="FILE", help="a .litertlm file, or its https address")
    p.add_argument("--json", action="store_true", help="print a report for programs")
    add_forms(p, finished=True)
    add_prompt_lengths(p)
    add_open_context(p)
    add_in_place(p)
    add_original(p)
    p.set_defaults(run=look)
    p = parsers.add_parser("file", help="write the faster file",
                           epilog="--form activations.fp16 and --form activations.fp16_fp32_accum run sixteen OLD first unless you give --no-test. "
                           "Above 4,096 tokens use the latter with LiteRT-LM 0.21.0 or later. A range fault stops the write. "
                           "If only the simulated token scores fail, the candidate keeps the .failed.litertlm suffix for GPU testing.")
    p.add_argument("old", metavar="OLD", help="the .litertlm file; it stays as it is")
    p.add_argument("new", metavar="NEW", help="the file to write; its name ends with .litertlm, and nothing of that name may be there")
    p.add_argument("--json", metavar="REPORT", help="write a report for programs into this new file")
    p.add_argument("--no-command", action="store_true", help="omit the command line from JSON. Other fields can still contain names and paths")
    add_forms(p, finished=True)
    add_prompt_lengths(p)
    add_open_context(p)
    add_in_place(p)
    add_original(p)
    add_gpu_options(p)
    p.add_argument("--no-test", action="store_true", help="do not run the released runtime on the new file")
    add_threads(p)
    p.set_defaults(run=file)
    for command, (module, function, text) in OTHERS.items():  # loaded only when they are called: they need packages of their own
        if sys.argv[1:2] == [command] or command == "test" and sys.argv[1:2] == ["check"]:
            add = getattr(importlib.import_module(module), function)
            if command == "pick":
                add(parsers, write_and_test)
            else:
                add(parsers)
        else:
            parsers.add_parser(command, help=text)
    return parser


def arguments_of_draft(words):
    """The options of `draft`, for the second file of `model`: arguments() adds only those of the command that was typed."""
    from fast.draft_command import add_draft_command

    parser = argparse.ArgumentParser()
    add_draft_command(parser.add_subparsers(dest="command"))
    return parser.parse_args(words)


def exit_code(error):
    return REFUSED if isinstance(error, Refused) else UNUSABLE


# The proof multiplies many small matrices, and more threads of the library of numpy would mostly wait for each other. The library reads
# this when it is loaded: OpenBLAS the first name, the one of a Mac the second. A number that is set already stays.
ONE_THREAD = "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"


def main():
    try:
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(errors="backslashreplace")
        try:
            return _main()
        finally:
            # argparse can exit with its help text still buffered.
            sys.stdout.flush()
    except BrokenPipeError:
        # Python flushes both streams again on exit.
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except BrokenPipeError:
                with open(os.devnull, "w") as sink:
                    os.dup2(sink.fileno(), stream.fileno())
        return FAILED


def _main():
    if why := not_ready():
        print(why, file=sys.stderr)
        return UNUSABLE
    for name in ONE_THREAD:
        os.environ.setdefault(name, "1")
    if sys.argv[1:2] == ["model"]:
        # The model command shares independent jobs across workers, including the column loop in text rounding.
        for name in (*ONE_THREAD, "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
            os.environ[name] = "1"
        from fast.loops import choose

        choose(sys.argv[2:])
    from fast import interrupted

    words = sys.argv[1:]
    if words[:1] == ["ask"]:
        # A bare --think before MODEL must leave both positional arguments in place.
        for i, word in enumerate(words[:-1]):
            if word == "--":
                break
            if word == "--think" and words[i + 1] not in ("on", "off"):
                words[i] = "--think=on"
    a = arguments().parse_args(words)
    interrupted.listen()
    try:
        from fast.progress import told

        checking = a.command == "sixteen" or a.command == "file" and not a.no_test and any("activations." in name for name in a.form)
        with told(interval=25 if checking else None):
            if a.command in ("look", "file"):
                from fast.arguments import keep_full

                keep_full(a)
            if a.command == "look" and not a.past and (legacy := check_decoder(a.file, a)):
                print(json.dumps(legacy) if a.json else "look at   " + legacy["why_not"])
                return DONE
            if TEXT in getattr(a, "form", ()) or a.command in ("look", "file") and a.past:
                return a.run(a)
            if a.command in ("look", "file") and a.template:
                raise Unusable(f"Give --template together with --form {TEXT}, because only that form changes the chat template.")
            for form in (FORM, STOPS, THOUGHTS, MESSAGES):
                if form in getattr(a, "form", ()) and len(a.form) > 1:
                    raise Unusable(f"Give --form {form} alone to keep the graph as it is.")
            if getattr(a, "original", None) is not None or getattr(a, "keep_table", False) or "head.int4" in getattr(a, "form", ()):
                from fast.head4 import prepared

                if a.command == "file":
                    return a.run(a, prepared(a))
                with prepared(a):
                    return a.run(a)
            code = a.run(a)
            if a.command in ("draft", "tune", "pick") and code == DONE and getattr(a, "new", None):
                from fast.message_text import copied

                for line in filter(None, (inherited(a), copied(a.new))):
                    print(f"look at   {line}")
            if a.command == "model" and code == DONE:
                from fast.second_file import write

                write(a, arguments_of_draft)
            return code
    except BrokenPipeError:
        raise
    except BaseException as e:
        sys.stdout.flush()  # so that the sentence stands last, also where both go into one log
        if interrupted.asked(e):
            print(interrupted.sentence(a), file=sys.stderr)
            return interrupted.exit_code()
        if not isinstance(e, (Refused, Unusable)):
            traceback.print_exc()
            print("This is a fault of the tool, not of your file. Please report it with the lines above.", file=sys.stderr)
            if a.command == "look" and a.json:
                print(json.dumps({"taken": False} | no_change("The tool has a fault of its own.", FAULT), indent=1))
            return FAULT
        way = None if getattr(a, "keep_full", False) else getattr(e, "way_out", None)
        if a.command == "look" and a.json:
            more = {"numbers_in_32_bits": way.text} if way else {}
            print(json.dumps({"taken": False} | getattr(a, "seen", {}) | no_change(str(e), exit_code(e)) | more, indent=1))
        else:
            front, asked = "", " and ".join(getattr(a, "form", None) or ())
            if isinstance(e, Refused) and a.command in ("look", "file") and not (a.original or a.past) and getattr(e, "front", True):
                front = CAN_NOT.replace("This tool", f"With {asked} this tool") if asked else getattr(e, "front", CAN_NOT)
            print(f"{e} {way.text}" if way else f"{front}{e}", file=sys.stderr)
        return exit_code(e)


if __name__ == "__main__":
    sys.exit(main())
