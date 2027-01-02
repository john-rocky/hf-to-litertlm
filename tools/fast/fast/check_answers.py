"""Run the answer tasks that fit in the available context.

Seven small tasks: three sentences to complete, one question through the chat template of the file, and three long numbers to copy
from further and further back. On a CPU one number more goes through each prompt graph that these do not call. Every file is asked in a
process of its own, so that a crash of the runtime is an answer too.
A run that is stopped from outside, or for lack of time or memory, is none: it is made once more, and then the line says "not finished".
Ask the old file about misses and template failures. For a head replacement or temporary INT4 comparison, run all applicable tasks in both files.
A missed long number can pass if both files score the correct continuation within tolerance.

With --gpu both files also say how likely they find each token of an ordinary text. Words can stay the same when the numbers are wrong,
and a small model may get no task right at all. When the two do not agree there, the old file on a CPU tells which of them is wrong."""
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

from .answer_tasks import ALL, ALL_TASKS, CHANCES, CHAT, COPY_NUMBERS, COUNTS, EXAMPLE, GRAPHS, NUMBERS, SCORE_NUMBERS, SPARE, TEMPLATE, THROUGH, TOO_LONG, TOO_SLOW
from .check import _own_process
from .check_file import File, Line
from .check_stopped import LIMIT, NotFinished, Stopped, decoded, not_finished, raise_own_fault, reason, resource_issue, retry, twice
from .errors import Refused, Unusable
from .given import opened
from .prompt_graphs import not_reached, too_slow

OTHER_PIECES = "The scores of single tokens were not compared, because the two tokenizers cut the same text into different tokens"
KERNEL_FAILURE = "the GPU path went on after an error"
BOTH_KERNELS = "one kernel does not compile in either file, so this GPU path cannot check them"
STATUS = re.compile(r"\b(RESOURCE_EXHAUSTED|DEADLINE_EXCEEDED|INVALID_ARGUMENT|UNIMPLEMENTED|FAILED_PRECONDITION|OUT_OF_RANGE|NOT_FOUND): .*")  # the runtime's reason
APART = 0.1  # two files are not the same when the logarithms of the chances differ by more than this for the average token
FAR = 0.4  # the same between a GPU and a CPU, where files with 8 bits round the inputs of every product: two right ones lie 0.2 apart
ONE_TOKEN = 10  # a single token may lie so many times as far apart. In two right files of a 4B model with 8 bits the furthest of 250 tokens was 0.5 apart,
# and 0.3 in one file that read its prompt at once and in two parts
NEWER = "update litert-lm (pip install -U litert-lm) and try again, or test on another machine"
EMPTY = "The runtime gave an empty reply to the chat question."
CONTEXT = {"cpu": 1024, "gpu": 2816}  # a graph that rounds its positions to 16 bits goes wrong behind 2,048 tokens, on a GPU only
ADAPTER = re.compile(r"Selected adapter: (.*?), arch=.*?adapterType=([^\n]*)")  # the line in which the runtime names what runs its GPU kernels


def common_room(old, new):
    return min(opened(file.decoder.slots()) for file in (old, new))


def answers(path, backend="cpu", threads=8, *, example=None):
    """([(task, what the file says, whether that is right)], [prompt graphs that did not run], [tasks that it has no room for],
    ([tasks], [prompt graphs]) that this machine is too slow for, what ran it) for a single file, such as one that was made from the original model."""
    context = min(opened(File(path).decoder.slots()), CONTEXT[backend])
    extra = (False, example) if example is not None else ()
    found, error, adapter = _ask(path, context, backend, threads, ALL, None if backend == "cpu" else (), *extra)
    if isinstance(error, Stopped):
        raise NotFinished(*twice(f"The run of {path}", error))
    if error:
        raise Unusable(f"The released runtime does not get through {path}: {error}")
    found.pop(NUMBERS, None)
    found.pop(COUNTS, None)
    graphs = found.pop(GRAPHS, {"not_reached": []})
    slow = [ALL_TASKS[n] for n in found.pop(TOO_SLOW, [])], graphs.get(TOO_SLOW, [])
    if message := found.pop(TEMPLATE, None):
        raise Unusable(f"The released runtime can not use the chat template of {path}: {message}")
    too_long = [EXAMPLE if example is not None and ALL_TASKS[n] == CHAT[0] else ALL_TASKS[n] for n in found.pop(TOO_LONG, [])]
    return [(task, text, right) for task, (right, text) in found.items()], graphs["not_reached"], too_long, slow, adapter


def needs_copies(old, slots, threads):
    """Only fall back for the CPU's datatype or allocation refusal on an actual INT2 file."""
    _, error, _ = _ask(old, min(opened(slots), CONTEXT["cpu"]), "cpu", threads, "0", ())
    if isinstance(error, Stopped):
        raise NotFinished(*twice("the run of the old file on a CPU", error))
    if error and ("unsupported datatype (int2)" in error.lower() or "failed to allocate tensors" in error.lower()):
        return True
    if error:
        raise Refused(f"the runtime could not run the old file on a CPU: {error}")
    return False


def cpu_answers(old, new, slots, threads):
    from .int2 import NOTE, copies, has_int2

    try:
        if has_int2(old) and needs_copies(old.path, slots, threads):
            with copies(old.path, new.path) as paths:
                line = compare_answers(*paths, slots, "cpu", threads, both=True)
                sentence = f"{NOTE}. {line.sentence[:1].upper()}{line.sentence[1:]}"
                return line._replace(sentence=sentence, details=line.details | {"int2_copies": True})
    except NotFinished as why:
        return not_finished(str(why), why.again)
    except BrokenPipeError:
        raise
    except (OSError, Unusable, Refused) as why:
        if issue := resource_issue(why):
            return not_finished(issue)
        return Line(False, f"could not check INT2 answers on a CPU. {why}")
    return compare_answers(old.path, new.path, slots, "cpu", threads)


def visible_tokens(path, line):
    """Report an empty reply to the chat question, and special tokens in it, even on a correct task."""
    from .check_text import LlmMetadata, _pieces
    from .reply_channels import stored_marks

    if line.details.get("chat_template"):  # The question ran as a plain completion.
        return line
    everything = line.details.get("tasks", ())
    tasks = [task for task in everything if task["task"] == CHAT[0]]
    if not tasks or not Path(path).is_file():
        return line
    special, named = set(), False
    for (kind, _), data in File(path).others().items():
        if kind == "HF_Tokenizer_Zlib":
            tokenizer = json.loads(zlib.decompress(data[8:]))
            special.update(t["content"] for t in tokenizer.get("added_tokens") or [] if t.get("special"))
        elif kind == "SP_Tokenizer":
            special.update(token for token, control in _pieces(data.tobytes()) if control)
        elif kind == "LlmMetadataProto":
            named = bool(stored_marks(LlmMetadata.FromString(data.tobytes())))
    warnings, leaks = [], []
    if empty := [task for task in tasks if not task["new"].strip()]:
        # A model without training can end its reply at once, and OLD can have the same fault. That says nothing about the new file.
        answers_elsewhere = any(task["right"] for task in everything) and all(task.get("old", "-").strip() for task in empty)
        if named or answers_elsewhere:
            return Line(False, EMPTY, line.details)
        warnings.append(EMPTY)
    for task in tasks:
        found = sorted(token for token in special if token and token in task["new"])
        if found:
            leaks.append({"task": task["task"], "tokens": found})
    details = line.details
    if leaks:
        names = sorted({token for leak in leaks for token in leak["tokens"]})
        warnings.append("Visible replies contain special tokens " + ", ".join(map(repr, names)) + ".")
        details = details | {"visible_special_tokens": leaks}
    return Line(line.passed and not (named and leaks), "\nlook at   ".join([line.sentence, *warnings]), details)


def compare_answers(old, new, slots, backend, threads, old_on_cpu=False, both=False, changed=False, *, gpu_only=False):
    line = _compare_answers(old, new, slots, backend, threads, old_on_cpu, both, changed, gpu_only)
    return visible_tokens(new, line)


def _compare_answers(old, new, slots, backend, threads, old_on_cpu, both, changed, gpu_only):
    """`slots` is the length of the cache. Use the CPU as a reference where the old file's state layout cannot run on the GPU."""
    context = min(opened(slots), CONTEXT[backend])
    reference = "cpu" if old_on_cpu else backend
    also = CHANCES if backend == "gpu" or changed else ""  # otherwise the CPU already compared logits with the same weights
    find = None if backend == "cpu" else ()  # the prompt graphs that the tasks do not call
    mine, error, adapter = _ask(new, context, backend, threads, ALL + also, find)
    place, gpu = _place(backend, adapter)
    if isinstance(error, Stopped):
        return not_finished(*twice(f"the run of the new file on {place}", error))
    if error:
        if old_on_cpu:
            return Line(False, f"the runtime does not get through the new file on {place}: {error}", {"backend": backend, "adapter": adapter, "gpu": gpu})
        _, same, _ = _ask(old, context, reference, threads, ALL, find)
        if error.startswith(KERNEL_FAILURE) and same and same.startswith(KERNEL_FAILURE):
            return not_finished(BOTH_KERNELS, again=False)
        blame = "; the old file does not run here either, so this may be the machine" if same else ""
        details = {"backend": backend, "adapter": adapter, "gpu": gpu} | ({"now": NEWER} if same else {})
        return Line(False, f"the runtime does not get through the new file on {place}: {error}{blame}", details)
    chances, message = mine.pop("chances", None), mine.pop(TEMPLATE, None)
    numbers, counts = mine.pop(NUMBERS, {}), mine.pop(COUNTS, {})
    graphs = mine.pop(GRAPHS, {"asked": [], "not_reached": []})
    left, slow = mine.pop(TOO_LONG, []), mine.pop(TOO_SLOW, [])
    wrong = [task for task, (right, _) in mine.items() if not right]
    line = f"on {place} the new file gets {len(mine) - len(wrong)} of {len(mine)} small tasks right" + (f" (wrong: {', '.join(wrong)})" if wrong else "")
    template = {"works": False, "message": message, "in_both_files": None} if message else None
    details = {"backend": backend, "adapter": adapter, "gpu": gpu, "context": context, "chat_template": template,
               "tasks": [{"task": task, "new": text, "right": right} for task, (right, text) in mine.items()]}
    for entry in details["tasks"]:
        if entry["task"] in counts:
            entry["tokens"] = counts[entry["task"]]
    details |= {"graphs_not_called": graphs["not_reached"], "left_out": [ALL_TASKS[n] for n in left]}
    if slowly := too_slow(slow, graphs.get(TOO_SLOW, [])):
        details["too_slow"] = [ALL_TASKS[n] for n in slow] + graphs.get(TOO_SLOW, [])
    through = "".join(f", 1 number through {graph}" for graph, *_ in graphs["asked"])
    silent = f"; {not_reached(graphs['not_reached'])}" if graphs["not_reached"] else ""
    everything = f"{line} (3 sentences, 1 chat question, 3 long numbers up to {context:,} tokens{through})"
    if left:
        everything = line = f"{line}; {len(left)} left out, because the files have no room for them"
    if slowly:
        everything = line = line + slowly
    if not mine:
        raise Refused(f"No answer task fits in the test's {context}-token context. Use a matching pair of files with a larger supported context.")
    mine_scores = chances[1] if chances else None
    if also and not _valid_scores(mine_scores):
        return Line(False, NO_SCORES, details)
    details.update(old_backend=None, asked_new=len(mine), right_new=len(mine) - len(wrong))
    if not wrong and not also and not message and not both:
        return Line(True, everything + silent, details)
    tasks = dict(zip((n for n in ALL if n not in left and n not in slow), mine))
    again = "".join(n for n, task in tasks.items() if task in wrong or (message and task == CHAT[0]))
    old_graphs = [x for x in graphs["asked"] if THROUGH + x[0] in wrong]
    if both or changed:
        again, old_graphs = "".join(n for n in ALL if n not in slow), graphs["asked"]
    theirs, error, old_adapter = _ask(old, context, reference, threads, again + also, old_graphs)
    kernel_failed = reference == "gpu" and error and error.startswith(KERNEL_FAILURE)
    if kernel_failed and gpu_only:
        return not_finished("The GPU could not compile a kernel of the old file. Try another GPU")
    if kernel_failed:
        old_on_cpu, reference = True, "cpu"
        theirs, error, old_adapter = _ask(old, context, reference, threads, again + also, old_graphs)
    details["old_attempt"] = reference
    if not error:
        details.update(old_backend=reference, old_adapter=old_adapter)
        if old_on_cpu:
            details["cpu_reference"] = "old GPU kernel failed" if kernel_failed else "old graph needs a CPU"
    if isinstance(error, Stopped):
        stopped = not_finished(*twice(f"{line}; the run of the old file", error))
        return stopped._replace(details=details | stopped.details)
    if error:
        if reference == "cpu":
            return Line(False, f"{line}, and the old file cannot be asked on a CPU: {error}", details | {"now": NEWER})
        return Line(False, f"{line}, and the old file does not run: {error}", details | {"now": NEWER})
    old_result = theirs.pop(GRAPHS, {})
    old_counts = theirs.pop(COUNTS, {})
    if old_result.get("not_reached"):
        details["old_graphs_not_called"] = old_result["not_reached"]
    no_room, no_time = ([tasks[n] for n in theirs.pop(kind, []) if n in tasks] for kind in (TOO_LONG, TOO_SLOW))
    no_time.extend(THROUGH + graph for graph in old_result.get(TOO_SLOW, []))
    prompts = theirs.pop(NUMBERS, {})
    repeat = {task: numbers[task] for task in wrong if task in numbers and task in theirs and theirs[task][0] and numbers[task] != prompts.get(task)}
    if repeat:
        copied, error, _ = _ask(old, context, reference, threads, repeat, old_graphs, True)
        if isinstance(error, Stopped):
            return not_finished(*twice(f"{line}. The second run of the old file", error))
        if error:
            return Line(False, f"{line}. The old file could not read the new prompt: {error}", details)
        no_room.extend(copied.pop(TOO_LONG, []))
        old_counts.update(copied.pop(COUNTS, {}))
        copied.pop(NUMBERS, None)
        theirs.update(copied)
    if omitted := no_room + no_time:
        details.update(old_left_out=omitted, old_no_room=no_room, old_too_slow=no_time)
        details["tasks"] = [entry for entry in details["tasks"] if entry["task"] not in omitted]
        for task in omitted:
            mine.pop(task)
            theirs.pop(task, None)
        wrong = [task for task in wrong if task in mine]
        notice = ". ".join(["With the tokenizer of the old file there was no room for: " + ", ".join(no_room)] * bool(no_room)
                           + ["This machine is too slow to ask the old file for: " + ", ".join(no_time)] * bool(no_time))
        if not mine:
            raise Refused(f"{notice}. No tasks fit in both files.")
        everything = line = f"{notice}. On {place} the new file gets {len(mine) - len(wrong)} of {len(mine)} remaining tasks right"
    for entry in details["tasks"]:
        if entry["task"] in old_counts:
            entry["old_tokens"] = old_counts[entry["task"]]
        key = entry["task"]
        if key in theirs:
            entry["old_right"], entry["old"] = theirs[key]
    if missing := set(wrong) - theirs.keys():
        return Line(False, f"{line}. The old file did not answer {', '.join(sorted(missing))}.", details)
    alike, same = silent, theirs.pop(TEMPLATE, None)
    if kernel_failed:
        alike += ". A kernel of the old file did not compile on the GPU path, so the old file ran on a CPU"
    elif old_on_cpu:
        alike += "; the old file ran on a CPU"
    if message:
        template["in_both_files"] = bool(same)
        if not same:
            return Line(False, f"the runtime can not use the chat template of the new file ({message}), and it can use the one of the old file", details)
        alike += f"; asked without the chat template: the runtime can not use the one in this file ({message}), in the old file as in the new one"
    if also:
        old_scores = theirs.pop("chances")[1]
        different_lengths = len(mine_scores) != len(old_scores)
        details["score_tokens"] = {"new": len(mine_scores), "old": len(old_scores)}
        if changed:
            if different_lengths:
                found = Line(True, OTHER_PIECES)
            else:
                apart = _apart(mine_scores, old_scores)
                if apart is None:
                    return Line(False, "the files did not give comparable scores for the same text", details)
                found = Line(True, f"mean absolute difference in log scores {apart:.6g} over {len(mine_scores)} tokens", {"apart": apart})
            if set(theirs) != set(mine):
                return Line(False, "the files did not answer the same tasks", details)
            before = sum(t["old_right"] for t in details["tasks"])
            details.update(old_right=before, new_right=len(mine) - len(wrong))
            alike += f", the old file gets {before} right"
        elif old_on_cpu:
            found = _cpu_reference(mine_scores, old_scores)
        else:
            found = _compare_chances(old, mine_scores, old_scores, context, threads, gpu_only)
        details |= found.details
        if not found.passed:
            return found._replace(sentence=f"on {place} {found.sentence}", details=details)
        alike += f". {found.sentence[0].upper()}{found.sentence[1:]}"
    if not wrong:
        return Line(True, everything + alike, details)
    lost = [task for task in wrong if theirs[task][0]]
    if lost:
        old_right = {task: f"the old file gets this one right: {task} (the new one says {mine[task][1][:60]!r})" for task in lost}
        if changed or old_on_cpu or also and different_lengths:
            line, alike = line + alike, ""
        if strict := next((task for task in lost if task not in numbers), None):
            return Line(False, f"{line}; {old_right[strict]}", details)
        limit = FAR if old_on_cpu else APART
        checked = {entry["task"]: entry for entry in details["tasks"] if entry["task"] in old_right}
        for entry in checked.values():
            entry.update(apart=None, limit=limit)
        # Both files score the same continuation. Use a space only if the old reply has one, since it can add a token.
        wanted = {task: (text, (" " if theirs[task][1].startswith(" ") else "") + number) for task, (text, number) in numbers.items() if task in checked}
        scores = []
        for path, name, on, prompts in ((new, "new", backend, find), (old, "old", reference, old_graphs)):
            scored, error, _ = _ask(path, context, on, threads, wanted, prompts)
            if error:
                fault = f"{line}; {old_right[lost[0]]}"
                if isinstance(error, Stopped):
                    stopped = not_finished(*twice(f"{fault}. Scoring the right number in the {name} file", error))
                    return stopped._replace(details=details | stopped.details)
                return Line(False, f"{fault}. The {name} file could not score the right number: {error}", details)
            scores.append(scored)
        passed, words = _number_distances(*scores, checked, old_right, limit)
        if changed and details["new_right"] < details["old_right"]:
            passed = False
        return Line(passed, f"{line}; {'; '.join(words)}{alike}", details)
    if changed:
        return Line(True, line + alike, details)
    different = sum(theirs[task][1] != mine[task][1] for task in wrong)
    words = f"with other words in {different}" if different else "in the same words"
    if len(wrong) == len(mine) and not omitted:
        where = f"with the new file on {place} and the old file on a CPU" if old_on_cpu else f"on {place}"
        text = f"{where} the runtime opens both files and runs them, but neither gets any of {len(mine)} small tasks right ({words})"
        return Line(True, text + ("" if also else ", so this line shows no more than that") + alike, details)
    return Line(True, f"{line}, and the old file gets the others wrong too, {words}{alike}", details)


def _number_distances(mine, theirs, checked, old_right, limit):
    """Whether both files find each token of the right numbers about as likely, and a sentence for each number. A fault at one place only
    would hide in the average, so the token that is furthest apart counts by itself too."""
    words, passed = [], True
    for task, entry in checked.items():
        a, b = mine[task][1], theirs[task][1]
        apart = entry["apart"] = _apart(a, b) if a and len(a) == len(b) else None
        most = entry["apart_at_most"] = None if apart is None else max(abs(x - y) for x, y in zip(a, b))
        close = apart is not None and apart <= limit and most <= ONE_TOKEN * limit
        passed &= close
        likely = "both files find the right number about as likely" if close else "the two files do not find the right number as likely"
        numbers = "no scores that can be compared"
        if apart is not None:
            numbers = f"logarithms {apart:.2g} apart for the average token, {most:.2g} at most; limits {limit:g} and {ONE_TOKEN * limit:g}"
        words.append(f"{old_right[task]}, {'but' if close else 'and'} {likely} ({numbers})")
    return passed, words


NO_SCORES = "the new file has no result for an ordinary text (not a number)"


def _valid_scores(scores):
    return scores is not None and len(scores) > 0 and all(isinstance(s, (int, float)) and math.isfinite(s) for s in scores)


def _cpu_reference(mine, theirs):
    """Compare the chances of the same text across the two backends."""
    if not _valid_scores(mine):
        return Line(False, NO_SCORES, {"apart": None})
    if len(mine) != len(theirs):
        return Line(True, OTHER_PIECES)
    apart = _apart(mine, theirs)
    details = {"from_the_old_file_on_a_cpu": {"new": apart}, "limit_there": FAR}
    if apart is None:
        return Line(False, "the files do not give comparable scores for an ordinary text", details)
    return Line(apart <= FAR, f"the scores of an ordinary text differ by {apart:.3f} from the old file on a CPU (limit {FAR:g})", details)


def _compare_chances(old, mine, theirs, context, threads, gpu_only=False):
    """A Line about the chances of a text on a GPU, `mine` of the new file and `theirs` of the old one.

    When they do not agree, one of the files goes wrong there, and it can be the old one. The judge is the old file on a CPU, which
    computes in 32 bits. The new file can not be the judge: a fault in its graph would be the same on both, and laid to the old file."""
    if not _valid_scores(mine):
        return Line(False, NO_SCORES, {"apart": None})
    if len(mine) != len(theirs):
        return Line(True, OTHER_PIECES)
    apart = _apart(mine, theirs)
    if apart is not None and apart <= APART:
        text = f"it finds the tokens of a text as likely as the old one does (logarithms {apart:.3f} apart, limit {APART:g})"
        return Line(True, text, {"apart": apart})
    fault = "the old file has no result for an ordinary text (not a number)"
    if apart is not None:
        fault = f"the new file finds the tokens of a text more or less likely than the old one: logarithms {apart:.2g} apart, limit {APART:g}"
    if gpu_only:
        return Line(False, fault, {"apart": apart})
    found, error, _ = _ask(old, context, "cpu", threads, CHANCES)
    if isinstance(error, Stopped):
        return not_finished(*twice(f"{fault}. The run of the old file on a CPU, which tells the wrong one,", error))
    if error:
        return Line(False, f"{fault}; which of them is wrong is not known, because the old file does not run on a CPU: {error}", {"apart": apart, "now": NEWER})
    right = found["chances"][1]
    if len(right) != len(mine):
        return Line(False, f"{fault}. The CPU returned a different number of token scores.", {"apart": apart})
    from_cpu = {"old": _apart(theirs, right), "new": _apart(mine, right)}
    details = {"apart": apart, "from_the_old_file_on_a_cpu": from_cpu, "limit_there": FAR, "tokens_in_front": context - SPARE - len(right)}
    if from_cpu["new"] is None:
        return Line(False, f"{fault}; the old file has no result on a CPU either", details | {"now": "look for another old file, this one gives no numbers"})
    old_far = "no result at all" if from_cpu["old"] is None else f"{from_cpu['old']:.2g}"
    numbers = f"(logarithms from what the old file gives on a CPU: old {old_far}, new {from_cpu['new']:.2g}, limit {FAR:g})"
    if from_cpu["new"] <= FAR and (from_cpu["old"] is None or from_cpu["old"] > FAR):
        return Line(True, f"behind {details['tokens_in_front']:,} tokens of text the OLD file goes wrong there, and the new one does not {numbers}", details)
    return Line(False, f"{fault} {numbers}", details)


def _apart(mine, theirs):
    """How far the logarithms of the chances lie apart for the average token, or None when one of them is not a number."""
    if not theirs or not all(map(math.isfinite, [*mine, *theirs])):
        return None
    return sum(abs(x - y) for x, y in zip(mine, theirs, strict=True)) / len(theirs)


def _adapter(log):
    """What runs the kernels for a GPU: {"name", "software"}, or None when the log does not say it."""
    found = ADAPTER.search(log)
    return found and {"name": found[1], "software": bool(re.search("cpu|software", found[2], re.I))}


def broken_kernel(log):
    """LiteRT-LM 0.21.0 goes on without a kernel that does not compile, and its answers are then wrong or empty. Only the log tells."""
    for pattern in (r"Error while parsing WGSL.*|\[Invalid (?:ShaderModule|ComputePipeline).*",
                    r"\b(?:Validation error|Shape mismatch|Invalid ShaderModule|Invalid shader module)\b.*"):
        for found in re.finditer(pattern, log):
            if found[0].startswith("Validation error") and LIMIT.search(found[0]):
                continue
            return f"{KERNEL_FAILURE}, so its answers do not count ({found[0].strip()[:200]})"


def _place(backend, adapter):
    """(words for what runs the file, whether that is a GPU). Where a machine has none, the runtime may take a driver that computes the
    same kernels on the CPU. That shows what the kernels make of the graph, but not what a GPU does."""
    if backend == "cpu":
        return "a CPU", False
    if not adapter:
        return "the GPU backend of the runtime, which does not say what it runs on,", False
    if adapter["software"]:
        return f"the WebGPU kernels of the runtime, run by a software driver ({adapter['name']}),", False
    return f"the GPU of this machine ({adapter['name']})", True


def _ask(*arguments):
    """The result of _ask_once, or that of a second try when the first one was stopped."""
    return retry(_ask_once, *arguments)


def _ask_once(path, context, backend, threads, tasks=ALL, graphs=(), copy=False, example=None):
    """`graphs`: [(prompt graph, low, high)] for numbers of so many tokens, or None for one through each graph that the tasks leave out.
    `tasks`: task digits to answer, or {task: (text, target)} to score or copy again.

    ({task: (right, text)}, None, adapter), or (None, why it did not work, adapter)."""
    mode = COPY_NUMBERS if copy else SCORE_NUMBERS if isinstance(tasks, dict) else tasks
    if example is not None:
        mode = "example"
        data = json.dumps([tasks, example])
    else:
        data = json.dumps(tasks) if isinstance(tasks, dict) else None
    command = [sys.executable, "-m", f"{__package__}.answer_tasks", str(Path(path).absolute()), str(context), backend, str(threads), mode]
    command += [json.dumps(graphs)] if graphs is None or graphs else []
    done = _run_process(command, input=data)
    raise_own_fault(done.returncode, done.stderr)
    adapter = _adapter(done.stderr)
    if fault := broken_kernel(done.stderr):
        return None, fault, adapter
    answers, beside, count = {}, {}, 0
    for line in done.stdout.splitlines():
        if not done.returncode and line.startswith("{"):
            answer = json.loads(line)
            if "cannot_score" in answer:
                raise Refused(answer["cannot_score"])
            if kind := next((k for k in (TOO_LONG, TOO_SLOW) if k in answer), None):
                beside.setdefault(kind, []).append(answer[kind])
                count += 1
                continue
            if GRAPHS in answer:
                beside |= answer
                continue
            answers[answer["task"]] = answer["right"], answer["text"]
            count += "graph" not in answer
            if "tokens" in answer:
                beside.setdefault(COUNTS, {})[answer["task"]] = answer["tokens"]
            if NUMBERS in answer:
                beside.setdefault(NUMBERS, {})[answer["task"]] = answer[NUMBERS]
            beside |= {TEMPLATE: answer["message"]} if "message" in answer else {}
    if done.returncode == 0 and count == len(tasks):
        return answers | beside, None, adapter
    lines = [x for x in done.stderr.splitlines() if x.strip()]
    errors = [found[0] for x in lines if (found := STATUS.search(x))][:1] or [x for x in lines if "rror" in x] or lines or ["no message"]
    if backend == "cpu" and tasks == "0" and (match := re.search(r"unsupported datatype \(INT2\)|Failed to allocate tensors", done.stderr, re.I)):
        errors = [match[0]]
    count = sum(line.startswith("{") and line.endswith("}") for line in done.stdout.splitlines())
    last = f"{errors[-1].strip()[:200]} (exit {done.returncode}, after {count} answers)"
    return None, reason(done.returncode, done.stderr, last, gpu=backend == "gpu"), adapter


def _run_process(command, *, input=None):
    # Keep the cache removable even if the answer process has to be killed.
    with tempfile.TemporaryDirectory(prefix="fast-test-") as cache, _own_process(
        command, stdin=subprocess.PIPE if input is not None else None, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, cwd=Path(__file__).resolve().parents[1], env=os.environ | {"FAST_TEST_CACHE": cache},
    ) as process:
        stdout, stderr = process.communicate(input.encode() if input is not None else None)
    return subprocess.CompletedProcess(command, process.returncode, *decoded(process.returncode, stdout, stderr))
