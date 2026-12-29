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
import random
import re
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path

from .check import _own_process
from .check_file import File, Line
from .check_stopped import TOO_SMALL, WORDS, NotFinished, Stopped, guarded, not_finished, raise_own_fault, was_stopped, why_stopped
from .check_text import TEXT
from .errors import Refused, Unusable
from .prompt_graphs import AFTER, called, left_out, not_reached, room_for, sizes_of, text_of, tokens_with

SENTENCES = (
    ("The capital of France is", "Paris"),
    ("One, two, three, four, five, six,", "seven"),
    ("The opposite of hot is", "cold"),
)
CHAT = "What is the capital of Italy? Answer with one word.", "Rome"
ROME = re.compile(r"\b(rome|roma)\b", re.I)  # some models answer in Italian
NUMBER = "The serial number of the device is"
ALL = "0123456"  # the sentences, the question and the numbers
ALL_TASKS = dict(zip(ALL, [*(task for task, _ in SENTENCES), CHAT[0], "a number behind 100 tokens", "a number in half the context", "a number in the whole context"]))
CHANCES = "7"
TEMPLATE = "the message about the chat template"  # beside the answers, when the runtime can not use it
TOO_LONG = "too long"  # beside the answers: the tasks that the file has no room for
GRAPHS = "the prompt graphs"  # beside the answers, on a CPU: those that got a prompt of their own, and those that none reaches
THROUGH = "a number of 24 digits through "
NUMBERS = "number prompts"
SCORE_NUMBERS = "score numbers"
STATUS = re.compile(r"\b(RESOURCE_EXHAUSTED|DEADLINE_EXCEEDED|INVALID_ARGUMENT|UNIMPLEMENTED|FAILED_PRECONDITION|OUT_OF_RANGE|NOT_FOUND): .*")  # the runtime's reason
APART = 0.1  # two files are not the same when the logarithms of the chances differ by more than this for the average token
FAR = 0.4  # the same between a GPU and a CPU, where files with 8 bits round the inputs of every product: two right ones lie 0.2 apart
ONE_TOKEN = 10  # a single token may lie so many times as far apart. In two right files of a 4B model with 8 bits the furthest of 250 tokens was 0.5 apart,
# and 0.3 in one file that read its prompt at once and in two parts
NEWER = "update litert-lm (pip install -U litert-lm) and try again, or test on another machine"
SPARE = 16  # places of the context that stay free behind the text of _chances
CONTEXT = {"cpu": 1024, "gpu": 2816}  # a graph that rounds its positions to 16 bits goes wrong behind 2,048 tokens, on a GPU only
ADAPTER = re.compile(r"Selected adapter: (.*?), arch=.*?adapterType=([^\n]*)")  # the line in which the runtime names what runs its GPU kernels


def answers(path, backend="cpu", threads=8):
    """([(task, what the file says, whether that is right)], [prompt graphs that did not run], [tasks that it has no room for], what ran it)
    for a single file, such as one that was made from the original model."""
    context = min(File(path).decoder.slots(), CONTEXT[backend])
    found, error, adapter = _ask(path, context, backend, threads, ALL, None if backend == "cpu" else ())
    if error:
        raise (NotFinished if isinstance(error, Stopped) else Unusable)(f"The released runtime does not get through {path}: {error}")
    found.pop(NUMBERS, None)
    missing = found.pop(GRAPHS, {"not_reached": []})["not_reached"]
    if message := found.pop(TEMPLATE, None):
        raise Unusable(f"The released runtime can not use the chat template of {path}: {message}")
    too_long = [ALL_TASKS[n] for n in found.pop(TOO_LONG, [])]
    return [(task, text, right) for task, (right, text) in found.items()], missing, too_long, adapter


def needs_copies(old, slots, threads):
    """Only fall back for the CPU's datatype or allocation refusal on an actual INT2 file."""
    _, error, _ = _ask(old, min(slots, CONTEXT["cpu"]), "cpu", threads, "0", ())
    if isinstance(error, Stopped):
        raise NotFinished(f"the run of the old file on a CPU was stopped twice: {error}")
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
        return not_finished(str(why))
    except (OSError, Unusable, Refused) as why:
        return Line(False, f"could not check INT2 answers on a CPU. {why}")
    return compare_answers(old.path, new.path, slots, "cpu", threads)


def compare_answers(old, new, slots, backend, threads, old_on_cpu=False, both=False, changed=False):
    """`slots` is the length of the cache. Use the CPU as a reference where the old file's state layout cannot run on the GPU."""
    context = min(slots, CONTEXT[backend])
    reference = "cpu" if old_on_cpu else backend
    also = CHANCES if backend == "gpu" or changed else ""  # otherwise the CPU already compared logits with the same weights
    find = None if backend == "cpu" else ()  # the prompt graphs that the tasks do not call
    mine, error, adapter = _ask(new, context, backend, threads, ALL + also, find)
    place, gpu = _place(backend, adapter)
    if isinstance(error, Stopped):
        return not_finished(f"the run of the new file on {place} was stopped twice: {error}")
    if error:
        if old_on_cpu:
            return Line(False, f"the runtime does not get through the new file on {place}: {error}", {"backend": backend, "adapter": adapter, "gpu": gpu})
        _, same, _ = _ask(old, context, reference, threads, ALL, find)
        if same and TOO_SMALL in error and TOO_SMALL in same:
            return not_finished(f"{place} can hold neither of the two files: {error}", again=False)
        blame = "; the old file does not run here either, so this may be the machine" if same else ""
        details = {"backend": backend, "adapter": adapter, "gpu": gpu} | ({"now": NEWER} if same else {})
        return Line(False, f"the runtime does not get through the new file on {place}: {error}{blame}", details)
    chances, message = mine.pop("chances", None), mine.pop(TEMPLATE, None)
    numbers = mine.pop(NUMBERS, {})
    graphs = mine.pop(GRAPHS, {"asked": [], "not_reached": []})
    left = mine.pop(TOO_LONG, [])
    wrong = [task for task, (right, _) in mine.items() if not right]
    line = f"on {place} the new file gets {len(mine) - len(wrong)} of {len(mine)} small tasks right" + (f" (wrong: {', '.join(wrong)})" if wrong else "")
    template = {"works": False, "message": message, "in_both_files": None} if message else None
    details = {"backend": backend, "adapter": adapter, "gpu": gpu, "context": context, "chat_template": template,
               "tasks": [{"task": task, "new": text, "right": right} for task, (right, text) in mine.items()]}
    details |= {"graphs_not_called": graphs["not_reached"], "left_out": [ALL_TASKS[n] for n in left]}
    through = "".join(f", 1 number through {graph}" for graph, *_ in graphs["asked"])
    silent = f"; {not_reached(graphs['not_reached'])}" if graphs["not_reached"] else ""
    everything = f"{line} (3 sentences, 1 chat question, 3 long numbers up to {context:,} tokens{through})"
    if left:
        everything = line = f"{line}; {len(left)} left out, because the files have no room for them"
    if not mine:
        raise Refused(f"No answer task fits in the test's {context}-token context. Use a matching pair of files with a larger supported context.")
    if not wrong and not also and not message and not both:
        return Line(True, everything + silent, details)
    again = "".join(n for n, task in zip([n for n in ALL if n not in left], mine) if task in wrong or (message and task == CHAT[0]))
    old_graphs = [x for x in graphs["asked"] if THROUGH + x[0] in wrong]
    if both or changed:
        again, old_graphs = ALL, graphs["asked"]
    theirs, error, _ = _ask(old, context, reference, threads, again + also, old_graphs)
    if old_on_cpu:
        details["old_backend"] = reference
    if isinstance(error, Stopped):
        return not_finished(f"{line}; the run of the old file was stopped twice: {error}")
    if error:
        if reference == "cpu" and backend == "cpu":
            return Line(False, f"{line}, and the old file cannot be asked on a CPU: {error}", details | {"now": NEWER})
        return Line(False, f"{line}, and the old file does not run: {error}", details | {"now": NEWER})
    theirs.pop(GRAPHS, None)
    alike, same = silent, theirs.pop(TEMPLATE, None)
    if old_on_cpu:
        alike += "; the old file ran on a CPU"
    if message:
        template["in_both_files"] = bool(same)
        if not same:
            return Line(False, f"the runtime can not use the chat template of the new file ({message}), and it can use the one of the old file", details)
        alike += f"; asked without the chat template: the runtime can not use the one in this file ({message}), in the old file as in the new one"
    if also:
        mine_scores, old_scores = chances[1], theirs.pop("chances")[1]
        if changed:
            apart = _apart(mine_scores, old_scores) if mine_scores and len(mine_scores) == len(old_scores) else None
            if apart is None:
                return Line(False, "the files did not give comparable scores for the same text", details)
            found = Line(True, f"mean absolute difference in log scores {apart:.6g} over {len(mine_scores)} tokens", {"apart": apart})
            if set(theirs) - {NUMBERS, TOO_LONG} != set(mine):
                return Line(False, "the files did not answer the same tasks", details)
            for task in details["tasks"]:
                task["old_right"], task["old"] = theirs[task["task"]]
            before = sum(t["old_right"] for t in details["tasks"])
            details.update(old_right=before, new_right=len(mine) - len(wrong))
            alike += f", the old file gets {before} right"
        elif old_on_cpu:
            found = _cpu_reference(mine_scores, old_scores)
        else:
            found = _compare_chances(old, mine_scores, old_scores, context, threads)
        details |= found.details
        if not found.passed:
            return found._replace(sentence=f"on {place} {found.sentence}", details=details)
        alike += f"; {found.sentence}"
    if not wrong:
        return Line(True, everything + alike, details)
    for task in details["tasks"]:
        if task["task"] in theirs:
            task["old"] = theirs[task["task"]][1]
    lost = [task for task in wrong if theirs[task][0]]
    if lost:
        old_right = {task: f"the old file gets this one right: {task} (the new one says {mine[task][1][:60]!r})" for task in lost}
        if changed:
            line, alike = line + alike, ""
        if strict := next((task for task in lost if task not in numbers), None):
            return Line(False, f"{line}; {old_right[strict]}", details)
        limit = FAR if old_on_cpu else APART
        checked = {entry["task"]: entry for entry in details["tasks"] if entry["task"] in old_right}
        for entry in checked.values():
            entry.update(apart=None, limit=limit)
        old_numbers = theirs.get(NUMBERS, {})
        if other_text := next((task for task in lost if numbers[task] != old_numbers.get(task)), None):
            return Line(False, f"{line}; {old_right[other_text]}. The files did not get the same prompt for this number", details)
        # Both files score the same continuation. Use a space only if the old reply has one, since it can add a token.
        wanted = {task: (text, (" " if theirs[task][1].startswith(" ") else "") + number) for task, (text, number) in numbers.items() if task in checked}
        scores = []
        for path, name, on, prompts in ((new, "new", backend, find), (old, "old", reference, old_graphs)):
            scored, error, _ = _ask(path, context, on, threads, wanted, prompts)
            if error:
                fault = f"{line}; {old_right[lost[0]]}"
                if isinstance(error, Stopped):
                    stopped = not_finished(f"{fault}. Scoring the right number in the {name} file was stopped twice: {error}")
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
    if len(wrong) == len(mine):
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


def _cpu_reference(mine, theirs):
    """Compare the chances of the same text across the two backends."""
    apart = _apart(mine, theirs) if mine and len(mine) == len(theirs) else None
    details = {"from_the_old_file_on_a_cpu": {"new": apart}, "limit_there": FAR}
    if apart is None:
        return Line(False, "the files do not give comparable scores for an ordinary text", details)
    return Line(apart <= FAR, f"the scores of an ordinary text differ by {apart:.3f} from the old file on a CPU (limit {FAR:g})", details)


def _compare_chances(old, mine, theirs, context, threads):
    """A Line about the chances of a text on a GPU, `mine` of the new file and `theirs` of the old one.

    When they do not agree, one of the files goes wrong there, and it can be the old one. The judge is the old file on a CPU, which
    computes in 32 bits. The new file can not be the judge: a fault in its graph would be the same on both, and laid to the old file."""
    if _apart(mine, mine) is None:
        return Line(False, "the new file has no result for an ordinary text (not a number)", {"apart": None})
    apart = _apart(mine, theirs)
    if apart is not None and apart <= APART:
        text = f"it finds the tokens of a text as likely as the old one does (logarithms {apart:.3f} apart, limit {APART:g})"
        return Line(True, text, {"apart": apart})
    fault = "the old file has no result for an ordinary text (not a number)"
    if apart is not None:
        fault = f"the new file finds the tokens of a text more or less likely than the old one: logarithms {apart:.2g} apart, limit {APART:g}"
    found, error, _ = _ask(old, context, "cpu", threads, CHANCES)
    if isinstance(error, Stopped):
        return not_finished(f"{fault}; the run of the old file on a CPU, which tells the wrong one, was stopped twice: {error}")
    if error:
        return Line(False, f"{fault}; which of them is wrong is not known, because the old file does not run on a CPU: {error}", {"apart": apart, "now": NEWER})
    right = found["chances"][1]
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
    if not all(map(math.isfinite, [*mine, *theirs])):
        return None
    return sum(abs(x - y) for x, y in zip(mine, theirs, strict=True)) / len(theirs)


def _adapter(log):
    """What runs the kernels for a GPU: {"name", "software"}, or None when the log does not say it."""
    found = ADAPTER.search(log)
    return found and {"name": found[1], "software": bool(re.search("cpu|software", found[2], re.I))}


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
    found = _ask_once(*arguments)
    return _ask_once(*arguments) if isinstance(found[1], Stopped) else found


def _ask_once(path, context, backend, threads, tasks=ALL, graphs=()):
    """`graphs`: [(prompt graph, low, high)] for numbers of so many tokens, or None for one through each graph that the tasks leave out.
    `tasks`: task digits to answer, or {task: (text, target)} to score.

    ({task: (right, text)}, None, adapter), or (None, why it did not work, adapter)."""
    scoring = isinstance(tasks, dict)
    command = [sys.executable, "-m", __name__, str(Path(path).absolute()), str(context), backend, str(threads), SCORE_NUMBERS if scoring else tasks]
    command += [json.dumps(graphs)] if graphs is None or graphs else []
    done = _run_process(command, input=json.dumps(tasks) if scoring else None)
    raise_own_fault(done.returncode, done.stderr)
    adapter = _adapter(done.stderr)
    answers, beside, count = {}, {}, 0
    for line in done.stdout.splitlines():
        if line.startswith("{"):
            answer = json.loads(line)
            if "cannot_score" in answer:
                raise Refused(answer["cannot_score"])
            if TOO_LONG in answer:
                beside.setdefault(TOO_LONG, []).append(answer[TOO_LONG])
                count += 1
                continue
            if GRAPHS in answer:
                beside |= answer
                continue
            answers[answer["task"]] = answer["right"], answer["text"]
            count += "graph" not in answer
            if NUMBERS in answer:
                beside.setdefault(NUMBERS, {})[answer["task"]] = answer[NUMBERS]
            beside |= {TEMPLATE: answer["message"]} if "message" in answer else {}
    if done.returncode == 0 and count == len(tasks):
        return answers | beside, None, adapter
    lines = [x for x in done.stderr.splitlines() if x.strip()]
    errors = [found[0] for x in lines if (found := STATUS.search(x))][:1] or [x for x in lines if "rror" in x] or lines or ["no message"]
    if backend == "cpu" and tasks == "0" and (match := re.search(r"unsupported datatype \(INT2\)|Failed to allocate tensors", done.stderr, re.I)):
        errors = [match[0]]
    kind = Stopped if was_stopped(done.returncode, done.stderr) else str
    return None, kind(why_stopped(done.stderr, f"{errors[-1].strip()[:200]} (exit {done.returncode}, after {len(answers)} answers)")), adapter


def _run_process(command, *, input=None):
    # Keep the cache removable even if the answer process has to be killed.
    with tempfile.TemporaryDirectory(prefix="fast-test-") as cache, _own_process(
        command, stdin=subprocess.PIPE if input is not None else None, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, cwd=Path(__file__).resolve().parents[1], env=os.environ | {"FAST_TEST_CACHE": cache},
    ) as process:
        stdout, stderr = process.communicate(input)
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


def _main(path, context, backend, threads, tasks, graphs="[]"):
    import litert_lm as lm

    context, graphs, prompts = int(context), json.loads(graphs), []
    sizes, slots = sizes_of(path) if graphs != [] else ({}, None)
    room = room_for(sizes, slots, context)
    if graphs:
        room = min(slots or room, max(room, *(high + AFTER for *_, high in graphs)))
    greedy = lm.SamplerConfig(top_k=1, top_p=1.0, temperature=0.0, seed=1)
    where, more = lm.Backend.GPU(), {}
    if backend == "cpu":
        # One library for both files: the runtime would choose it by the operators of the graph, and they round differently.
        where, more = lm.Backend.CPU(thread_count=int(threads)), {"enable_ynnpack": False, "enable_benchmark": True}

    cache_dir = os.environ.get("FAST_TEST_CACHE")
    with (nullcontext(cache_dir) if cache_dir else tempfile.TemporaryDirectory(prefix="fast-test-")) as cache, lm.Engine(
        path, backend=where, max_num_tokens=room, cache_dir=cache, **more
    ) as engine:

        def note(talk):
            if backend == "cpu":
                prompts.append(talk.get_benchmark_info().last_prefill_token_count)

        def go_on(text, tokens, target=None):
            with engine.create_session(apply_prompt_template=False, sampler_config=greedy, max_output_tokens=tokens) as session:
                session.run_prefill([text])
                note(session)
                if target is None:
                    return session.run_decode().texts[0]
                scores = session.run_text_scoring([target], store_token_lengths=True).token_scores
                return scores[0] if scores else []

        if tasks == SCORE_NUMBERS:
            for task, (text, target) in json.load(sys.stdin).items():
                print(json.dumps({"task": task, "right": True, "text": go_on(text, 40, target)}), flush=True)
            return

        def copy_number(task, text, answer, **more):
            reply = go_on(text, 40)
            right = answer in "".join(c for c in reply if c.isdigit())
            print(json.dumps({"task": task, "right": right, "text": reply, NUMBERS: [text, answer]} | more), flush=True)

        def fits(text, tokens):
            return len(engine.tokenize(text)) + tokens < room

        class PromptError(Exception):
            pass

        def in_a_chat(question):
            with engine.create_conversation(sampler_config=greedy, extra_context={"enable_thinking": False}) as chat:
                message = {"role": "user", "content": [{"type": "text", "text": question}]}
                try:
                    prompt = chat.render_message_to_string(message)
                except (RuntimeError, ValueError) as error:
                    if any(word in str(error) for word in WORDS):
                        raise
                    raise PromptError(str(error)) from error
                if not fits(prompt, 48):
                    return None
                reply = chat.send_message(message, max_output_tokens=48)
                note(chat)
            return str(getattr(reply, "contents", reply))

        for n in map(int, tasks):
            more = {}
            if str(n) == CHANCES:
                try:
                    scores = _chances(engine, context)
                except Refused as why:
                    print(json.dumps({"cannot_score": str(why)}), flush=True)
                    return
                print(json.dumps({"task": "chances", "right": True, "text": scores}), flush=True)
                continue
            if n < len(SENTENCES):
                task, answer = SENTENCES[n]
                reply = go_on(task, 8) if fits(task, 8) else None
            elif n == len(SENTENCES):
                task, answer = CHAT
                try:
                    reply = in_a_chat(task)
                except PromptError as error:  # A failure after rendering is a failed run, even if a plain question works.
                    reply, more = go_on(task, 48), {"message": " ".join(str(error).split())[:200]}
            else:
                place = n - len(SENTENCES) - 1
                answer = "".join(random.Random(place).choices("0123456789", k=24))
                text = _text_with_number(engine, answer, (100, context // 2, context - 100)[place])
                name = ("a", "a second", "a third")[place]  # in a short context two of these texts can have the same length
                tokens = len(engine.tokenize(text))
                if tokens + 40 < room:
                    copy_number(f"{name} number of 24 digits, {tokens:,} tokens", text, answer)
                    continue
                reply = None
            if reply is None:
                print(json.dumps({TOO_LONG: str(n)}), flush=True)
                continue
            right = bool(ROME.search(reply)) if task == CHAT[0] else answer.lower() in reply.lower()
            print(json.dumps({"task": task, "right": right, "text": reply} | more), flush=True)
        asked, left = [], left_out(sizes, prompts, room) if graphs is None else graphs
        count = tokens_with(engine) if left else None
        for graph, low, high in left:
            answer = "".join(random.Random(low).choices("0123456789", k=24))
            if text := text_of(count, low, high, f"{NUMBER} {answer}.\n\n", f"\n{NUMBER}"):
                asked.append([graph, low, high])
                copy_number(THROUGH + graph, text, answer, graph=graph)
        if sizes:
            ran = called(sizes, prompts, room)
            print(json.dumps({GRAPHS: {"asked": asked, "not_reached": [name for name in sizes if name not in ran]}}), flush=True)


def _chances(engine, context):
    """How likely the file finds each token of the end of TEXT, behind as much of the rest, over and over, as there is room for."""
    head, target = TEXT[:-200], TEXT[-200:]
    room = context - len(engine.tokenize(target)) - SPARE  # some tokens are cut otherwise when the text is put together again
    length = len(engine.tokenize(head))
    if room <= 0 or not length:
        raise Refused(f"Scoring needs a nonempty tokenized prompt and its full continuation within {context} tokens. Check the tokenizer or use a matching pair with a larger context.")
    tokens = engine.tokenize(head * (room // length + 1))[-room:]
    if len(tokens) != room:
        raise Refused(f"The tokenizer gave {len(tokens)} tokens for a scoring prompt that needs {room}. Check that both files use the original tokenizer before retrying.")
    with engine.create_session(apply_prompt_template=False) as session:
        session.run_prefill([engine.detokenize(tokens)])
        found = session.run_text_scoring([target], store_token_lengths=True).token_scores[0]
    if len(found) < 10:
        raise Refused(f"Scoring returned only {len(found)} of the 10 required token scores. Check that both files use the original tokenizer before retrying.")
    return found


def _text_with_number(engine, number, length):
    """The number, about `length` tokens of other text, and the beginning of the sentence with the number again."""
    head, tail, lines = f"{NUMBER} {number}.\n\n", f"\n{NUMBER}", []
    rooms = ["kitchen", "garden", "office", "cellar", "library", "workshop", "hall", "studio"]
    left = length - len(engine.tokenize(head + tail))
    while left > 0:
        line = f"Then the {rooms[len(lines) % 8]} was checked, and nothing was missing on shelf {'ABCDEFGHJK'[len(lines) // 8 % 10]}.\n"
        left -= len(engine.tokenize(line))
        lines.append(line)
    return head + "".join(lines[:-1]) + tail


if __name__ == "__main__":
    guarded(_main, sys.argv[1:])
