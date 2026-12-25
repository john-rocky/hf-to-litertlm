"""Checks a file that was made from an original model. There is no older file to compare it with, but there are the
original's own numbers and a plain decoder for them:

weights   every number of the original is in the file, in its place, and no further off than the rounding makes it
kernels   a GPU can open the operators of the file, and what they tell it is what they compute on a CPU
logits    with every prompt graph and in every part of the cache the file computes what the plain decoder computes with the same numbers
control   a copy of the graph with one wrong scale is refused by the line above
limits    no score of an attention is so low that a GPU would take it for a hidden one; a CPU has no such limit, so no other line can see it
prompts   the released runtime writes for every conversation what the author's chat template writes in the transformers library, and it takes a
          second question
agreement how often the released runtime picks the next word that the original picks; only a gross fault shows here
answers   the runtime gets through the file and it says something. What it gets wrong is told and is no fault by itself, because a
          small model, or one that knows no English, gets such things wrong in its original too
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from . import progress
from .check import run_lines
from .check_advice import advised
from .check_agreement import compare_agreement
from .check_file import File, Line, Refused
from .check_rounding import compare_with_original
from .check_stopped import NotFinished, why_stopped
from .errors import Unusable


def checks(path, chat, original, threads):
    """Yields (name, Line). `original` is the read_hf.Original that the file was made from."""
    for name, line in _lines(path, chat, original, threads):
        yield name, advised(name, line, model=True)


def _lines(path, chat, original, threads):
    folder = original.weights["embed"].path.parent
    try:
        progress.step("the check weights")
        yield "weights", compare_with_original(File(path), folder, threads)
        yield from run_lines("fast.check_model", Path(path).resolve(), folder.resolve(), original.config.cache, threads)
    except Refused as error:
        yield "graph", Line(False, f"these checks do not understand the file: {error}")
        return
    progress.step("the check prompts")
    yield "prompts", compare_prompts(path, chat.cases())
    progress.step("the check agreement: the original model reads a text on this CPU", progress.BY_SIZE)
    yield "agreement", compare_agreement(path, original, threads)
    progress.step("the check answers: the released runtime answers on this CPU", progress.BY_SIZE)
    yield "answers", judge_answers(path, threads)


def compare_prompts(path, cases):
    written, error = written_prompts(path, cases)
    if error:
        return Line(False, f"the released runtime does not get through the file: {error}")
    written, second_question = written
    details = {"prompts": [{"case": what, "runtime": got, "author": wanted} for (what, _, _, wanted), got in zip(cases, written)], "second_question_fits": second_question}
    for p in details["prompts"]:
        if p["runtime"] not in (p["author"], None):
            return Line(False, f"for {p['case']} the released runtime writes {p['runtime'][:200]!r}, and the author's template {p['author'][:200]!r}", details)
    fits = len(cases) - written.count(None)
    text = f"the released runtime writes {'all ' if fits == len(cases) else ''}{fits}{'' if fits == len(cases) else f' of {len(cases)}'} prompts as the author's template does"
    left = [f"{len(cases) - fits} longer ones"] * (fits < len(cases)) + ["the second question of a talk"] * (not second_question)
    return Line(True, text + (f"; left out, because the file has no room for them: {' and '.join(left)}" if left else ", and takes a second question"), details)


def judge_answers(path, threads):
    from .check_answers import answers
    from .prompt_graphs import not_reached

    try:
        found, missing, too_long = answers(path, threads=threads)
    except Unusable as error:
        return Line(False, str(error))
    details = {"tasks": [{"task": task, "new": text, "right": right} for task, text, right in found], "graphs_not_called": missing, "left_out": too_long}
    if not found:
        return Line(True, "not asked: the file has no room for any of the small tasks", details | {"shown": False})
    line = f"{sum(right for *_, right in found)} of {len(found)} small tasks are right on a CPU" + (f"; {not_reached(missing)}" if missing else "")
    line += f"; {len(too_long)} left out, because the file has no room for them" if too_long else ""
    wrong = [f"{task!r} gives {text[:60]!r}" for task, text, right in found if not right]
    if not any(text.strip() for _, text, _ in found):
        return Line(False, "the runtime gets through the file, but it says nothing at all", details)
    return Line(True, line + (f"; no fault by itself, look whether the original does better: {'; '.join(wrong)}" if wrong else ""), details)


def written_prompts(path, cases):
    """([the prompts, whether a second question was asked], None), or (None, why it did not work). A prompt without room is None."""
    return in_own_process(__name__, path, data=json.dumps([(messages, context) for _, messages, context, _ in cases]))


def in_own_process(module, path, *arguments, data=""):
    """(what the module prints, None), or (None, why it did not work). A crash there is an answer too, and the file is closed behind it."""
    command = [sys.executable, "-m", module, str(Path(path).resolve()), *map(str, arguments)]
    place = Path(__file__).resolve().parents[1]
    done = subprocess.run(command, input=data, capture_output=True, text=True, cwd=place)
    lines = [line for line in done.stdout.splitlines() if line.startswith("[")]
    if done.returncode == 0 and lines:
        return json.loads(lines[-1]), None
    if why := why_stopped(done.stderr, None):
        raise NotFinished(why)
    return None, f"{error_line(done.stderr)[:300]} (exit {done.returncode})"


def error_line(text):
    """The last line that names an error, else the last one that is no remark of the runtime and no frame."""
    lines = [line for line in map(str.strip, text.splitlines()) if re.match(r"\w", line) and not re.match(r"INFO|WARNING|[IW]\d", line)]
    return next((line for line in reversed(lines) if "rror" in line), (lines or ["no message"])[-1])


def main(path):
    import litert_lm as lm

    prompts, second_question = [], True
    with tempfile.TemporaryDirectory(prefix="fast-test-") as cache, lm.Engine(path, backend=lm.Backend.CPU(), cache_dir=cache) as engine:  # with all the room that the file has: some models write a long system text by themselves
        for messages, context in json.load(sys.stdin):
            thinking = lm.ThinkingConfig(context["enable_thinking"]) if context else None
            try:
                with engine.create_conversation(messages=messages[:-1], thinking_config=thinking) as talk:
                    prompts.append(talk.render_message_to_string(messages[-1]))
            except RuntimeError as error:
                prompts.append(no_room(error))
        try:
            with engine.create_conversation() as talk:  # stops with an error when the second prompt does not begin with the first one
                for message in ("What is the capital of France?", "And of Italy?"):
                    talk.send_message(message, max_output_tokens=8)
        except RuntimeError as error:
            second_question = bool(no_room(error))
    print(json.dumps([prompts, second_question]))


def no_room(error):
    """None when the text was longer than the file has room for. Any other error is a fault."""
    if not any(words in str(error) for words in ("too long", "Not enough space left in the context window")):
        raise error
    return None


if __name__ == "__main__":
    main(*sys.argv[1:])
