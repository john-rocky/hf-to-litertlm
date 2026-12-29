"""Checks a file that was made from an original model. There is no older file to compare it with, but there are the
original's own numbers and a plain decoder for them:

weights   every number of the original is in the file, in its place, and no further off than the rounding makes it
kernels   a GPU can open the operators of the file, and what they tell it is what they compute on a CPU
logits    with every prompt graph and in every part of the cache the file computes what the plain decoder computes with the same numbers
control   a copy of the graph with one wrong scale is refused by the line above
limits    no score of an attention is so low that a GPU would take it for a hidden one; a CPU has no such limit, so no other line can see it
prompts   compare selected normalized prompts and try a second question with default settings
agreement how often the released runtime agrees on stripped next-token text; only a gross fault shows here
products  only for weights that were rounded with a text: see check_products.py
texts     only for weights that were rounded with a text: see check_texts.py
answers   the runtime gets through the file and it says something. What it gets wrong is told and is no fault by itself, because a
          small model, or one that knows no English, gets such things wrong in its original too; with --gpu the GPU is asked as well
replies   only on a GPU, for weights that were rounded with a text: see check_replies.py

These lines find gross faults, not every one. Whether a rounding with a text lost a language they do not tell: a file with one scale a row can pass them all
and still be weak in some kinds of text. The commands pieces, read and compare look for that.
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from . import chat_template, metadata, progress, read_hf, spread
from .check import run_lines
from .check_advice import advised
from .check_agreement import compare_agreement
from .check_file import KIND, File, Line, Refused
from .check_products import Products
from .check_replies import compare_replies
from .check_rounding import compare_with_original
from .check_spread import same_model
from .check_stopped import TOO_SMALL, NotFinished, not_finished, was_stopped, why_stopped
from .check_texts import compare_texts
from .container import Container
from .errors import Unusable
from .thought_rewind import outcome


def checks(path, chat, original, threads, by_text=False, author=None):
    """Yields (name, Line). `original` is the read_hf.Original that the file was made from. `by_text`: see check_rounding.py. `author`: the author's own
    model, where `original` has its hidden state spread."""
    with spread.Writes.in_use():
        if author:
            yield "spread", same_model(author, original, threads)
        for name, line in _lines(path, chat, original, threads, by_text):
            yield name, advised(name, line, model=True)


def checkpoint_lines(folder, file, gpu, threads, *, no_gpu=False):
    """Run the same checks as the model command, using an original checkpoint on disk."""

    from .model import ends_told, opens_alone

    if file.only_on_a_gpu:
        raise Refused("Only a GPU may run this file, and the comparison with a checkpoint also asks a CPU.")
    original, author = read_hf.read_model(folder, file.decoder.slots()), None
    if file.spread:
        original, author = spread.turned(original)[0], original
    # Use the template in the file, which may have been supplied with --template.
    section = next((s for s in file.sections if s[0] == KIND.LlmMetadataProto), None)
    if section is None:
        raise Refused("The file has no metadata with its chat template.")
    _, _, begin, end = section
    content = metadata.LlmMetadata.FromString(bytes(file.bytes[begin:end]))
    tokenizer = metadata.Tokenizer(folder, original.config.vocab)
    chat = chat_template.Chat(content.jinja_prompt_template, tokenizer.special)
    chat.template = content.jinja_prompt_template
    yield from ends_told(checks(file.path, chat, original, threads, file.rounding == "text", author))
    line = opens_alone(file.path, no_gpu, asked=gpu)
    yield "opens", line
    if not gpu or not line.details.get("shown", True):
        return
    if file.rounding == "text":
        yield "replies", compare_replies(file.path, original, threads)
    yield "answers", judge_answers(file.path, threads, "gpu")


def _lines(path, chat, original, threads, by_text):
    folder = original.weights["embed"].path.parent
    try:
        progress.step("the check weights")
        yield "weights", compare_with_original(File(path), folder, threads, by_text)
        yield from run_lines("fast.check_model", Path(path).absolute(), folder.resolve(), original.config.cache, threads)
    except Refused as error:
        yield "graph", Line(False, f"these checks do not understand the file: {error}")
        return
    progress.step("the check prompts")
    again = chat.read_again()
    yield "prompts", compare_prompts(path, chat.cases(), again, chat.thought, chat.excluded(again))
    progress.step("the check agreement: the original model reads a text on this CPU", progress.BY_SIZE)
    products = Products(File(path), original) if by_text else None
    yield "agreement", compare_agreement(path, original, threads, products)
    if products:
        products.read(threads)
        yield "products", products.line()
        progress.step("the check texts: the original and the numbers of the file read short texts", progress.BY_SIZE)
        try:
            yield "texts", compare_texts(path, original, products, threads)
        except MemoryError:
            raise NotFinished("this computer has too little free memory for the check texts; fewer --threads need less") from None
    progress.step("the check answers: the released runtime answers on this CPU", progress.BY_SIZE)
    yield "answers", judge_answers(path, threads)


def compare_prompts(path, cases, again=(), marks=None, excluded=()):
    try:
        written, error = written_prompts(path, cases, again, marks)
    except NotFinished as why:
        return not_finished(str(why), why.again)
    if error:
        return Line(False, f"the released runtime does not get through the file: {error}")
    written, second_question, stop, *skips = written
    details = {"prompts": [{"case": what, "runtime": got, "author": wanted} for (what, _, _, wanted), got in zip(cases, written)], "second_question_fits": second_question,
               "stops_behind_a_thought": stop}
    for p in details["prompts"]:
        if p["runtime"] not in (p["author"], None):
            return Line(False, f"for {p['case']} the released runtime writes {p['runtime'][:200]!r}, and the author's template {p['author'][:200]!r}", details)

    fits = len(cases) - written.count(None)
    text = f"the released runtime matched {fits} of {len(cases)} normalized prompts"
    if fits < len(cases):
        text += f". Skipped {len(cases) - fits} for lack of room"
    text += ". The second question with default settings " + ("fit" if second_question else "had no room")
    if rewind := outcome(stop, again, excluded, skips[0] if skips else []):
        text += ". " + rewind
    return Line(stop is None, text, details)


def judge_answers(path, threads, backend="cpu"):
    from .check_answers import _place, answers
    from .prompt_graphs import not_reached

    try:
        found, missing, too_long, adapter = answers(path, backend, threads)
    except Unusable as error:
        return Line(False, str(error))
    details = {"tasks": [{"task": task, "new": text, "right": right} for task, text, right in found], "graphs_not_called": missing, "left_out": too_long}
    place, gpu = _place(backend, adapter)
    details |= {"gpu": True, "adapter": adapter} if gpu else {}
    if not found:
        return Line(True, "not asked: the file has no room for any of the small tasks", details | {"shown": False})
    line = f"{sum(right for *_, right in found)} of {len(found)} small tasks are right on {place.rstrip(',')}" + (f"; {not_reached(missing)}" if missing else "")
    line += f"; {len(too_long)} left out, because the file has no room for them" if too_long else ""
    wrong = [f"{task!r} gives {text[:60]!r}" for task, text, right in found if not right]
    if not any(text.strip() for _, text, _ in found):
        return Line(False, "the runtime gets through the file, but it says nothing at all", details)
    return Line(True, line + (f"; no fault by itself, look whether the original does better: {'; '.join(wrong)}" if wrong else ""), details)


def written_prompts(path, cases, again=(), marks=None):
    """([the prompts, whether a second question was asked, where the runtime stops behind a thought or None], None), or (None, why it did not work). A prompt without room is None."""
    data = {"prompts": [(messages, context) for _, messages, context, _ in cases], "again": again, "marks": marks}
    return in_own_process(__name__, path, data=json.dumps(data))


def in_own_process(module, path, *arguments, data=""):
    """(what the module prints, None), or (None, why it did not work). A crash there is an answer too, and the file is closed behind it."""
    command = [sys.executable, "-m", module, str(Path(path).absolute()), *map(str, arguments)]
    place = Path(__file__).resolve().parents[1]
    done = subprocess.run(command, input=data, capture_output=True, text=True, cwd=place)
    messages = "\n".join((done.stdout, done.stderr))
    small = done.returncode != 0 and TOO_SMALL in messages
    if small or was_stopped(done.returncode, messages):
        if done.returncode < 0 and not done.stderr.strip():
            reason = f"the system ended the process (signal {-done.returncode}), often because memory ran out"
        else:
            reason = f"the process was stopped: {error_line(done.stderr or done.stdout)[:300]} (exit {done.returncode})"
        raise NotFinished(why_stopped(messages, reason), again=not small)
    lines = [line for line in done.stdout.splitlines() if line.startswith("[")]
    if done.returncode == 0 and lines:
        return json.loads(lines[-1]), None
    return None, f"{error_line(done.stderr)[:300]} (exit {done.returncode})"


def error_line(text):
    """The last line that names an error, else the last one that is no remark of the runtime and no frame."""
    lines = [line for line in map(str.strip, text.splitlines()) if re.match(r"\w", line) and not re.match(r"INFO|WARNING|[IW]\d", line)]
    return next((line for line in reversed(lines) if "rror" in line), (lines or ["no message"])[-1])


def main(path):
    import litert_lm as lm

    from .check_template import runtime_stop

    data = json.load(sys.stdin)
    prompts, second_question = [], True
    with tempfile.TemporaryDirectory(prefix="fast-test-") as cache, lm.Engine(path, backend=lm.Backend.CPU(), cache_dir=cache) as engine:  # with all the room that the file has: some models write a long system text by themselves
        for messages, context in data["prompts"]:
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
        stop, short = None, []
        if data["again"]:
            box = Container(path)
            template = metadata.LlmMetadata.FromString(bytes(box.data(next(s for s in box.sections if s.kind == "LlmMetadataProto")))).jinja_prompt_template
            stop, short = runtime_stop(engine, lm, data["again"], data["marks"], template)
    print(json.dumps([prompts, second_question, stop, short]))


def lacks_room(error):
    return bool(re.search(r"too long|not enough space left in the context window|context(?: window)? (?:is )?too small", str(error), re.I))


def no_room(error):
    """None when the text was longer than the file has room for. Any other error is a fault."""
    if not lacks_room(error):
        raise error
    return None


if __name__ == "__main__":
    main(*sys.argv[1:])
