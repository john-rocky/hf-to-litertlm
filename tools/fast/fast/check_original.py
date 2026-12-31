"""Checks a file that was made from an original model. There is no older file to compare it with, but there are the
original's own numbers and a plain decoder for them:

weights   every number of the original is in the file, in its place, and no further off than the rounding makes it
kernels   a GPU can open the operators of the file, and what they tell it is what they compute on a CPU
logits    with every prompt graph and in every part of the cache the file computes what the plain decoder computes with the same numbers
control   a copy of the graph with one wrong scale is refused by the line above
limits    no score of an attention is so low that a GPU would take it for a hidden one; a CPU has no such limit, so no other line can see it
prompts   compare selected normalized prompts and try a second question with default settings
range     largest inputs, intermediate values and outputs of products.fp16 on the original text
agreement how often the released runtime agrees on stripped next-token text; only a gross fault shows here
products  squared ReLU approximation and the effect of text rounding
texts     only for weights that were rounded with a text: see check_texts.py
sums      for 4-bit weights: does the file still get the short sums right that the original can do? See check_sums.py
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
from .check_opens import check_opens
from .check_products import Products
from .check_replies import compare_replies
from .check_rounding import compare_with_original
from .check_spread import same_model
from .check_stopped import CONTEXT, Limit, NotFinished, not_finished, resource_issue, run_checked
from .check_sums import four_bits
from .check_texts import reading_work, readings
from .container import Container
from .errors import Unusable
from .thought_rewind import outcome


def checks(path, chat, original, threads, by_text=False, author=None, *, no_sums=False, tuned=False):
    """Yields (name, Line). `original` is the read_hf.Original that the file was made from. `by_text`: see check_rounding.py. `author`: the author's own
    model, where `original` has its hidden state spread."""
    with spread.Writes.in_use():
        if author:
            yield "spread", same_model(author, original, threads)
        for name, line in _lines(path, chat, original, threads, by_text, no_sums, tuned):
            yield name, advised(name, line, model=True)


def stored_chat(content, special, round_trip=None):
    """Probe complete turns without the history wrapper. Keep the wrapper for prompt checks."""
    from .reply_channels import decoded_marks

    template = content.jinja_prompt_template
    chat = chat_template.complete_turns(template, special)
    if not chat.text_content:
        if content.HasField("text_content_config"):
            raise Refused("The stored template does not identify its named reply headers.")
        return chat_template.Chat(template, special) if chat.author != template else chat
    chat.template = template
    if round_trip is not None:
        chat.reply_marks = decoded_marks(chat, round_trip)
        (start, end), (final, close) = chat.reply_marks
        channel = next((c for c in content.channels if c.channel_name == "thought"), None)
        if channel is None and content.channels:
            raise Refused(f"The stored channel is {content.channels[0].channel_name!r}. The template needs 'thought'.")
        text = content.text_content_config
        for name, actual, expected in (
            ("thought start", channel.start if channel else "", start),
            ("thought end", channel.end if channel else "", end),
            ("answer start", text.start, final),
            ("answer end", text.end, close),
        ):
            if actual != expected:
                raise Refused(f"The stored {name} is {actual!r}. The template and tokenizer give {expected!r}. "
                              "To write the marks anew, run python fast.py file FILE NEW --form text.original --original MODEL")
    return chat


def file_chat(file, special, vocab):
    from .check_template import reply_texts

    def section(kind):
        for number, _, begin, end in file.sections:
            if number == kind:
                return bytes(file.bytes[begin:end])
        return None

    def round_trip(rows):
        tokenizer = section(KIND.HF_Tokenizer_Zlib)
        if tokenizer is None:
            raise Refused("The file has no tokenizer for checking its reply headers.")
        return reply_texts(vocab, tokenizer, rows)

    data = section(KIND.LlmMetadataProto)
    if data is None:
        raise Refused("The file has no metadata with its chat template.")
    return stored_chat(metadata.LlmMetadata.FromString(data), special, round_trip)


def checkpoint_lines(folder, file, gpu, threads, *, no_gpu=False, no_sums=False, tuned=False):
    """Run the same checks as the model command, using an original checkpoint on disk."""

    tuned = tuned or file.tuned
    original, author = read_hf.read_model(folder, file.decoder.slots(), file.passes), None
    if file.spread:
        original, author = spread.turned(original)[0], original
    # Use the template in the file, which may have been supplied with --template.
    tokenizer = metadata.Tokenizer(folder, original.config.vocab)
    chat = file_chat(file, tokenizer.special, original.config.vocab)
    yield from ends_told(checks(file.path, chat, original, threads, file.rounding == "text", author, no_sums=no_sums, tuned=tuned))
    line = opens_alone(file.path, no_gpu, asked=gpu)
    yield "opens", line
    if not gpu or not line.passed:
        return
    if file.rounding == "text":
        yield "replies", compare_replies(file.path, original, threads)
    yield "answers", judge_answers(file.path, threads, "gpu")


def _lines(path, chat, original, threads, by_text, no_sums=True, tuned=False):
    from .check_half import cpu_path

    folder = original.folder
    try:
        progress.step("the check weights")
        file = File(path)
        if fault := file.mamba_fault():
            yield "graph", Line(False, fault)
            return
        weights = compare_with_original(file, folder, threads, by_text)
        yield "weights", weights
        if warning := weights.details.get("floor_warning"):
            yield "look at", Line(True, warning)
        # Short texts and vocabulary entries can still overflow after logits.
        remaining, words = [], ["tuned"] if tuned else []
        for name, line in run_lines("fast.check_model", Path(path).absolute(), folder.resolve(), original.config.cache, threads, *words):
            if file.half_products and name in ("control", "limits") and line.details.get("finished", True):
                remaining.append((name, line))
                continue
            yield name, line
            if line.passed is False:
                return
        if file.only_on_a_gpu and not file.half_products:
            yield "answers", Line(None, "only a GPU may run this file", {"backend": "cpu"})
            return
        sums = not no_sums and four_bits(file)
        with cpu_path(file) as cpu:
            for name, line in _read(cpu, chat, original, threads, by_text, file, sums, tuned):
                yield name, line
                if file.half_products and line.passed is False:
                    return
            # An overflowing layer can hide the deliberate error in the control trial.
            yield from remaining
            progress.step("the check answers: the released runtime answers on this CPU", progress.BY_SIZE)
            yield "answers", judge_answers(cpu, threads)
    except OSError as error:
        if not (issue := resource_issue(error)):
            raise
        raise NotFinished(issue) from error
    except Refused as error:
        yield "graph", Line(False, f"these checks do not understand the file: {error}")


def _read(path, chat, original, threads, by_text, file, sums, tuned=False):
    from .check_product_range import Ranges

    progress.step("the check prompts")
    if chat.text_content and chat.template != chat.author:
        file_chat(File(path), chat.special, original.config.vocab)
    again = chat.read_again()
    yield "prompts", compare_prompts(path, chat.cases(), again, chat.thought, chat.excluded(again))
    progress.step("the check agreement: the original model reads a text on this CPU", progress.BY_SIZE)
    if file.kv_scales:
        from .check_cache import balanced
        original = balanced(file, original)
    m = original.config.mixture
    square = m and not m.gate
    products = Products(File(path), original, activation_only=not by_text) if by_text or square else None
    ranges = None
    if file.half_products:
        from .check_expert_weights import placement, tables_by_layer

        config = products.config if products else placement(original.config, tables_by_layer(File(path).decoder, "decode"))
        ranges = Ranges(original, products, config)
    agreement = compare_agreement(path, original, threads, ranges or products)
    if ranges:
        ranges.read(File(path), threads)
        line = ranges.line()
        if not by_text or not agreement.passed or not line.passed:
            yield from range_lines(line)
            if not line.passed:
                return
    if products and not ranges and (by_text or square):
        progress.step("checking the matrix products")
        products.read(threads)
    result = products.line() if products and (by_text or square) else None
    if not agreement.passed and result and not result.passed and "activation_error" in result.details:
        yield "products", result
    yield "agreement", agreement
    if result and agreement.passed:
        if by_text and ranges and not result.passed:
            yield from range_lines(line)
        yield "products", result
    texts = by_text or bool(file.kv_scales)  # an 8-bit cache can cut keys and values off, whatever rounded the weights
    if texts or sums:
        what = "texts and sums" if texts and sums else "texts" if texts else "sums"
        progress.step(f"the check {what}: one pass per reader for {reading_work(texts, sums)}", progress.BY_SIZE)
        if not by_text:  # what the lines above needed can hold less than all matrices
            products, ranges = Products(File(path), original), None
        try:
            for name, line in readings(path, original, products, threads, texts, sums, ranges=ranges, tuned=tuned):
                if ranges and name == "texts":
                    yield from range_lines(ranges.line())
                yield name, line
        except MemoryError:
            raise NotFinished(f"this computer has too little free memory for the check {what}; fewer --threads need less") from None


def range_lines(line):
    yield "range", line
    for warning in line.details.get("small_products", ()):
        yield "look at", Line(True, warning)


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
    from .check_answers import _place, answers, visible_tokens
    from .prompt_graphs import not_reached, too_slow

    try:
        found, missing, too_long, slow, adapter = answers(path, backend, threads)
    except NotFinished as why:
        return not_finished(str(why), why.again)
    except Unusable as error:
        return Line(False, str(error))
    details = {"tasks": [{"task": task, "new": text, "right": right} for task, text, right in found], "graphs_not_called": missing, "left_out": too_long}
    if slowly := too_slow(*slow):
        details["too_slow"] = [*slow[0], *slow[1]]
    place, gpu = _place(backend, adapter)
    details |= {"gpu": True, "adapter": adapter} if gpu else {}
    if not found:
        return Line(True, "not asked: the file has no room for any of the small tasks", details | {"shown": False})
    line = f"{sum(right for *_, right in found)} of {len(found)} small tasks are right on {place.rstrip(',')}" + (f"; {not_reached(missing)}" if missing else "")
    line += (f"; {len(too_long)} left out, because the file has no room for them" if too_long else "") + slowly
    wrong = [f"{task!r} gives {text[:60]!r}" for task, text, right in found if not right]
    if not any(text.strip() for _, text, _ in found):
        return Line(False, "the runtime gets through the file, but it says nothing at all", details)
    result = Line(True, line + (f"; no fault by itself, look whether the original does better: {'; '.join(wrong)}" if wrong else ""), details)
    return visible_tokens(path, result)


def written_prompts(path, cases, again=(), marks=None):
    """([the prompts, whether a second question was asked, where the runtime stops behind a thought or None], None), or (None, why it did not work). A prompt without room is None."""
    data = {"prompts": [(messages, context) for _, messages, context, _ in cases], "again": again, "marks": marks}
    return in_own_process(__name__, path, data=json.dumps(data))


def in_own_process(module, path, *arguments, data=""):
    """(what the module prints, None), or (None, why it did not work). A crash there is an answer too, and the file is closed behind it."""
    command = [sys.executable, "-m", module, str(Path(path).absolute()), *map(str, arguments)]
    place = Path(__file__).resolve().parents[1]
    gpu = module == "fast.check_replies"
    done = run_checked(subprocess.run, command, gpu=gpu, input=data.encode(), capture_output=True, cwd=place)
    if gpu:
        from .check_answers import broken_kernel

        if fault := broken_kernel(done.stderr):
            return None, fault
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

    from .check_template import prompt_writer, runtime_stop

    data = json.load(sys.stdin)
    prompts, second_question = [], True
    with tempfile.TemporaryDirectory(prefix="fast-test-") as cache, lm.Engine(path, backend=lm.Backend.CPU(), cache_dir=cache) as engine:  # with all the room that the file has: some models write a long system text by themselves
        write = prompt_writer(engine, lm)
        for messages, context in data["prompts"]:
            try:
                prompts.append(write(messages, context))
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
    return bool(CONTEXT.search(str(error)) or re.search("too long", str(error), re.I))


def no_room(error):
    """None when the text was longer than the file has room for. Any other error is a fault."""
    if not lacks_room(error):
        raise error
    return None


if __name__ == "__main__":
    main(*sys.argv[1:])


def opens_alone(path, no_gpu, asked=False):
    """Without an old file nobody can say whether the graph or this machine is the reason for a refusal: the line tells it and passes. Only a kernel that does
    not compile is the fault of the file."""
    line = check_opens(None, path, no_gpu=no_gpu, asked=asked)
    if line.passed is not None:
        return line
    if asked:
        stopped = not_finished(line.sentence, again=not isinstance(line.sentence, Limit))
        return stopped._replace(details=line.details | stopped.details)
    return line._replace(passed=True, details=line.details | {"shown": False})


def ends_told(lines):
    """The lines of the test. Where a process ended without one, a line that says why."""
    try:
        yield from lines
    except NotFinished as why:
        yield "test", not_finished(str(why), why.again)
