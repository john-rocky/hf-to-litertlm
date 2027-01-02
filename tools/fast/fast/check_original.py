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
from contextlib import nullcontext
from pathlib import Path

from . import cpu_budget, awake, chat_template, check_checkpoint, check_memory, metadata, progress, spread
from .check import _worker, run_lines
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
from .errors import Unusable
from .thought_rewind import outcome


def checks(path, chat, original, threads, by_text=False, author=None, *, no_sums=False, tuned=False, expected=None, file=None, options=(), prior=None, sums_first=False, example=None):
    """Yields (name, Line). `original` is the read_hf.Original that the file was made from. `by_text`: see check_rounding.py. `author`: the author's own
    model, where `original` has its hidden state spread. `sums_first`: a file that loses the short sums is not looked at any further."""
    from . import tiles
    lengths, mixed, sums = [], False, False
    if not tiles.current.get().workers:
        file = file or File(path)
        graph = file.decoder
        mixed, sums = file.half_products, not no_sums and four_bits(file)
        lengths = [int(graph.subgraph(key).tensors[ports["input_pos"]].shape[-1])
                   for key in graph.signatures if key != "decode" and "input_pos" in (ports := graph.ports(key)[0])]
    cache = getattr(file, "kv_scales", ())
    with cpu_budget.checking(original.config, lengths, threads, by_text, sums, mixed, kv_cache=cache) as threads, spread.Writes.in_use():
        if chat is None:
            # Use the template in the file, which may have been supplied with --template.
            tokenizer = metadata.Tokenizer(original.folder, original.config.vocab)
            chat = file_chat(file, tokenizer.special, original.config.vocab, example=example)
            del tokenizer
        if sums_first and not no_sums:
            file = file or File(path)
            plain = not getattr(original.config, "hybrid", None) and not getattr(original.config, "inkling", False) and not getattr(original.config, "sage", False) and not file.kv_scales
            if plain and four_bits(file) and not file.half_products and not file.only_on_a_gpu and not check_memory.shortage(file):
                progress.step("the check sums, before the others", progress.BY_SIZE)
                for name, line in readings(path, original, Products(file, original), threads, False, True, tuned=tuned):
                    yield name, line
                    if line.passed is False:
                        return
                no_sums = True
        if author:
            yield "spread", same_model(author, original, threads)
        for name, line in _lines(path, chat, original, threads, by_text, no_sums, tuned, expected, file, prior):
            yield name, advised(name, line, model=True, options=options)


def stored_chat(content, special, round_trip=None, *, one_question=False, example=None):
    """Probe complete turns without the history wrapper. Keep the wrapper for prompt checks."""
    from .reply_channels import decoded_marks, stored_prompt_end

    template = content.jinja_prompt_template
    from . import ocr
    if ocr.ONE_PAGE in template and template == ocr.page_template():
        return ocr.page_chat(special)
    if one_question:
        return chat_template.Chat(template, special, one_question=True, example=example)
    chat = chat_template.complete_turns(template, special, example=example)
    if not chat.text_content:
        if content.HasField("text_content_config"):
            raise Refused("The stored template does not identify its named reply headers.")
        chat = chat_template.Chat(template, special, example=example) if chat.author != template else chat
        if start := stored_prompt_end(content):
            chat.prompt_end, chat.template = start, template
            if not chat.thought:
                chat.thought = next(((c.start, c.end) for c in content.channels if c.channel_name == "thought"), None)
                if not chat.thought:
                    raise Refused("The file does not identify the thought marks in prompt_end.")
                chat.prompt_marks = chat.thought, None
        return chat
    chat.template = template
    if round_trip is not None:
        chat.reply_marks = decoded_marks(chat, round_trip)
        if chat.reply_marks is None:
            if content.channels or content.HasField("text_content_config"):
                raise Refused("The tokenizer does not preserve the stored reply headers.")
            return chat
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
                              "To write the marks anew, run uv run fast.py file FILE NEW --form text.original --original MODEL")
    return chat


def file_chat(file, special, vocab, *, example=None):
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
    one_question = "--one-question" in str(file.model_command).split()
    return stored_chat(metadata.LlmMetadata.FromString(data), special, round_trip, one_question=one_question, example=example)


def checkpoint_lines(folder, file, gpu, threads, *, no_gpu=False, no_sums=False, tuned=False, example=None):
    """Run the same checks as the model command, using an original checkpoint on disk."""

    from .origin import input_digest
    from .template_render import read_example

    command = str(file.model_command)
    if "--example" in command.split():
        if example is None or f"--example FILE (sha256 {input_digest(example)})" not in command:
            raise Unusable("Give --example FILE with the same message file used to write this model.")
    example_path, example = example, read_example(example)
    retry_path = None if tuned else file.path  # tune installs its file only after the checks pass

    def stopped(space, what, gpu):
        line = check_memory.stopped(space, folder, retry_path, what, gpu=gpu)
        return check_memory.with_example(line, example_path) if retry_path is not None else line

    tuned = tuned or file.tuned
    original, author = check_checkpoint.original(folder, file.decoder.slots(), file.passes), None
    if file.spread:
        original, author = spread.turned(original)[0], original
    lines = checks(file.path, None, original, threads, file.rounding == "text", author, no_sums=no_sums, tuned=tuned, file=file, example=example)
    for name, line in ends_told(lines):
        if "runtime_bytes" in line.details:
            what = "hybrid agreement or answers" if name == "agreement" else "answers"
            if not no_gpu:
                what += " or the GPU check"
            yield name, stopped(line.details, what, gpu or file.only_on_a_gpu)
            return
        yield name, line
    if not no_gpu and (space := check_memory.shortage(file)):
        yield "opens", stopped(space, "the GPU check", True)
        return
    line = opens_alone(file.path, no_gpu, asked=gpu)
    yield "opens", line
    if not gpu or not line.passed:
        return
    if file.rounding == "text":
        yield "replies", compare_replies(file.path, original, threads)
    yield "answers", judge_answers(file.path, threads, "gpu", example=example)


def _lines(path, chat, original, threads, by_text, no_sums=True, tuned=False, expected=None, file=None, prior=None):
    from .check_half import cpu_path, for_cpu

    probe = {"example": chat.example} if getattr(chat, "example", None) else {}
    folder = original.folder
    try:
        progress.step("the check weights")
        file = file or File(path)
        if fault := file.mamba_fault():
            yield "graph", Line(False, fault)
            return
        if getattr(original.config, "inkling", False):
            if space := check_memory.shortage(file):
                yield "agreement", check_memory.stopped(space, folder, path, "agreement or answers")
                return
            from .check_conditions import compare_conditions

            kernels = compare_conditions(None, file)
            if kernels is not None:
                yield "kernels", kernels
                if not kernels.passed:
                    return
            yield from _read(path, chat, original, threads, False, file, False, expected=expected)
            yield "answers", judge_answers(path, threads, **probe)
            return
        if getattr(original.config, "hybrid", None) or getattr(original.config, "sage", False):
            from .hybrid_proof import check

            for name, line in check(path, original, threads):
                yield name, line
                if not line.passed:
                    return
            space = check_memory.shortage(file)
            yield from _read(path, chat, original, threads, False, file, False, expected=expected, plain_file=file if space else None)
            if space:
                yield "agreement", check_memory.stopped(space, folder, path, "hybrid agreement or answers")
            else:
                yield "answers", judge_answers(path, threads, **probe)
            return
        weights = compare_with_original(file, folder, threads, by_text)
        yield "weights", weights
        if warning := weights.details.get("floor_warning"):
            yield "look at", Line(True, warning)
        yield from file.decoder.awake_lines()
        # Short texts and vocabulary entries can still overflow after logits.
        remaining, words = [], ["tuned"] if tuned else []
        for name, line in run_lines("fast.check_model", Path(path).absolute(), folder.resolve(), original.config.cache, threads, *words):
            if file.half_products and name in ("control", "limits") and line.details.get("finished", True):
                remaining.append((name, line))
                continue
            yield name, line
            if line.passed is False:
                return
        space = check_memory.shortage(file)
        if file.only_on_a_gpu and not file.half_products and not space:
            yield "answers", Line(None, "only a GPU may run this file", {"backend": "cpu"})
            return
        sums = not no_sums and four_bits(file)
        # A half-product file only needs a disk copy for the released CPU runtime.
        with nullcontext(path) if space else cpu_path(file) as cpu:
            plain_file = for_cpu(file) if space else None
            for name, line in _read(cpu, chat, original, threads, by_text, file, sums, tuned, getattr(file, "kimi_products", ""),
                                    expected=expected, plain_file=plain_file, prior=prior):
                if file.half_products and name != "look at":
                    line = line._replace(details=line.details | {"half_copies": ["new"]})
                yield name, line
                if (file.half_products or space) and line.passed is False:
                    return
            # An overflowing layer can hide the deliberate error in the control trial.
            yield from remaining
            if space:
                yield "answers", check_memory.stopped(space, folder, path, "answers", gpu=file.only_on_a_gpu)
                return
            progress.step("the check answers: the released runtime answers on this CPU", progress.BY_SIZE)
            line = judge_answers(cpu, threads, **probe)
            if file.half_products:
                line = line._replace(details=line.details | {"half_copies": ["new"]})
            yield "answers", line
    except MemoryError:
        raise NotFinished("this computer ran out of free memory during the checks. Try fewer --threads or a larger computer") from None
    except awake.Fault as error:
        yield "awake", Line(False, str(error))
        return
    except OSError as error:
        if not (issue := resource_issue(error)):
            raise
        raise NotFinished(issue) from error
    except Refused as error:
        yield "graph", Line(False, f"these checks do not understand the file: {error}")


def _read(path, chat, original, threads, by_text, file, sums, tuned=False, kimi="", *, expected=None, plain_file=None, prior=None):
    progress.step("the check prompts")
    try:
        with check_memory.text_model(path, original.config, expected, bool(plain_file)) as tokenizer:
            for name, line in _reading(path, chat, original, threads, by_text, file, sums, tuned, kimi, tokenizer, plain_file, prior):
                if plain_file and name != "look at":
                    line = check_memory.plain(line, name == "prompts")
                yield name, line
    except check_memory.WrongSettings as why:
        yield "prompts", Line(False, str(why))


def _reading(path, chat, original, threads, by_text, file, sums, tuned, kimi, tokenizer, plain_file, prior=None):
    from .check_product_range import Ranges

    if chat.text_content and chat.template != chat.author:
        file_chat(File(path), chat.special, original.config.vocab, example=chat.example)
    again, cases = chat.read_again(), list(chat.cases())
    if not cases:
        raise Refused("The chat template cannot write any of the test prompts.")
    yield "prompts", compare_prompts(tokenizer, cases, again, chat.thought, chat.excluded(again), one_question=chat.one_question)
    if plain_file and (getattr(original.config, "hybrid", None) or getattr(original.config, "sage", False)):
        return  # the hybrid reference expands all matrices at once
    if file.kv_scales:
        from .check_cache import balanced
        original = balanced(file, original)
    m = original.config.mixture
    square = m and not m.gate
    if plain_file:
        from .check_products import TOKENS

        what = "agreement and products" if by_text or square else "agreement"
        progress.step(f"the check {what}: the plain decoder reads the original and the file layer by layer")
        check_memory.estimate(original, threads, TOKENS, what, products=by_text or square)
    else:
        progress.step("the check agreement: the original model reads a text on this CPU", progress.BY_SIZE)
    products = Products(plain_file or File(path), original, activation_only=not by_text) if by_text or square else None
    ranges = None
    if file.half_products:
        from .check_expert_weights import placement, tables_by_layer

        config = products.config if products else placement(original.config, tables_by_layer((plain_file or File(path)).decoder, "decode"))
        ranges = Ranges(original, products, config, kimi=kimi)
    agreement = compare_agreement(tokenizer, original, threads, ranges or products, plain_file=plain_file, prior=prior)
    if ranges:
        ranges.read(plain_file or File(path), threads, tuned=tuned)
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
        progress.step(f"the check {what}: each reader checks {reading_work(texts, sums)} in batches", "" if plain_file else progress.BY_SIZE)
        if not by_text:  # what the lines above needed can hold less than all matrices
            products, ranges = Products(plain_file or File(path), original), None
        try:
            for name, line in readings(path, original, products, threads, texts, sums, ranges=ranges, tuned=tuned,
                                       tokenizer=tokenizer if plain_file else None):
                if ranges and name == "texts":
                    yield from range_lines(ranges.line())
                yield name, line
        except MemoryError:
            raise NotFinished(f"this computer has too little free memory for the check {what}; fewer --threads need less") from None


def range_lines(line):
    yield "range", line
    for warning in line.details.get("small_products", ()):
        yield "look at", Line(True, warning)


def compare_prompts(path, cases, again=(), marks=None, excluded=(), *, one_question=False):
    try:
        written, error = written_prompts(path, cases, again, marks, one_question=one_question)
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
    if cases and not fits:
        return Line(False, "the file has no room for any test prompt", details)
    text = f"the released runtime matched {fits} of {len(cases)} normalized prompts"
    if fits < len(cases):
        text += f". Skipped {len(cases) - fits} for lack of room"
    if one_question:
        details["one_question"] = second_question == "refused"
        details["second_question_fits"] = None
        if not details["one_question"]:
            return Line(False, "the file did not refuse a second user message with the one-question limit", details)
        text += ". The file refused a second user message"
    elif second_question == "one page":
        text += ". The template requires one picture and one question"
    elif second_question is not None:
        text += ". The second question with default settings " + ("fit" if second_question else "had no room")
    if rewind := outcome(stop, again, excluded, skips[0] if skips else []):
        text += ". " + rewind
    return Line(stop is None, text, details)


def judge_answers(path, threads, backend="cpu", *, example=None):
    from .answer_tasks import EXAMPLE
    from .check_answers import _place, answers, visible_tokens
    from .prompt_graphs import not_reached, too_slow

    try:
        found, missing, too_long, slow, adapter = answers(path, backend, threads, **({"example": example} if example else {}))
    except NotFinished as why:
        return not_finished(str(why), why.again)
    except Unusable as error:
        return Line(False, str(error))
    reply = next(((text, present) for task, text, present in found if task == EXAMPLE), None)
    found = [entry for entry in found if entry[0] != EXAMPLE]
    details = {"tasks": [{"task": task, "new": text, "right": right} for task, text, right in found], "graphs_not_called": missing, "left_out": too_long}
    if slowly := too_slow(*slow):
        details["too_slow"] = [*slow[0], *slow[1]]
    place, gpu = _place(backend, adapter)
    details.update(backend=backend, adapter=adapter, gpu=gpu, single_file=True)
    if example is not None and reply is not None:
        details["example"] = {"reply": reply[0], "received": reply[1]}
        if not reply[1]:
            return Line(False, "The model gave no reply to --example.", details)
        notice = "The model gave a reply to --example."
        if found:
            notice += f" The model got {sum(right for *_, right in found)} of {len(found)} other answers right on {place.rstrip(',')}."
        if missing:
            notice += " " + not_reached(missing)
        return Line(True, notice + slowly, details)
    notice = ""
    if example is not None:
        details["example"] = {"asked": False, "status": "inconclusive"}
        notice = "--example was not asked because there was no room for a reply. "
    if not found:
        return Line(True, notice + "not asked: the file has no room for any of the small tasks", details | {"shown": False})
    line = f"{sum(right for *_, right in found)} of {len(found)} small tasks are right on {place.rstrip(',')}" + (f"; {not_reached(missing)}" if missing else "")
    line += (f"; {len(too_long)} left out, because the file has no room for them" if too_long else "") + slowly
    wrong = [f"{task!r} gives {text[:60]!r}" for task, text, right in found if not right]
    if not any(text.strip() for _, text, _ in found):
        return Line(False, notice + "the runtime gets through the file, but it says nothing at all", details)
    result = Line(True, notice + line + (f"; no fault by itself, look whether the original does better: {'; '.join(wrong)}" if wrong else ""), details)
    return visible_tokens(path, result)


def written_prompts(path, cases, again=(), marks=None, *, one_question=False):
    """([the prompts, whether a second question was asked, where the runtime stops behind a thought or None], None), or (None, why it did not work). A prompt without room is None."""
    data = {"prompts": [(messages, context) for _, messages, context, _ in cases], "again": again, "marks": marks, "one_question": one_question}
    return in_own_process(__name__, path, data=json.dumps(data))


def in_own_process(module, path, *arguments, data=""):
    """(what the module prints, None), or (None, why it did not work). A crash there is an answer too, and the file is closed behind it."""
    command = [sys.executable, "-m", module, str(Path(path).absolute()), *map(str, arguments)]
    place = Path(__file__).resolve().parents[1]
    gpu = module == "fast.check_replies" or module == "fast.check_media" and arguments[1:2] == ("gpu",)
    done = run_checked(subprocess.run, command, gpu=gpu, input=data.encode(), capture_output=True, cwd=place)
    if gpu:
        from .check_answers import _adapter, broken_kernel

        if module == "fast.check_media" and hasattr(_worker, "media_adapters"):
            _worker.media_adapters.append(_adapter(done.stderr))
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

    from .check_template import prompt_writer, runtime_stop, stored_template

    data = json.load(sys.stdin)
    prompts, second_question = [], None
    with tempfile.TemporaryDirectory(prefix="fast-test-") as cache, lm.Engine(path, backend=lm.Backend.CPU(), cache_dir=cache) as engine:  # with all the room that the file has: some models write a long system text by themselves
        write = prompt_writer(engine, lm)
        for messages, context in data["prompts"]:
            try:
                prompts.append(write(messages, context))
            except RuntimeError as error:
                prompts.append(no_room(error))
        # Use the same questions as the prompt checks. A one-question file has no such pair.
        pair = next((messages for messages, context in data["prompts"] if not context and
                     [m["role"] for m in messages] == ["user", "assistant", "user"]), None)
        if data.get("one_question"):
            # Ask the stored template itself. Rebuilding the guard locally would hide a missing guard.
            user = data["prompts"][0][0][-1]
            try:
                write([user, chat_template.ASSISTANT, user | {"content": user["content"] + "?"}], {})
            except RuntimeError as error:
                if chat_template.ONE_QUESTION in str(error):
                    second_question = "refused"
        elif pair:
            try:
                with engine.create_conversation() as talk:
                    for message in pair[::2]:
                        talk.send_message(message["content"], max_output_tokens=8)
                second_question = True
            except RuntimeError as error:
                from .ocr import ONE_PAGE, page_template
                single = ONE_PAGE in str(error) and stored_template(path)[0] == page_template()
                second_question = "one page" if single else bool(no_room(error))
        stop, short = None, []
        if data["again"]:
            stop, short = runtime_stop(engine, lm, data["again"], data["marks"], *stored_template(path))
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
