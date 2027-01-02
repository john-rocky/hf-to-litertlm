"""The small tasks of the check answers, and the process that gives them to the released runtime.

    python -m fast.answer_tasks FILE CONTEXT cpu|gpu THREADS TASKS [GRAPHS]

prints one JSON object a line. check_answers.py starts it and judges what comes back."""
import json
import os
import random
import re
import sys
import tempfile
import time
from contextlib import nullcontext

from .check_stopped import guarded, was_stopped
from .check_text import TEXT
from .errors import Refused
from .passes import needs_ynnpack
from .prompt_graphs import AFTER, Pace, called, left_out, room_for, sizes_of, text_of, tokens_with
from .reply_channels import begins_a_header

SENTENCES = (
    ("The capital of France is", "Paris"),
    ("One, two, three, four, five, six,", "seven"),
    ("The opposite of hot is", "cold"),
)
EXAMPLE = "a nonempty reply to --example"
CHAT = "What is the capital of Italy? Answer with one word.", "Rome"
ROME = re.compile(r"\b(rome|roma)\b", re.I)  # some models answer in Italian
NUMBER = "The serial number of the device is"
ALL = "0123456"  # the sentences, the question and the numbers
ALL_TASKS = dict(zip(ALL, [*(task for task, _ in SENTENCES), CHAT[0], "a number behind 100 tokens", "a number in half the context", "a number in the whole context"]))
CHANCES = "7"
TEMPLATE = "the message about the chat template"  # beside the answers, when the runtime can not use it
TOO_LONG = "too long"  # beside the answers: the tasks that the file has no room for
TOO_SLOW = "too slow"  # the same for the tasks and prompt graphs with a step that would take this CPU longer than the runtime waits
GRAPHS = "the prompt graphs"  # beside the answers, on a CPU: those that got a prompt of their own, and those that none reaches
THROUGH = "a number of 24 digits through "
NUMBERS = "number prompts"
COUNTS = "prompt token counts"
UNFINISHED = "(no answer yet when the context was full)"  # of a model that thinks although it is asked not to
SCORE_NUMBERS, COPY_NUMBERS = "score numbers", "copy numbers"
SPARE = 16  # places of the context that stay free behind the text of chances


def main(path, context, backend, threads, tasks, graphs="[]"):
    import litert_lm as lm

    example = None
    if tasks == "example":
        tasks, example = json.load(sys.stdin)
    context, graphs, prompts = int(context), json.loads(graphs), []
    sizes, slots = sizes_of(path)
    least = (min(sizes.values(), default=0) + 3) // 4 * 4
    room = max(context, least)
    if graphs is None:
        room = room_for(sizes, slots, room)
    if graphs == []:
        sizes = {}  # A retry needs room for a prompt but no report on the graphs.
    if graphs:
        room = max(room, *(high + AFTER for *_, high in graphs))
    if slots:
        room = min(slots, room)
    greedy = lm.SamplerConfig(top_k=1, top_p=1.0, temperature=0.0, seed=1)
    where, more = lm.Backend.GPU(), {}
    if backend == "cpu":
        # One library for both files: the runtime would choose it by the operators of the graph, and they round differently. A looped file needs YNNPACK.
        where, more = lm.Backend.CPU(thread_count=int(threads)), {"enable_ynnpack": needs_ynnpack(path)}

    cache_dir = os.environ.get("FAST_TEST_CACHE")
    with (nullcontext(cache_dir) if cache_dir else tempfile.TemporaryDirectory(prefix="fast-test-")) as cache, lm.Engine(
        path, backend=where, max_num_tokens=room, cache_dir=cache, enable_benchmark=True, **more
    ) as engine:

        pace, slow = Pace(sizes, room), []
        in_front = 0

        def note(talk, seconds=0, text=None):
            nonlocal in_front
            if backend == "cpu":
                prompts.append(talk.get_benchmark_info().last_prefill_token_count)
                if sizes and text is not None and not pace.places:
                    in_front = prompts[-1] - len(engine.tokenize(text))
                pace.note(prompts[-1], seconds)

        def go_on(text, tokens, target=None):
            with engine.create_session(apply_prompt_template=False, sampler_config=greedy, max_output_tokens=tokens) as session:
                begin = time.monotonic()
                session.run_prefill([text])
                note(session, time.monotonic() - begin, text)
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

        if tasks == COPY_NUMBERS:
            for task, (text, answer) in json.load(sys.stdin).items():
                tokens = len(engine.tokenize(text))
                if tokens + 40 < room:
                    copy_number(task, text, answer, tokens=tokens)
                else:
                    print(json.dumps({TOO_LONG: task}), flush=True)
            return

        def fits(text, tokens):
            return len(engine.tokenize(text)) + tokens < room

        class PromptError(Exception):
            pass

        def in_a_chat(question, limit=48):
            with engine.create_conversation(sampler_config=greedy, extra_context={"enable_thinking": False},
                                            filter_channel_content_from_kv_cache=False) as chat:
                message = {"role": "user", "content": [{"type": "text", "text": question}]}
                try:
                    prompt = chat.render_message_to_string(message)
                except (RuntimeError, ValueError) as error:
                    if was_stopped(1, str(error)):
                        raise
                    raise PromptError(str(error)) from error
                if not fits(prompt, limit):
                    return None
                reply = chat.send_message(message, max_output_tokens=limit)
                note(chat)
                count = chat.get_benchmark_info().last_decode_token_count
            text = str(getattr(reply, "contents", reply))
            if count < limit or text.strip() and not begins_a_header(path, text):
                return text
            # A thought has filled the reply, or the reply ended inside the header of the answer. Ask again with all the room that there is.
            most = room - len(engine.tokenize(prompt)) - 1
            return UNFINISHED if limit >= most else in_a_chat(question, most)

        for n in map(int, tasks):
            more = {}
            if str(n) == CHANCES:
                try:
                    scores = chances(engine, context)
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
                if example is not None:
                    task, answer = EXAMPLE, None
                try:
                    reply = in_a_chat(example or task)
                except PromptError as error:  # A failure after rendering is a failed run, even if a plain question works.
                    from .ocr import ONE_PAGE, page_template
                    from .check_template import stored_template
                    reply = go_on(example or task, 48)
                    if ONE_PAGE not in str(error) or stored_template(path)[0] != page_template():
                        more = {"message": " ".join(str(error).split())[:200]}
            else:
                place = n - len(SENTENCES) - 1
                answer = "".join(random.Random(place).choices("0123456789", k=24))
                text = text_with_number(engine, answer, (100, context // 2, context - 100)[place])
                name = ("a", "a second", "a third")[place]  # in a short context two of these texts can have the same length
                tokens = len(engine.tokenize(text))
                if tokens + 40 < room:
                    if pace.too_slow(tokens + in_front):
                        print(json.dumps({TOO_SLOW: str(n)}), flush=True)
                    else:
                        copy_number(f"{name} number of 24 digits", text, answer, tokens=tokens)
                    continue
                reply = None
            if reply is None:
                print(json.dumps({TOO_LONG: str(n)}), flush=True)
                continue
            if answer is None:
                right = bool(reply.strip()) and reply != UNFINISHED
            else:
                right = bool(ROME.search(reply)) if task == CHAT[0] else answer.lower() in reply.lower()
            print(json.dumps({"task": task, "right": right, "text": reply} | more), flush=True)
        asked, left = [], left_out(sizes, prompts, room) if graphs is None else graphs
        count = tokens_with(engine) if left else None
        for graph, low, high in left:
            if pace.too_slow(low):
                slow.append(graph)
                continue
            answer = "".join(random.Random(low).choices("0123456789", k=24))
            if text := text_of(count, low, high, f"{NUMBER} {answer}.\n\n", f"\n{NUMBER}"):
                asked.append([graph, low, high])
                copy_number(THROUGH + graph, text, answer, graph=graph)
        if sizes:
            ran = called(sizes, prompts, room)
            print(json.dumps({GRAPHS: {"asked": asked, "not_reached": [name for name in sizes if name not in ran and name not in slow], TOO_SLOW: slow}}), flush=True)


def chances(engine, context):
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


def text_with_number(engine, number, length):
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
    guarded(main, sys.argv[1:])
