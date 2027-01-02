"""The line "replies" for a file whose weights were rounded with a text: does it now and then write what the original would hardly write?

Such a file can answer the small tasks and still break off in longer replies: in the middle of a sentence behind a word that makes no sense,
or with one short piece said over and over. It can do so in 16-bit floats, as a GPU computes, and not in the same questions on a CPU. So this
line needs a GPU. The file answers QUESTIONS short questions with numbers there, each in a conversation of its own, with at most WORDS
tokens. Replies that say one thing over and over are counted; good files hardly ever do so in a reply this short. The original does not judge
them, for it finds a repetition likely once it has begun. It reads up to JUDGED replies spread across the lengths that ended by themselves
and cut back into as many tokens as the runtime counted with the ending token. It reads them in 32-bit floats on this CPU. CHANCE lies
between the least likely tokens of broken replies and those of good ones. A reply without such a token counts as the model's own way to
answer.

    python -m fast.check_replies FILE        prints the replies and token counts of the runtime, as JSON"""
import json
import random
import re
import sys
import tempfile
import zlib

import numpy as np

from .check_file import Line
from .check_stopped import NotFinished, not_finished
from .given import opened

QUESTIONS, WORDS, JUDGED = 150, 64, 40
ROOM = 2048  # tokens of prompt and answer; some templates write a long text by themselves
REPEATS = 0.4  # of the size of a text that says one thing again and again, when it is packed
ALLOWED = 1  # broken replies
REPEATING = 5  # replies that repeat themselves; the smallest models can have one or two in a good file
CHANCE = -18.0  # a token whose logarithm lies below this counts as none of the original's own (see above)
NAMES = "Ada Ben Carla David Elena Felix Greta Hugo Ines Jonas Kemal Lena Marco Nadia Omar Petra Quinn Rosa Samir Tara".split()
THINGS = "apples pencils stamps marbles tickets bottles cards shells cookies books".split()
FORMS = (
    "{a} has {x} {t} and buys {y} more. Then {a} gives {z} {t} to {b}. How many {t} does {a} have now?",
    "A box holds {z} {t}. {a} fills {x} boxes and {b} fills {y} boxes. How many {t} are in the boxes together?",
    "{a} reads {x} pages on Monday, {y} pages on Tuesday and {z} pages on Wednesday. How many pages does {a} read on average a day?",
    "A train leaves with {x} people. At the first stop {z} people get off and {y} get on. How many people are on the train then?",
    "{a} sells {x} {t} for {z} dollars each and {b} sells {y} {t} for {w} dollars each. Who earns more, and by how much?",
    "{a} is {z} years older than {b}. In {w} years their ages add up to {x} years. How old is {b} today?",
    "A shirt costs {x} dollars. The shop takes {z} percent off. {a} pays with a {q} dollar note. How much money does {a} get back?",
    "{a} runs {z} kilometers a day for {w} weeks, and {b} runs {y} kilometers in total. Who runs further?",
)


def question(n):
    r, form = random.Random(n), FORMS[n % len(FORMS)]
    a, b = r.sample(NAMES, 2)
    x, y, z, w = r.randint(30, 90), r.randint(12, 60), r.randint(3, 12) * (5 if "percent" in form else 1), r.randint(2, 9)
    return form.format(a=a, b=b, t=r.choice(THINGS), x=x, y=y, z=z, w=w, q=x + 10 - x % 10)


def repeats(text):
    """A text that packs well says things again and again: English and Chinese of this length keep more than half of their size. (Scripts like Tamil
    or Thai may not. The questions here are English.) Or it ends with a piece that stands there four times or more, three times if it is longer
    than 30 characters. Spaces, the rule in a table and one number such as 0.3333 are no fault behind other words."""
    data, end = text.encode(), re.search(r"(.{1,30}?)\1{3,}\s*\Z|(.{31,130}?)\2{2,}\s*\Z", text[-400:], re.DOTALL)
    return len(data) >= 40 and len(zlib.compress(data, 9)) < REPEATS * len(data) or bool(end) and len(end[0]) >= 20 and not re.fullmatch(r"[\s|:=_-]*|[\d.,]{1,40}\s*", end[0])


def compare_replies(path, original, threads):
    """`original` is a read_hf.Original."""
    from .check_file import File
    from .check_original import in_own_process
    from .check_rounding import finer
    from .check_text import Vocabulary

    try:
        found, error = in_own_process(__name__, path)
    except NotFinished as why:
        return not_finished(str(why), why.again)
    if error:
        return Line(False, f"the released runtime does not get through {QUESTIONS} short questions: {error}")
    asked, repeated, found = found[0], found[1], found[2:]
    if not asked:
        return Line(True, "not asked: the file has no room for a short question and its answer",
                    {"shown": False, "read_by_the_original": 0, "ended_but_not_read": 0, "not_the_same_tokens": 0, "not_ended": 0})
    file = File(path)
    beginning = Vocabulary(file).beginning  # the runtime puts this token in front by itself
    front = len(beginning)
    replies = [*found, *repeated]
    for reply in replies:
        if reply["prompt"][:front] != beginning:
            reply["prompt"] = beginning + reply["prompt"]
        reply["generated"] = reply["token_count"] - len(reply["prompt"])
    # A reply that may have hit the limit cannot tell us how the runtime counted the opener.
    evidence = [r for r in replies if r["ends"] and r["generated"] + front < WORDS]
    matches = [sum(r["generated"] + extra == len(r["tokens"]) + 1 for r in evidence) for extra in (0, front)]
    extra = front if matches[1] > matches[0] else 0
    ended = [r for r in found if r["generated"] + extra < WORDS]
    same = sorted((r for r in ended if r["ends"] and r["generated"] + extra == len(r["tokens"]) + 1), key=lambda r: len(r["tokens"]))
    read = same if len(same) <= JUDGED else [same[i * (len(same) - 1) // (JUDGED - 1)] for i in range(JUDGED)]
    again = [r["text"] for r in repeated]
    told = []
    for reply in read:
        if least_chance(original, reply["prompt"], reply["tokens"], reply["ends"], threads) < CHANCE:
            told.append(reply)
    left, different, capped = len(same) - len(read), len(ended) - len(same), len(found) - len(ended)
    details = {"questions": asked, "read_by_the_original": len(read), "repeating": again,
               "ended_but_not_read": left, "not_the_same_tokens": different, "not_ended": capped,
               "broken": [{"question": question(r["n"]), "reply": r["text"]} for r in told]}
    text = f"of {asked} short replies {len(again)} repeat themselves (allowed: {REPEATING})"
    text += f", and {len(told)} of the {len(read)} that the original read are not in its way (allowed: {ALLOWED})" if read else ""
    text += f"; {left} more ended and are not read" if left else ""
    text += f"; {different} ended but are not read, because their text does not give the number of tokens that the runtime counted" if different else ""
    text += f"; {capped} had not ended after {WORDS} tokens and are not judged" if capped else ""
    text += "; this part tells little because the original could read fewer than 10 replies" if len(read) < 10 else ""
    if len(told) > ALLOWED or len(again) > REPEATING:
        ends = [r["text"] for r in told] if len(told) > ALLOWED else again
        return Line(False, f"{text}: {'; '.join(repr(end[-60:]) for end in ends[:3])}. Give talks like these with --text{finer(file)}", details)
    return Line(True, text, details)


def least_chance(original, prompt, reply, ends, threads):
    """The logarithm of the chance that the original gives the least likely token of the reply. `ends`: one of these tokens ended it, if any."""
    from .check_agreement import next_scores

    scores = next_scores(original, [*prompt, *reply], threads)[len(prompt) - 1 :].astype("f8")
    scores -= scores.max(1, keepdims=True)
    scores -= np.log(np.exp(scores).sum(1, keepdims=True))
    said = scores[np.arange(len(reply)), reply]
    return float(min([*said, *([scores[-1, ends].max()] if ends else [])], default=0.0))


def main(path):
    import litert_lm as lm

    from .check_file import File
    from .check_original import no_room
    from .metadata import LlmMetadata

    file = File(path)
    content = next(LlmMetadata.FromString(data.tobytes()) for (kind, _), data in file.others().items() if kind == "LlmMetadataProto")
    stops = [i for token in content.stop_tokens for i in token.token_ids.ids]
    greedy, found, again, asked = lm.SamplerConfig(top_k=1, top_p=1.0, temperature=0.0, seed=1), [], [], 0
    with tempfile.TemporaryDirectory(prefix="fast-test-") as cache, lm.Engine(
        path, backend=lm.Backend.GPU(), max_num_tokens=min(opened(file.decoder.slots()), ROOM), cache_dir=cache
    ) as engine:
        for n in range(QUESTIONS):
            try:
                with engine.create_conversation(sampler_config=greedy, extra_context={"enable_thinking": False}) as talk:
                    message = {"role": "user", "content": [{"type": "text", "text": question(n)}]}
                    prompt = engine.tokenize(talk.render_message_to_string(message))
                    reply = talk.send_message(message, max_output_tokens=WORDS)
                    count = talk.token_count
            except RuntimeError as error:
                no_room(error)
                continue
            asked += 1
            text = str(getattr(reply, "contents", reply))
            collected = again if repeats(text) else found
            collected.append({"n": n, "text": text, "prompt": prompt, "tokens": engine.tokenize(text), "ends": stops, "token_count": count})
    print(json.dumps([asked, again, *found]))


if __name__ == "__main__":
    main(*sys.argv[1:])
