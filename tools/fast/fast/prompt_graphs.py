"""Which prompt graphs of a file the released runtime calls, and a prompt for each of the others.

A file has several graphs that read a prompt, one for 1,024 tokens at once, one for 256 and so on, and the runtime cuts a prompt so that
they fit. The questions of the test are short. Without more prompts some graphs would never run in it, and a fault there would not show.

    sizes_of(path)                  ({prompt graph: how many tokens it takes at once}, the length of the cache)
    called(sizes, prompts, room)    the graphs that run on a CPU for prompts of so many tokens
    left_out(sizes, prompts, room)  how long a prompt has to be for each of the others
    text_of(count, low, high)       a text of such a length
    tokens_with(engine)             how the runtime counts, for text_of
    not_reached(names)              what to say about graphs that no prompt reaches
    Pace(sizes, room)               whether a step of a prompt would take longer than the runtime waits
    too_slow(tasks, names)          what to say about tasks and graphs that were left out for that"""
import bisect

from .check_inplace import PROMPT
from .check_text import TEXT
from .container import Container
from .inplace import find_decoder, slots_of
from .old_graph import Model
from .skim import Skim

AFTER = 64  # places of the cache that stay free behind such a prompt, for what the test asks then
PATIENCE = 480  # seconds. LiteRT-LM waits 600 seconds between steps. Leave room for a slower run.


def sizes_of(path):
    container = Container(path)
    skim = Skim(Model(container.source, find_decoder(container).begin))
    return {name: opened(call.tokens) for name, call in skim.signatures.items() if name.startswith(PROMPT)}, slots_of(skim)


def opened(tokens):
    """How many tokens a graph takes once the runtime has opened it. A prime from 11 on only holds the place of a rounder number below it
    (LiteRT-LM 0.21.0, GetDefaultTargetNumber in runtime/executor/magic_number_configs_helper.cc)."""
    if tokens < 11 or any(tokens % n == 0 for n in range(2, int(tokens**0.5) + 1)):
        return tokens
    return tokens // 256 * 256 if tokens > 256 else 1 << tokens.bit_length() - 1


def room_for(sizes, slots, least):
    """How many tokens a conversation has to hold so that a prompt can fill the largest graph, as far as the cache goes."""
    room = max(least, max(sizes.values(), default=0) + min(sizes.values(), default=0) + 2 * AFTER)
    return min(room, slots) if slots else least


def called(sizes, prompts, room):
    """The runtime takes the largest graph as long as the prompt fills it, then the next one, and the smallest for what is left. So it does on
    a CPU (LiteRT-LM 0.21.0, GetOptimizedPrefillWorkGroups in runtime/executor/litert_compiled_model_executor_utils.cc); on a GPU it may fill
    up a larger one. Two graphs of one size count as not called, because nothing tells which of them it takes."""
    found, order = set(), sorted({n for n in sizes.values() if n <= room}, reverse=True)
    for left in prompts:
        for n in order:
            if left >= n or left and n == order[-1]:
                found.add(n)
                left %= n
    return [name for name, n in sizes.items() if n in found and list(sizes.values()).count(n) == 1]


def left_out(sizes, prompts, room):
    """[(graph, low, high)]: a prompt of at least `low` tokens, and of less than `high`, makes the runtime call this graph. Each is as short as
    it can be. A graph that no prompt reaches is not in the list."""
    have, ask = called(sizes, prompts, room), []
    for name, n in sorted(sizes.items(), key=lambda item: item[1]):
        if name in have or n + AFTER > room or name not in called(sizes, [n], room):
            continue
        # What is left of a longer prompt goes to a smaller graph, which writes all its places of the cache, filled or not.
        ask.append((name, n, min([m for m in sizes.values() if n < m <= room] + [max(n + 1, room - AFTER - min(sizes.values()) + 1)])))
    return ask


def text_of(count, low, high, head="", tail=""):
    """A text of at least `low` tokens and less than `high`, or None. `count(text)` tells how many the runtime makes of a text."""
    words = TEXT.split()
    make = lambda k, more="": head + " ".join(words[i % len(words)] for i in range(k)) + more + tail
    k = bisect.bisect_left(range(high), low, lo=1, key=lambda k: count(make(k)))
    if count(make(k)) < high:
        return make(k)
    for more in (" a" * i + "." * j for i in range(AFTER) for j in (0, 1)):  # a word less, and small steps from there
        if low <= count(make(k - 1, more)) < high:
            return make(k - 1, more)
    return None


def tokens_with(engine):
    """count(text) for text_of: the tokens of a text with what the runtime puts in front of it by itself. The engine needs enable_benchmark."""
    with engine.create_session(apply_prompt_template=False) as session:
        session.run_prefill(["a"])
        in_front = session.get_benchmark_info().last_prefill_token_count - len(engine.tokenize("a"))
    return lambda text: in_front + len(engine.tokenize(text))


class Pace:
    """Estimate the rate from the longest measured prompt. Each graph computes all its places, filled or not."""

    def __init__(self, sizes, room):
        self.sizes, self.places, self.seconds = sorted({n for n in sizes.values() if n <= room}, reverse=True), 0, 0

    def work(self, tokens):
        places = 0
        for n in self.sizes:
            places += tokens // n * n
            tokens %= n
        return places + (self.sizes[-1] if tokens else 0)

    def note(self, tokens, seconds):
        if self.sizes and seconds and self.work(tokens) >= self.places:
            self.places, self.seconds = self.work(tokens), seconds

    def too_slow(self, tokens):
        if not self.places or not tokens:
            return False
        # The CPU takes the largest graph it can fill first. Each run restarts the clock.
        longest = next((n for n in self.sizes if n <= tokens), self.sizes[-1])
        return longest * self.seconds / self.places > PATIENCE


def too_slow(tasks, names):
    if not tasks and not names:
        return ""
    parts = [f"{len(tasks)} of the tasks"] * bool(tasks) + [f"the prompt graph{'s' * (len(names) > 1)} {', '.join(names)}"] * bool(names)
    return (f"; {' and '.join(parts)} left out, because this machine would need longer for one step of a prompt of that length than the 10 minutes after which LiteRT-LM gives up."
            " A faster machine can check that too")


def not_reached(names):
    *front, last = names
    return f"no prompt was found that makes the runtime call {', '.join(front)}{' and ' * bool(front)}{last} on a CPU, so this line does not speak for {'them' if front else 'it'}"
