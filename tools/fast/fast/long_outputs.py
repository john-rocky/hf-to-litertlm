"""Finds the few matrices whose output is far longer than what a later layer finds left of the hidden state.

At a few tokens of every text, mostly the first mark or line end, some models add a vector that is many times as long as the usual hidden state, and a layer
or two later they take most of it away again. What 4 bits cost in the matrix that writes this vector is small beside the vector, but it stays when the vector is
gone, and then it is large. A layer with a running state carries it on to every later token.

So a file with --bits 4 can keep 8 bits for such a matrix. To find it, the original reads the beginnings of a few conversations of the sample text."""
from collections import defaultdict
from dataclasses import replace
from functools import partial
from threading import Lock

import numpy as np

from .check_products import expert_answer
from .check_template import sample_options, tokens_of
from .errors import Unusable
from .quantize import finite_rows
from .reference import before_a_text, decoder
from .text_inputs import sample_talks

TIMES = 4  # as long as the shortest hidden state of the same token that a later layer reads. The last norm reads one too, but a long output there costs one token only
TALKS, LONG = 16, 64  # the beginnings of so many conversations, and the tokens of each
WRITERS = {"o", "mo", "down"}  # the matrices that add to the hidden state


def starts(folder, plan, template, needed=False):
    """The tokens that the original reads. Where the runtime cannot cut a text into tokens, a file with plain rounding does without the search."""
    if hasattr(plan, "starts"):
        return plan.starts
    try:
        return [tokens[:LONG] for tokens in tokens_of(folder, plan.config, template, sample_talks(plan.chat)[:TALKS], **sample_options(plan))]
    except Unusable as why:
        if needed:
            raise
        print(f"look at   The tool could not look for matrices with very long outputs, so all get 4 bits: {why}", flush=True)
        return None


def in_words(found, c):
    if c.norms_behind or c.extra_norms:
        return "not looked for: a norm behind the attention and feed-forward parts gives every output its usual length"
    more = " The experts were not looked at." if c.mixture else ""
    if not found:
        return f"for no matrix: no output is {TIMES} times as long as the hidden state that a later layer reads.{more}"
    mixed = "attention or Mamba" if c.mamba_heads else "attention or convolution" if c.conv_layers and not c.linear_heads else "attention"
    parts = {"down": "feed-forward", "mo": "Mamba", "o": mixed}
    once, each = c.norms_between[0] + 1 if c.norms_between else c.layers, {}  # a model that runs its layers several times has each matrix once
    for name, times in found.items():
        layer, _, role = name.rpartition(".")
        key = parts[role], int(layer) % once
        each[key] = max(times, each.get(key, 0))
    longest = ", ".join(f"the last matrix of the {part} part of layer {layer} ({times:.0f} times)" for (part, layer), times in sorted(each.items(), key=lambda x: -x[1]))
    one = len(each) == 1
    return (f"for {len(each)} matri{'x' if one else 'ces'}, whose output is much longer than the hidden state that a later layer reads: {longest}. "
            f"--long-outputs 4 gives {'it' if one else 'them'} 4 bits too. Layers count from zero.{more}")


def size(x):
    return np.sqrt(np.square(x, dtype="f8").sum(1))


class Output:
    """A matrix as reference.decoder wants it. It notes the length of its output at each token."""

    def __init__(self, numbers, note=None):
        self.numbers, self.note = numbers, note

    def times(self, x):
        y = np.asarray(x, "f4") @ self.numbers.T
        if self.note:
            self.note(size(y))
        return y


def find(original, pieces, pool, tell, *, head=None):
    """{name: how many times as long as the hidden state of the same token in a later layer its output gets} of the matrices that reach TIMES."""
    c = original.config
    if c.norms_behind or c.extra_norms:
        return {}  # a norm behind these matrices gives every output its usual length
    if c.mixture and c.mixture.inside:
        c = replace(c, mixture=replace(c.mixture, inside=0))
        original = replace(original, config=c)
    here, written, states, lock = {}, defaultdict(dict), defaultdict(dict), Lock()
    asked, answers = [None] * len(pieces), [None] * len(pieces)

    def weight(name, i=None):
        if head and name == "head" and i == 0:
            head.tokens = pieces[i]
            return head
        if name in original.vectors:
            return np.frombuffer(original.vectors[name].codes(0, 1), "<f4")
        with lock:
            if name not in here:
                w = original.weights[name]
                here[name] = np.empty((0, w.shape[1]), "f4") if name == "head" else np.ascontiguousarray(finite_rows(w, 0, w.shape[0]))
            numbers, writes = here[name], name.rpartition(".")[2] in WRITERS
            return numbers if name in ("cos", "sin") else Output(numbers, partial(written[name].__setitem__, i) if writes else None)

    def reading(i, tokens):
        n, places = len(tokens), np.arange(len(tokens))
        empty = np.zeros((c.kv_heads, n, c.head_dim), "f4")

        def ask(x):
            asked[i] = np.asarray(x, "f4")
            return lambda: answers[i]

        return decoder(
            c, lambda name: ask if name.endswith(".moe") else weight(name, i), np.concatenate([finite_rows(original.weights["embed"], t, 1) for t in tokens]),
            places, places, np.tri(n, dtype="?"), lambda layer, q: empty.copy(), lambda layer: empty.copy(), history=before_a_text(c), attention=np.float32,
            between_layers=True, stored=False, between_norm="between_norm" if "between_norm" in original.vectors else "norm",
            behind=lambda layer, h: states[layer].__setitem__(i, size(h)),
        )  # fmt: skip

    def advance(step):
        with np.errstate(over="ignore", invalid="ignore"):
            next(step)

    steps = [reading(i, tokens) for i, tokens in enumerate(pieces)]
    list(pool.map(advance, steps))  # to the first layer
    for layer in range(c.layers):
        tell(f"layer {layer + 1} of {c.layers}")
        list(pool.map(advance, steps))
        if layer in c.expert_layers:  # each piece waits for its experts
            x = np.concatenate(asked)
            scores = weight(f"{layer}.expert_router").times(x)
            result = expert_answer(original, layer, x, scores, pool, texts=True)[0]
            answers[:] = np.split(result, np.cumsum([len(tokens) for tokens in pieces])[:-1])
            list(pool.map(advance, steps))
        for name in [name for name in here if not name.startswith(f"{layer + 1}.")]:
            del here[name]
    together = lambda parts: np.concatenate([parts[i] for i in range(len(pieces))])
    left = np.stack([together(states[layer]) for layer in range(c.layers)])
    first = 0
    for last in (*c.norms_between, c.layers - 1):  # the shortest state from a layer on. A model that runs its layers twice has a norm between, and another length behind it.
        part = left[first : last + 1]
        part[:-1] = np.minimum.accumulate(part[-2::-1])[::-1]
        first = last + 1
    left[list(c.norms_between)] = np.inf  # only the state behind this norm was noted
    found = {}
    for name, parts in written.items():
        layer, _, role = name.rpartition(".")
        outputs = together(parts) * (c.down_scale if role == "down" else 1)
        found[name] = float((outputs / np.maximum(left[int(layer)], 1e-30)).max())
    # Some models run their layers several times.
    same = {id(original.weights[name]): times for name, times in found.items() if times >= TIMES}
    return {name: max(found[name], same[id(original.weights[name])]) for name in found if id(original.weights[name]) in same}
