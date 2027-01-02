"""Random models in random forms: does the graph writer ever write a graph that computes something else, without an error?

    python -m unittest tests.test_writer        or        python tests/test_writer.py
    python tests/test_writer.py --count 2000 --seed 1000 --jobs 8        a longer search with a report

Every graph is computed in numpy with random weights and compared with the plain decoder of fast/reference.py, which shares no code
with the writer. This is done twice: once a composite is its body, as on a CPU, and once it is its definition from
fast/check_definitions.py, which goes by the attributes and the inputs alone, as on a GPU. fast/padded.py adds a prompt that is shorter than
its graph, and fast/contract.py looks for what else a GPU would refuse or misread.

A case ends as proven, as refused by the writer with a sentence, or as wrong. A wrong case is made smaller: every setting that can go back
to its default without the fault going away does so, and what is left is shown.

The test takes about a minute with 4 free threads. It needs what the tool needs, no model and no download.
"""
import argparse
import os
import random
import sys
import unittest
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from small_front import front_of, width_of  # noqa: E402

from fast import decoder, kv_cache, operators  # noqa: E402
from fast.check_definitions import DEFINITIONS, Disagree, definition  # noqa: E402
from fast.container import Source  # noqa: E402
from fast.contract import OTHER, broken  # noqa: E402
from fast.errors import Refused, Unusable  # noqa: E402
from fast.graph import frequencies  # noqa: E402
from fast.old_graph import Model  # noqa: E402
from fast.padded import prove_padded  # noqa: E402
from fast.parts import CHOICES, FORMS, SHARED, Form, forms_of  # noqa: E402
from fast.prove import Weights, prove  # noqa: E402
from fast.record import Config  # noqa: E402
from fast.rewrite import stand_in_by_name  # noqa: E402

COUNT, JOBS = 390, 4
LIMIT = 3e-6  # of the largest number: the constants of a graph have 32 bits, those of the plain decoder 64, which made 8e-7 in 750 cases
SIZES = dict(layers=2, hidden=64, heads=8, kv_heads=2, head_dim=16, ffn=96, vocab=50, cache=40, theta=1e4, norm_eps=1e-5)
BYTE_CACHE = dict(kv_scales=((.03125, .0625), (.015625, .03125)), kv_balance=kv_cache.DESCRIPTION + "{}")
STRETCHED = "stretched"  # stands for frequencies that no theta gives; how many there are depends on the head
WIDE = dict(input_width="wide", decode_input="embeddings")  # how wide depends on the model
SHORT = "short"  # stands for frequencies that turn only 8 numbers of a head, and so another part of it than the other layers do
# What models differ in. A case has another value than the default in about every third line, and each value has its turn.
MODELS = {
    "heads": [dict(kv_heads=1), dict(heads=4, kv_heads=4), dict(heads=9, kv_heads=3), dict(heads=1, kv_heads=1), dict(head_dim=8), dict(head_dim=24)],
    "sizes": [dict(layers=1), dict(layers=3), dict(hidden=128), dict(cache=37), dict(cache=48)],
    "frequencies": [dict(frequencies=STRETCHED), dict(frequencies=STRETCHED, frequency_layers=(1,)), dict(frequencies=STRETCHED, rope_gain=1.25),
                    dict(frequencies=STRETCHED, exact_angles=True), dict(frequencies=SHORT, frequency_layers=(1,))],  # fmt: skip
    "window": [dict(window=12, window_layers=(0,)), dict(window=5, window_layers=(1,)), dict(window=30, window_layers=(0, 1))],
    "head_gates": [dict(head_gates=True), dict(head_gates=True, head_activation="softplus")],
    "heads_per_layer": [dict(heads_per_layer=True)],
    "activation": [dict(activation="gelu")],
    "turned": [dict(turned=8)],
    "unrotated": [dict(unrotated=(1,)), dict(unrotated=(0,), unrotated_q_scale=1.0), dict(unrotated=(0, 1))],
    "q_scale": [dict(q_scale=0.015625)],
    "qk_norm": [dict(qk_norm="before"), dict(qk_norm="after"), dict(qk_norm="whole")],
    "qkv_bias": [dict(qkv_bias=True)],
    "norms": [dict(norms_behind=True), dict(norm_groups=4), dict(norms_between=(0,)), dict(centered_norms=True)],
    "side_by_side": [dict(side_by_side=True)],
    "embed_scale": [dict(embed_scale=12.0)],
    "logit_scale": [dict(logit_scale=0.125)],
    "back": [dict(back=True)],
    "prefill_input": [dict(prefill_input="tokens")],
    "decode_input": [dict(decode_input="embeddings")],
    "split": [dict(split="width")],
    "rope_order": [dict(rope_order="late")],
    "tables": [dict(tables=True)],
    "mean_by_sum": [dict(mean_by_sum=True)],
    "passing_norm": [dict(passing_norm=True)],
    "causal": [dict(prefill_causal=False), dict(decode_causal=False)],
    "front": [dict(WIDE), dict(given_rotation=True), dict(WIDE, given_rotation=True), dict(WIDE, given_rotation=True, vectors_between=(0,))],
}
VALUES = [(line, i) for line, values in MODELS.items() for i in range(len(values))]


def config(settings):
    """The Config of a model with these settings."""
    given = SIZES | settings
    if given.get("frequencies") == SHORT:
        given["frequencies"] = tuple(float(x) for x in frequencies(5e6, 8))
    elif "frequencies" in given:
        half = (given.get("turned") or given["head_dim"]) // 2
        given["frequencies"] = tuple(float(x) / 2 ** min(3, 8 * i // half) for i, x in enumerate(frequencies(given["theta"], 2 * half)))
    if "input_width" in given:
        given["input_width"] = width_of(given["hidden"], len(given.get("vectors_between", ())))
    if given.get("heads_per_layer"):
        given["heads_per_layer"] = tuple(given["heads"] + i * given["kv_heads"] for i in range(given["layers"]))
    c = Config(**given)
    if c.passing_norm:  # its file holds the factor in the gain of a norm, in 16 bits, so it is one that fits into them
        c = replace(c, q_scale=float(np.float16(operators.PASS * c.q_scale)) / operators.PASS)
    return c


@dataclass
class Case:
    model: dict  # {line of MODELS: number of the value in it}
    form: dict  # as write_graph takes it

    def settings(self):
        return {k: v for line, i in self.model.items() for k, v in MODELS[line][i].items()}

    def config(self):
        return config(self.settings())

    def __str__(self):
        return f"{self.settings() or 'the default model'} as { {k: v for k, v in self.form.items() if v} }"


def random_form(rng):
    """A form by its name, at times with other ways for some of its parts. A form that contradicts itself is drawn again."""

    def ways(parts):
        return {part: rng.choice(CHOICES[part]) for part in parts if rng.random() < 0.25}

    while True:
        form = {"form": rng.choice(list(FORMS)), "prompt": {}, "decode": {}}
        if rng.random() < 0.7:
            both = ways(SHARED)
            form |= {side: ways([part for part in CHOICES if part not in SHARED]) | both for side in ("prompt", "decode")}
        try:
            forms_of(form)
            return form
        except ValueError:
            pass


def random_case(seed):
    rng = random.Random(seed)
    model = {line: rng.randrange(len(values)) for line, values in MODELS.items() if rng.random() < 0.2}
    return Case(model | dict([VALUES[seed % len(VALUES)]]), random_form(rng))


# The comparison with the plain decoder


def random_weights(c):
    """Weights by the names of record.py."""
    d, q, k = c.head_dim, c.heads * c.head_dim, c.kv_heads * c.head_dim
    whole = c.qk_norm == "whole"
    shapes = dict(q=(q, c.hidden), k=(k, c.hidden), v=(k, c.hidden), o=(c.hidden, q), gate=(c.ffn, c.hidden), up=(c.ffn, c.hidden), down=(c.hidden, c.ffn))
    shapes |= dict(q_bias=(1, q), k_bias=(1, k), v_bias=(1, k), qn=(1, q if whole else d), kn=(1, k if whole else d), head_gate=(c.heads, c.hidden))
    shapes |= {name: (1, c.hidden) for name in ("in_norm", "post_norm", "attn_post_norm", "ffn_post_norm")}
    model = {"embed": (c.vocab, c.hidden), "head": (c.vocab, c.hidden), "norm": (1, c.hidden), "back": (c.hidden, c.hidden)}
    weights = Weights(model | {f"{layer}.{name}": shape for layer in range(c.layers) for name, shape in shapes.items()})
    for i, heads in enumerate(c.heads_per_layer):
        rows = heads * d
        weights.shapes.update({f"{i}.q": (rows, c.hidden), f"{i}.o": (c.hidden, rows), f"{i}.head_gate": (heads, c.hidden),
                               f"{i}.q_bias": (1, rows), f"{i}.qn": (1, rows if whole else d)})
    if c.tables:
        turns = np.float64(c.frequencies or frequencies(c.theta, c.turned or d))
        angles = np.outer(np.arange(c.cache), [*turns, *turns])
        weights.made |= {"cos": np.cos(angles), "sin": np.sin(angles)}
    return weights


def by_definition(name, stated, slots):
    """What a GPU computes for a composite when the cache has `slots` slots. Where the file states another length, the runtime replaces it in
    the attributes too (litert/runtime/magic_number_utils.cc)."""

    def kernel(operator, inputs):
        told = operator.attributes
        if told.get("cache_size") == stated:
            told = told | {"cache_size": slots}
        place = {"slots": slots, "written": True}
        if name in (kv_cache.ATTEND, kv_cache.PRODUCT):
            place["steps"] = [kv_cache.scale(t) for t in operator.inputs if t.type == "INT8"]
        int8_cache = name == kv_cache.WRITE and all(t.type == "INT8" for t in operator.inputs[3:5])
        return definition(name, told, len(inputs), int8_cache)(told | place, *inputs)

    return kernel


# A signature, the position of its first token, and whether its tokens see all slots in front of them; else the mask is random.
RUNS = ("decode", 1, False), ("decode", -1, True), ("prefill_8", 3, False), ("prefill_1", 2, False)
RIGHT = "proven", "refused"


def largest_difference(model, c, weights, kernels):
    """Between the graphs of a model and the plain decoder. One that is larger than LIMIT raises Refused."""
    signature, stand_in, front = {name: model.signature(name) for name in model.signature_names}, stand_in_by_name(weights), front_of(c)
    gaps = [prove(signature[name], c, weights, stand_in, start % c.cache, kernels, LIMIT, full=full, front=front) for name, start, full in RUNS]
    return max(*gaps, prove_padded(signature["prefill_8"], signature["decode"], c, weights, stand_in, kernels, LIMIT, front=front)[0])


def outcome(case, **settings):
    """How a case ends, and what is said about it: a sentence, or for a proven case the largest difference."""
    try:
        c = replace(case.config(), **settings)
        graph = decoder.write_graph(c, case.form, (8, 1), front_of(c))
    except ValueError as e:
        return "refused", str(e)
    except Exception as e:
        return "broken", f"{type(e).__name__}: {e}"
    if breaks := [x for x in broken(Model(Source(graph))) if x.effect != OTHER]:
        return "wrong on a GPU", str(breaks[0])
    c, weights, gaps = replace(c, q_scale=float(np.float32(c.q_scale))), random_weights(c), []  # the graph holds the factor in 32 bits
    for length in [c.cache] + [24] * (c.cache % 2):  # an odd length only holds the place of the one that a user asks for
        model, few = Model(Source(graph), sizes={c.cache: length}), replace(c, cache=length)
        for place, kernels in (("CPU", None), ("GPU", {name: by_definition(name, c.cache, length) for name in DEFINITIONS})):
            try:
                gaps.append(largest_difference(model, few, weights, kernels))
            except (Refused, Unusable, Disagree) as e:
                return f"wrong on a {place}", str(e)
            except Exception as e:
                return "broken", f"{type(e).__name__}: {e}"
    return "proven", max(gaps)


def smaller(case, end):
    """The same fault with as few settings as possible."""
    names = list(FORMS)
    while True:
        trials = [Case({}, case.form)] if len(case.model) > 1 else []  # the largest step first
        trials += [Case({k: v for k, v in case.model.items() if k != line}, case.form) for line in case.model]
        for side in ("prompt", "decode"):
            trials += [Case(case.model, case.form | {side: {k: v for k, v in case.form[side].items() if k != part}}) for part in case.form[side]]
        trials += [Case(case.model, case.form | {"form": name}) for name in names[: names.index(case.form["form"])]]
        found = next((trial for trial in trials if outcome(trial)[0] == end), None)
        if found is None:
            return case
        case = found


def tried(case):
    """How a case ends, what is said about it, and for a wrong one the smaller case that is left of it."""
    end, said = outcome(case)
    if end not in RIGHT:
        case = smaller(case, end)
        said = f"{end}: {case}: {outcome(case)[1]}"
    return end, said, case


# Faults that are put into the writer to show that the search finds them


@contextmanager
def replaced(place, name, make):
    """`place.name` is make(what it was before) as long as this lasts."""
    before = getattr(place, name)
    setattr(place, name, make(before))
    try:
        yield
    finally:
        setattr(place, name, before)


def seeing(method, when=lambda *_: True, **changes):
    """A method of decoder.Call that sees another Config where `when` holds. A change is a function of the old value."""

    def wrong(self, *given):
        before = self.c
        if when(*given):
            self.c = replace(before, **{name: change(getattr(before, name)) for name, change in changes.items()})
        try:
            return method(self, *given)
        finally:
            self.c = before

    return wrong


def without_scale_where_stretched(attend):
    def wrong(self, q, k, v, *more, **named):
        self.q_has_scale |= self.stretched
        return attend(self, q, k, v, *more, **named)

    return wrong


def exchanged_in_second_layer(remember):
    def wrong(self, layer, k, v):
        k, v = (v, k) if layer == 1 and self.form.cache == "operator" else (k, v)
        return remember(self, layer, k, v)

    return wrong


def told_wrong(runtime_bmm):
    return lambda g, a, cache, live, values: runtime_bmm(g, a, cache, live, values=False)


# {fault: (where it has to show, the owner of the function, its name, what stands in its place)}. A case that shows one of them needs no
# other setting than the default, but for those that begin with "a stretched".
FAULTS = {
    "a stretched layer lacks the factor on q": ("CPU", decoder.Call, "attend", without_scale_where_stretched),
    "k and v are exchanged in the second layer": ("CPU", decoder.Call, "remember", exchanged_in_second_layer),
    "the last norm has another epsilon": ("CPU", decoder.Call, "stream_norm", lambda f: seeing(f, lambda x, name: name == "norm", norm_eps=lambda x: 3 * x)),
    "a stretched rotation lacks its gain": ("CPU", decoder.Call, "begin", lambda f: seeing(f, rope_gain=lambda x: 1.0)),
    "the slots that are hidden have a score of -10,000": ("CPU", operators, "HIDDEN", lambda x: -10000.0),
    "the same where two products make the attention": ("CPU", decoder, "HIDDEN_16", lambda x: -10000.0),
    "there it is minus infinity in 16 bits": ("CPU", decoder, "HIDDEN_16", lambda x: -1e30),
    "is_src says k where v is": ("GPU", decoder, "runtime_bmm", told_wrong),
    "a GPU is told another base of the rotation": ("GPU", operators, "timescales", lambda f: lambda c, rotated=True: f(replace(c, max_timescale=1.001 * c.max_timescale), rotated)),
    "the used slots come without the count of new tokens": ("GPU", decoder, "live_range", lambda f: lambda g, params: params),
}


def written(case):
    """The graph of a case, or what the writer says in its place."""
    try:
        c = case.config()
        return decoder.write_graph(c, case.form, (8, 1), front_of(c))
    except ValueError as e:
        return str(e)


def found(fault):
    """The first case that a writer with this fault gets wrong, as `tried` returns it. Where the graph stays the same nothing is to be tried."""
    _, *what = FAULTS[fault]
    for case in map(random_case, range(COUNT)):
        right = written(case)
        with replaced(*what):
            if written(case) != right:
                end, said, left = tried(case)
                if end not in RIGHT:
                    return end, said, left
    return "not found", "", None


EARLIER = ("learned_positions", "consecutive_places", "alibi", "layer_norm_bias", "o_bias", "mlp_bias", "head_bias", "ungated", "parallel_mlp", "table_norm",
           "inverse_layer_scale")


class Writer(unittest.TestCase):
    def test_every_setting_is_in_the_search(self):
        listed = {name for values in MODELS.values() for settings in values for name in settings}
        # activation_note tells a GPU how to compute. Without experts no operator depends on it. Attention with compressed keys and values has tests of
        # its own (test_latent_logits.py), so have the decoders of EARLIER (test_classic.py, test_earlier.py), and so have the places of a picture's tokens (test_places.py) and a raised token table (test_table_lift.py).
        self.assertEqual({f.name for f in fields(Config)}, {*SIZES, *listed, *BYTE_CACHE, "down_scale", "max_timescale", "activation_note", "latent", "places", "token_lift",
                                                          *EARLIER})
        self.assertEqual({f.name for f in fields(Form)}, set(CHOICES))

    def test_down_scale(self):
        for form in ("plain", "max"):
            end, message = outcome(Case({}, {"form": form}), down_scale=float(np.float32(.22)))
            self.assertEqual(end, "proven", message)

    def test_byte_cache(self):
        # Keep the original search seeds. Exercise both definitions with fixed steps for two layers.
        for form in ("published", "max", "products", "rows"):
            with self.subTest(form=form):
                end, message = outcome(Case({}, {"form": form}), **BYTE_CACHE)
                self.assertEqual(end, "proven", message)

    def test_what_prompt_and_decode_share(self):
        for part in SHARED:
            others = {"cache": "written", "attention": "written", "mask": "float"} if part == "cache" else {part: CHOICES[part][-1]}
            with self.subTest(part):
                self.assertRaisesRegex(ValueError, "in the same way", forms_of, {"decode": others})
                forms_of({"prompt": others, "decode": others})

    def test_random_models(self):
        with ProcessPoolExecutor(JOBS) as pool:
            ends = list(pool.map(tried, map(random_case, range(COUNT)), chunksize=5))
        self.assertFalse("\n".join(said for end, said, _ in ends if end not in RIGHT))
        cases = [case for end, _, case in ends if end == "proven"]
        settings = {value for case in cases for value in case.model.items()}
        self.assertEqual(settings, set(VALUES), "settings that no case has")
        ways = {(side, part, getattr(form, part)) for case in cases for side, form in enumerate(forms_of(case.form)) for part in CHOICES}
        every = {(side, part, way) for side in (0, 1) for part, known in CHOICES.items() for way in known}
        # A prompt has no single row, and products in 16 bits are for block schedules (test_half_products.py).
        never = {(0, "attention", "rows"), (0, "products", "fp16"), (1, "products", "fp16"), (0, "choice", "by_rank")}
        self.assertEqual(ways, every - never, "ways that no case has")

    def test_faults(self):
        with ProcessPoolExecutor(JOBS) as pool:
            for fault, (end, said, case) in zip(FAULTS, pool.map(found, FAULTS)):
                with self.subTest(fault, said=said):
                    self.assertEqual(end, f"wrong on a {FAULTS[fault][0]}")
                    self.assertEqual(list(case.model), ["frequencies"] if fault.startswith("a stretched") else [])


def search(count, seed, jobs):
    ends, words, largest = Counter(), Counter(), 0.0
    with ProcessPoolExecutor(jobs) as pool:
        for end, said, _ in pool.map(tried, map(random_case, range(seed, seed + count)), chunksize=5):
            ends[end] += 1
            if end == "proven":
                largest = max(largest, said)
            else:
                words[said] += 1
    print(f"{dict(ends)}, largest difference in a proven case {largest:.1e}, limit {LIMIT:g}")
    for said, times in words.most_common():
        print(f"{times:5}  {said}")
    return 1 if set(ends) - set(RIGHT) else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=0, help="how many cases; without it the test runs")
    parser.add_argument("--seed", type=int, default=0, help="the number of the first case")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    given = parser.parse_args()
    if given.count:
        sys.exit(search(given.count, given.seed, given.jobs))
    unittest.main()
