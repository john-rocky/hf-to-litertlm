"""The Tamaki checkpoint runs the stock Nanbeige class with extra cache settings."""
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np

from fast import pack, quantize
from fast.check_agreement import next_scores
from fast.check_file import File
from fast.check_logits import LIMIT, Question, Text, _gap, _keep_rows, ask
from fast.check_run import Program
from fast.decoder import write_graph
from fast.errors import Refused, Unusable
from fast.hf_config import to_config
from fast.read_hf import read_model
from tests.test_expert_checks import byte_tokenizer
from tests.test_original import Folder, shapes, write_original

SLIDE, FULL, READ = "sliding_attention", "full_attention", "shared_kv"
TOKENS = [(17 * i + 13) % 93 + 3 for i in range(65)]


def small(folder, **settings):
    settings.update(
        rope_theta=120000000, rope_parameters=dict(rope_theta=120000000, rope_type="default"), rms_norm_eps=1e-5,
        hidden_size=64, head_dim=16, kv_channels=16, num_attention_heads=12, num_key_value_heads=2,
        num_hidden_layers=4, intermediate_size=96, vocab_size=259, bos_token_id=1, eos_token_id=2,
        sliding_window=7, sliding_window_sink_tokens=2,
        hybrid_layer_types=[SLIDE, FULL, SLIDE, SLIDE, READ, READ, FULL, SLIDE],
        sliding_window_pattern=[True, False, True, True, True, False, False, True],
        shared_kv_from=[None] * 4 + [0, 1, None, None],
    )
    random = np.random.default_rng(42)
    weights = {}
    for name, shape in shapes("nanbeige").items():
        if name in ("model.embed_tokens.weight", "lm_head.weight"):
            shape = (259, 64)
        elif name.endswith("q_proj.weight"):
            shape = (192, 64)
        elif name.endswith("o_proj.weight"):
            shape = (64, 192)
        weights[name] = random.normal(1 if len(shape) == 1 else 0, .03, shape).astype("<f4")
    write_original(folder, "nanbeige", weights, **settings)
    byte_tokenizer(folder / "tokenizer.json")
    return folder


# First six logits at positions 0, 5, 8, 15, 32, 64 from NanbeigeForCausalLM in float32.
AUTHOR = np.array([
    [.03607384, .14346413, -.12770404, -.16877362, .54187077, -.29092523],
    [.10566235, .25439307, .18342432, -.45206740, .03433169, -.28950617],
    [.12601639, .26683414, .19552703, -.50691628, .01527190, -.30029356],
    [.11896537, .22453329, .21176630, -.45388302, -.12107603, -.26398706],
    [.21778785, .11522663, .24011728, -.56151509, -.25116885, -.13862404],
    [.21249381, .23967104, .30770120, -.47856924, -.29921904, -.09804532],
])
# The same class at position 64 with matrices unpacked from the two files.
ROUNDED = {
    8: np.array([.21799028, .24095039, .30868417, -.48229095, -.29039457, -.09898733]),
    4: np.array([.33768007, .29471356, .27175316, -.43136442, -.22930248, -.02178959]),
}


class Schedule(Folder):
    def setUp(self):
        super().setUp()
        small(self.folder)
        self.settings = json.loads((self.folder / "config.json").read_text())

    def test_only_the_complete_schedule_lifts_the_window_limit(self):
        c = self.settings
        keys = ("hybrid_layer_types", "shared_kv_from", "sliding_window_pattern", "sliding_window_sink_tokens")
        for key in keys:
            self.assertRaisesRegex(Refused, key, to_config, c | {key: None})
            self.assertRaisesRegex(Refused, key, to_config, {k: v for k, v in c.items() if k != key})
        plain = {k: v for k, v in c.items() if k not in keys}
        self.assertRaises(Unusable, to_config, plain, 256)
        self.assertEqual(to_config(c, 256), to_config(plain | {"sliding_window": None}, 256))
        self.assertRaisesRegex(Refused, "hybrid_layer_types", to_config, c | {
            "model_type": "llama", "architectures": ["LlamaForCausalLM"]})

    def test_bad_schedule(self):
        for key, value in (
            ("hybrid_layer_types", [FULL] * 4),
            ("hybrid_layer_types", ["other"] * 8),
            ("sliding_window_pattern", [True] * 8),
            ("sliding_window_pattern", [1] * 8),
            ("sliding_window_sink_tokens", -1),
            ("sliding_window_sink_tokens", True),
            ("sliding_window", 0),
            ("shared_kv_from", [None] * 8),
            ("shared_kv_from", [0] * 8),
            ("shared_kv_from", [None] * 4 + [False, 1, None, None]),
            ("shared_kv_from", [None] * 4 + [5, 1, None, None]),
            ("shared_kv_from", [None] * 4 + [0, 4, None, None]),
            ("layer_types", [FULL] * 4),
            ("loop_share_kv", True),
            ("another_cache_switch", True),
        ):
            with self.subTest(key=key, value=value):
                self.assertRaisesRegex(Refused, key, to_config, self.settings | {key: value}, 256)

    def test_full_history(self):
        model = read_model(self.folder, 256)
        self.assertIn("separate keys and values", " ".join(model.notes))
        self.assertEqual(model.config.norms_between, (3,))
        self.assertIs(model.weights["4.k"], model.weights["0.k"])

        def distance(original):
            scores = next_scores(original, TOKENS, 1)
            return _gap(AUTHOR, scores[[0, 5, 8, 15, 32, 64], :6])

        self.assertLess(distance(model), LIMIT)
        wrong = replace(model.config, window=7, window_layers=(0, 2, 3, 4, 7))
        self.assertGreater(distance(replace(model, config=wrong)), LIMIT)


def graph_scores(programs, lengths, wrong=False):
    """Call prefill graphs and then decode. Carry the actual cache rows between calls."""
    text = Text(TOKENS)
    questions = []
    at = 0
    for length in lengths:
        questions.append(Question(programs[length], at, length, writes=True))
        at += length

    def keep(question, name, before, after):
        _keep_rows(question, name, after, text)

    if wrong:
        ask(questions[:-1], text, 1, keep)
        # Plant the mistake suggested by shared_kv_from. The weights of 4 and 0
        # are the same, but the states that went into those projections differ.
        for part in "kv":
            text.cache[f"kv_cache_{part}_4"] = text.cache[f"kv_cache_{part}_0"].copy()
        ask(questions[-1:], text, 1, keep)
    else:
        ask(questions, text, 1, keep)
    return np.stack([q.answers["logits"] for q in questions if "logits" in q.answers])


class Graph(Folder):
    def test_separate_caches_on_both_passes(self):
        original = read_model(small(self.folder), 256)
        c = replace(original.config, prefill_input="tokens")
        graph = write_graph(c, "products", lengths=(64, 16))
        for bits, expected in ROUNDED.items():
            with self.subTest(bits=bits), ThreadPoolExecutor(1) as pool:
                path = self.folder / f"{bits}.litertlm"
                matrices = dict(quantize.rounded(original.weights, bits, pool))
                pack.write_file(path, graph, matrices | original.vectors, [])
                decoder = File(path).decoder
                programs = {p.count: p for p in (Program(decoder, name) for name in decoder.signatures)}
                for lengths in ([64, 1], [16] * 4 + [1], [1] * 65):
                    scores = graph_scores(programs, lengths)
                    self.assertLess(_gap(expected, scores[-1, :6]), LIMIT)
                wrong = graph_scores(programs, [64, 1], wrong=True)
                self.assertGreater(_gap(expected, wrong[-1, :6]), LIMIT)
