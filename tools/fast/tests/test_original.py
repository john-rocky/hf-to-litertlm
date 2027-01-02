"""The command `model` on small random originals: every type that it knows becomes a file that is read again with the same numbers, and what it
does not understand is refused before anything is written. No download and no torch; only the class Runtime needs litert-lm.

    python -m unittest tests.test_original        or        python tests/test_original.py"""
import json
import struct
import sys
import tempfile
import unittest
import zlib
from argparse import ArgumentParser
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fast import find_model, metadata, quantize  # noqa: E402
from fast.errors import Refused, Unusable  # noqa: E402
from fast.graph import frequencies  # noqa: E402
from fast.hf_config import TYPES  # noqa: E402
from fast.hf_rotation import read_rotation  # noqa: E402
from fast.model import add_model_command  # noqa: E402
from fast.next_steps import say_what_is_usual  # noqa: E402
from fast.read_hf import read_model, read_settings, weight_files  # noqa: E402
from fast.record import Config  # noqa: E402
from fast.reference import rotations  # noqa: E402

from tests import bailing_fixture, corrected_model, latent_model, olmicro_plain
from tests.original_settings import BASE, EXAMPLE, EXPERTS, FFN, HEADS, HIDDEN, KEYS, LAYERS, OWN, VOCAB, WIDTH, YARN

Q, K = (HEADS * WIDTH, HIDDEN), (KEYS * WIDTH, HIDDEN)
FRONT = {"input_layernorm.weight": (HIDDEN,), "post_attention_layernorm.weight": (HIDDEN,)}
BEHIND = {"post_attention_layernorm.weight": (HIDDEN,), "post_feedforward_layernorm.weight": (HIDDEN,)}
ATTENTION = {"self_attn.q_proj.weight": Q, "self_attn.k_proj.weight": K, "self_attn.v_proj.weight": K, "self_attn.o_proj.weight": Q[::-1]}
FEED = {"mlp.gate_proj.weight": (FFN, HIDDEN), "mlp.up_proj.weight": (FFN, HIDDEN), "mlp.down_proj.weight": (HIDDEN, FFN)}
HEAD_NORMS = {"self_attn.q_norm.weight": (WIDTH,), "self_attn.k_norm.weight": (WIDTH,)}
LINEAR = {
    "linear_attn.in_proj_qkv.weight": (320, HIDDEN), "linear_attn.conv1d.weight": (320, 1, 4), "linear_attn.in_proj_z.weight": (64, HIDDEN), "linear_attn.in_proj_b.weight": (2, HIDDEN),
    "linear_attn.in_proj_a.weight": (2, HIDDEN), "linear_attn.dt_bias": (2,), "linear_attn.A_log": (2,), "linear_attn.norm.weight": (32,), "linear_attn.out_proj.weight": (HIDDEN, 64),
}  # fmt: skip
LFM = {
    "operator_norm.weight": (HIDDEN,), "ffn_norm.weight": (HIDDEN,),
    "feed_forward.w1.weight": (FFN, HIDDEN), "feed_forward.w3.weight": (FFN, HIDDEN), "feed_forward.w2.weight": (HIDDEN, FFN),
}  # fmt: skip
LFM_EXPERTS = {
    "operator_norm.weight": (HIDDEN,), "ffn_norm.weight": (HIDDEN,),
    "feed_forward.gate.weight": (EXPERTS, HIDDEN), "feed_forward.expert_bias": (EXPERTS,),
    **{f"feed_forward.experts.{e}.w{j}.weight": (HIDDEN, 32) if j == 2 else (32, HIDDEN)
       for e in range(EXPERTS) for j in (1, 2, 3)},
}
LFM3 = LFM | {"post_operator_norm.weight": (HIDDEN,), "post_ffn_norm.weight": (HIDDEN,)}
LFM2_ATTENTION = {k: v for k, v in ATTENTION.items() if "o_proj" not in k} | {"self_attn.q_layernorm.weight": (WIDTH,), "self_attn.k_layernorm.weight": (WIDTH,), "self_attn.out_proj.weight": Q[::-1]}
LFM3_ATTENTION = ATTENTION | HEAD_NORMS | {"self_attn.gate_proj.weight": (HEADS, HIDDEN)}
WHOLE_NORMS = {"self_attn.q_norm.weight": Q[:1], "self_attn.k_norm.weight": K[:1]}
MIXTURE = {
    "mlp.gate.weight": (EXPERTS, HIDDEN), "mlp.experts.gate_up_proj": (EXPERTS, 2 * 32, HIDDEN), "mlp.experts.down_proj": (EXPERTS, HIDDEN, 32), "mlp.shared_expert_gate.weight": (1, HIDDEN),
    **{f"mlp.shared_expert.{name.removeprefix('mlp.')}": shape for name, shape in FEED.items()},
}  # fmt: skip


MINICPM_ATTENTION = FRONT | ATTENTION | {"self_attn.q_proj.weight": (4 * Q[0], HIDDEN), "self_attn.o_proj.weight": (HIDDEN, 2 * Q[0])}
MINICPM_EXPERTS = {
    "mlp.gate.weight": (EXPERTS, HIDDEN), "mlp.gate.e_score_correction_bias": (EXPERTS,),
    **{f"mlp.{branch}.{part}_proj.weight": (HIDDEN, 32) if part == "down" else (32, HIDDEN)
       for branch in ["shared_experts", *(f"experts.{e}" for e in range(EXPERTS))] for part in ("gate", "up", "down")},
}


ROUTED = {name: shape for name, shape in MIXTURE.items() if "shared" not in name}


def short(tokens):
    return {"conv.in_proj.weight": (3 * HIDDEN, HIDDEN), "conv.conv.weight": (HIDDEN, 1, tokens), "conv.out_proj.weight": (HIDDEN, HIDDEN)}


FLINT = FRONT | HEAD_NORMS | ATTENTION | {"self_attn.sinks": (8,), "self_attn.q_proj.weight": (128, HIDDEN), "self_attn.o_proj.weight": (HIDDEN, 128)}
FLINT_EXPERTS = {k: v for k, v in MIXTURE.items() if "shared" not in k} | {
    f"mlp.shared_expert.{part}_proj.weight": (64, 64) for part in ("gate", "up", "down")
}
NEXT_DELTA = {
    "linear_attn.in_proj_qkvz.weight": (768, HIDDEN), "linear_attn.in_proj_ba.weight": (8, HIDDEN),
    "linear_attn.conv1d.weight": (640, 1, 4), "linear_attn.dt_bias": (4,), "linear_attn.A_log": (4,),
    "linear_attn.norm.weight": (32,), "linear_attn.out_proj.weight": (HIDDEN, 128),
}
NEXT_FULL = {"self_attn.q_proj.weight": (256, HIDDEN), "self_attn.k_proj.weight": (64, HIDDEN),
             "self_attn.v_proj.weight": (64, HIDDEN), "self_attn.o_proj.weight": (HIDDEN, 128),
             "self_attn.q_norm.weight": (64,), "self_attn.k_norm.weight": (64,)}
NEXT_EXPERTS = {
    "mlp.gate.weight": (EXPERTS, HIDDEN), "mlp.shared_expert_gate.weight": (1, HIDDEN),
    **{f"mlp.shared_expert.{part}_proj.weight": (64, 64) for part in ("gate", "up", "down")},
    **{f"mlp.experts.{e}.{part}_proj.weight": (HIDDEN, 32) if part == "down" else (32, HIDDEN)
       for e in range(EXPERTS) for part in ("gate", "up", "down")},
}
OTHER_LAYERS = {  # the tensors of a layer, or of each layer, as the author of the type calls them, where they differ from Llama's
    "internlm2": {**{k: v for k, v in LFM.items() if not k.startswith("operator_norm")},
                  "attention_norm.weight": (HIDDEN,), "attention.wo.weight": Q[::-1],
                  "attention.wqkv.weight": (Q[0] + 2 * K[0], HIDDEN)},
    "flint": [FLINT | FEED] * 2 + [FLINT | FLINT_EXPERTS] * 2,
    "bailing_hybrid": bailing_fixture.layers(FRONT, FEED),
    "minicpm5_moe": [MINICPM_ATTENTION | FEED] + [MINICPM_ATTENTION | MINICPM_EXPERTS] * (LAYERS - 1),
    "qwen2_moe": [FRONT | ATTENTION | part | {"self_attn.q_proj.bias": Q[:1], "self_attn.k_proj.bias": K[:1], "self_attn.v_proj.bias": K[:1]} for part in (FEED, MIXTURE) * 2],
    "olmoe": FRONT | ATTENTION | WHOLE_NORMS | ROUTED,
    "mixtral": FRONT | ATTENTION | ROUTED,
    "qwen3_moe": [FRONT | ATTENTION | HEAD_NORMS | part for part in (FEED, ROUTED) * 2],
    "qwen2": FRONT | ATTENTION | FEED | {"self_attn.q_proj.bias": Q[:1], "self_attn.k_proj.bias": K[:1], "self_attn.v_proj.bias": K[:1]},
    "qwen3": FRONT | ATTENTION | FEED | HEAD_NORMS,
    "aion_instruct": FRONT | ATTENTION | FEED | HEAD_NORMS,
    "hunyuan_v1_dense": FRONT | ATTENTION | FEED | {"self_attn.query_layernorm.weight": (WIDTH,), "self_attn.key_layernorm.weight": (WIDTH,)},
    "olmo2": BEHIND | ATTENTION | FEED | WHOLE_NORMS,
    "olmo3": BEHIND | ATTENTION | FEED | WHOLE_NORMS,
    "spark2_5": FRONT | FEED | {"self_attn.q_k_v_proj.weight": ((HEADS + 2 * KEYS) * 32, HIDDEN),
                               "self_attn.g_proj.weight": (HEADS, HIDDEN), "self_attn.out_proj.weight": (HIDDEN, HEADS * 32)},
    "granitemoehybrid": FRONT | ATTENTION | {"shared_mlp.input_linear.weight": (2 * FFN, HIDDEN), "shared_mlp.output_linear.weight": (HIDDEN, FFN)},
    "phi3": FRONT
    | {"self_attn.qkv_proj.weight": (Q[0] + 2 * K[0], HIDDEN), "self_attn.o_proj.weight": Q[::-1]}
    | {"mlp.gate_up_proj.weight": (2 * FFN, HIDDEN), "mlp.down_proj.weight": (HIDDEN, FFN)},
    "muse_glimmer_text": FRONT | BEHIND | ATTENTION | FEED | {
        "pre_feedforward_layernorm.weight": (HIDDEN,), "self_attn.gate_proj.weight": Q,
    },
    "qwen3_vl_moe_text": FRONT | ATTENTION | HEAD_NORMS | ROUTED,
    "ernie4_5_moe": [FRONT | ATTENTION | FEED] + [FRONT | ATTENTION | {
        ("mlp.moe_statics.e_score_correction_bias" if k.endswith("bias") else k): (1, EXPERTS) if k.endswith("bias") else v
        for k, v in MINICPM_EXPERTS.items()}] * (LAYERS - 1),
    "qwen3_vl_text": FRONT | ATTENTION | FEED | HEAD_NORMS,
    "relic": FRONT | ATTENTION | FEED | HEAD_NORMS,
    "qwen3_5_text": [FRONT | FEED | LINEAR] * 3 + [FRONT | FEED | ATTENTION | HEAD_NORMS | {"self_attn.q_proj.weight": (2 * Q[0], HIDDEN)}],
    "qwen3_next": [FRONT | NEXT_EXPERTS | NEXT_DELTA] * 3 + [FRONT | NEXT_EXPERTS | NEXT_FULL],
    "qwen3_5_moe_text": [FRONT | MIXTURE | LINEAR] * 3 + [FRONT | MIXTURE | ATTENTION | HEAD_NORMS | {"self_attn.q_proj.weight": (2 * Q[0], HIDDEN)}],
    "lfm2_moe": [LFM | short(3), LFM | short(3), LFM_EXPERTS | LFM2_ATTENTION, LFM_EXPERTS | short(3)],
    "lfm2": [LFM | short(3), LFM | LFM2_ATTENTION, LFM | short(3), LFM | short(3)],
    "lfm3": [LFM3 | short(7), LFM3 | LFM3_ATTENTION, LFM3 | LFM3_ATTENTION, LFM3 | short(7)],
}
OTHER_LAYERS["seed_oss"] = OTHER_LAYERS["qwen2"]
TEMPLATE = (
    "{% for m in messages %}{{ '<|start|>' + m.role + '\n' }}{% if m.role == 'assistant' and loop.last %}{{ '<think>\n\n</think>\n\n' }}{% endif %}"
    "{{ m.content + '<|end|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|start|>assistant\n' }}{% endif %}"
)


def shapes(kind):
    if kind == "dory2":
        from fast.condition import shapes as checkpoint
        from fast.hf_config import to_config
        return checkpoint(to_config(BASE | OWN[kind] | dict(model_type=kind, architectures=[TYPES[kind].name])))
    if kind in corrected_model.CLASSES:
        return dict(corrected_model.shapes(OWN[kind]))
    if kind in latent_model.CLASSES or kind == "deepseek_v2":
        return dict(latent_model.shapes(OWN[kind]))
    if kind == "laguna":
        return {k: x.shape for k, x in EXAMPLE.items()}
    if kind == "olmicro":
        return olmicro_plain.shapes(BASE | OWN[kind])
    layers = OTHER_LAYERS.get(kind, FRONT | ATTENTION | FEED)
    last = "model.embedding_norm.weight" if kind in ("lfm2", "lfm2_moe", "lfm3") else "model.norm.weight"
    table = "model.embedding.weight" if kind == "spark2_5" else "model.embed_tokens.weight"
    head = "lm_head.weight"
    if kind == "internlm2":
        table, head = "model.tok_embeddings.weight", "output.weight"
    found = {table: (VOCAB, HIDDEN), last: (HIDDEN,), head: (VOCAB, HIDDEN)}
    return found | {f"model.layers.{i}.{name}": shape for i in range(LAYERS) for name, shape in (layers[i] if isinstance(layers, list) else layers).items()}


def tensors(kind):
    numbers = np.random.default_rng(1)
    if kind == "dory2":
        return {name: numbers.normal(1.0 if name.endswith(("norm.weight", "norm_f.weight")) else 0., 0.06, shape).astype("<f4")
                for name, shape in shapes(kind).items()}
    if kind == "olmicro":  # a read near zero passes two norms here, and layers that add less than the table gives keep its last digits out of the scores
        return olmicro_plain.checkpoint(BASE | OWN[kind], branches=.2)
    return {name: numbers.normal(1.0 if len(shape) == 1 else 0.0, 0.1, shape).astype("<f4") for name, shape in shapes(kind).items()}


def write_original(folder, kind, weights=None, name="model.safetensors", **changes):
    """A model as Hugging Face keeps it. A change to None takes the key away."""
    head, body = {}, b""
    for tensor, x in (weights or tensors(kind)).items():
        head[tensor] = {"dtype": "F32", "shape": list(x.shape), "data_offsets": [len(body), len(body) + x.nbytes]}
        body += x.tobytes()
    text = json.dumps(head).encode()
    (folder / name).write_bytes(struct.pack("<Q", len(text)) + text + body)
    config = BASE | {"model_type": kind, "architectures": [TYPES[kind].name]} | OWN.get(kind, {}) | changes
    # Direct query projections require an explicit null rank.
    saved = {k: v for k, v in config.items() if v is not None or k == "q_lora_rank" and k not in changes}
    (folder / "config.json").write_text(json.dumps(saved))
    words = {w: i for i, w in enumerate(["<unk>", "<|start|>", "<|end|>", *(f"word{i}" for i in range(VOCAB - 3))])}
    added = [dict(id=i, content=w, special=True, single_word=False, lstrip=False, rstrip=False, normalized=False) for w, i in list(words.items())[:3]]
    (folder / "tokenizer.json").write_text(json.dumps({"added_tokens": added, "model": {"type": "WordLevel", "vocab": words, "unk_token": "<unk>"}}))
    (folder / "chat_template.jinja").write_text(TEMPLATE)
    return folder


class Folder(unittest.TestCase):
    def setUp(self):
        keep = tempfile.TemporaryDirectory()
        self.addCleanup(keep.cleanup)
        self.folder = Path(keep.name)


class MissingTokens(Folder):
    """Ornith-1.5-9B: tokenizer_config.json names seven tokens for sound behind the last one of tokenizer.json."""

    def tokenizer(self, *ids, hole=None):
        write_original(self.folder, "llama")
        there = json.loads((self.folder / "tokenizer.json").read_text())
        there["model"]["vocab"] = {word: i for word, i in there["model"]["vocab"].items() if i < 100 and i != hole}
        (self.folder / "tokenizer.json").write_text(json.dumps(there))
        beside = {str(i): dict(content=f"<sound_{i}>", single_word=False, lstrip=False, rstrip=True, normalized=False, special=True) for i in ids}
        beside["1"] = dict(content="<|start|>", special=True)
        (self.folder / "tokenizer_config.json").write_text(json.dumps({"added_tokens_decoder": beside}))
        return metadata.Tokenizer(self.folder, VOCAB)

    def test_they_are_added(self):
        made = self.tokenizer(101, 100)
        self.assertEqual(made.new, ["<sound_100>", "<sound_101>"])
        section = made.section()
        written = json.loads(zlib.decompress(section[8:]))
        self.assertEqual(len(section[8:]) and int.from_bytes(section[:8], "little"), len(zlib.decompress(section[8:])))
        self.assertEqual(written["added_tokens"][-1], dict(id=101, content="<sound_101>", single_word=False, lstrip=False, rstrip=True, normalized=False, special=True))
        self.assertEqual([x["id"] for x in written["added_tokens"]], [0, 1, 2, 100, 101])
        _, notes, _ = metadata.describe(self.folder, read_settings(self.folder, 256)[2])
        self.assertTrue(any("lacks 2 tokens" in note and "<sound_100>" in note for note in notes), notes)

    def test_line_ends_come_before_the_bytes(self):
        """Nanbeige 4.3: a line end is the byte <0x0A>, and the decoder joins bytes that stand side by side."""
        write_original(self.folder, "llama")
        path = self.folder / "tokenizer.json"
        there = json.loads(path.read_text())
        space, join, line = dict(type="Replace", pattern=dict(String="▁"), content=" "), dict(type="ByteFallback"), dict(type="Replace", pattern=dict(String="<0x0A>"), content="\n")
        words = {word: i for word, i in there["model"]["vocab"].items() if i < 100}

        def decoders(steps, **more):
            path.write_text(json.dumps(there | dict(decoder=dict(type="Sequence", decoders=steps), model=there["model"] | dict(vocab=words | more))))
            made = metadata.Tokenizer(self.folder, VOCAB)
            return json.loads(zlib.decompress(made.section()[8:]))["decoder"]["decoders"], made.data == path.read_bytes()

        self.assertEqual(decoders([space, join], **{"<0x0A>": 100}), ([space, line, join], False))
        for steps, more in (([space, line, join], {"<0x0A>": 100}), ([space, join], {"<0x0A>": 100, "\n": 101}), ([space, join], {}), ([space], {"<0x0A>": 100})):
            with self.subTest(steps=steps, more=more):
                self.assertEqual(decoders(steps, **more), (steps, True))
                section = metadata.Tokenizer(self.folder, VOCAB).section()
                self.assertIs(metadata.with_line_ends(section), section)
        with self.subTest("the section of an older file"):
            path.write_text(json.dumps(there | dict(decoder=dict(type="Sequence", decoders=[space, join]), model=there["model"] | dict(vocab=words | {"<0x0A>": 100}))))
            older = metadata.as_section(path.read_bytes())
            text = lambda section: json.loads(zlib.decompress(section[8:]))
            self.assertEqual(text(metadata.with_line_ends(older)), text(metadata.Tokenizer(self.folder, VOCAB).section()))

    def test_unused_word_and_processor(self):
        write_original(self.folder, "llama", eos_token_id=2)
        path = self.folder / "tokenizer.json"
        doc = json.loads(path.read_text())
        word = "<spare>"
        doc["added_tokens"].append(dict(id=VOCAB, content=word, special=True))
        doc["added_tokens"].append(dict(id=VOCAB + 1, content="<other>", special=True))
        path.write_text(json.dumps(doc))
        config = read_settings(self.folder)[2]
        sections, notes, _ = metadata.describe(self.folder, config)
        note = next(note for note in notes if "behind the last row" in note)
        for value in (word, "<other>", str(VOCAB), str(VOCAB + 1), "text"):
            self.assertIn(value, note)
        self.assertNotIn(word.encode(), zlib.decompress(sections[-1][2][8:]))
        doc["post_processor"] = dict(type="TemplateProcessing", special_tokens={word: dict(id=word, ids=[2], tokens=[word])})
        path.write_text(json.dumps(doc))
        with self.assertRaisesRegex(Refused, word):
            metadata.describe(self.folder, config)

    def test_unused_processor_alias(self):
        path = self.folder / "tokenizer.json"
        alias = dict(id="X", ids=[1, 2], tokens=["b", "X"])
        seq = [dict(Sequence=dict(id="A", type_id=0))]
        step = dict(type="TemplateProcessing", single=seq, pair=seq, special_tokens={"X": alias})
        doc = dict(model=dict(vocab={"a": 0, "b": 1}), post_processor=dict(type="Sequence", processors=[step]))
        path.write_text(json.dumps(doc))
        self.assertEqual(metadata.Tokenizer(self.folder, 2).ids, {"a": 0, "b": 1})
        for key in ("single", "pair"):
            step[key] = [dict(SpecialToken=dict(id="X", type_id=0)), *seq]
            path.write_text(json.dumps(doc))
            with self.subTest(key=key), self.assertRaisesRegex(Refused, "token 2"):
                metadata.Tokenizer(self.folder, 2)
            step[key] = seq

    def test_processor_numbers(self):
        path = self.folder / "tokenizer.json"
        doc = dict(model=dict(vocab={"a": 0, "b": 1}), added_tokens=[dict(id=2, content="<spare>", special=True)])
        alias = dict(type="TemplateProcessing", special_tokens={"X": dict(id="X", ids=[1, 2], tokens=["b", "X"])})
        for step in (alias, dict(type="BertProcessing", cls=["X", 2], sep=["b", 1]),
                     dict(type="RobertaProcessing", cls=["b", 1], sep=["X", 2])):
            path.write_text(json.dumps(doc | dict(post_processor=dict(type="Sequence", processors=[step]))))
            with self.subTest(step=step), self.assertRaisesRegex(Refused, "2"):
                metadata.Tokenizer(self.folder, 2)
        path.write_text(json.dumps(doc | dict(post_processor=dict(type="TemplateProcessing", single=[dict(Sequence=dict(id="A", type_id=2))]))))
        self.assertEqual(metadata.Tokenizer(self.folder, 2).ids, {"a": 0, "b": 1})

    def test_ordinary_word_outside_the_table(self):
        doc = dict(model=dict(vocab={"a": 0, "b": 1}), added_tokens=[dict(id=2, content="ab", special=False)])
        (self.folder / "tokenizer.json").write_text(json.dumps(doc))
        with self.assertRaisesRegex(Refused, "ab"):
            metadata.Tokenizer(self.folder, 2)
        token = doc.pop("added_tokens")[0]
        (self.folder / "tokenizer.json").write_text(json.dumps(doc))
        (self.folder / "tokenizer_config.json").write_text(json.dumps(dict(added_tokens_decoder={"2": token})))
        with self.assertRaisesRegex(Refused, "ab"):
            metadata.Tokenizer(self.folder, 2)

    def test_a_name_behind_the_last_row(self):
        """Granite Docling 258M: added_tokens.json names a token with the number of the vocabulary's size, which no row stands for."""
        self.tokenizer()
        for number, fits in ((VOCAB, True), (VOCAB - 1, False)):
            (self.folder / "added_tokens.json").write_text(json.dumps({"<end_of_utterance>": number}))
            with self.subTest(number=number):
                if fits:
                    self.assertEqual(metadata.Tokenizer(self.folder, VOCAB).new, [])
                else:
                    self.assertRaisesRegex(Refused, "end_of_utterance", metadata.Tokenizer, self.folder, VOCAB)

    def test_a_gap_is_refused(self):
        for ids in ((101,), (100, 102), range(100, VOCAB + 1)):
            with self.subTest(ids=ids):
                self.assertRaisesRegex(Refused, "does not hold '<sound_10[01]>' as token 10[01]", self.tokenizer, *ids)

    def test_a_vocabulary_with_a_hole_is_refused(self):
        """The runtime counts the words, and would give the added token the number 99."""
        self.assertRaisesRegex(Refused, "does not hold '<sound_100>' as token 100", self.tokenizer, 100, hole=50)


class ChatSettings(Folder):
    def setUp(self):
        super().setUp()
        write_original(self.folder, "llama")
        self.config = read_settings(self.folder, 256)[2]
        self.path = self.folder / "tokenizer.json"
        self.doc = json.loads(self.path.read_text())

    def test_configured_and_inferred_stops(self):
        from fast.check_template import small_config

        def stops(end):
            sections, _, _ = metadata.describe(self.folder, self.config, TEMPLATE.replace("<|end|>", end))
            meta = metadata.LlmMetadata.FromString(sections[0][2])
            return [s.token_ids.ids[0] for s in meta.stop_tokens]

        config = self.folder / "config.json"
        self.config = small_config(248320, 256)
        config.write_text(json.dumps({"text_config": {"eos_token_id": 248044}}))
        self.assertEqual(stops("<|end|>"), [248044, 2])
        added = self.doc["added_tokens"]
        added.append(added[0] | dict(id=3, content="word0", special=False))
        self.path.write_text(json.dumps(self.doc))
        config.write_text(json.dumps({"eos_token_id": [4, 5], "text_config": {"eos_token_id": [5, 6]}}))
        generation = self.folder / "generation_config.json"
        generation.write_text(json.dumps({"eos_token_id": [7, 4, 7]}))
        self.assertEqual(stops("word0<|end|>"), [7, 4, 5, 6, 2])
        self.assertEqual(stops("  word0 "), [7, 4, 5, 6, 3])
        self.assertEqual(stops("<|end|>more"), [7, 4, 5, 6, 2])
        generation.write_text(json.dumps({"eos_token_id": 3}))
        self.assertEqual(stops("word0<|end|>"), [3, 4, 5, 6, 2])
        generation.write_text("{}")
        config.write_text("{}")
        self.assertEqual(stops("word0<|end|>"), [2])
        self.assertEqual(stops("plain text<|end|><|start|>"), [2])

    def test_thought_end_is_not_a_fallback(self):
        from types import SimpleNamespace

        (self.folder / "config.json").write_text("{}")
        tokenizer = metadata.Tokenizer(self.folder, VOCAB)
        tokenizer.special["eos_token"] = "<|end|>"
        chat = SimpleNamespace(text_content=("<think>", "<|end|>"), answer_end="")
        for generation in ({}, dict(eos_token_id=2)):
            with self.subTest(generation=generation), self.assertRaisesRegex(Refused, "answer ends"):
                metadata.stop_tokens(self.folder, generation, tokenizer, chat, [])
        chat.answer_end = "<|end|>"
        self.assertEqual(metadata.stop_tokens(self.folder, {}, tokenizer, chat, []), [2])

    def test_token_numbers_before_and_after_adding_tokens(self):
        words = self.doc["model"]["vocab"]
        for word, i in (("<|end|>", VOCAB), ("<|end|>", 3), ("other", 3), ("other", -1)):
            with self.subTest(word=word, i=i), self.assertRaises(Refused):
                self.doc["model"]["vocab"] = words | {word: i}
                self.path.write_text(json.dumps(self.doc))
                metadata.describe(self.folder, self.config)
        self.doc["model"]["vocab"] = {w: i for w, i in words.items() if i < 100}
        self.doc["model"]["vocab"]["<|end|>"] = 100
        self.path.write_text(json.dumps(self.doc))
        with self.assertRaisesRegex(Refused, "two numbers"):
            metadata.describe(self.folder, self.config)
        self.doc["model"]["vocab"]["<|end|>"] = 2
        self.path.write_text(json.dumps(self.doc))
        self.assertEqual(metadata.Tokenizer(self.folder, VOCAB).ids["<|end|>"], 2)
        beside = {str(i): {"content": "same"} for i in (100, 101)}
        (self.folder / "tokenizer_config.json").write_text(json.dumps({"added_tokens_decoder": beside}))
        with self.assertRaises(Refused):
            metadata.describe(self.folder, self.config)

    def test_sampling_limits(self):
        meta = metadata.LlmMetadata(max_num_tokens=32768)
        metadata.set_sampling(meta, {"do_sample": True}, [], 128256)
        self.assertEqual(meta.sampler_params.k, 50)
        for context, rows, k, expected in ((512, 128256, 0, 4096), (32768, 128256, -1, 4096), (512, 128, 0, 128),
                                           (32768, 128256, 0, 4096),
                                           (512, 128, None, 50), (512, 128, 20, 20)):
            meta, notes = metadata.LlmMetadata(max_num_tokens=context), []
            metadata.set_sampling(meta, dict(do_sample=True, top_k=k, top_p=0.9), notes, rows)
            self.assertEqual(meta.sampler_params.k, expected)
            self.assertAlmostEqual(meta.sampler_params.p, 0.9)
            if k in (0, -1):
                self.assertIn(f"{expected:,}", notes[0])
            else:
                self.assertFalse(notes)
        for option in ("temperature", "top_p"):
            meta = metadata.LlmMetadata(max_num_tokens=512)
            metadata.set_sampling(meta, {"do_sample": True, option: 0}, [], 128)
            self.assertFalse(meta.HasField("sampler_params"))


class Dust(Folder):
    def test_numbers_that_a_gpu_takes_for_zero(self):
        """LFM2.5-2.6B: whole channels of the checkpoint are numbers around 3e-39."""
        weights = tensors("llama")
        up, down, gain = (f"model.layers.1.{name}.weight" for name in ("mlp.up_proj", "mlp.down_proj", "input_layernorm"))
        weights[up][3], weights[down][:, 3], weights[gain][5] = 3e-39, -3e-39, 1e-40
        write_original(self.folder, "llama", weights)
        read = read_model(self.folder)
        read.weights["embed"].pass_over()
        rows = read.weights["1.up"].rows(0, FFN)
        self.assertFalse(rows[3].any() or read.weights["1.down"].rows(0, HIDDEN)[:, 3].any())
        np.testing.assert_array_equal(np.delete(rows, 3, 0), np.delete(weights[up], 3, 0))
        for bits in ("8", "4"):
            with self.subTest(bits=bits):
                code, told = run_model(self.folder, self.folder / f"new{bits}.litertlm", "--bits", bits, "--context", "256")
                self.assertEqual(code, 0, told)


class EveryType(Folder):
    def test_becomes_a_file_that_is_read_again(self):
        for kind in TYPES:
            for bits in ("8", "4"):
                with self.subTest(kind=kind, bits=bits):
                    folder = self.folder / f"{kind}-{bits}"
                    folder.mkdir()
                    code, told = run_model(write_original(folder, kind), folder / "new.litertlm", "--bits", bits, "--context", "256")
                    self.assertEqual(code, 0, told)
                    self.assertTrue((folder / "new.litertlm").is_file())
                    self.assertIn("every byte as computed", told)

    def test_a_tensor_too_few_or_too_many(self):
        for kind in TYPES:
            with self.subTest(kind=kind):
                whole = tensors(kind)
                last = list(whole)[-1]
                write_original(self.folder, kind, {k: v for k, v in whole.items() if k != last})
                self.assertRaisesRegex(Refused, "has no", read_model, self.folder)
                write_original(self.folder, kind, whole | {"model.layers.0.self_attn.other.weight": whole[last]})
                self.assertRaisesRegex(Refused, "does not have", read_model, self.folder)
                write_original(self.folder, kind, whole | {last: whole[last][:-1]})
                self.assertRaisesRegex(Refused, "has the shape", read_model, self.folder)


class Settings(Folder):
    def test_yarn_ignores_attn_factor(self):
        rope = YARN | dict(factor=4.)
        plain = read_settings(write_original(self.folder, "qwen3", rope_scaling=rope))[2]
        self.assertAlmostEqual(plain.rope_gain, 1 + .1 * np.log(4))
        for key in ("rope_scaling", "rope_parameters"):
            extra = rope | dict(attn_factor=.8)
            self.assertEqual(read_settings(write_original(self.folder, "qwen3", **{key: extra}))[2], plain)
            both = extra | dict(attention_factor=1.2)
            self.assertEqual(read_settings(write_original(self.folder, "qwen3", **{key: both}))[2].rope_gain, 1.2)
            self.assertRaisesRegex(Refused, "attn_factor", read_settings, write_original(self.folder, "llama", **{key: extra}))
        legacy = dict(type="yarn", factor=4., original_max_position_embeddings=4096, attn_factor=.9)
        new = dict(rope_type="yarn", factor=4., original_max_position_embeddings=4096)
        folder = write_original(self.folder, "qwen3", rope_scaling=legacy, rope_parameters=new)
        self.assertEqual(read_settings(folder)[2], plain)
        folder = write_original(self.folder, "qwen3", rope_scaling=legacy, rope_parameters=new | dict(attention_factor=.9))
        self.assertRaisesRegex(Refused, "attention_factor", read_settings, folder)
        for wrong in (dict(rope_type="default", attn_factor=.8), rope | dict(attn_factor=True), rope | dict(unknown=1)):
            self.assertRaises(Refused, read_settings, write_original(self.folder, "qwen3", rope_scaling=wrong))

    def test_yarn_needs_whole_pairs(self):
        for kind in ("ministral3", "olmo3"):
            with self.subTest(kind=kind), self.assertRaisesRegex(Refused, "even"):
                read_settings(write_original(self.folder, kind, head_dim=WIDTH + 1))

    WRONG = (
        ("llama", dict(hidden_act="gelu"), "hidden_act"),
        ("llama", dict(attention_bias=True), "q_proj.bias"),
        ("llama", dict(another_switch=1), "another_switch"),
        ("llama", dict(another_list=[]), "another_list"),
        ("llama", dict(another_switch=True), "another_switch"),
        ("llama", dict(use_mrope=True), "use_mrope"),
        ("mistral", dict(num_key_value_heads=None), "num_key_value_heads"),
        ("qwen3", dict(rope_theta=None), "does not say rope_theta"),
        ("llama", dict(rope_parameters=dict(rope_type="default", rope_theta=5000.0)), "two values for rope_theta"),
        ("llama", dict(architectures=["LlamaForSequenceClassification"]), "LlamaForCausalLM only"),
        ("llama", dict(quantization_config={"bits": 4}), "already rounded"),
        ("llama", dict(auto_map={"AutoModelForCausalLM": "mine.Mine"}), "auto_map"),
        ("llama", dict(rope_scaling=dict(type="linear", factor=4.0)), "linear"),
        ("llama", dict(rope_scaling=dict(rope_type="llama3", factor=4.0)), "low_freq_factor"),
        ("llama", dict(rope_parameters=dict(rope_type="default", rope_theta=10000.0), rope_scaling=dict(type="linear", factor=4.0)), "twice"),
        ("qwen3", dict(attention_bias=True), "attention_bias"),
        ("granite", dict(residual_multiplier=None), "residual_multiplier"),
        ("granitemoehybrid", dict(position_embedding_type=None), "position_embedding_type"),
        ("granitemoehybrid", dict(num_local_experts=8), "num_local_experts"),
        ("granitemoehybrid", dict(layer_types=["mamba"] * LAYERS), "mamba"),
        ("olmo3", dict(layer_types=["sliding_attention"]), "every layer"),
        ("smollm3", dict(no_rope_layers=[1, 0]), "every layer"),
        ("phi3", dict(partial_rotary_factor=1.0), "short_factor"),
        ("hunyuan_v1_dense", dict(use_qk_norm=False), "use_qk_norm"),
        ("k2_horizon", dict(num_experts=4), "num_experts"),
        ("k2_horizon", dict(num_experts=None), "num_experts"),
        ("k2_horizon", dict(mova_num_experts=2), "mova_num_experts"),
        ("k2_horizon", dict(original_max_position_embeddings=4096, rope_scaling=YARN | dict(original_max_position_embeddings=2048)), "two values"),
        ("nanbeige", dict(num_loops=None), "num_loops"),
        ("nanbeige", dict(num_loops=0), "layers"),
        ("nanbeige", dict(loop_loss_weights=[0.5]), "loop_loss_weights"),
        ("nanbeige", dict(skip_loop_final_norm=True), "skip_loop_final_norm"),
        ("nanbeige", dict(kv_channels=2 * WIDTH), "two sizes of a head"),
        ("nanbeige", dict(enable_double_loop_split=True), "enable_double_loop_split"),
    )

    def test_what_is_not_understood_is_refused(self):
        for kind, changes, word in self.WRONG:
            with self.subTest(kind=kind, changes=changes):
                self.assertRaisesRegex(Refused, word, read_model, write_original(self.folder, kind, **changes))

    def test_a_number_that_stands_there_twice(self):
        twice = dict(ffn_hidden_size=FFN, head_dim=WIDTH, kv_channels=WIDTH, num_query_groups=KEYS, rotary_base=10000.0, seq_length=8192)
        self.assertEqual(read_settings(write_original(self.folder, "llama", **twice))[2], read_settings(write_original(self.folder, "llama"))[2])
        self.assertRaisesRegex(Refused, "holds ffn_hidden_size,", read_settings, write_original(self.folder, "llama", **twice | {"ffn_hidden_size": FFN + 1}))

    def test_llama_length_comes_from_positions(self):
        plain = read_settings(write_original(self.folder, "llama", max_position_embeddings=512))[2]
        for length in (256, 512, 1024):
            folder = write_original(self.folder, "llama", max_position_embeddings=512, max_sequence_length=length)
            self.assertEqual(read_settings(folder)[2], plain)
            self.assertRaisesRegex(Unusable, "512", read_settings, folder, 1024)
        for kind, length in (("llama", True), ("llama", -1), ("qwen3", 8192)):
            self.assertRaisesRegex(Refused, "max_sequence_length", read_settings, write_original(self.folder, kind, max_sequence_length=length))

    def test_remarks_are_told_and_change_nothing(self):
        write_original(self.folder, "llama", trained_with="some tool", another_switch=False, unsloth_version="2025.1", dropout=0.1)
        (note,) = read_model(self.folder).notes
        self.assertIn('another_switch = false, trained_with = "some tool"', note)

    def test_what_the_library_does_when_config_is_silent(self):
        write_original(self.folder, "llama", num_key_value_heads=None, rope_theta=None)
        config = read_settings(self.folder)[2]
        self.assertEqual((config.kv_heads, config.theta), (HEADS, 10000.0))
        write_original(self.folder, "qwen2", attention_bias=True)
        self.assertTrue(read_model(self.folder).config.qkv_bias)

    def test_layers_that_run_more_than_once(self):
        for times, between in ((1, ()), (2, (3,)), (3, (3, 7))):
            with self.subTest(times=times):
                found = read_model(write_original(self.folder, "nanbeige", num_loops=times))
                self.assertEqual((found.config.layers, found.config.norms_between), (LAYERS * times, between))
                self.assertEqual(len(found.weights), 2 + 7 * LAYERS * times)
                self.assertEqual(len({id(w) for w in found.weights.values()}), 2 + 7 * LAYERS)
                self.assertEqual(len(found.notes), times > 1)

    def test_parts_that_are_switched_off(self):
        """The class of Nanbeige 4.2 writes a number for every part that it has, also for those that this model does not use."""
        off = dict(enable_hyper_connection=False, num_residual_streams=4, mhc_sinkhorn_iterations=20, enable_depth_attention=False, depth_attention_static_anchor_once=True, insert_ngram_layer_idx=[])
        self.assertEqual(len(read_model(write_original(self.folder, "nanbeige", **off)).notes), 1)
        for change in (dict(enable_hyper_connection=True), dict(enable_depth_attention=True), dict(insert_ngram_layer_idx=[1]), dict(emb_neighbor_num=3)):
            self.assertRaisesRegex(Refused, *change, read_model, write_original(self.folder, "nanbeige", **off | change))

    def test_the_text_can_not_be_longer_than_the_model_allows(self):
        for kind, changes, longest in (
            ("llama", dict(max_position_embeddings=2048), 2048),
            ("mistral", dict(sliding_window=1024), 1024),
            ("ministral", {}, 4096),
            ("ministral3", {}, 4096),
            ("olmo3", dict(sliding_window=None), 8192),
            ("phi3", dict(max_position_embeddings=131072), 4096),
        ):
            with self.subTest(kind=kind):
                write_original(self.folder, kind, **changes)
                self.assertRaisesRegex(Unusable, str(longest), read_model, self.folder, longest + 4)
                self.assertRaisesRegex(Unusable, "multiple of 4", read_model, self.folder, longest - 2)
                self.assertEqual(read_model(self.folder, longest).config.cache, longest)
                self.assertEqual(read_model(self.folder).config.cache, 1984 if longest == 2048 else min(4096, longest))  # 2 query heads a key head x 1,024 tokens

    def test_the_cache_is_no_size_of_the_model(self):
        write_original(self.folder, "llama", max_position_embeddings=131072, hidden_size=4096)
        self.assertEqual(read_settings(self.folder)[2].cache, 4032)
        self.assertEqual(read_settings(self.folder, 4096)[2].cache, 4096)

    def test_a_context_that_is_a_size_of_the_model(self):
        write_original(self.folder, "llama", num_attention_heads=1, num_key_value_heads=1)  # one head of 64 numbers
        self.assertRaisesRegex(Unusable, "--context 68", read_settings, self.folder, 64)
        self.assertEqual(read_settings(self.folder, 68)[2].cache, 68)

    def test_which_model_was_meant(self):
        write_original(self.folder, "llama")
        (self.folder / "adapter_config.json").write_text("{}")
        self.assertRaisesRegex(Refused, "whether the adapter is merged", read_model, self.folder)
        (self.folder / "adapter_config.json").rename(self.folder / "adapter_model.safetensors")
        self.assertRaisesRegex(Refused, "whether the adapter is merged", read_model, self.folder)
        self.assertRaisesRegex(Refused, "not a whole model", weight_files, self.folder, ["config.json", "adapter_config.json"])
        (self.folder / "adapter_model.safetensors").unlink()
        (self.folder / "model.fp16.safetensors").write_bytes(b"")
        self.assertEqual(weight_files(self.folder), ["model.safetensors"])  # what it reads, not what lies there
        index = self.folder / "model.safetensors.index.json"
        for other in ("model.safetensors", "model-00001-of-00002.safetensors"):  # the second one is not there
            index.write_text(json.dumps({"weight_map": {"lm_head.weight": other}}))
            self.assertEqual(weight_files(self.folder), ["model.safetensors"])
        self.assertIsNone(find_model.find_model(str(self.folder)).left_out() or None)
        (self.folder / other).write_bytes(b"")  # a second set: the library reads model.safetensors, and so does the tool
        self.assertEqual(weight_files(self.folder), ["model.safetensors"])
        self.assertIn("two sets of weights", find_model.find_model(str(self.folder)).left_out())
        self.assertIn("head", read_model(self.folder).weights)
        names = [p.name for p in self.folder.iterdir() if not p.name.startswith("adapter")]
        self.assertEqual(weight_files(self.folder, names), ["model.safetensors"])
        index.write_text("[]")
        self.assertRaisesRegex(Unusable, "which file holds which tensor", read_model, self.folder)

    def test_indexed_main_file(self):
        main, side, extra = "model.safetensors", "head.safetensors", "extra.safetensors"
        weights = tensors("llama")
        head = weights.pop("lm_head.weight")
        write_original(self.folder, "llama", weights)
        index = self.folder / "model.safetensors.index.json"
        files = dict.fromkeys(weights, main) | {"lm_head.weight": side}
        index.write_text(json.dumps({"weight_map": files}))

        def missing(name):
            names = {p.name: p.stat().st_size for p in self.folder.iterdir()}
            for listing in (None, names):
                with self.subTest(missing=name, remote=listing is not None):
                    self.assertRaisesRegex(Unusable, name, weight_files, self.folder, listing)

        missing(side)
        write_original(self.folder, "llama", {"lm_head.weight": head}, side)
        self.assertEqual(weight_files(self.folder), [main, side])
        self.assertEqual(weight_files(self.folder, [index.name, main, side]), [main, side])
        model = read_model(self.folder)
        np.testing.assert_array_equal(model.weights["head"].rows(0, VOCAB), head)
        np.testing.assert_array_equal(model.weights["embed"].rows(0, VOCAB), weights["model.embed_tokens.weight"])
        index.write_text(json.dumps({"weight_map": files | {"extra": extra}}))
        missing(extra)
        index.write_text(json.dumps({"weight_map": files}))
        (self.folder / main).unlink()
        missing(main)

    def test_a_file_that_was_cut_off(self):
        path = write_original(self.folder, "llama") / "model.safetensors"
        path.write_bytes(path.read_bytes()[:-1])
        self.assertRaisesRegex(Unusable, "Download it again", read_model, self.folder)


def run_model(*arguments):
    if "--no-gpu" not in arguments and "--help" not in arguments:
        arguments = (*arguments, "--no-gpu")  # test_opens.py asks a GPU
    parser = ArgumentParser()
    add_model_command(parser.add_subparsers())
    a = parser.parse_args(["model", *map(str, arguments), "--no-test"])
    with redirect_stdout(StringIO()) as told:
        return a.run(a), told.getvalue()


class Download(Folder):
    """A name on Hugging Face, with a folder in the place of the server."""

    def server(self, size, **changes):
        write_original(self.folder, "llama", **changes)
        (self.folder / "model.safetensors").rename(self.folder / "there")
        source = find_model.Source(self.folder, "owner/model", "0123456789", "2026-01-01", {"model.safetensors": size})
        self.enterContext(mock.patch.object(find_model, "ask_server", lambda name: source))
        self.fetched = self.enterContext(mock.patch.object(find_model, "download"))
        self.fetched.side_effect = lambda *_: (self.folder / "there").rename(self.folder / "model.safetensors")

    def test_the_weights_come_last_and_their_size_is_told(self):
        size = (write_original(self.folder, "llama") / "model.safetensors").stat().st_size
        self.server(size)
        with mock.patch.object(find_model.shutil, "disk_usage", lambda _: mock.Mock(free=10**12)):
            code, told = run_model("owner/model", self.folder / "new.litertlm", "--bits", "8")
        self.assertEqual(code, 0)
        self.assertIn(f"download  model.safetensors, {size:,} bytes", told)
        self.fetched.assert_called_once()

    def test_a_model_that_is_not_taken_is_not_fetched(self):
        self.server(1, model_type="phi")
        self.assertRaisesRegex(Refused, "phi", run_model, "owner/model", self.folder / "new.litertlm", "--bits", "8")
        self.fetched.assert_not_called()

    def test_a_disk_without_room(self):
        self.server(10**18)
        self.assertRaisesRegex(Unusable, "1000000000.0 GB for its weights", run_model, "owner/model", self.folder / "new.litertlm", "--bits", "8")
        self.fetched.assert_not_called()


class Words(Folder):
    def test_float_cache_needs_no_balance(self):
        from fast import check_original
        from fast.check_file import File, Graph, Line

        path = self.folder / "plain.litertlm"
        run_model(write_original(self.folder, "llama"), path, "--bits", 8, "--context", 128, "--threads", 1)
        original = read_model(self.folder, 128)
        with mock.patch.object(Graph, "ports", autospec=True, side_effect=Graph.ports) as ports:
            self.assertFalse(File(path).kv_scales)
        with self.subTest("ports"):
            ports.assert_not_called()

        ok = Line(True, "ok")
        chat = mock.Mock(text_content=False)
        chat.cases.return_value = [mock.sentinel.prompt]
        with mock.patch.multiple(check_original, File=mock.Mock(wraps=File), run_lines=mock.Mock(return_value=[]),
                                 compare_prompts=mock.Mock(return_value=ok), compare_agreement=mock.Mock(return_value=ok),
                                 judge_answers=mock.Mock(return_value=ok)), mock.patch("fast.check_cache.balanced", wraps=lambda f, o: o) as balanced:
            lines = list(check_original._lines(path, chat, original, 1, False))
            self.assertEqual([name for name, line in lines], ["weights", "prompts", "agreement", "answers"])
            check_original.File.assert_called_once_with(path)
            balanced.assert_not_called()

    def test_a_folder_without_weights(self):
        write_original(self.folder, "llama")
        for path in self.folder.glob("*.safetensors"):
            path.unlink()
        self.assertRaisesRegex(Unusable, "holds no weights.*tokenizer.json.*Qwen/Qwen3-0.6B", weight_files, self.folder)

    def test_what_the_agreement_means(self):
        with redirect_stdout(StringIO()) as told:
            say_what_is_usual({"places": 97, "same": 67, "floor": 0.5})
            say_what_is_usual({})
        self.assertEqual(told.getvalue().strip().split(".")[0], "that is 69%")
        self.assertIn("below 50% the file fails", told.getvalue())

    def test_long_steps_are_said_before_they_begin(self):
        code, told = run_model(write_original(self.folder, "llama"), self.folder / "new.litertlm", "--bits", "8", "--context", "256")
        self.assertEqual(code, 0, told)
        lines = [line.split()[0] for line in told.splitlines()]
        self.assertLess(lines.index("proof"), lines.index("next"))
        self.assertLess(lines.index("next"), lines.index("numbers"))


class PartOfAWhole(Folder):
    """The language part of a model that also looks at pictures."""

    def write(self, tied, **outside):
        weights = {f"language_model.{k}": x for k, x in tensors("ministral3").items() if not tied or k != "lm_head.weight"}
        write_original(self.folder, "ministral3", weights | {"vision_tower.x.weight": np.zeros((2, 2), "<f4")})
        path = self.folder / "config.json"
        inner = json.loads(path.read_text())
        inner["tie_word_embeddings"] = tied if "tie_word_embeddings" not in outside else None
        path.write_text(json.dumps({"model_type": "mistral3", "architectures": ["Mistral3ForConditionalGeneration"], "text_config": inner} | outside))

    def test_whether_the_table_is_tied_can_stand_outside(self):
        for tied in (True, False):
            for outside in ({}, {"tie_word_embeddings": tied}):
                self.write(tied, **outside)
                found = read_model(self.folder)
                self.assertEqual(found.weights["head"] is found.weights["embed"], tied)
                self.assertIn("language part", found.notes[0])


class Rounding(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(2).laplace(0, 0.05, (4096, 32)).astype("<f4")
        self.x[0], self.x[1] = 0, 1e-12  # rows that have hardly a scale

    def test_the_search_never_does_worse_than_the_others(self):
        errors = {s: quantize.squared_error(self.x, quantize.block_scales(self.x, 32, s)) for s in ("error", "clip", None)}
        self.assertTrue((errors["error"] <= errors[None]).all())
        self.assertLess(errors["error"].sum(), errors["clip"].sum())
        self.assertLess(errors["clip"].sum(), errors[None].sum())

    def test_scales_are_numbers_that_every_runtime_keeps(self):
        for search in ("error", "clip", None):
            scale = quantize.block_scales(self.x, 32, search)
            self.assertTrue((scale > 0).all())
            np.testing.assert_array_equal(scale, quantize.to_bfloat16(scale))
            np.testing.assert_array_equal(scale, scale.astype("<f2").astype("<f4"))


class Rotation(unittest.TestCase):
    LLAMA3 = dict(rope_type="llama3", factor=32.0, low_freq_factor=1.0, high_freq_factor=4.0, original_max_position_embeddings=8192)
    YARN = dict(rope_type="yarn", beta_fast=32.0, beta_slow=1.0)
    KNOWN = (  # frequencies 1, a third, a half and the last, and the gain: from the transformers library 5.14.1, its own code run in 64 bits
        ("Llama 3.2 1B", LLAMA3, 5e5, 64, (0.6636012376960885, 0.016560440080994446, 0.00042955679655936815, 9.418306725434909e-08), 1.0),
        ("Olmo 3 7B", YARN | dict(factor=8.0, original_max_position_embeddings=8192, attention_factor=1.2079441541679836), 5e5, 128,
         (0.8146172338565447, 0.0114073403483535, 0.000395147907133659, 3.068925988914511e-07), 1.2079441541679836),
        ("Ministral 3 3B", YARN | dict(factor=16.0, original_max_position_embeddings=16384, mscale=1.0, mscale_all_dim=1.0), 1e6, 128,
         (0.8058421877614819, 0.010153463672006566, 0.00033823529411764706, 7.755861004698247e-08), 1.0),
        ("yarn, plain", dict(rope_type="yarn", factor=4.0, original_max_position_embeddings=32768), 1e6, 64,
         (0.6493816315762113, 0.01333521432163324, 0.0005833333333333333, 3.84981631514873e-07), 1.138629436111989),
    )  # fmt: skip

    def test_the_numbers_are_those_of_the_library(self):
        for what, settings, base, width, known, gain in self.KNOWN:
            with self.subTest(model=what):
                r = read_rotation(settings, base, width, 131072)
                n = width // 2
                for i, value in zip((1, n // 3, n // 2, n - 1), known):
                    self.assertAlmostEqual(r.frequencies[i] / value, 1, delta=1e-14)  # the last digits of a power are the machine's
                self.assertAlmostEqual(r.gain, gain, delta=1e-14)

    def test_an_angle_that_is_rounded_as_the_graph_rounds_it(self):
        config = Config(layers=1, hidden=64, heads=1, kv_heads=1, head_dim=64, ffn=8, vocab=8, cache=32768, theta=10000.0, norm_eps=1e-6)
        place = np.array([32767])
        (cosine, _), _ = rotations(config, None, place, in_32_bits=True)
        (exact, _), _ = rotations(config, None, place)
        angles = np.float32(32767) * np.float32(frequencies(10000.0, 64))
        self.assertLess(np.abs(cosine[0] - np.cos(angles.astype("f8"))).max(), 2e-7)
        self.assertGreater(np.abs(cosine - exact).max(), 1e-4)  # this alone made a right file fail

    def test_phi_turns_a_part_by_short_factors(self):
        settings = dict(rope_type="longrope", short_factor=[1.0] * 48, long_factor=[2.0] * 48, original_max_position_embeddings=4096)
        r = read_rotation(settings, 1e4, 96, 131072)
        self.assertAlmostEqual(r.frequencies[24], 0.01, delta=1e-16)
        self.assertAlmostEqual(r.gain, 1.1902380714238083, delta=1e-14)
        self.assertEqual(r.longest, 4096)


if __name__ == "__main__":
    unittest.main()
