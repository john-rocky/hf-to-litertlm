"""The command `model` on small random originals: every type that it knows becomes a file that is read again with the same numbers, and what it
does not understand is refused before anything is written. No download and no torch; only the class Runtime needs litert-lm.

    python -m unittest tests.test_original        or        python tests/test_original.py"""
import importlib.util
import json
import struct
import sys
import tempfile
import unittest
from argparse import ArgumentParser
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fast import chat_template, check_agreement, find_model, quantize  # noqa: E402
from fast.check_original import compare_prompts, error_line, judge_answers, no_room  # noqa: E402
from fast.check_template import check_template  # noqa: E402
from fast.errors import Refused, Unusable  # noqa: E402
from fast.graph import frequencies  # noqa: E402
from fast.hf_config import TYPES  # noqa: E402
from fast.hf_rotation import read_rotation  # noqa: E402
from fast.model import add_model_command, say_what_is_usual  # noqa: E402
from fast.read_hf import read_model, read_settings, weight_files  # noqa: E402
from fast.record import Config  # noqa: E402
from fast.reference import rotations  # noqa: E402

LAYERS, HIDDEN, HEADS, KEYS, WIDTH, FFN, VOCAB = 4, 64, 4, 2, 16, 96, 128
BASE = dict(
    hidden_act="silu", hidden_size=HIDDEN, intermediate_size=FFN, max_position_embeddings=8192, num_attention_heads=HEADS, num_hidden_layers=LAYERS,
    num_key_value_heads=KEYS, rms_norm_eps=1e-6, rope_theta=10000.0, tie_word_embeddings=False, vocab_size=VOCAB, eos_token_id=2,
)  # fmt: skip
GRANITE = dict(attention_multiplier=0.25, embedding_multiplier=3.0, residual_multiplier=0.5, logits_scaling=4.0)
YARN = dict(rope_type="yarn", factor=8.0, original_max_position_embeddings=4096, beta_fast=32.0, beta_slow=1.0)
PLAIN_GRANITE = dict(shared_intermediate_size=FFN, num_local_experts=0, position_embedding_type="rope", normalization_function="rmsnorm", layer_types=["attention"] * LAYERS)
OWN = {  # what config.json of a type says besides BASE
    "granite": GRANITE,
    "granitemoehybrid": GRANITE | PLAIN_GRANITE,
    "ministral": dict(layer_types=["full_attention", "sliding_attention"] * 2, sliding_window=4096),
    "ministral3": dict(rope_theta=None, rope_parameters=YARN | dict(rope_theta=10000.0, llama_4_scaling_beta=0.1)),
    "mistral": dict(sliding_window=None),
    "olmo3": dict(layer_types=["sliding_attention", "full_attention"] * 2, sliding_window=4096, rope_scaling=YARN | dict(attention_factor=1.2)),
    "phi3": dict(partial_rotary_factor=0.5, original_max_position_embeddings=4096, rope_scaling=dict(type="longrope", short_factor=[1, 1.1, 1.2, 1.3], long_factor=[1, 2, 3, 4])),
    "smollm3": dict(no_rope_layers=[1, 1, 1, 0]),
    "hunyuan_v1_dense": dict(use_qk_norm=True, use_rotary_pos_emb=True, norm_type="rms", rope_scaling=dict(type="dynamic", alpha=1000.0, factor=1.0)),
    "k2_horizon": dict(layernorm_num_groups=4, num_experts=0, mova_num_experts=0, query_key_norm=False, attention_gate_func=None),
    "nanbeige": dict(num_loops=2, loop_loss_weights=[], skip_loop_final_norm=False, kv_channels=WIDTH),
}
Q, K = (HEADS * WIDTH, HIDDEN), (KEYS * WIDTH, HIDDEN)
FRONT = {"input_layernorm.weight": (HIDDEN,), "post_attention_layernorm.weight": (HIDDEN,)}
BEHIND = {"post_attention_layernorm.weight": (HIDDEN,), "post_feedforward_layernorm.weight": (HIDDEN,)}
ATTENTION = {"self_attn.q_proj.weight": Q, "self_attn.k_proj.weight": K, "self_attn.v_proj.weight": K, "self_attn.o_proj.weight": Q[::-1]}
FEED = {"mlp.gate_proj.weight": (FFN, HIDDEN), "mlp.up_proj.weight": (FFN, HIDDEN), "mlp.down_proj.weight": (HIDDEN, FFN)}
WHOLE_NORMS = {"self_attn.q_norm.weight": Q[:1], "self_attn.k_norm.weight": K[:1]}
OTHER_LAYERS = {  # the tensors of a layer as the author of the type calls them, where they differ from Llama's
    "qwen2": FRONT | ATTENTION | FEED | {"self_attn.q_proj.bias": Q[:1], "self_attn.k_proj.bias": K[:1], "self_attn.v_proj.bias": K[:1]},
    "qwen3": FRONT | ATTENTION | FEED | {"self_attn.q_norm.weight": (WIDTH,), "self_attn.k_norm.weight": (WIDTH,)},
    "hunyuan_v1_dense": FRONT | ATTENTION | FEED | {"self_attn.query_layernorm.weight": (WIDTH,), "self_attn.key_layernorm.weight": (WIDTH,)},
    "olmo2": BEHIND | ATTENTION | FEED | WHOLE_NORMS,
    "olmo3": BEHIND | ATTENTION | FEED | WHOLE_NORMS,
    "granitemoehybrid": FRONT | ATTENTION | {"shared_mlp.input_linear.weight": (2 * FFN, HIDDEN), "shared_mlp.output_linear.weight": (HIDDEN, FFN)},
    "phi3": FRONT
    | {"self_attn.qkv_proj.weight": (Q[0] + 2 * K[0], HIDDEN), "self_attn.o_proj.weight": Q[::-1]}
    | {"mlp.gate_up_proj.weight": (2 * FFN, HIDDEN), "mlp.down_proj.weight": (HIDDEN, FFN)},
}
TEMPLATE = (
    "{% for m in messages %}{{ '<|start|>' + m.role + '\n' }}{% if m.role == 'assistant' and loop.last %}{{ '<think>\n\n</think>\n\n' }}{% endif %}"
    "{{ m.content + '<|end|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|start|>assistant\n' }}{% endif %}"
)


def tensors(kind):
    layer = OTHER_LAYERS.get(kind, FRONT | ATTENTION | FEED)
    shapes = {"model.embed_tokens.weight": (VOCAB, HIDDEN), "model.norm.weight": (HIDDEN,), "lm_head.weight": (VOCAB, HIDDEN)}
    shapes |= {f"model.layers.{i}.{name}": shape for i in range(LAYERS) for name, shape in layer.items()}
    numbers = np.random.default_rng(1)
    return {name: numbers.normal(1.0 if len(shape) == 1 else 0.0, 0.1, shape).astype("<f4") for name, shape in shapes.items()}


def write_original(folder, kind, weights=None, name="model.safetensors", **changes):
    """A model as Hugging Face keeps it. A change to None takes the key away."""
    head, body = {}, b""
    for tensor, x in (weights or tensors(kind)).items():
        head[tensor] = {"dtype": "F32", "shape": list(x.shape), "data_offsets": [len(body), len(body) + x.nbytes]}
        body += x.tobytes()
    text = json.dumps(head).encode()
    (folder / name).write_bytes(struct.pack("<Q", len(text)) + text + body)
    config = BASE | {"model_type": kind, "architectures": [TYPES[kind].name]} | OWN.get(kind, {}) | changes
    (folder / "config.json").write_text(json.dumps({k: v for k, v in config.items() if v is not None}))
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
                write_original(self.folder, kind, whole | {"model.layers.0.self_attn.other.weight": whole["lm_head.weight"]})
                self.assertRaisesRegex(Refused, "does not have", read_model, self.folder)
                write_original(self.folder, kind, whole | {last: whole[last][:-1]})
                self.assertRaisesRegex(Refused, "has the shape", read_model, self.folder)


class Settings(Folder):
    WRONG = (
        ("llama", dict(hidden_act="gelu"), "hidden_act"),
        ("llama", dict(attention_bias=True), "attention_bias"),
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
            ("olmo3", dict(sliding_window=None), 4096),  # the length that the library takes when config.json is silent
            ("phi3", dict(max_position_embeddings=131072), 4096),
        ):
            with self.subTest(kind=kind):
                write_original(self.folder, kind, **changes)
                self.assertRaisesRegex(Unusable, str(longest), read_model, self.folder, longest + 4)
                self.assertRaisesRegex(Unusable, "multiple of 4", read_model, self.folder, longest - 2)
                self.assertEqual(read_model(self.folder, longest).config.cache, longest)
                self.assertEqual(read_model(self.folder).config.cache, 1984 if longest == 2048 else longest)  # 2 query heads a key head x 1,024 tokens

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
        (self.folder / other).write_bytes(b"")
        self.assertRaisesRegex(Refused, "two sets of weights", read_model, self.folder)
        index.write_text("[]")
        self.assertRaisesRegex(Unusable, "which file holds which tensor", read_model, self.folder)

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
        self.server(2_500_000_000)
        with mock.patch.object(find_model.shutil, "disk_usage", lambda _: mock.Mock(free=10**12)):
            code, told = run_model("owner/model", self.folder / "new.litertlm", "--bits", "8")
        self.assertEqual(code, 0)
        self.assertIn("download  model.safetensors, 2.5 GB", told)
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


@unittest.skipUnless(importlib.util.find_spec("litert_lm"), "litert-lm is not installed")
class Runtime(Folder):
    def test_the_runtime_is_asked_about_the_template(self):
        write_original(self.folder, "llama")
        config = read_settings(self.folder)[2]
        for more, wrong in (("", None), ("{{ messages[0].role.title() }}{{ messages[0].content.split(' ', 2)[2] }}", None), ("{{ messages[0].role.swapcase() }}", "no method named swapcase")):
            with self.subTest(wrong=wrong):
                chat = chat_template.Chat(more + TEMPLATE, {})
                chat.check()  # the library writes both
                if wrong:
                    self.assertRaisesRegex(Refused, wrong, check_template, self.folder, config, more + TEMPLATE, chat)
                else:
                    self.assertIn("writes all", check_template(self.folder, config, more + TEMPLATE, chat)[0])

    def test_questions_that_have_no_room_are_left_out(self):
        cases = [("a question", [], {}, "Hi"), ("a longer talk", [], {}, "Hi, hi")]
        for written, second, passed, words in (
            (["Hi", "Hi, hi"], True, True, "writes all 2 prompts as the author's template does, and takes a second question"),
            (["Hi", None], False, True, "writes 1 of 2 prompts as the author's template does; left out, because the file has no room for them: 1 longer ones and the second question of a talk"),
            (["Ho", None], False, False, "for a question the released runtime writes 'Ho'"),
        ):
            with self.subTest(written=written), mock.patch("fast.check_original.written_prompts", return_value=((written, second), None)):
                line = compare_prompts("file", cases)
                self.assertEqual(line.passed, passed)
                self.assertIn(words, line.sentence)
        for found, too_long, words in (([("a", "b", True)], ["c"], "1 of 1 small tasks are right on a CPU; 1 left out, because the file has no room"), ([], ["c"], "not asked: the file has no room")):
            with mock.patch("fast.check_answers.answers", return_value=(found, [], too_long, None)):
                line = judge_answers("file", 1)
                self.assertTrue(line.passed)
                self.assertIn(words, line.sentence)

    def test_a_gpu_is_asked_as_well(self):
        """The last line tells the verdict that a real GPU has answered. A software driver is none."""
        file = SimpleNamespace(path="file", rounding="text", only_on_a_gpu=False)
        for software in (False, True):
            adapter = {"name": "a name", "software": software}
            with self.subTest(software=software), mock.patch("fast.check_answers.answers", return_value=([("a", "b", True)], [], [], adapter)) as asked:
                line = judge_answers(file.path, 1, "gpu")
                self.assertEqual(asked.call_args.args, ("file", "gpu", 1))
                self.assertEqual(line.details.get("gpu", False), not software)
                self.assertIn("a name", line.sentence)

    def test_too_few_places_show_nothing(self):
        said = json.dumps({"tokens": [5] * 216, "places": [24, 216], "picks": ["a", "b"]})
        with mock.patch("fast.check_agreement.subprocess.run", return_value=mock.Mock(returncode=0, stderr="", stdout=said)):
            line = check_agreement.compare_agreement("file", mock.Mock(config=mock.Mock(cache=4096)), 1)
        self.assertIn("Next-token agreement was skipped. The passage has too few token-preserving split points (2 found, 30 needed).", line.sentence)
        self.assertFalse(line.details["shown"])

    def test_a_tokenizer_that_begins_every_text_as_a_word(self):
        def tokenize(text):
            return [x for word in text.split() for x in ("_" + word[:3], word[3:]) if x]

        def detokenize(tokens):
            return "".join(tokens).replace("_", " ").strip()

        tokens = tokenize("one longer day the weather was milder and " * 12)
        found = check_agreement.pieces(tokenize, detokenize, tokens)
        self.assertGreater(len(found), 30)
        self.assertTrue(all(tokens[start].startswith("_") for start, _ in found))
        self.assertEqual([start for start, _ in found][1:], [end for _, end in found][:-1])
        letters = list("a text of letters, which any piece gives back " * 5)
        found = check_agreement.pieces(list, "".join, letters)
        self.assertEqual([end for _, end in found], list(range(24, len(letters) + 1, 2)))

    def test_an_error_that_is_no_lack_of_room(self):
        self.assertIsNone(no_room(RuntimeError("Input token ids are too long. Exceeding the maximum number of tokens allowed: 88 >= 64")))
        self.assertRaisesRegex(RuntimeError, "no such filter", no_room, RuntimeError("no such filter"))

    def test_the_line_with_the_error(self):
        self.assertEqual(error_line("Traceback\nRuntimeError: no such thing\nINFO: [a.cc:43] closed\n"), "RuntimeError: no such thing")
        self.assertEqual(error_line("W0000 1\nstopped\n  ^^^^\n"), "stopped")
        self.assertEqual(error_line(""), "no message")


class Template(unittest.TestCase):
    def test_a_last_answer_that_is_written_in_another_way(self):
        chat = chat_template.Chat(TEMPLATE, {})
        chat.check()
        self.assertFalse(chat.second_question_fails())
        talk = chat_template.parts([chat_template.USER, chat_template.ASSISTANT])
        self.assertNotIn("<think>", chat_template.render(chat.template, talk, add_generation_prompt=False))

    def test_thoughts_that_only_the_last_answer_keeps(self):
        template = (
            "{% for m in messages %}<|start|>{{ m.role }}\n{% if m.role == 'assistant' %}<think>{% if loop.last and m.reasoning_content %}{{ m.reasoning_content }}{% endif %}</think>{% endif %}"
            "{{ m.content }}<|end|>\n{% endfor %}{% if add_generation_prompt %}{{ '<|start|>assistant\n<think>\n' }}{% endif %}"
        )
        chat = chat_template.Chat(template, {})
        chat.check()
        self.assertFalse(chat.second_question_fails())
        self.assertIn("cut_at", chat.template)
        chat.template = chat_template.FRONT + template  # without the open end
        self.assertTrue(chat.second_question_fails())

    def test_a_start_token_in_front_of_every_question(self):
        template = "{% for m in messages %}{% if m.role == 'user' %}{{ bos_token + '[INST] ' + m.content.strip() + ' [/INST]' }}{% else %}{{ ' ' + m.content + ' ' + eos_token }}{% endif %}{% endfor %}"
        chat = chat_template.Chat(template, {"bos_token": "<s>", "eos_token": "</s>"})
        chat.check()
        self.assertFalse(chat.second_question_fails())
        talk = chat_template.render(chat.template, chat_template.parts([chat_template.USER, chat_template.ASSISTANT, chat_template.AGAIN]), add_generation_prompt=True)
        self.assertTrue(talk.startswith("[INST]"))
        self.assertIn(" </s><s>[INST] And of Italy?", talk)

    def test_the_filters_of_the_runtime(self):
        self.assertEqual(chat_template.render("{{ messages[0].content | lstrip('\\n') }}|{{ ' a ' | rstrip }}", [{"content": "\n\n a"}]), " a| a")

    def test_a_template_that_begins_with_white_space(self):
        plain = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}"
        for begin, rest, wanted in (("\n", plain, "\n"), ("\n  ", plain, "\n"), (" \n ", "{{ '' }}" + plain, " \n "), ("\n", "{%- if true %}" + plain + "{% endif %}", ""), ("\n", TEMPLATE, "\n")):
            with self.subTest(begin=begin, rest=rest[:14]):
                chat = chat_template.Chat(begin + rest, {})
                chat.check()
                self.assertFalse(chat.second_question_fails())
                text = chat_template.render(chat.template, chat_template.parts([chat_template.USER]), add_generation_prompt=True)
                self.assertEqual(text[: len(text) - len(text.lstrip())], wanted)

    def test_tools_are_none_only_where_it_is_needed(self):
        """In the runtime `none is iterable` is true, and the length of none is an error."""
        plain = chat_template.Chat("{% if tools is iterable and tools | length > 0 %}tools{% endif %}" + TEMPLATE, {})
        self.assertNotIn("default(none)", plain.template)
        needed = chat_template.Chat("{% if tools is not none %}{{ tools | tojson }}{% endif %}{% if tools is iterable and tools | length > 0 %}tools{% endif %}" + TEMPLATE, {})
        needed.check()
        self.assertIn("set tools = tools | default(none)", needed.template)
        self.assertIn("(tools is iterable and tools is not none) and tools | length", needed.template)

    def test_what_the_engine_of_the_runtime_lacks(self):
        for author, ours in (
            ("{{ m['role'].title() + ': ' }}", "{{ (m['role'] | title) + ': ' }}"),
            ("{{ m.role.capitalize().strip() }}", "{{ (m.role | capitalize).strip() }}"),
            ("{% set x = m.content.split('</think>', 1)[1] %}", "{% set x = (m.content.split('</think>', 1))[1] %}"),
            ("{{ a.split('(')[1].split(')')[2] }}", "{{ ((a.split('('))[1].split(')'))[2] }}"),
            ("{{ a.split('x')[0] + a.split('x')[-1] + b[1] + c.lstrip('\\n') }}",) * 2,  # all of this it knows
            ("write m.title() and f(x)[1]",) * 2,  # words of the prompt, not of the template
            ("{% endif %}\n\n", "{% endif %}\n"),
            ("{% endif %}\n",) * 2,
        ):
            with self.subTest(author=author):
                self.assertEqual(chat_template.in_words_of_the_runtime(author), ours)

    def test_lines_that_end_as_on_windows(self):
        chat = chat_template.Chat(TEMPLATE.replace("\n", "\r\n"), {})
        chat.check()
        self.assertNotIn("\r", chat.template)

    def test_marks_for_training_keep_the_white_space_beside_them(self):
        """What transformers 5.10.2 writes for these: K2 Horizon has the first form."""
        for template, wanted in (
            ("{{- 'assistant' }}\n   {% generation %}\n   {%- if true -%}thoughts{%- endif -%}\n   {{- '|' -}}\n   {%- endgeneration -%}\n   end", "assistant\nthoughts|end"),
            ("{{- 'assistant' }}\n   {%- generation -%}\n   thoughts {% endgeneration %}\nend", "assistantthoughts end"),
        ):
            self.assertEqual(chat_template.render(template, []), wanted)

    def test_what_the_library_gives_to_every_template(self):
        chat = chat_template.Chat("{% if tools is none %}no tools{% else %}{{ tools | tojson }}{% endif %}" + TEMPLATE, {})
        chat.check()
        self.assertTrue(chat_template.render(chat.template, chat_template.parts([chat_template.USER])).startswith("no tools"))

    def test_a_template_that_wants_the_thoughts_of_every_answer(self):
        thoughts = "{% if m.role == 'assistant' %}{% if m.reasoning_content is not defined %}{{ raise_exception('no thoughts') }}{% endif %}<my|think>\n{{ m.reasoning_content }}</my|think>{% endif %}"
        template = "{% for m in messages %}<|start|>{{ m.role }}\n" + thoughts + "{{ m.content }}<|end|>\n{% endfor %}{% if add_generation_prompt %}{{ '<|start|>assistant\n<my|think>\n' }}{% endif %}"
        chat = chat_template.Chat(template, {})
        chat.check()
        self.assertTrue(chat.wants_thoughts)
        self.assertFalse(chat.second_question_fails())
        self.assertEqual(chat.thought, ("<my|think>\n", "</my|think>"))
        self.assertEqual(len(chat.cases()), 4)

    def test_a_talk_that_begins_anew_is_noticed(self):
        chat = chat_template.Chat("{{ (messages | last).content }}{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}", {})
        self.assertTrue(chat.second_question_fails())


if __name__ == "__main__":
    unittest.main()
