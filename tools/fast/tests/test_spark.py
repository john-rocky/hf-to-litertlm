"""The dense Spark decoder, including the end of a 512-token window."""
import json
import unittest
from dataclasses import replace

import numpy as np

from fast import forms
from fast.check import run_lines
from fast.check_file import File, matrices, tables
from fast.check_logits import Question, Text, _gap, _keep_rows, ask
from fast.check_rounding import compare_with_original
from fast.check_run import Program
from fast.container import Source
from fast.decoder import write_graph
from fast.errors import Refused
from fast.hf_config import to_config
from fast.old_graph import Model
from fast.optional_torch import torch
from fast.read_hf import read_model
from fast.template_render import in_words_of_the_runtime, render
from tests.spark_decoder import forward
from tests.test_laguna_logits import arrays, execute, TOKENS
from tests.test_original import BASE, OWN, Folder, run_model, tensors, write_original

KIND = "spark2_5"
SETTINGS = BASE | OWN[KIND] | dict(model_type=KIND, architectures=["Spark2_5ForCausalLM"])
CODE = dict(AutoConfig="configuration_spark.Spark2_5Config", AutoModel="modeling_spark.Spark2_5Model",
            AutoModelForCausalLM="modeling_spark.Spark2_5ForCausalLM")


class Settings(unittest.TestCase):
    def test_published(self):
        for depth, hidden, ffn, heads in ((28, 2048, 6656, 8), (36, 2560, 10240, 16)):
            settings = dict(SETTINGS, hidden_size=hidden, intermediate_size=ffn, num_attention_heads=heads,
                            num_key_value_heads=heads // 4, head_dim=256, num_hidden_layers=depth, vocab_size=131072,
                            max_position_embeddings=1048576, layer_types=SETTINGS["layer_types"] * (depth // 4),
                            sliding_window=512, auto_map=CODE, tie_word_embeddings=True)
            c = to_config(settings)
            self.assertEqual((c.hidden, c.joined, c.ffn), (hidden, heads * 384, ffn))
            self.assertEqual((c.head_gates, c.head_activation, c.activation, c.qk_norm), (True, "sigmoid", "gelu", "none"))
            self.assertEqual((c.window, c.theta, c.turned), (512, 10000, 0))
            self.assertEqual(c.window_layers, tuple(i for i in range(depth) if i % 4 != 3))
            self.assertEqual(c.frequency_layers, tuple(range(3, depth, 4)))
            np.testing.assert_allclose(c.frequencies, 5000000. ** (-np.arange(32) / 32), rtol=2e-7)
            short = to_config(settings, 128)
            self.assertFalse(short.window_layers)
            self.assertEqual(short.frequencies, c.frequencies)
            self.assertEqual(short.frequency_layers, c.frequency_layers)

    def test_explicit_default(self):
        rope = {name: dict(part, rope_type="default") for name, part in SETTINGS["rope_parameters"].items()}
        self.assertEqual(to_config(dict(SETTINGS, rope_parameters=rope)), to_config(SETTINGS))

    def test_schedule(self):
        c = to_config(dict(SETTINGS, layer_types=None))
        self.assertEqual((c.window, c.theta, c.turned), (0, 5000000, 8))
        c = to_config(dict(SETTINGS, layer_types=["sliding_attention"] * 4))
        self.assertEqual((c.window_layers, c.theta, c.frequencies), ((0, 1, 2, 3), 10000, ()))
        c = to_config(dict(SETTINGS, layer_types=["full_attention", "sliding_attention"] * 2))
        self.assertEqual((c.window_layers, c.frequency_layers), ((1, 3), (0, 2)))

    def test_stored_epsilon(self):
        for eps in (1e-45, 2**-149, 3.4028235e38):
            self.assertEqual(to_config(SETTINGS | dict(rms_norm_eps=eps)).norm_eps, float(np.float32(eps)))
        for eps in (1e-46, 3.402824e38, True, 10**400):
            with self.assertRaisesRegex(Refused, "rms_norm_eps"):
                to_config(SETTINGS | dict(rms_norm_eps=eps))

    def test_refused(self):
        wrong = dict(auto_map={"AutoModel": "other"}, hidden_act="silu", headwise_attn_output_gate=1,
                     gate_attn_act_mode="silu", mlp_bias=True, attention_bias=True, use_sliding_window=False,
                     sliding_window=0, head_dim=31, rope_theta=5000000, rope_scaling={}, unknown="other",
                     layer_types=["attention"] * 4, num_attention_heads=False, num_key_value_heads=3, rms_norm_eps=0, use_cache=False)
        for key, value in wrong.items():
            with self.subTest(key=key), self.assertRaisesRegex(Refused, key):
                to_config(SETTINGS | {key: value})
        for key, value in (("rope_type", "proportional"), ("rope_theta", -1), ("partial_rotary_factor", .125),
                           ("partial_rotary_factor", True), ("partial_rotary_factor", 1.5)):
            rope = dict(SETTINGS["rope_parameters"], full_attention={key: value})
            with self.subTest(key=key, value=value), self.assertRaisesRegex(Refused, key):
                to_config(SETTINGS | dict(rope_parameters=rope))

    def test_literal_json(self):
        text = "<|Bot|>tool.function | tojson(separators=(',', ':')) and v | tojson(separators=(', ', ': '))"
        self.assertEqual(render(in_words_of_the_runtime(text), []), text)

    def test_tool_json(self):
        template = r"""{%- for tool in tools %}
        {{- '\n' + (tool.function | tojson(separators=(',', ':'))) }}
        {%- endfor %}<｜start▁of▁sentence｜><|Bot|>
        {%- for k, v in args.items() %}
        {{- '<arg_key>' ~ k ~ '</arg_key><arg_value>' ~ (v if v is string else v | tojson(separators=(', ', ': '))) ~ '</arg_value>' }}
        {%- endfor %}"""
        tool = {"name": "find", "values": ["a, b: c", 2]}
        context = dict(tools=[dict(function=tool)], args={"x": tool})
        expected = json.dumps(tool, separators=(",", ":")) + "<｜start▁of▁sentence｜><|Bot|><arg_key>x</arg_key><arg_value>" + json.dumps(tool) + "</arg_value>"
        for body in (template, in_words_of_the_runtime(template)):
            self.assertEqual(render(body, [], **context).strip(), expected)


def rounded(file, weights):
    """Use the verified file matrices in the author's order, keeping the original gains."""
    def rows(m):
        return m.floats(0, m.rows)

    found = {name: x for name, x in weights.items() if x.ndim == 1}
    found["model.embedding.weight"] = rows(tables(file)[0])
    products = iter(m for (where, _), m in matrices(file.decoder, "decode") if where != "table")
    for i in range(4):
        for name in ("self_attn.q_k_v_proj", "self_attn.g_proj", "self_attn.out_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            found[f"model.layers.{i}.{name}.weight"] = rows(next(products))
    found["lm_head.weight"] = rows(next(products))
    return found


def compare(file, weights, settings, chunks):
    text = Text(np.random.default_rng(42).integers(3, 128, sum(chunks)))
    scores, cache = forward(settings, weights, text.tokens)
    programs = {n: Program(file.decoder, "decode" if n == 1 else f"prefill_{n}") for n in set(chunks)}
    at, prompt, decode = 0, 0., 0.
    for n in chunks:
        q = Question(programs[n], at, n, writes=True)
        ask([q], text, 1, lambda q, name, before, after: _keep_rows(q, name, after, text))
        end = at + n
        if n == 1:
            decode = max(decode, _gap(scores[at], q.answers["logits"]))
        else:
            for name, expected in cache.items():
                prompt = max(prompt, _gap(expected[at:end], text.cache[name][at:end, 0]))
        at = end
    return prompt, decode


@unittest.skipIf(torch is None, "needs PyTorch")
class Decoder(Folder):
    def test_unrounded(self):
        w = tensors(KIND)
        del w["lm_head.weight"]
        settings = dict(tie_word_embeddings=True)
        scores, _ = forward(SETTINGS | settings, w, TOKENS)
        original = read_model(write_original(self.folder, KIND, w, **settings), 128)
        c = replace(original.config, prefill_input="tokens")
        form = forms.choose(c, KIND, 8)[0]
        form["prompt"]["end"] = "logits"
        graph = Model(Source(write_graph(c, form, (16, 4))))
        for chunks in ([1] * 25, [16, 4] + [1] * 5):
            errors = [_gap(scores[i], y) for i, y in execute(graph, arrays(original, 0), chunks)]
            print("Spark float", chunks[0], max(errors), flush=True)
            self.assertLess(max(errors), 1e-4)

    def test_files(self):
        w = tensors(KIND)
        del w["lm_head.weight"]
        settings = dict(tie_word_embeddings=True, sliding_window=512)
        write_original(self.folder, KIND, w, **settings)
        original = read_model(self.folder, 768)
        self.assertIs(original.weights["embed"], original.weights["head"])
        for bits in (4, 8):
            with self.subTest(bits=bits):
                path = self.folder / f"spark{bits}.litertlm"
                code, told = run_model(self.folder, path, "--bits", bits, "--threads", 1, "--context", 768,
                                       "--prompt-lengths", "256,16", "--path", "webgpu", "--runtime", "0.21.0")
                self.assertEqual(code, 0, told)
                self.assertIn("every byte as computed", told)
                file = File(path)
                check = compare_with_original(file, self.folder, 1)
                self.assertTrue(check.passed, check.sentence)
                lines = dict(run_lines("fast.check_model", path, self.folder, 768, 1))
                self.assertEqual({name for name, line in lines.items() if line.passed}, {"kernels", "logits", "control", "limits"}, lines)
                data = rounded(file, w)
                # The file can round the two uses of a tied table to different precisions.
                stored = dict(SETTINGS, sliding_window=512, tie_word_embeddings=False)
                for chunks in ([1] * 9, [256, 256, 1, 16] + [1] * 5):
                    prompt, decode = compare(file, data, stored, chunks)
                    print("Spark", bits, chunks[0], prompt, decode, lines["logits"].details["largest_difference"], flush=True)
                    self.assertLess(max(prompt, decode), 1e-4)
