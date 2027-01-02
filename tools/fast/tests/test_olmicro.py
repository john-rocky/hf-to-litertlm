"""Olmicro: the published settings and weights of five sizes, the author's equations at every position, and faults that have to be seen."""
import json
import struct
import sys
from argparse import ArgumentParser
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fast import check_olmicro, decoder, delta_block, graph, mamba_step, model, olmicro, padded, read_hf, recurrent, sixteen
from fast.check_agreement import next_scores
from fast.check_file import File, TYPE
from fast.check_model import AgainstTheOriginal, Numbers as FileNumbers
from fast.check_rounding import compare_with_original
from fast.container import Container, Source
from fast.errors import Differs, Refused, Unusable
from fast.flow import Flow
from fast.old_graph import Model
from fast.prove_new import ExpertWeights, prove_graph
from fast.record import Config
from fast.simulate import run
from tests import olmicro_plain as plain, router_files
from tests.test_expert_checks import byte_tokenizer
from tests.test_look_notes import cli
from tests.test_original import Folder

PUBLISHED = json.loads(Path(__file__).with_name("olmicro.json").read_text())
# The table in the README of the models. All have heads of 128 numbers and room for 65,536 tokens.
SIZES = {  # layers, hidden size, query heads, key-value heads, feed-forward size, millions of parameters
    "275M": (10, 640, 8, 8, 5120, 275.5), "450M": (15, 768, 8, 8, 6144, 454.2), "810M": (15, 1024, 16, 8, 8192, 810.4),
    "1.4B": (20, 1280, 16, 8, 10240, 1420), "2.7B": (30, 1536, 16, 8, 12288, 2690),
}
SHARED = dict(num_key_value_heads=1, linear_num_key_heads=1)  # two heads of q for each head of k and v, in both kinds of layers
TOKENS = np.random.default_rng(7).integers(3, 259, 40).tolist()


def size(name):
    """config.json of one size."""
    layers, hidden, heads, keys, ffn, _ = SIZES[name]
    return PUBLISHED["config"] | dict(
        num_hidden_layers=layers, hidden_size=hidden, num_attention_heads=heads, num_key_value_heads=keys, intermediate_size=ffn, embed_scale=hidden**.5,
        linear_num_key_heads=heads, linear_num_value_heads=heads, layer_types=(["linear_attention"] * 4 + ["full_attention"]) * (layers // 5),
    )


def empty(folder, settings, shapes):
    """A checkpoint with these names and shapes. Its numbers are zeros that take no room on the disk."""
    (folder / "config.json").write_text(json.dumps(settings))
    head, at = {}, 0
    for name, shape in shapes.items():
        end = at + 2 * int(np.prod(shape))
        head[name], at = dict(dtype="BF16", shape=list(shape), data_offsets=[at, end]), end
    text = json.dumps(head).encode()
    with open(folder / "model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text)
        f.truncate(f.tell() + at)


class Small(Folder):
    def original(self, branches=1., **changes):
        self.settings = plain.SETTINGS | changes
        self.weights = plain.checkpoint(self.settings, branches=branches)
        return self.save()

    def save(self, drop=(), **changes):
        router_files.checkpoint(self.folder, self.settings, {k: v for k, v in (self.weights | changes).items() if k not in drop})
        return read_hf.read_model(self.folder, 256)


class Published(Folder):
    def test_five_sizes(self):
        self.assertEqual(size("275M"), PUBLISHED["config"])
        self.assertEqual(plain.shapes(size("275M")), {k: tuple(v) for k, v in PUBLISHED["weights"].items()})
        for name, (layers, hidden, heads, keys, ffn, millions) in SIZES.items():
            with self.subTest(size=name):
                settings = size(name)
                shapes = plain.shapes(settings)
                count = sum(int(np.prod(x)) for x in shapes.values()) / 1e6
                self.assertLess(abs(count / millions - 1), .005)
                empty(self.folder, settings, shapes)
                c = read_hf.read_model(self.folder).config
                self.assertEqual((c.layers, c.hidden, c.heads, c.kv_heads, c.ffn, c.head_dim), (layers, hidden, heads, keys, ffn, 128))
                self.assertEqual((c.linear_keys, c.linear_heads, c.linear_value, c.beta_scale), (heads, heads, 256, 2.))
                self.assertEqual(c.unrotated, tuple(range(4, layers, 5)))
                self.assertEqual(c.unrotated, tuple(i for i in range(layers) if i not in c.conv_layers))
                self.assertEqual(Config.from_dict(json.loads(json.dumps(c.as_dict()))), c)

    def read(self, **changes):
        settings = {k: v for k, v in (PUBLISHED["config"] | changes).items() if v != "absent"}
        (self.folder / "config.json").write_text(json.dumps(settings))
        return read_hf.read_settings(self.folder)[2]

    def test_defaults_of_the_author(self):
        whole = self.read()
        optional = [k for k in PUBLISHED["config"] if k in olmicro.DEFAULTS and k != "max_position_embeddings"]
        self.assertEqual(self.read(**dict.fromkeys(optional, "absent")), whole)
        self.assertEqual(self.read(linear_num_key_heads=None, linear_num_value_heads=None, linear_value_head_dim=None, layer_types=None, embed_scale=None), whole)
        self.assertEqual(self.read(num_hidden_layers=3, layer_types=None).unrotated, (2,))  # the last one where no fifth layer is there
        self.assertEqual(self.read(linear_allow_neg_eigval=False).beta_scale, 1.)
        self.assertEqual(self.read(use_attention_gate=False).channel_gates, False)
        # Nothing reads the rotation, and these settings are for the first step of a training.
        self.assertEqual(self.read(rope_parameters=dict(rope_theta=5e5, rope_type="default"), linear_a_log_max=8., linear_dt_min=.01), whole)

    def test_refused_settings(self):
        for key, value in dict(
            another_switch=True, hidden_act="gelu", attention_bias=True, use_head_qk_norm=False, linear_conv_kernel_dim=3,
            linear_key_head_dim=64, linear_value_head_dim=96, linear_allow_neg_eigval=2, embed_scale=0, embed_scale_="x", embedding_norm_eps=-1e-6,
            layer_types=["full_attention"] * 10, linear_num_key_heads=3, num_hidden_layers=9, rope_parameters=[1], use_attention_gate="yes",
            auto_map={"AutoModelForCausalLM": "mine.Mine"}, architectures=["OlmicroForSequenceClassification"],
        ).items():
            with self.subTest(key=key, value=value), self.assertRaises(Refused) as seen:
                self.read(**{key.rstrip("_"): value})
            self.assertLess(len(str(seen.exception)), 400)

    def test_schedule_and_window(self):
        kinds = PUBLISHED["config"]["layer_types"]
        for wrong in ([], kinds[:-1], kinds + kinds[:1], kinds[:-1] + [[]]):
            with self.subTest(schedule=wrong), self.assertRaisesRegex(Refused, "layer_types"):
                self.read(layer_types=wrong)
        whole = self.read()
        self.assertEqual(self.read(sliding_window=32), whole)
        self.assertEqual(self.read(sliding_window=32, use_sliding_window=True, max_window_layers=1), whole)


class Numbers(Small):
    def test_every_position(self):
        """The plain decoder, and the operators of the new graph with the numbers of the checkpoint, in prompts and alone."""
        for changes in ({}, SHARED, dict(linear_allow_neg_eigval=False, use_attention_gate=False, embed_scale=3.)):
            with self.subTest(changes=changes):
                original = self.original(**changes)
                expected = plain.scores(self.settings, self.weights, TOKENS)
                near = dict(rtol=0, atol=3e-5 * np.abs(expected).max())
                np.testing.assert_allclose(next_scores(original, TOKENS, 1), expected, **near)
                with patch.object(router_files, "TOKENS", np.array(TOKENS)):
                    calls = router_files.float_graph(original)
                    for lengths in ([16, 20, 1, 0, 0, 0], [4, 1, 20, 0, 0]):
                        for i, row in calls(lengths).items():
                            np.testing.assert_allclose(row, expected[i], **near)

    def test_another_reading_gives_other_scores(self):
        """Each number that the author's code alone names is seen in the comparison above."""
        self.original()
        right = plain.scores(self.settings, self.weights, TOKENS)
        for change in (dict(beta=1.), dict(read_eps=1e-6), dict(unit_eps=1e-5)):
            self.assertGreater(np.abs(plain.scores(self.settings, self.weights, TOKENS, **change) - right).max(), 1e-4 * np.abs(right).max(), change)
        for name in ("embed_scale", "embedding_norm_eps"):
            other = self.settings | {name: self.settings[name] * (1.01 if name == "embed_scale" else 1e4)}
            shift = np.abs(plain.scores(other, self.weights, TOKENS) - right).max()
            self.assertGreater(shift, 0, name)

    def test_weights_of_the_checkpoint(self):
        self.original()
        for name in ("model.embed_norm.weight", "model.layers.0.linear_attn.k_conv1d.weight", "model.layers.5.linear_attn.A_log", "model.layers.4.self_attn.attn_gate.weight"):
            self.assertRaisesRegex(Refused, name.replace(".", r"\."), self.save, drop=(name,))
        extra = np.zeros((2, 2), "f4")
        self.assertRaises(Refused, self.save, **{"model.layers.0.linear_attn.conv1d.weight": extra})
        self.save(**{"mtp.norm.weight": extra})  # the author's code leaves these out


class Faults(Small):
    def check(self, written=None, **options):
        c = self.model.config
        sizes = {k: w.shape for k, w in (self.model.weights | self.model.vectors).items()}
        return prove_graph(decoder.write_graph(written or c, "max", (16, 4), **options), c, ExpertWeights(sizes, {}))

    def test_faults_in_the_graph(self):
        self.model = self.original(num_hidden_layers=3, layer_types=["linear_attention", "linear_attention", "full_attention"], **SHARED)
        c = self.model.config
        self.check()
        for bad in (dict(beta_scale=1.), dict(channel_gates=False), dict(qk_norm="none"), dict(unrotated=())):
            with self.subTest(config=bad), self.assertRaises((Refused, Differs)):
                self.check(replace(c, **bad))
        heads, softplus, norm, scan = olmicro.heads, olmicro.softplus, olmicro.rms_norm, olmicro.update

        def other_epsilon(g, x, gain, c, *, epsilon=None):
            return norm(g, x, gain, c, epsilon=1e-6 if epsilon == c.read_eps else epsilon)

        def other_unit(g, x, gain, c, *, epsilon=None):
            return norm(g, x, gain, c, epsilon=c.unit_eps if epsilon == c.unit_eps / 128 else epsilon)

        wrong = dict(
            q_for_k=("heads", lambda *a: (lambda q, k, v: [k, q, v])(*heads(*a))),
            no_softplus=("softplus", lambda g, a: g.each(olmicro.OP.RELU, a)),
            half_a_softplus=("softplus", lambda g, a: g.multiply(softplus(g, a), g.number(.5))),
            epsilon_of_the_read=("rms_norm", other_epsilon), epsilon_of_the_units=("rms_norm", other_unit),
            decay_for_take=("update", lambda g, c, q, k, v, take, decay, old: scan(g, c, q, k, v, decay, take, old)),
            lost_correction=("update", lambda g, c, q, k, v, take, decay, old: scan(g, c, q, k, v, g.multiply(take, g.number(.999)), decay, old)),
        )
        for name, (part, change) in wrong.items():
            with self.subTest(fault=name), patch.object(olmicro, part, change), self.assertRaises((Refused, Differs)):
                self.check()
        update = delta_block.update
        with self.subTest(fault="old state"), self.assertRaises((Refused, Differs)), patch.object(
                delta_block, "update", lambda g, q, k, v, take, decay, old: (update(g, q, k, v, take, decay, old)[0], g.add(old, g.number(0)))):
            self.check()

    def test_the_operators(self):
        """The states go through the same operators as those of Qwen 3.5, and no weight or setting stands where a kernel does not read it."""
        self.model = self.original()
        written = Model(Source(decoder.write_graph(self.model.config, "max", (16, 4))))
        for name in written.signature_names:
            call = written.signature(name)
            self.assertTrue(mamba_step.small_steps(self.model.config, call.graph))
            flow = Flow(call)
            self.assertEqual(len(list(recurrent.softplus(flow, flow.steps))), len(self.model.config.conv_layers))
            kinds = [o.kind for o in call.graph.operators]
            self.assertEqual((kinds.count("odml.short_conv_step"), kinds.count("gated_delta_update"), kinds.count("odml.gated_delta_block")), (8, 8, 0))
            self.assertIn("input_pos", written.signature(name).inputs)

    def test_16_bits(self):
        """Check the padded proof under rounding even though the file asks for 32 bits."""
        self.model = self.original()
        self.assertEqual(len(self.model.config.conv_layers) + len(self.model.config.unrotated), 10)
        self.assertEqual(self.model.config.activation_note, "fp32")
        self.assertEqual(np.float16(self.model.config.epsilon_of("unit_q")), 0)
        ran = []
        follow = padded._follow

        def watched(*args, **more):
            result = follow(*args, **more)
            if args[8]:
                ran.append((args[7], result))
            return result

        with patch.object(padded, "_follow", watched):
            self.check()
        self.assertTrue(ran)
        for limit, apart in ran:
            self.assertEqual(limit, .1)
            self.assertLess(np.max(apart), limit)

    def test_small_steps(self):
        """The projection can take a step far outside the range of the initial bias."""
        for half in (False, True):
            x, step, decay, keep = sweep(half)
            want = np.logaddexp(0, x)
            # A backend can flush a subnormal intermediate to zero. Bound the absolute loss there.
            tail = x < (-9 if half else -30)
            self.assertLess(np.max(abs(step[tail] - want[tail])), 2e-7 if half else 4e-19)
            use = ~tail & (x <= 100)
            for value, exact in ((step, want), (decay, -16 * want)):
                self.assertLess(np.max(abs(value[use] / exact[use] - 1)), .004 if half else 2e-6)
            self.assertLess(np.max(abs(keep - np.exp(-16 * want))), .002 if half else 1e-6)
            self.assertEqual(step[x == -20].item() == 0, half)
            self.assertEqual(np.isinf(decay[x == 4096]).item(), half)


def sweep(half):
    """Run the serialized operators at the upper initial rate. Compare at the exact input of each precision."""
    from ai_edge_litert.interpreter import Interpreter

    x = np.unique(np.r_[np.linspace(-104, 100, 204001), 4096, 65504].astype("f2" if half else "f4"))
    file = graph.Model()
    g = file.graph("step")
    a = g.tensor([len(x)])
    step = olmicro.softplus(g, a)
    decay = g.multiply(step, g.number(-16))
    file.signature(g, {"a": a}, {"step": step, "decay": decay, "keep": g.each(graph.OP.EXP, decay)})
    data = file.serialize()
    if half:
        sub = Model(Source(data)).signature("step").graph
        with np.errstate(over="ignore"):
            values = run(sub, [x.astype("f8")], lambda t: t.values().astype("f2").astype("f8"), half_width=True)
    else:
        result = Interpreter(model_content=data, num_threads=1).get_signature_runner("step")(a=x)
        values = [result[name].astype("f8") for name in ("step", "decay", "keep")]
    return x.astype("f8"), *values


class Files(Small):
    def write(self, name, *words, forms=("--path", "cpu")):
        byte_tokenizer(self.folder / "tokenizer.json")
        (self.folder / "chat_template.jinja").unlink(missing_ok=True)
        (self.folder / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|end|>"}))
        parser = ArgumentParser()
        model.add_model_command(parser.add_subparsers())
        path = self.folder / name
        args = parser.parse_args(["model", str(self.folder), str(path), "--threads", "1", "--context", "256", "--no-gpu", *forms, *words])
        with redirect_stdout(StringIO()) as log:
            code = args.run(args)
        return path, code, log.getvalue()

    def test_tied_table(self):
        self.original(branches=.2, num_hidden_layers=2, layer_types=[olmicro.LINEAR, olmicro.FULL])
        self.settings["tie_word_embeddings"] = True
        with self.assertRaisesRegex(Refused, "different"):
            self.save()
        del self.weights["lm_head.weight"]
        original = self.save()
        table = self.weights["model.embed_tokens.weight"]
        np.testing.assert_array_equal(original.weights["head"].rows(0, len(table)), table)
        want = plain.scores(self.settings, self.weights | {"lm_head.weight": table}, TOKENS)
        np.testing.assert_allclose(next_scores(original, TOKENS, 1), want, rtol=0, atol=3e-5 * np.abs(want).max())
        path, code, told = self.write("tied.litertlm", "--bits", "4", "--table", "4", "--output-bits", "8",
                                      "--template", "plain", "--prompt-lengths", "4,1", "--no-test")
        self.assertEqual(code, 0, told)
        result = compare_with_original(File(path), self.folder, 1)
        self.assertTrue(result.passed, result.sentence)
        self.assertIn("state shapes match the checkpoint", result.sentence)
        self.assertFalse(result.details["table_shared"])
        self.save(**{"lm_head.weight": table})
        self.assertTrue(compare_with_original(File(path), self.folder, 1).passed)
        with self.assertRaises(Refused):
            self.save(**{"lm_head.weight": table[::-1].copy()})
        self.assertFalse(compare_with_original(File(path), self.folder, 1).passed)

    def test_int8_attention_and_float_states(self):
        from fast import text_inputs

        original = self.original(branches=.2, num_hidden_layers=2, layer_types=[olmicro.LINEAR, olmicro.FULL])
        with patch.multiple(text_inputs, LONG=32, PIECES=8, FEWEST=4), patch("fast.model_rounding.tokens_of", return_value=[TOKENS] * 6):
            path, code, told = self.write("cache.litertlm", "--bits", "8", "--template", "plain", "--kv-cache", "int8", "--no-test")
        self.assertEqual(code, 0, told)
        file = File(path)
        line = compare_with_original(file, self.folder, 1)
        self.assertTrue(line.passed, line.sentence)
        graph = file.decoder
        for side, port, wrong in ((0, "kv_cache_k_1", TYPE.FLOAT32), (1, "kv_cache_v_1", TYPE.FLOAT32),
                                  (0, "kv_cache_c_0", TYPE.INT8), (1, "kv_cache_r_0", TYPE.INT8)):
            tensor = graph.subgraph("decode").tensors[graph.ports("decode")[side][port]]
            with self.subTest(port=port), patch.object(tensor, "type", wrong), self.assertRaisesRegex(Refused, port):
                check_olmicro.states(graph, original.config)

    def test_finished_file(self):
        original = self.original(branches=.2, num_hidden_layers=2, layer_types=[olmicro.LINEAR, olmicro.FULL])
        path, code, told = self.write("check.litertlm", "--bits", "8", "--template", "plain", "--prompt-lengths", "4,1", "--no-test")
        self.assertEqual(code, 0, told)
        with self.subTest("precision"):
            file = File(path)
            self.assertEqual(file.activation_note, "fp32")
            self.assertRegex(told, "32-bit.*norm.*decay")
            self.assertTrue(FileNumbers(file, original, None, []).by_series)
            line = sixteen.check(Container(path), 1, pieces={"short": TOKENS[:4]})
            self.assertEqual(line.details["recommended"], "fp32", line.sentence)
        for args in (["look", str(path)], ["file", str(path), str(self.folder / "other.litertlm")]):
            with self.subTest(command=args[0]), patch.object(sys, "argv", ["fast.py", *args]), redirect_stdout(StringIO()) as out, redirect_stderr(out):
                cli.main()
                self.assertRegex(out.getvalue(), "Olmicro.*original checkpoint")
                self.assertNotIn("0.out_norm", out.getvalue())
        for change in (dict(linear_heads=4), dict(linear_keys=1), dict(kv_heads=1)):
            other = replace(original, config=replace(original.config, **change))
            with self.subTest(change=change), self.assertRaisesRegex(Refused, "state.*checkpoint"):
                AgainstTheOriginal(File(path), other, 1)
        for side, port in enumerate(("kv_cache_c_0", "kv_cache_r_0")):
            file = File(path)
            graph = file.decoder
            index = graph.ports("prefill_4")[side][port]
            graph.subgraph("prefill_4").tensors[index].shape = [1, 1, 1]
            line = compare_with_original(file, self.folder, 1)
            self.assertFalse(line.passed)
            self.assertRegex(line.sentence, f"state {port}.*checkpoint")
        with self.assertRaisesRegex(Refused, "lm_head.weight"):
            self.save(drop=("lm_head.weight",))
        line = compare_with_original(File(path), self.folder, 1)
        self.assertFalse(line.passed)
        self.assertIn("lm_head.weight", line.sentence)

    def test_the_command(self):
        self.original(branches=.2)
        self.assertRaisesRegex(Refused, "--template plain", self.write, "none.litertlm", "--bits", "8")
        path, code, told = self.write("eight.litertlm", "--bits", "8", "--template", "plain")
        self.assertEqual(code, 0, told)
        for name in ("weights", "kernels", "logits", "control", "limits", "prompts", "agreement", "answers"):
            self.assertRegex(told, rf"(?m)^{name} +ok")
        line = sixteen.check(Container(path), 1)
        self.assertTrue(line.passed, line.sentence)
        self.faults_in_the_checkpoint(path)

    def faults_in_the_checkpoint(self, path):
        """The file stays, and the checkpoint that it is compared with changes in one place."""
        def same():
            return compare_with_original(File(path), self.folder, 1)

        self.assertTrue(same().passed)
        p = "model.layers.1."
        flipped = lambda name: {name: self.weights[name][::-1].copy()}
        swap = lambda a, b: {a: self.weights[b], b: self.weights[a]}
        for changes in (
            flipped("model.embed_norm.weight"), flipped(p + "linear_attn.A_log"), flipped(p + "linear_attn.dt_bias"), flipped(p + "linear_attn.o_norm.weight"),
            flipped(p + "linear_attn.v_proj.weight"), {p + "linear_attn.q_conv1d.weight": self.weights[p + "linear_attn.q_conv1d.weight"][..., ::-1].copy()},
            swap(p + "linear_attn.q_conv1d.weight", p + "linear_attn.k_conv1d.weight"), swap(p + "linear_attn.a_proj.weight", p + "linear_attn.b_proj.weight"),
            swap(p + "linear_attn.v_proj.weight", p + "linear_attn.g_proj.weight"), swap(p + "ffn_layernorm.weight", p + "post_feedforward_layernorm.weight"),
            swap(p + "post_attention_layernorm.weight", p + "input_layernorm.weight"), swap("model.layers.4.self_attn.attn_gate.weight", "model.layers.4.self_attn.q_proj.weight"),
        ):
            with self.subTest(changed=list(changes)):
                self.save(**changes)
                self.assertFalse(same().passed)
        self.save(drop=())
        (self.folder / "config.json").write_text(json.dumps(self.settings | dict(embedding_norm_eps=1.)))
        self.assertFalse(same().passed)
        self.save()
        self.assertTrue(same().passed)

    def test_four_bits_and_shared_heads(self):
        self.original(branches=.2, **SHARED)
        path, code, told = self.write("four.litertlm", "--bits", "4", "--template", "plain", forms=())
        self.assertEqual(code, 0, told)
        self.assertRegex(told, r"(?m)^agreement +ok")
        self.assertTrue(compare_with_original(File(path), self.folder, 1).passed)

    def test_rounding_by_a_text(self):
        self.original(branches=.2)
        pieces = np.random.default_rng(16).integers(3, 259, (8, 64))
        pieces[:, 0] = 1
        with patch.object(model, "text_pieces", return_value=pieces.tolist()):
            path, code, told = self.write("text.litertlm", "--bits", "4", "--template", "plain", "--rounding", "text")
        self.assertEqual(code, 0, told)

    def test_what_does_not_fit(self):
        self.original()
        for words, reason in ((["--form", "linear_attention.block"], "at most 128 numbers"), (["--runtime", "0.20.0"], "0.21.0 or later"),
                              (["--spread", "--rounding", "text"], "a norm behind")):
            with self.subTest(words=words), self.assertRaisesRegex((Refused, Unusable), reason):
                self.write("no.litertlm", "--bits", "4", "--template", "plain", *words)
            self.assertFalse((self.folder / "no.litertlm").exists())

    def test_the_table_is_computed_twice(self):
        original = self.original(embed_scale=5., embedding_norm_eps=.01)
        found = {}
        found[None, "table"], found[None, check_olmicro.TABLE_NORM] = (self.tensor(f"model.{x}.weight") for x in ("embed_tokens", "embed_norm"))
        gain = found[None, check_olmicro.TABLE_NORM].floats(0, 64).ravel().astype("f8")
        table = check_olmicro.Table(found[None, "table"], 5., .01, gain)
        x = self.weights["model.embed_tokens.weight"].astype("f8") * 5
        want = x / np.sqrt((x * x).mean(1, keepdims=True) + .01) * self.weights["model.embed_norm.weight"]
        np.testing.assert_allclose(table.floats(3, 200), want[3:200], rtol=2e-7)
        np.testing.assert_allclose(original.weights["embed"].rows(3, 197), want[3:200], rtol=2e-7)

    def tensor(self, name):
        from fast.check_sources import Tensor

        x = self.weights[name]
        return Tensor(x, "F32", x.shape, 1.)
