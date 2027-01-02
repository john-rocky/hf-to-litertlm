"""Check the published headers, the two bias conventions and the graphs that read the split rows."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from fast import check_checkpoint, check_rounding, read_hf, read_lm
from fast.check_file import File
from fast.check_model import AgainstTheOriginal
from fast.errors import Refused, Unusable
from fast.find_model import Source
from fast.given import Open, place_holder
from fast.hf_config import to_config
from tests import makers
from tests.test_default_context import settings as small_settings
from tests.internlm_model import checkpoint, logits, read, write
from tests.test_granite import execute, stored
from tests.test_internvl_pictures import settings
from tests.test_original import Folder, run_model
from tests.vision_decoders import sparse


class InternLM(Folder):
    def test_published(self):
        for name in ("intern-2", "intern-25", "intern-3", "intern-vl2", "intern-vl25"):
            with self.subTest(name=name):
                sparse(self.folder, name)
                raw = read(self.folder, "config")
                text = raw.get("llm_config", raw)
                maximum = text["max_position_embeddings"]
                original = read_hf.read_model(self.folder, maximum)
                c = original.config
                source = Source(self.folder, "local")
                source.missing()
                head = read_hf.read_head(source, (c.vocab, c.hidden))
                self.assertEqual(head.name, original.weights["head"].name)
                self.assertEqual((c.cache, c.theta, c.frequencies), (maximum, text["rope_theta"], ()))
                plain = text | dict(rope_scaling=None)
                self.assertEqual(c, to_config(plain if text is raw else raw | dict(llm_config=plain), maximum))
                for asked in (maximum+4, Open(maximum+256)):
                    with self.assertRaisesRegex(Unusable, str(maximum)):
                        read_hf.read_settings(self.folder, asked)
                found, extra, _, _, tied = check_rounding._original(self.folder)
                self.assertFalse(extra or tied)
                self.assertEqual(len(found), len(original.weights) + len(original.vectors))
                for part in "qkv":
                    self.assertEqual(found[0, part].data.shape, original.weights["0."+part].shape)
                if text is not raw:
                    vision = settings(self.folder)
                    tensors = read(makers.folders()[name], "tensors")
                    self.assertEqual(dict(vision.shapes()), {vision.short(k): tuple(shape) for k, (_, shape) in tensors.items()
                                                            if not k.startswith("language_model.")})

    def test_dynamic_bound(self):
        for kind in ("internlm2", "internlm3", "llama", "qwen2", "qwen3"):
            raw = small_settings(kind) | dict(max_position_embeddings=512, rope_scaling=None)
            scaled = raw | dict(rope_scaling=dict(rope_type="dynamic", factor=2.))
            with self.subTest(kind=kind):
                self.assertEqual(to_config(raw, 512), to_config(scaled, 512))
                self.assertEqual(to_config(raw, Open(256)), to_config(scaled, Open(256)))
                with self.assertRaisesRegex(Unusable, "512"):
                    to_config(scaled, 516)
                for asked in (Open(512), Open(768)):
                    with self.assertRaisesRegex(Unusable, "--context open:256"):
                        to_config(scaled, asked)
                for value in (0, False, None, float("nan")):
                    with self.assertRaisesRegex(Refused, "factor"):
                        to_config(raw | dict(rope_scaling=dict(type="dynamic", factor=value)))

    def test_wrapped_experts(self):
        text = small_settings("qwen3_moe") | dict(max_position_embeddings=512, rope_theta=500000.)
        for kind, name, key in (("internvl", "InternVLForConditionalGeneration", "text_config"),
                                ("internvl_chat", "InternVLChatModel", "llm_config")):
            with self.subTest(kind=kind):
                outer = dict(model_type=kind, architectures=[name])
                scaled = outer | {key: text | dict(rope_scaling=dict(type="dynamic", factor=2.))}
                for asked in (512, Open(256)):
                    expected = to_config(text, asked)
                    self.assertEqual(to_config(scaled, asked), expected)
                    self.assertEqual(check_checkpoint.dimensions(scaled, expected.cache), expected)
                for asked in (Open(512), Open(768)):
                    with self.assertRaisesRegex(Unusable, "--context open:256"):
                        to_config(scaled, asked)
                with self.assertRaisesRegex(Refused, "512"):
                    check_checkpoint.dimensions(scaled, place_holder(512))
                scaled[key]["rope_scaling"]["factor"] = False
                with self.assertRaisesRegex(Refused, "factor"):
                    to_config(scaled)

    def test_norm_and_positions(self):
        for name in ("intern-2", "intern-3", "intern-vl2"):
            for key, value in (("rms_norm_eps", 1e-6), ("max_position_embeddings", 2048)):
                with self.subTest(name=name, key=key):
                    raw = read(makers.folders()[name], "config")
                    text = raw.get("llm_config", raw)
                    text[key] = value
                    expected = to_config(raw, 2048)
                    del text[key]
                    self.assertEqual(to_config(raw, 2048), expected)
                    if key == "max_position_embeddings":
                        with self.assertRaisesRegex(Unusable, "2048"):
                            to_config(raw, 2052)
                    text[key] = None
                    with self.assertRaisesRegex(Refused, key):
                        to_config(raw)

    def test_head_width(self):
        for kind in ("internlm2", "internlm3"):
            raw = small_settings(kind) | dict(hidden_size=68, num_attention_heads=8)
            raw.pop("head_dim", None)
            if kind == "internlm3":
                self.assertEqual(to_config(raw), to_config(raw | dict(head_dim=8)))
            else:
                with self.assertRaisesRegex(Refused, "head_dim"):
                    to_config(raw)

    def test_epsilon(self):
        for kind in ("internlm2", "internlm3"):
            for value in (None, False, 0, float("inf"), float("nan")):
                with self.subTest(kind=kind, value=value), self.assertRaisesRegex(Refused, "positive.*rms_norm_eps"):
                    to_config(small_settings(kind) | dict(rms_norm_eps=value))

    def test_settings(self):
        for name in ("intern-2", "intern-3"):
            raw = read(makers.folders()[name], "config")
            changes = dict(bias=1, mlp_bias=True, attention_bias=True, sliding_window=8, layer_types=["attention"],
                           architectures=["Other"], auto_map={"AutoModel": "other.Class"}, other="ignored",
                           hidden_act="gelu", head_dim=13, rope_theta=0, num_key_value_heads=False, qkv_bias=1)
            if name == "intern-2":
                changes.update(head_dim=64, pretraining_tp=2, qkv_bias=True)
            for k, v in changes.items():
                with self.subTest(name=name, key=k), self.assertRaises(Refused):
                    to_config(raw | {k: v})
            rope = dict(type="dynamic", factor=2.)
            for change in (dict(factor=True), dict(factor=.5), dict(factor=float("inf")), dict(type="linear"),
                           dict(rope_type="default"), dict(alpha=4), dict(original_max_position_embeddings=32)):
                with self.subTest(name=name, change=change), self.assertRaises(Refused):
                    to_config(raw | dict(rope_scaling=rope | change))

    def test_bias_settings(self):
        for name in ("intern-2", "intern-3"):
            for bias, qkv in ((True, False), (False, True), (True, True)):
                c, _ = checkpoint(self.folder, name, bias, qkv)
                original = read_hf.read_model(self.folder)
                found = check_rounding._original(self.folder)[0]
                for part, expected in (("q", bias if name == "intern-2" else qkv), ("o", bias),
                                       ("gate", name == "intern-3" and bias)):
                    self.assertEqual("0."+part+"_bias" in original.vectors, expected)
                    self.assertEqual((0, part+" bias") in found, expected)
                for key in ("bias", "qkv_bias") if name == "intern-3" else ("bias",):
                    write(self.folder, "config", c | {key: not c[key]})
                    for reader in (read_hf.read_model, check_rounding._original):
                        with self.subTest(name=name, key=key, reader=reader), self.assertRaises(Refused):
                            reader(self.folder)

    def test_defaults(self):
        for name in ("intern-2", "intern-3"):
            raw = read(makers.folders()[name], "config")
            for key in ("bias", "qkv_bias", "num_key_value_heads"):
                raw.pop(key, None)
            raw.update(num_attention_heads=64, hidden_size=8192)
            c = to_config(raw)
            self.assertEqual((c.o_bias, c.qkv_bias, c.kv_heads), (True, True, 64) if name == "intern-2" else (False, False, 32))
            self.assertEqual(to_config(raw | dict(num_key_value_heads=None)).kv_heads, 64)
            with self.assertRaisesRegex(Refused, "num_key_value_heads"):
                to_config(raw | dict(num_key_value_heads=3))

    def build(self, name, **options):
        c, w = checkpoint(self.folder, name, **options)
        path = self.folder / "result.litertlm"
        status, log = run_model(self.folder, path, "--bits", 8, "--no-gpu", "--context", 256,
                                "--prompt-lengths", "64,8", "--threads", 1)
        self.assertEqual(status, 0, log)
        saved = read_lm.read(path)
        saved.prove()
        self.assertTrue(check_rounding.compare_with_original(File(path), self.folder, 1).passed)
        ids = np.random.default_rng(59).integers(3, 110, 72)
        expected = logits(c, w, ids)
        for length in (64, 8):
            for n in (1, 5, 70):
                with self.subTest(length=length, prompt=n):
                    actual = list(execute(saved.model, ids, n, length))
                    np.testing.assert_allclose(actual, expected[n-1:n+2], atol=2e-6, rtol=2e-6)
        return path, saved, ids, expected[69:72]

    def test_third(self):
        self.build("intern-3", bias=False, qkv=True)

    def test_third_mlp(self):
        self.build("intern-3", bias=True, qkv=False)

    def test_inside(self):
        self.build("intern-vl2", template=False)

    def test_second_and_faults(self):
        path, saved, ids, target = self.build("intern-2")

        def detect(graph, **options):
            actual = list(execute(graph, ids, 70, 8, **options))
            self.assertGreater(np.max(abs(actual - target)), 1e-4)

        for name in ("0.qkv", "0.qkv_bias", "0.o_bias"):
            t = next(t for t in saved.decode.graph.tensors if t.name == name)
            at, size, _ = t.place
            data = bytearray(path.read_bytes())
            rows = np.frombuffer(data, np.uint8, count=size, offset=at)
            if name == "0.qkv":
                # Misread the original as all queries, then all keys, then all values.
                rows[:] = rows.reshape(8, -1)[[0, 1, 4, 6, 2, 3, 5, 7]].ravel()
            else:
                rows.fill(0)
            bad = self.folder / (name+".litertlm")
            bad.write_bytes(data)
            self.assertFalse(check_rounding.compare_with_original(File(bad), self.folder, 1).passed)
            detect(read_lm.read(bad).model)

        graph = saved.model
        detect(graph, shift=1)
        ops = graph.signature("decode").graph.operators
        first, middle = [op.inputs[0] for op in ops if op.kind == "odml.rms_norm"
                         and op.inputs[1].name in ("0.in_norm", "0.post_norm")]
        add = next(op for op in ops if op.kind == "ADD" and middle in op.inputs)
        with patch.object(add, "inputs", [first if t is middle else t for t in add.inputs]):
            detect(graph)
        detect(graph, weights=lambda t: 2*t.values() if t.name == "norm" else stored(t))
        original = read_hf.read_model(self.folder, 256)
        check = AgainstTheOriginal(File(path), original, 1)
        port = check.text.port

        def shifted(question, name):
            x = port(question, name)
            return (x + 1) % 256 if name == "input_pos" else x

        with patch.object(check.text, "port", shifted):
            self.assertFalse(check.run()[0].passed)
        file = File(path)
        sub = file.decoder.subgraph("decode")
        op = next(op for op in sub.operators if op.outputs[0] == add.outputs[0].index)
        op.inputs = np.where(op.inputs == middle.index, first.index, op.inputs)
        self.assertFalse(AgainstTheOriginal(file, original, 1).run()[0].passed)
        wrong = replace(original, config=replace(original.config, q_scale=1.))
        line, _ = AgainstTheOriginal(File(path), wrong, 1).run()
        self.assertFalse(line.passed)
