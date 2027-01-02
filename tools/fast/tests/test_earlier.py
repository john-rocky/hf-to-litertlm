"""Exercise the finished graphs on padded calls and on the next two cache updates."""
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import patch

import numpy as np

import makers
from earlier_plain import CLASSES, checkpoint, library_bias, logits
from test_granite import execute, stored
from test_original import Folder, run_model
from fast import alibi, check_rounding, check_written, forms, plain_decoder, precision, read_hf, read_lm, simulate
from fast.check_file import File
from fast.check_model import AgainstTheOriginal
from fast.errors import Refused, Unusable
from fast.find_model import find_model
from fast.given import Open
from fast.plans import plan_for
from fast.hf_config import to_config
from fast.record import Config


class Earlier(Folder):
    def build(self, kind, **settings):
        raw, w = checkpoint(self.folder, kind, **settings)
        out = self.folder / f"result{len(list(self.folder.glob('*.litertlm')))}.litertlm"
        code, log = run_model(self.folder, out, "--bits", 8, "--context", 256, "--prompt-lengths", "64,8", "--threads", 1)
        self.assertEqual(code, 0, log)
        self.assertIn("--template plain", log)
        check = check_rounding.compare_with_original(File(out), self.folder, 1)
        self.assertTrue(check.passed, check)
        packed = read_lm.read(out)
        packed.prove()
        ids = np.random.default_rng(59).integers(3, 128, 73)
        target = logits(raw, w, ids)
        for length in (64, 8):
            for n in (1, 5, 70):
                actual = list(execute(packed.model, ids, n, length))
                np.testing.assert_allclose(actual, target[n-1:n+2], atol=2e-6, rtol=2e-6)
        return out, packed, ids, target, raw, w

    def damage(self, built, name):
        out, packed, ids, target, _, _ = built
        t = next(t for t in packed.decode.graph.tensors if t.name == name)
        at, size, _ = t.place
        data = bytearray(out.read_bytes())
        rows = np.frombuffer(data, np.uint8, count=size, offset=at).reshape(t.shape[0], -1)
        if name == "position":
            rows[:] = np.roll(rows, 1, axis=0)
        elif name == "0.qkv":
            rows[:] = rows.reshape(3, 4, 16, -1).swapaxes(0, 1).reshape(rows.shape)
        else:
            rows.fill(0)
        path = self.folder / (name + ".litertlm")
        path.write_bytes(data)
        self.assertFalse(check_rounding.compare_with_original(File(path), self.folder, 1).passed)
        if name == "alibi":
            with self.assertRaises(Refused):
                read_lm.read(path).prove()
        wrong = list(execute(read_lm.read(path).model, ids, 70, 8))
        self.assertGreater(np.max(abs(wrong - target[69:72])), 1e-4)

    def wrong_setting(self, built, **change):
        out, _, ids, target, raw, w = built
        original = read_hf.read_model(self.folder, 256)
        other = replace(original, config=replace(original.config, **change))
        line, _ = AgainstTheOriginal(File(out), other, 1).run()
        self.assertFalse(line.passed)
        setting = "scale_attn_weights" if "q_scale" in change else "parallel_attn"
        wrong = logits(raw | {setting: False}, w, ids)
        self.assertGreater(np.max(abs(wrong[69:72] - target[69:72])), 1e-4)

    def test_neo(self):
        built = self.build("gpt_neo")
        self.damage(built, "position")
        self.damage(built, "0.o_bias")

    def test_big(self):
        self.wrong_setting(self.build("gpt_bigcode"), q_scale=1.)
        built = self.build("gpt_bigcode", multi_query=False, scale_attn_weights=False, attention_softmax_in_fp32=False,
                           scale_attention_softmax_in_fp32=False)
        self.damage(built, "0.qkv")

    def test_star(self):
        self.build("starcoder2")
        self.build("starcoder2", use_bias=False)

    def test_falcon(self):
        self.build("falcon")
        for norms in (1, 2):
            built = self.build("falcon", new_decoder_architecture=True, num_ln_in_parallel_attn=norms, num_kv_heads=2, bias=True)
        self.wrong_setting(built, parallel_mlp=False)

    def test_bloom(self):
        built = self.build("bloom")
        self.bias_in_calls(built)
        self.damage(built, "table_norm_bias")
        self.damage(built, "alibi")

    def test_alibi(self):
        self.bias_in_calls(self.build("falcon", alibi=True, rope_theta=None, multi_query=False, bias=True, parallel_attn=False))

    def bias_in_calls(self, built):
        """Read the actual addend on both prompt calls, including the padded one, and ten decode calls."""
        _, packed, ids, _, raw, _ = built
        state, start = {}, 0
        heads = raw["num_attention_heads"]
        width = raw["hidden_size"] // heads if raw["model_type"] == "falcon" else None
        for count in (64, 6, *([1] * 10)):
            size = 1 if count == 1 else 64
            sig = packed.model.signature("decode" if size == 1 else "prefill_64")
            end = start + count
            pos = np.arange(start, start + size)
            mask = (np.arange(256) <= pos[:, None]) & (pos[:, None] < end)
            given = dict(tokens=np.resize(ids, size), input_pos=np.where(pos < end, pos, 0), mask=mask,
                         param_tensor=np.array([start, end, end, 0, 0, 0, 0]))
            ports = {t: name for name, t in sig.inputs.items()}
            inputs = [(given | state).get(ports[t], np.zeros(t.shape)).reshape(t.shape) for t in sig.graph.inputs]
            expected = library_bias(heads, (np.arange(256) < end).astype(int), width)

            def check(op, product, bias):
                shown = np.where(mask, np.broadcast_to(bias, product.shape), 0)
                np.testing.assert_allclose(shown[0], np.where(mask, expected, 0), rtol=2e-7)
                return product + bias

            adds = {op: check for op in sig.graph.operators if op.kind == "ADD" and op.inputs[1].name == "alibi"}
            self.assertEqual(len(adds), 2 if size == 1 else 1)
            outputs = simulate.run(sig.graph, inputs, stored, overrides=adds)
            results = dict(zip(sig.graph.outputs, outputs, strict=True))
            state = {name: results[t] for name, t in sig.outputs.items()}
            start = end
        self.assertEqual(start, 80)

    def test_grouped_bias(self):
        _, _, ids, target, _, _ = self.build("falcon", new_decoder_architecture=True, num_kv_heads=2,
                                              bias=False, alibi=True, rope_theta=None, tie_word_embeddings=True)
        path = self.folder / "config.json"
        raw = json.loads(path.read_text())
        del raw["tie_word_embeddings"]
        path.write_text(json.dumps(raw))
        original = read_hf.read_model(self.folder, 256)
        self.assertIs(original.weights["embed"], original.weights["head"])
        self.assertTrue(check_rounding._original(self.folder)[-1])
        with ThreadPoolExecutor(1) as pool:
            batch = plain_decoder.Batch(plain_decoder.Decoder(original, pool), 2, len(ids))
            start = 0
            for end in (1, 5, 37, 69, 70, 71):
                scores = batch.step([0, 1], start, [ids[start:end], ids[start:end]], [0, 1])
                np.testing.assert_allclose(scores, target[[end-1, end-1]], atol=2e-6, rtol=2e-6)
                start = end

    def test_alibi_precision(self):
        for kind, settings in (("bloom", {}), ("falcon", dict(alibi=True, rope_theta=10000.))):
            raw, _ = checkpoint(self.folder, kind, **settings)
            c = to_config(raw, 256)
            with self.subTest(kind=kind):
                self.assertEqual(c.activation_note, "fp32")
                self.assertEqual(Config.from_dict(c.as_dict()), c)
            for form in precision.NOTES:
                with self.subTest(kind=kind, form=form), self.assertRaisesRegex(forms.LedgerError, "ALiBi"):
                    forms.choose(c, kind, 8, switches=[form])
            out = self.folder / (kind + ".litertlm")
            code, log = run_model(self.folder, out, "--bits", 8, "--context", 256, "--prompt-lengths", 8, "--threads", 1, "--why")
            self.assertEqual(code, 0, log)
            self.assertIn("ALiBi requests 32-bit activations", log)
            with self.subTest(kind=kind, header=True):
                self.assertEqual(File(out).activation_note, "fp32")
                self.assertEqual(read_lm.read(out).config.activation_note, "fp32")
            for form in precision.NOTES:
                with self.subTest(kind=kind, edit=form), self.assertRaisesRegex(Refused, "ALiBi"):
                    plan_for(out, [form], in_place=True, threads=1)
                with self.subTest(kind=kind, rewrite=form), self.assertRaisesRegex(Unusable, "ALiBi"):
                    plan_for(out, [form], threads=1)

    def test_stored_alibi(self):
        for kind in ("bloom", "falcon"):
            settings = dict(alibi=True, rope_theta=None) if kind == "falcon" else {}
            out, packed, *_ = self.build(kind, **settings)
            t = next(t for t in packed.decode.graph.tensors if t.name == "alibi")
            at, size, _ = t.place
            self.assertTrue(check_written.compare(out, packed.matrices)["same"])
            for fault in ("zero", "shift", "swap"):
                data = bytearray(out.read_bytes())
                table = np.frombuffer(data, "<f4", count=size // 4, offset=at).reshape(-1, 256)
                if fault == "zero":
                    table.fill(0)
                elif fault == "shift":
                    table += 1
                else:
                    table[[0, 1]] = table[[1, 0]]
                path = self.folder / f"{kind}-{fault}.litertlm"
                path.write_bytes(data)
                with patch.object(alibi, "rows", return_value=table):
                    with self.subTest(kind=kind, fault=fault, check="writer"):
                        result = check_written.compare(path, packed.matrices)
                        self.assertFalse(result["same"])
                        self.assertIn("ALiBi", result["after"]["why"])
                    with self.subTest(kind=kind, fault=fault, check="weights"):
                        line = check_rounding.compare_with_original(File(path), self.folder, 1)
                        self.assertFalse(line.passed)
                        self.assertIn("ALiBi", line.sentence)
                    with self.subTest(kind=kind, fault=fault, check="proof"), self.assertRaises(Refused):
                        read_lm.read(path).prove()

    def test_bloom_settings(self):
        raw = json.loads((makers.folders()["earlier-bloom"] / "config.json").read_text())
        self.assertEqual(to_config(raw), to_config(raw | dict(pretraining_tp=2, slow_but_exact=False)))
        self.assertEqual(to_config(raw), to_config(raw | dict(slow_but_exact=True)))
        for change, message in ((dict(pretraining_tp=2, slow_but_exact=True), "pretraining_tp.*slow_but_exact"),
                                (dict(slow_but_exact=1), "slow_but_exact"), (dict(pretraining_tp=True), "pretraining_tp"),
                                (dict(apply_residual_connection_post_layernorm=True), "set to false"),
                                (dict(n_inner=128), "set to null")):
            with self.subTest(change=change), self.assertRaisesRegex(Refused, message):
                to_config(raw | change)

    def test_bloom_head(self):
        from test_original import write_original

        raw, w = checkpoint(self.folder, "bloom")
        write_original(self.folder, "llama", {"transformer." + name: x for name, x in w.items()})
        (self.folder / "config.json").write_text(json.dumps(raw))
        table = w["word_embeddings.weight"]
        head = read_hf.read_head(find_model(self.folder, head=True), table.shape)
        np.testing.assert_array_equal(head.rows(0, len(table)), table)

    def test_serial_falcon(self):
        raw = json.loads((makers.folders()["earlier-falcon-2"] / "config.json").read_text())
        subset = {key: raw["auto_map"][key] for key in ("AutoConfig", "AutoModelForCausalLM")}
        for change in (dict(auto_map=subset), dict(num_ln_in_parallel_attn=2), dict(rope_theta=10000.),
                       dict(rope_parameters=dict(rope_type="default", rope_theta=10000.)), dict(rope_scaling=dict(type="default"))):
            with self.subTest(change=change):
                self.assertEqual(to_config(raw), to_config(raw | change))
        for change in (dict(auto_map=subset | dict(AutoModel="other")), dict(auto_map=subset | dict(extra="other")),
                       dict(parallel_attn=True, num_ln_in_parallel_attn=2), dict(new_decoder_architecture=True),
                       dict(rope_parameters=dict(rope_type="linear", factor=2)), dict(rope_theta=-1)):
            with self.subTest(change=change), self.assertRaises(Refused):
                to_config(raw | change)

    def test_fixed_alibi(self):
        for key in ("earlier-falcon-2", "earlier-bloom"):
            raw = json.loads((makers.folders()[key] / "config.json").read_text())
            for context in (Open(), Open(4096)):
                with self.subTest(key=key, context=context), self.assertRaisesRegex(Refused, r"^Use a fixed --context [^.]+\.$"):
                    to_config(raw, context)

    def test_unrotated_width(self):
        from fast.decoder import write_graph

        _, packed, *_ = self.build("bloom", num_attention_heads=8)
        c = packed.config
        self.assertEqual(c.head_dim, 12)
        with self.assertRaisesRegex(ValueError, "groups of eight"):
            write_graph(replace(c, alibi="", unrotated=(0,)), "plain", (8,))

    def test_graph_forms(self):
        from fast.decoder import write_graph
        from fast.prove import Weights
        from fast.prove_new import prove_graph

        for kind in CLASSES:
            raw, _ = checkpoint(self.folder, kind)
            c = to_config(raw, 256)
            shapes = {k: (1, *s) if len(s) == 1 else s for k, s in read_hf.shapes(c).items()}
            for form in ("plain", "products", "max"):
                with self.subTest(kind=kind, form=form):
                    graph = write_graph(c, dict(form=form, prompt=dict(end="logits")), (8, 4, 1))
                    prove_graph(graph, c, Weights(shapes))

    def test_settings(self):
        wrong = dict(gpt_neo=dict(window_size=0, attention_types=[[["full"], 24]], attention_layers=["local"], num_heads=0),
                     gpt_bigcode=dict(multi_query=1, scale_attention_softmax_in_fp32=0, attention_softmax_in_fp32=None,
                                      add_cross_attention=True, scale_attn_weights="yes"),
                     starcoder2=dict(num_key_value_heads=5, sliding_window=False, rope_scaling={"type": "linear"}, use_bias=1),
                     falcon=dict(activation="relu", num_ln_in_parallel_attn=3, auto_map={"AutoModel": "other"}, bias="no"),
                     bloom=dict(apply_residual_connection_post_layernorm=True, n_inner=512, layer_norm_epsilon=0))
        for kind, options in wrong.items():
            settings = dict(model_type=kind, architectures=[CLASSES[kind]])
            for key, value in (options | dict(unknown_setting=False, tie_word_embeddings=1)).items():
                with self.subTest(kind=kind, key=key), self.assertRaises(Refused):
                    to_config(settings | {key: value})
        settings = dict(model_type="bloom", architectures=[CLASSES["bloom"]])
        self.assertEqual(to_config(settings), to_config(settings | dict(slow_but_exact=True)))
        self.assertRaises(Refused, to_config, settings | dict(hidden_size=64, n_embed=128))

    def test_published(self):
        sources = [folder for key, folder in makers.folders().items() if key.startswith("earlier-")]
        self.assertEqual(len(sources), 8)
        for source in sources:
            with self.subTest(source=source.name):
                config = (source / "config.json").read_bytes()
                (self.folder / "config.json").write_bytes(config)
                header, offset = {}, 0
                for name, (dtype, shape) in json.loads((source / "tensors.json").read_text()).items():
                    end = offset + math.prod(shape) * {"F16": 2, "BF16": 2, "F32": 4, "U8": 1}[dtype]
                    header[name] = dict(dtype=dtype, shape=shape, data_offsets=[offset, end])
                    offset = end
                if not header:
                    # Only the settings were published for this layout.
                    self.assertEqual(to_config(json.loads(config)).alibi, "falcon")
                    continue
                raw = json.dumps(header).encode()
                with (self.folder / "model.safetensors").open("wb") as file:
                    file.write(len(raw).to_bytes(8, "little") + raw)
                    file.truncate(file.tell() + offset)
                original = read_hf.read_model(self.folder)
                c = original.config
                self.assertEqual(Config.from_dict(c.as_dict()), c)
                found, extra, _, _, tied = check_rounding._original(self.folder)
                self.assertFalse(extra)
                self.assertEqual(tied, original.weights["head"] is original.weights["embed"])
                self.assertEqual(len(found), len(original.weights) + len(original.vectors))
                for part in "qkv":
                    self.assertEqual(found[0, part].data.shape, original.weights["0." + part].shape)
