"""MiniCPM5 with a dense first layer, corrected routing and a gate inside every query head."""
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fast import check_half, decoder, forms, grouped_experts, inplace, metadata, model, moe_layer, read_hf, rewrite
from fast.check_agreement import next_scores
from fast.check_expert_weights import tables_by_layer
from fast.check_file import File, TYPE
from fast.check_model import AgainstTheOriginal
from fast.check_product_range import Ranges
from fast.check_rounding import compare_with_original
from fast.container import Container
from fast.errors import Differs, Refused, Unusable
from fast.graph import Graph, OP
from fast.grouped_experts import choice
from fast.hf_config import to_config
from fast.prove_new import ExpertWeights, prove_graph
from test_original import BASE, OWN, TEMPLATE, Folder, run_model, tensors, write_original

KIND = "minicpm5_moe"
SETTINGS = BASE | OWN[KIND] | dict(model_type=KIND, architectures=["MiniCPM5MoEForCausalLM"])
TOKENS = [0, 7, 5, 12, 49, 53, 19, 11, 32, 97, 54, 8, 12, 4, 120, 29]


def checkpoint(folder, **changes):
    weights = tensors(KIND)
    for name, w in weights.items():
        if name.endswith("e_score_correction_bias"):
            w[:] = [.3, -.15, .05, -.04, .01, .15, -.2, .09]
    write_original(folder, KIND, weights, **(SETTINGS | changes))
    return weights


def independent(w, ids):
    """Follow the checkpoint names directly, without the reader's splits, norms or router."""
    n, heads, keys, d = len(ids), 8, 2, 16
    inv = 1 / (5_000_000. ** (np.arange(0, d, 2, dtype="f4") / d))
    angles = np.arange(n, dtype="f4")[:, None] * inv
    angles = np.concatenate([angles, angles], axis=-1)

    def rotate(x):
        left, right = np.split(x, 2, axis=-1)
        return x * np.cos(angles) + np.concatenate([-right, left], axis=-1) * np.sin(angles)

    def norm(x, name):
        return x * (1 / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)) * w[name + ".weight"]

    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    def mlp(x, prefix):
        gate = x @ w[prefix + "gate_proj.weight"].T
        up = x @ w[prefix + "up_proj.weight"].T
        return (gate * sigmoid(gate) * up) @ w[prefix + "down_proj.weight"].T

    changed = 0
    h = w["model.embed_tokens.weight"][ids]
    for layer in range(4):
        prefix = f"model.layers.{layer}."
        x = norm(h, prefix + "input_layernorm")
        a = prefix + "self_attn."
        qg = (x @ w[a + "q_proj.weight"].T).reshape(n, heads, 2 * d)
        q, gate = np.split(qg, 2, axis=-1)
        k = (x @ w[a + "k_proj.weight"].T).reshape(n, keys, d).transpose(1, 0, 2)
        v = (x @ w[a + "v_proj.weight"].T).reshape(n, keys, d).transpose(1, 0, 2)
        q = rotate(q.transpose(1, 0, 2))
        k = np.repeat(rotate(k), heads // keys, axis=0)
        v = np.repeat(v, heads // keys, axis=0)
        scores = q @ k.swapaxes(1, 2) * d ** -.5
        scores[:, np.triu(np.ones((n, n), dtype=bool), 1)] = -np.inf
        probs = np.exp(scores - scores.max(-1, keepdims=True))
        out = (probs / probs.sum(-1, keepdims=True) @ v).transpose(1, 0, 2)
        h = h + (out * sigmoid(gate)).reshape(n, -1) @ w[a + "o_proj.weight"].T
        x = norm(h, prefix + "post_attention_layernorm")
        p = prefix + "mlp."
        if layer == 0:
            h = h + mlp(x, p)
            continue
        scores = sigmoid(x.astype("f4") @ w[p + "gate.weight"].T)
        ranked = scores + w[p + "gate.e_score_correction_bias"]
        chosen = np.argsort(-ranked, axis=1)[:, :2]
        changed += np.count_nonzero(np.sort(chosen) != np.sort(np.argsort(-scores)[:, :2]))
        shares = np.take_along_axis(scores, chosen, axis=1)
        shares /= shares.sum(-1, keepdims=True) + 1e-20
        shares *= 3.66
        y = np.zeros_like(h)
        for e in range(8):
            tokens, ranks = np.where(chosen == e)
            y[tokens] += mlp(x[tokens], p + f"experts.{e}.") * shares[tokens, ranks, None]
        h = h + (y + mlp(x, p + "shared_experts."))
    return norm(h, "model.norm") @ w["lm_head.weight"].T, changed


def proof(c):
    sizes = {k: s if len(s) == 2 else (1, *s) for k, s in read_hf.shapes(c).items() if len(s) <= 2}
    prove_graph(decoder.write_graph(c, "max", (16, 4, 1)), c, ExpertWeights(sizes))


class MiniCPM(Folder):
    def test_old_routers(self):
        from test_nemotron_experts import check_routers

        checkpoint(self.folder)
        check_routers(self)

    def test_plain(self):
        w = checkpoint(self.folder)
        expected, changes = independent(w, TOKENS)
        self.assertGreater(changes, 0)
        found = next_scores(read_hf.read_model(self.folder), TOKENS, 1)
        np.testing.assert_allclose(found, expected, rtol=0, atol=2e-5 * np.abs(expected).max())

    def test_settings(self):
        c = to_config(SETTINGS)
        self.assertEqual(c.expert_layers, (1, 2, 3))
        self.assertEqual(c.shared_layers, c.expert_layers)
        self.assertEqual((c.ffn, c.shared_width, c.mixture.width), (96, 32, 32))
        self.assertEqual(c, to_config(SETTINGS | dict(architectures=["MiniCPM5MoeForCausalLM"], mlp_layer_types=["dense"] + ["sparse"] * 3)))
        for key in ("rope_theta", "use_gated_attention", "first_k_dense_replace", "n_shared_experts", "routed_scaling_factor"):
            self.assertEqual(c, to_config({k: v for k, v in SETTINGS.items() if k != key}))
        wrong = dict(use_gated_attention=False, attention_bias=True, hidden_act="gelu", norm_topk_prob=False,
                     n_group=2, topk_group=2, n_shared_experts=2, first_k_dense_replace=-1, mlp_layer_types=["sparse"] * 4,
                     routed_scaling_factor=0, sliding_window=128, rms_norm_eps=0, rope_theta=-5, head_dim=15,
                     output_router_logits=True, scoring_func="softmax", mlp_bias=True, num_key_value_heads=0)
        for key, value in wrong.items():
            with self.subTest(key=key), self.assertRaisesRegex(Refused, key):
                to_config(SETTINGS | {key: value})
        with self.assertRaisesRegex(forms.LedgerError, "steps.short"):
            forms.choose(c, KIND, 4, switches=["steps.short"])
        with self.assertRaisesRegex(forms.LedgerError, "products.fp16.*32-bit.*fp16"):
            forms.choose(replace(c, activation_note="fp16"), KIND, 4, switches=["products.fp16"])
        with self.assertRaisesRegex(forms.LedgerError, "32-bit"):
            forms.choose(c, KIND, 4, switches=["products.fp16", "activations.fp16"])
        form, _ = forms.choose(c, KIND, 4, switches=["products.fp16"])
        self.assertEqual([form[place]["products"] for place in ("prompt", "decode")], ["fp16", "fp16"])
        qwen = read_hf.read_settings(write_original(self.folder, "qwen3_5_moe_text"))[2]
        with self.assertRaisesRegex(forms.LedgerError, "no activation note"):
            forms.choose(qwen, "qwen3_5_moe_text", 4, switches=["products.fp16"])

    def test_metadata(self):
        checkpoint(self.folder, bos_token_id=0, eos_token_id=[1, 2])
        (self.folder / "tokenizer_config.json").write_text('{"bos_token":"<unk>"}')
        (self.folder / "generation_config.json").write_text('{"eos_token_id":[1,2]}')
        sections, _, _ = metadata.describe(self.folder, to_config(SETTINGS), "{{ bos_token }}" + TEMPLATE)
        meta = metadata.LlmMetadata.FromString(sections[0][2])
        self.assertEqual(meta.start_token.token_str, "<unk>")
        self.assertEqual([list(t.token_ids.ids) for t in meta.stop_tokens], [[1], [2]])
        thought, = meta.channels
        self.assertTrue(thought.is_reasoning_channel)
        self.assertEqual((thought.start, thought.end), ("<think>", "</think>"))

    def test_small_shares(self):
        m = to_config(SETTINGS).mixture
        scores = np.array([[-40, -50, -51, -52, -53, -54, -55, -56]], "f4")
        ids, shares = choice(scores, m, np.zeros(8, "f4"), stored=True)
        np.testing.assert_array_equal(ids, [[0, 1]])
        x = 1 / (1 + np.exp(-scores[:, :2]))
        np.testing.assert_allclose(shares, x / (x.sum() + 1e-20) * 3.66)

    def test_graph_and_faults(self):
        c = to_config(SETTINGS, 256)
        proof(c)
        proof(forms.pack_dense(c))
        write, add = moe_layer.write, Graph.add

        def routed(call, layer, x):
            g = call.g
            start = len(g.sub.operators)
            y = write(call, layer, x)
            if layer != 1 or not call.decode:
                return y
            ops = {g.model.schema.operatorCodes[o.opcodeIndex].builtinCode: o for o in g.sub.operators[start:]}
            top = ops[OP.TOPK_V2]
            if fault == "corrected shares":
                ops[OP.DIV].inputs[0] = ops[OP.SUM].inputs[0] = top.outputs[0]
            elif fault == "uncorrected choice":
                top.inputs[0] = ops[OP.LOGISTIC].outputs[0]
            elif fault == "missing factor":
                ops[OP.MUL].inputs[1] = g.number(1)
            else:
                g.repeat_shared = y
            needed = {y}
            for op in reversed(g.sub.operators[start:]):
                if needed.intersection(op.outputs):
                    needed.update(op.inputs)
                else:
                    g.sub.operators.remove(op)
            return y

        def plus(g, x, y):
            if y == getattr(g, "repeat_shared", None):
                x = add(g, x, x)
            return add(g, x, y)

        for fault in ("corrected shares", "uncorrected choice", "missing factor", "shared twice"):
            with self.subTest(fault=fault), patch.object(moe_layer, "write", routed), patch.object(Graph, "add", plus):
                with self.assertRaises(Differs):
                    proof(c)

    def command(self, *args):
        done = subprocess.run([sys.executable, Path(__file__).resolve().parents[1] / "fast.py", *args],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertEqual(done.returncode, 0, done.stdout)
        return done.stdout

    def test_commands(self):
        checkpoint(self.folder)
        cpu = "--threads", "1", "--no-gpu"
        for bits in ("8", "4"):
            path = self.folder / f"model{bits}.litertlm"
            extra = ("--form", "experts.with_dense") if bits == "4" else ()
            log = self.command("model", self.folder, path, "--bits", bits, "--context", "256", *extra, *cpu)
            for line in ("weights   ok", "logits    ok", "answers   ok"):
                self.assertIn(line, log)
            found = tables_by_layer(File(path).decoder, "decode")
            self.assertEqual(set(found), {1, 2, 3})
            self.assertEqual(found[1]["up"].inside, int(bits == "4"))
        self.assertIn("8 experts, 2 per token", self.command("look", path))
        changed = self.folder / "changed.litertlm"
        log = self.command("file", path, changed, "--form", "decode:attention.one_operator", "--form", "activations.fp32", *cpu)
        self.assertTrue(changed.is_file(), log)
        self.assertIn("weights   ok", log)

    def test_half_products(self):
        checkpoint(self.folder)
        old, mixed, packed = (self.folder / f"{n}.litertlm" for n in ("old", "mixed", "packed"))
        cpu = "--threads", "1", "--no-gpu"
        args = "--form", "products.fp16"
        code, log = run_model(self.folder, old, "--bits", 4, "--context", 112, *cpu)
        self.assertEqual(code, 0, log)
        self.assertFalse(File(old).half_products)
        log = self.command("file", old, mixed, *args, *cpu)
        self.assertIn("every byte of the weights as before", log)
        self.assertIn("logits    ok", log)
        difference = re.search(r"logits +ok .*largest difference ([0-9.e+-]+)", log)
        self.assertLess(float(difference[1]), 1e-5, log)
        self.assertIn("products.fp16", self.command("look", mixed))
        file = File(mixed)
        self.assertTrue(file.only_on_a_gpu and file.half_products)
        self.assertEqual(file.activation_note, "fp32")
        with check_half.cpu_path(file) as path:
            cpu_file = File(path)
            self.assertFalse(cpu_file.only_on_a_gpu or cpu_file.half_products)
            graph = cpu_file.decoder
            for sub in graph.model.subgraphs:
                for op in sub.operators:
                    if graph.name(op) == "CAST":
                        self.assertNotIn(TYPE.FLOAT16, [sub.tensors[i].type for i in (*op.inputs, *op.outputs)])
        log = self.command("model", self.folder, packed, "--bits", "8", "--context", "112", *args, "--form", "experts.with_dense", *cpu)
        self.assertIn("range     ok", log)
        self.assertIn("shared product", log)
        self.assertIn("answers   ok", log)
        wrong = self.folder / "wrong.litertlm"
        for path in (old, mixed):
            wrong.write_bytes(path.read_bytes().replace(b"fp32", b"fp16", 1))
            self.assertEqual(File(wrong).activation_note, "fp16")
            if path == old:
                with self.assertRaisesRegex(Unusable, "32-bit activations.*fp16"):
                    rewrite.Rewrite(wrong, ["products.fp16"])
            else:
                self.assertIn("32-bit activations", check_half.fault(File(wrong)).sentence)

    def test_half_faults(self):
        checkpoint(self.folder)
        path = self.folder / "casts.litertlm"
        code, log = run_model(self.folder, path, "--bits", 4, "--context", 112, "--threads", 1, "--form", "products.fp16")
        self.assertEqual(code, 0, log)
        self.assertIsNone(check_half.fault(File(path)))
        for fault, message in (("router", "router"), ("missing", "CAST back"), ("type", "shape and types")):
            with self.subTest(fault=fault):
                file = File(path)
                g = file.decoder
                sub = g.subgraph("decode")
                matrices = {sub.tensors[o.inputs[1]].name.removeprefix(b"weight:"): o for o in sub.operators if g.name(o) == "FULLY_CONNECTED"}
                gu = matrices[b"1.gu"]
                back = next(o for o in sub.operators if gu.outputs[0] in o.inputs)
                if fault == "router":
                    router = matrices[b"1.expert_router"]
                    router.inputs = [gu.inputs[0], *router.inputs[1:]]
                elif fault == "missing":
                    sub.operators.remove(back)
                else:
                    back.builtinOptions.inDataType = TYPE.FLOAT32
                line = compare_with_original(file, self.folder, 1)
                self.assertFalse(line.passed)
                self.assertIn(message, line.sentence)

    def test_swiglu_range(self):
        weights = checkpoint(self.folder)
        original = read_hf.read_model(self.folder)
        ranges = Ranges(original)
        np.testing.assert_array_equal(next_scores(original, TOKENS, 1, ranges), next_scores(original, TOKENS, 1))
        line = ranges.line()
        self.assertTrue(line.passed, line.sentence)
        self.assertEqual(set(ranges.maxima), {"q", "k", "v", "o", "routed product"} |
                         {f"{kind} {role}" for kind in ("dense", "shared", "routed") for role in ("gate", "up", "down")})
        self.assertGreater(line.details["unchosen"], 0)
        self.assertEqual(line.details["tokens"], len(TOKENS))
        self.assertEqual(ranges.maxima["routed product"]["write"], ranges.maxima["routed down"]["read"])
        # Expert 7 can never win. Only its SwiGLU product overflows.
        prefix = "model.layers.1.mlp."
        weights[prefix + "gate.e_score_correction_bias"][7] = -2
        for role in ("gate", "up", "down"):
            matrix = weights[prefix + f"experts.7.{role}_proj.weight"]
            matrix.fill(0)
            if role != "down":
                matrix[:2, 0] = [5000, -5000]
        write_original(self.folder, KIND, weights)
        original = read_hf.read_model(self.folder)
        for tokens in (TOKENS, TOKENS[:1]):
            ranges = Ranges(original)
            next_scores(original, tokens, 1, ranges)
            line = ranges.line()
            self.assertFalse(line.passed, line)
            self.assertIn("routed product exceeds the FLOAT16 range", line.sentence)
            self.assertLess(ranges.maxima["routed product"]["activated"], 65504)
            self.assertLess(ranges.maxima["routed product"]["other"], 65504)

    def test_factor_and_signed_loss(self):
        checkpoint(self.folder)
        ranges = Ranges(read_hf.read_model(self.folder))
        one = np.ones((1, 1))
        ranges.down("routed", one, one * 20000, one * 3.66)
        self.assertTrue(ranges.line().passed)
        self.assertEqual(ranges.line().details["largest"], 20000)
        tiny = -one * 2.**-25
        ranges.small(1, "routed", tiny, one, tiny)
        self.assertIn("turn small products of the routed part of layer 1 into 0", ranges.line().sentence)

    def test_shared_last_projection(self):
        checkpoint(self.folder)
        path = self.folder / "model.litertlm"
        code, log = run_model(self.folder, path, "--bits", 4, "--rounding", "plain", "--threads", 1, "--context", 256, "--no-test")
        self.assertEqual(code, 0, log)
        file = File(path)
        all_graphs = compare_with_original(file, self.folder, 1)
        file.decoder.signatures = {"decode": file.decoder.signatures["decode"]}
        decode = compare_with_original(file, self.folder, 1)
        self.assertTrue(all_graphs.passed and decode.passed, (all_graphs, decode))
        for key in ("numbers", "cut_off", "matrices"):
            self.assertEqual(all_graphs.details[key], decode.details[key])

    def test_weights_and_schedule(self):
        w = checkpoint(self.folder)
        path = self.folder / "original.litertlm"
        code, log = run_model(self.folder, path, "--bits", 4, "--threads", 1, "--context", 256)
        self.assertEqual(code, 0, log)
        file = File(path)
        self.assertTrue(compare_with_original(file, self.folder, 1).passed)
        key = "model.layers.1.self_attn.q_proj.weight"
        swapped = w[key].reshape(8, 2, 16, -1)[:, ::-1].reshape(w[key].shape)
        experts = w.copy()
        for part in ("gate", "up", "down"):
            a, b = (f"model.layers.1.mlp.experts.{e}.{part}_proj.weight" for e in (1, 2))
            experts[a], experts[b] = w[b], w[a]
        for wrong, reason in ((w | {key: swapped}, "q of layer 1"), (experts, "expert 1")):
            write_original(self.folder, KIND, wrong)
            line = compare_with_original(file, self.folder, 1)
            self.assertFalse(line.passed)
            self.assertIn(reason, line.sentence)
        write_original(self.folder, KIND, w, first_k_dense_replace=0)
        with self.assertRaisesRegex(Refused, "layers.0"):
            read_hf.read_model(self.folder)

    def test_scales_and_text(self):
        checkpoint(self.folder)
        pieces = np.random.default_rng(9).integers(3, 128, (8, 32))
        pieces[:, 0] = 0
        with patch.object(model, "text_pieces", return_value=pieces.tolist()), patch.object(model, "check_template", return_value=("", True, None)):
            for mode, scales in (("plain", ["32", "64", "128", "row", "mixed", "fit"]), ("text", ["fit"])):
                for scale in scales:
                    with self.subTest(mode=mode, scale=scale):
                        path = self.folder / f"{mode}{scale}.litertlm"
                        args = ("--form", "experts.with_dense") if mode == "text" else ()
                        if mode == "plain" and scale in ("row", "mixed"):
                            with self.assertRaisesRegex(Unusable, f"--scales {scale} requires --rounding text"):
                                run_model(self.folder, path, "--bits", 4, "--rounding", mode, "--scales", scale)
                            continue
                        code, log = run_model(self.folder, path, "--bits", 4, "--threads", 1, "--context", 112,
                                              "--rounding", mode, "--scales", scale, *args)
                        self.assertEqual(code, 0, log)
                        line = compare_with_original(File(path), self.folder, 1)
                        self.assertTrue(line.passed, line.sentence)

    def test_keep_router_in_32_bits(self):
        checkpoint(self.folder)
        path = self.folder / "old.litertlm"
        code, log = run_model(self.folder, path, "--bits", 4, "--threads", 1, "--context", 112)
        self.assertEqual(code, 0, log)
        for form in ("activations.fp16", "activations.fp16_fp32_accum"):
            for plan, source in ((inplace.Plan, Container(path)), (rewrite.Rewrite, path)):
                advice = "Keep 32-bit activations" if plan is inplace.Plan else "--form products.fp16"
                with self.subTest(form=form, plan=plan), self.assertRaisesRegex(Refused, "router.*32 bits.*zero.*" + advice) as caught:
                    plan(source, [form])
                self.assertEqual("products.fp16" in str(caught.exception), plan is rewrite.Rewrite)

    def test_router_with_wide_scales(self):
        from test_experts import write
        from test_precision import changed

        source, path = self.folder / "original.litertlm", self.folder / "wide.litertlm"
        write(source, first=True, offset=True)
        changed(source, path, lambda *_: False, note=True)
        for plan, source in ((inplace.Plan, Container(path)), (rewrite.Rewrite, path)):
            with self.assertRaisesRegex(Refused, "router.*Keep 32-bit activations") as caught:
                plan(source, ["activations.fp16"])
            self.assertNotIn("products.fp16", str(caught.exception))

    def test_close_sigmoid(self):
        m = replace(to_config(SETTINGS).mixture, chosen=1)
        scores = np.array([[.01, 0, -2, -2, -2, -2, -2, -2]], "f4")
        bias = np.array([0, .0025, 0, 0, 0, 0, 0, 0], "f4")
        far = scores * 100
        from ai_edge_litert import interpreter
        from threading import local
        from fast.graph import Model

        model = Model()
        g = model.graph("probabilities")
        x = g.tensor([1, 8])
        model.signature(g, {"x": x}, {"y": g.each(OP.LOGISTIC, x)})
        sigmoid = interpreter.Interpreter(model_content=model.serialize(), num_threads=1).get_signature_runner("probabilities")
        with patch.object(grouped_experts, "_kernel", local()), patch.object(interpreter, "Interpreter", wraps=interpreter.Interpreter) as build:
            cases = [(scores, bias), (np.vstack([far, scores, scores]), bias),
                     ([[-10, -10.0002, -.30859375] + [-20] * 5], [0, 0, -.42341265] + [0] * 5),
                     ([[-20, -1.9719287] + [-5] * 6], [.122181855] + [0] * 7)]
            for rows, correction in cases:
                rows, correction = np.asarray(rows, "f4"), np.asarray(correction, "f4")
                chosen, shares = choice(rows, m, correction, stored=True)
                self.assertEqual(build.call_count, 1)
                expected = (sigmoid(x=rows)["y"] + correction).argmax(axis=1)
                np.testing.assert_array_equal(chosen[:, 0], expected)
                np.testing.assert_allclose(shares, m.total)
            self.assertEqual(build.call_count, 1)

    def test_changed_winner(self):
        m = replace(to_config(SETTINGS).mixture, chosen=2)
        scores = np.array([[2, -10, -10.0002, -.30859375] + [-20] * 4], "f4")
        bias = np.array([0, 0, 0, -.42341265] + [0] * 4, "f4")
        probabilities = 1 / (1 + np.exp(-scores))
        with patch.object(grouped_experts, "_runtime", return_value=(probabilities, np.array([[0, 3]]))) as run:
            choice(scores, m, bias)
            run.assert_not_called()
            np.testing.assert_array_equal(choice(scores, m, bias, stored=True)[0], [[0, 3]])
            bias[3] -= .1
            with self.assertRaisesRegex(Refused, "cutoff"):
                choice(scores, m, bias, stored=True)

    def test_packed_close_choice(self):
        weights = tensors(KIND)
        for key in list(weights):
            if key.startswith("model.layers.0.mlp."):
                del weights[key]
            elif key.startswith("model.layers.1.mlp."):
                weights[key.replace(".1.mlp.", ".0.mlp.")] = weights[key].copy()
        weights["model.embed_tokens.weight"][:] = 1
        weights["model.layers.0.self_attn.o_proj.weight"][:] = 0
        weights["model.layers.0.post_attention_layernorm.weight"][:] = 1
        prefix = "model.layers.0.mlp."
        router = weights[prefix + "gate.weight"]
        router[:] = 0
        router[0, 0] = 11 / 1024
        weights[prefix + "gate.e_score_correction_bias"][:] = [0, 11 / 4096, -1, -1, -1, -1, -1, -1]
        settings = dict(first_k_dense_replace=0, num_experts_per_tok=1)
        write_original(self.folder, KIND, weights, **settings)
        path = self.folder / "close.litertlm"
        code, log = run_model(self.folder, path, "--bits", 8, "--threads", 1, "--context", 128)
        self.assertEqual(code, 0, log)
        file = File(path)
        for line in AgainstTheOriginal(file, read_hf.read_model(self.folder, 128), 1).run():
            self.assertTrue(line.passed, line)
        self.assertTrue(compare_with_original(file, self.folder, 1).passed)
        tables = tables_by_layer(file.decoder, "decode")
        tables[0]["up"].bias = np.array([0] * 7 + [2], "f4")
        with patch("fast.check_model.tables_by_layer", return_value=tables):
            logits, _ = AgainstTheOriginal(file, read_hf.read_model(self.folder, 128), 1).run()
            self.assertFalse(logits.passed, logits)
        for key in ("experts.1.down_proj.weight", "gate.e_score_correction_bias", "gate.weight"):
            with self.subTest(key=key):
                changed = weights | {prefix + key: weights[prefix + key] + .1}
                write_original(self.folder, KIND, changed, **settings)
                self.assertFalse(compare_with_original(file, self.folder, 1).passed)
