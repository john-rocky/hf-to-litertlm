"""Scheduled Nemotron-H with shared and routed squared-ReLU experts."""
import json
import math
import subprocess
import sys
import unittest
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from test_nemotron import checkpoint, settings
from test_original import Folder, write_original

from fast import decoder, moe_layer, read_hf, read_lm, reference
from fast.check_file import File
from fast.check_text import TEXT
from fast.errors import Differs, Refused
from fast.graph import Graph, OP
from fast.hf_config import to_config
from fast.plain_experts import plain
from fast.prove import Weights
from fast.prove_new import prove_graph
from fast.record import Config

PATTERN = "MEM*EM-E"
EXPERTS = dict(n_routed_experts=8, num_experts_per_tok=3, moe_intermediate_size=32, n_shared_experts=1,
               moe_shared_expert_intermediate_size=128, routed_scaling_factor=2.5, norm_topk_prob=True,
               n_group=1, topk_group=1, mlp_hidden_act="relu2")


def make(folder, pattern=PATTERN, shards=1, groups=2):
    weights = checkpoint(folder, pattern.replace("E", "-"), groups)
    rng = np.random.default_rng(188)
    for i, b in enumerate(pattern):
        if b != "E":
            continue
        p = f"backbone.layers.{i}.mixer."
        for part in ("up", "down"):
            del weights[p + part + "_proj.weight"]
        weights[p + "gate.weight"] = rng.normal(0, .05, (8, 64)).astype("f4")
        weights[p + "gate.e_score_correction_bias"] = rng.normal(0, .08, 8).astype("f4")
        for e in range(9):
            key, width = (p + f"experts.{e}.", 32) if e < 8 else (p + "shared_experts.", 128)
            for part, shape in (("up", (width, 64)), ("down", (64, width))):
                weights[key + part + "_proj.weight"] = rng.normal(0, .045, shape).astype("f4")
    if shards == 1:
        write_original(folder, "llama", weights)
    else:
        (folder / read_hf.ONE).unlink()
        index = {}
        for i in range(shards):
            name = f"model-{i}.safetensors"
            part = {k: weights[k] for k in list(weights)[i::shards]}
            write_original(folder, "llama", part, name)
            index.update(dict.fromkeys(part, name))
        (folder / read_hf.INDEX).write_text(json.dumps(dict(weight_map=index)))
    (folder / "config.json").write_text(json.dumps(settings(pattern, groups) | EXPERTS))
    data = folder / "tokenizer.json"
    tokenizer = json.loads(data.read_text())
    tokenizer["pre_tokenizer"] = {"type": "WhitespaceSplit"}
    words = list(dict.fromkeys(TEXT.split() + [f"word{i}" for i in range(125)]))[:125]
    vocab = ["<unk>", "<|start|>", "<|end|>", *words]
    tokenizer["model"]["vocab"] = {w: i for i, w in enumerate(vocab)}
    data.write_text(json.dumps(tokenizer))
    (folder / "text.json").write_text(json.dumps([[" ".join(words[i] for i in rng.integers(0, 125, 510)), "word1"] for _ in range(25)]))
    return weights


def inventory(c):
    names = {}
    sizes = read_hf.shapes(c)
    for name, shape in sizes.items():
        for e in range(shape[0] if len(shape) == 3 else 1):
            key, _, size, _ = read_hf.place(name, sizes, read_hf.DECODERS["nemotron_h"], e)
            names[key] = ("F32" if name.endswith("expert_bias") else "BF16", list(size))
    return names


def expected_inventory(c):
    hidden, heads = c.hidden, c.mamba_heads
    width = heads * c.mamba_width
    channels = width + 2 * c.groups * c.state_size
    q, k = c.heads * c.head_dim, c.kv_heads * c.head_dim
    shapes = {"backbone.embeddings.weight": [c.vocab, hidden], "backbone.norm_f.weight": [hidden], "lm_head.weight": [c.vocab, hidden]}
    for i, block in enumerate(c.blocks):
        prefix = f"backbone.layers.{i}."
        shapes[prefix + "norm.weight"] = [hidden]
        if block == "M":
            parts = {"in_proj.weight": [width + channels + heads, hidden], "conv1d.weight": [channels, 1, 4], "conv1d.bias": [channels],
                     "A_log": [heads], "dt_bias": [heads], "D": [heads], "norm.weight": [width], "out_proj.weight": [hidden, width]}
        elif block == "*":
            parts = {"q_proj.weight": [q, hidden], "k_proj.weight": [k, hidden], "v_proj.weight": [k, hidden], "o_proj.weight": [hidden, q]}
        elif block == "E":
            m = c.mixture
            parts = {"gate.weight": [m.experts, hidden], "gate.e_score_correction_bias": [m.experts]}
            for e in range(m.experts + 1):
                group, size = (f"experts.{e}", m.width) if e < m.experts else ("shared_experts", c.shared_width)
                parts[group + ".up_proj.weight"] = [size, hidden]
                parts[group + ".down_proj.weight"] = [hidden, size]
        else:
            parts = {"up_proj.weight": [c.ffn, hidden], "down_proj.weight": [hidden, c.ffn]}
        shapes.update({prefix + "mixer." + name: size for name, size in parts.items()})
    return {name: ("F32" if name.endswith("e_score_correction_bias") else "BF16", size) for name, size in shapes.items()}


def proof(c, form="max", lengths=(64, 16, 1)):
    sizes = {k: (1, math.prod(s)) if len(s) == 1 or k.endswith(".filter") else s for k, s in read_hf.shapes(c).items() if len(s) < 3}
    return prove_graph(decoder.write_graph(c, form, lengths), c, Weights(sizes))


def router_files(folder):
    """Pack live changes to one router, without asking the writer to prove the damaged graph."""
    from types import SimpleNamespace
    from fast import metadata, model, pack

    original = read_hf.read_model(folder, 256)
    c = original.config
    sections, _, _ = metadata.describe(folder, c)
    items = dict(model_type="tf_lite_prefill_decode", prefer_activation_type=c.activation_note)
    if c.blocks:
        items["nemotron_h"] = "".join(c.blocks)
    settings = SimpleNamespace(threads=1, bits=8, table=8, scales="32", output_bits=8)
    write = moe_layer.write

    def flat(g, probabilities, numbers):
        from fast.graph import INT32

        _, tokens, n = g.shapes[probabilities]
        k = g.shapes[numbers][-1]
        offsets = g.constant(np.arange(tokens) * n, [1, tokens, 1], INT32)
        indices = g.reshape(g.add(numbers, offsets), [tokens * k, 1])
        values = g.op(OP.GATHER_ND, [g.reshape(probabilities, [tokens * n]), indices], [tokens * k])
        return g.reshape(values, [1, tokens, k])

    def routed(call, layer, x):
        g = call.g
        start = len(g.sub.operators)
        result = write(call, layer, x)
        if not op or layer != 1 or g.sub.name != name:
            return result
        ops = {g.model.schema.operatorCodes[o.opcodeIndex].builtinCode: o for o in g.sub.operators[start:]}
        top = ops[OP.TOPK_V2]
        rank = next(o for o in g.sub.operators[start:] if top.inputs[0] in o.outputs)
        scores = rank.inputs[0]
        if fault == "corrected":
            gather = ops[OP.GATHER]
            source = next(o for o in g.sub.operators[start:] if gather.inputs[0] in o.outputs)
            source.inputs[0] = rank.outputs[0]
            return result
        if fault == "scale":
            target = g.sub.operators[-1]
            target.inputs[1] = g.multiply(target.inputs[1], g.number(2))
        elif fault == "smallest":
            target = top
            top.inputs[0] = g.each(OP.NEG, top.inputs[0])
        else:
            target = rank
            mask = [0, 0, 1, 0, 1, 0, 0, 1] if fault == "mask" else [1] * 6 + [0, 1]
            if fault == "offset":
                rank.inputs[0] = g.add(scores, g.constant([.001] + [0] * 7, [1, 1, 8]))
            else:
                rank.inputs[0] = g.multiply(scores, g.constant(mask, [1, 1, 8]))
        g.sub.operators.insert(g.sub.operators.index(target), g.sub.operators.pop())
        return result

    with ThreadPoolExecutor(1) as pool:
        matrices = model.Rounding(settings, None).plain(original, pool) | original.vectors
        for fault, name, op in (("", "decode", ""), ("flat", "prefill_4", ""),
                                ("mask", "decode", "MUL"), ("mask", "prefill_4", "MUL"),
                                ("offset", "decode", "ADD"), ("smallest", "decode", "NEG"),
                                ("corrected", "decode", "ADD"), ("blocked", "prefill_4", "MUL"),
                                ("scale", "decode", "MUL")):
            path = folder / f"{name}-{fault or 'right'}.litertlm"
            picked = flat if fault == "flat" else moe_layer.picked
            with patch.object(moe_layer, "write", routed), patch.object(moe_layer, "picked", picked):
                graph = decoder.write_graph(c, {"form": "max", "prompt": {"input": "tokens"}}, (4, 1))
            pack.write_file(path, graph, matrices, sections, items=items)
            yield path, name, op


def check_routers(test):
    for path, name, op in router_files(test.folder):
        with test.subTest(path=path.name):
            if op:
                with test.assertRaisesRegex(Refused, f"{op}.*{name}"):
                    read_lm.read(path).prove()
            else:
                test.assertLess(read_lm.read(path).prove(), 1e-10)


class Models(Folder):
    def test_old_routers(self):
        make(self.folder, "ME*M")
        check_routers(self)

    def test_commuted_router(self):
        from fast.check_weights import compare_weights
        from test_minicpm5_moe import checkpoint as mini

        write = moe_layer.write

        def reverse(call, layer, x):
            g = call.g
            start = len(g.sub.operators)
            result = write(call, layer, x)
            for op in g.sub.operators[start:]:
                if g.model.schema.operatorCodes[op.opcodeIndex].builtinCode in (OP.ADD, OP.MUL):
                    op.inputs.reverse()
            return result

        for build in (mini, make):
            folder = self.folder / build.__name__
            folder.mkdir()
            build(folder)
            path, *_ = next(router_files(folder))
            old = path.rename(folder / "original.litertlm")
            with patch.object(moe_layer, "write", reverse):
                path, *_ = next(router_files(folder))
            self.assertLess(read_lm.read(path).prove(), 1e-10)
            line = compare_weights(File(old), File(path), 1)
            self.assertTrue(line.passed, line)

    def test_all_ranks(self):
        from fast import plain_experts
        from fast.grouped_experts import choice

        m = to_config(settings("EM") | EXPERTS | dict(n_routed_experts=128, num_experts_per_tok=6), 256).mixture
        for size in (1, 16, 128):
            rows, changed = [], False
            for scores, bias, expected in plain_experts.trials("0.expert_router", 128, 6, True, size):
                chosen, _ = choice(scores, m, bias)
                np.testing.assert_array_equal(chosen, expected)
                rows.extend(chosen)
                uncorrected, _ = choice(scores, m, np.zeros(128))
                changed |= np.any(np.sort(chosen) != np.sort(uncorrected))
            np.testing.assert_array_equal(np.sort(rows, axis=0), np.tile(np.arange(128)[:, None], (1, 6)))
            self.assertTrue(changed)


    def command(self, *args):
        done = subprocess.run([sys.executable, HERE.parent / "fast.py", *args], text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(done.returncode, 0, done.stdout)
        return done.stdout

    def test_commands(self):
        cpu = "--threads", "1", "--no-gpu"
        make(self.folder, shards=3)
        text = ["--rounding", "text", "--text", self.folder / "text.json", "--scales"]
        for bits, extra, block in (("8", [], 0), ("4", [], 32), ("4", [*text, "row"], 0), ("4", [*text, "64"], 32)):
            with self.subTest(bits=bits, extra=extra):
                path = self.folder / f"{bits}-{extra[-1] if extra else 'plain'}.litertlm"
                log = self.command("model", self.folder, path, "--bits", bits, "--context", "256", *cpu, *extra)
                self.assertIn("answers   ok", log)
                self.assertIn("8 experts, 3 per token", self.command("look", path))
                self.assertIn("shared width 128", log)
                old = read_lm.read(path)
                self.assertEqual((old.config.shared_width, old.config.mixture.bits), (128, int(bits)))
                self.assertEqual(old.config.mixture.block, block)
                if extra:
                    self.assertIn("products  ok", log)
                    self.assertIn("texts     ok", log)
                if bits == "8":
                    self.command("test", self.folder, path, *cpu)
                    self.command("file", path, self.folder / "changed.litertlm", "--form", "decode:attention.two_products", *cpu)

    def test_cpu_scores(self):
        import litert_lm as lm
        from fast.check_model import Numbers

        class CPU(Numbers):
            # The CPU quantizes each activation row at a quantized fully connected operator.
            # Use its dot product alone. The decoder, routing and experts remain independent.
            def product(self, m, x, router=False):
                return cpu_product(m, x)

        make(self.folder, PATTERN)
        path = self.folder / "cpu.litertlm"
        self.command("model", self.folder, path, "--bits", "4", "--context", "256", "--no-test", "--threads", "1")
        original = read_hf.read_model(self.folder, 256)
        file = File(path)
        with lm.Engine(str(path), backend=lm.Backend.CPU(thread_count=1), max_num_tokens=256,
                       cache_dir=str(self.folder), enable_ynnpack=False) as engine, ThreadPoolExecutor(1) as pool:
            target = " ".join(TEXT.split()[70:76])
            for count in (1, 16, 64):
                prefix = " ".join(TEXT.split()[:count])
                tokens = ([engine.bos_token_id] if engine.bos_token_id is not None else []) + engine.tokenize(prefix)
                after = engine.tokenize(target)
                with engine.create_session(apply_prompt_template=False) as session:
                    session.run_prefill([prefix])
                    actual = session.run_text_scoring([target]).token_scores[0]
                ids = np.array(tokens + after)
                weight = CPU(file, original, pool, np.arange(len(ids)))
                rows = scores(original.config, ids, weight, weight.vectors(ids))[len(tokens) - 1:-1]
                expected = rows[np.arange(len(after)), after] - np.log(np.exp(rows).sum(-1))
                # The runtime has its own loops for each processor. On an Intel Xeon with AVX-512 they were off by 0.002.
                np.testing.assert_allclose(actual, expected, rtol=0, atol=.01)

    def test_schedules(self):
        for pattern in (PATTERN, "EE-M*E-", "E*E", "ME", "EMEE"):
            with self.subTest(pattern=pattern):
                tensors = make(self.folder, pattern)
                original = read_hf.read_model(self.folder, 256)
                c = original.config
                self.assertEqual(Config.from_dict(c.as_dict()), c)
                self.assertEqual(c.expert_layers, tuple(i for i, b in enumerate(pattern) if b == "E"))
                self.assertEqual((c.ffn, c.shared_width, c.mixture.width), (96, 128, 32))
                self.assertLess(proof(c), 1e-10)
                self.assertLess(proof(c, {"form": "max", "prompt": {"end": "logits"}}), 1e-10)
                ids = np.random.default_rng(11).integers(0, 128, 94)
                expected = independently(tensors, pattern, ids)
                for n in (1, 16, 64, len(ids)):
                    actual = original_scores(original, ids[:n])
                    np.testing.assert_allclose(actual, expected[:n], atol=2e-7, rtol=1e-7)

    def test_expert_scale_sizes(self):
        from fast import blocks, forms
        from fast.prompt_lengths import LENGTHS

        # Both dimensions divide into blocks of 64, but not 128.
        c = to_config(settings("ME*") | EXPERTS | dict(moe_intermediate_size=64), 2048)
        for scales, expected in zip(("128", "64", "32", "fit", "row"), (64, 64, 32, 0, 0)):
            self.assertEqual(blocks.by_matrix(scales, None, c)["expert_up"], expected)
            self.assertEqual(blocks.expert_block(c, 4, scales, text=True), expected)
        c = replace(c, mixture=replace(c.mixture, bits=4, block=32), prefill_input="tokens")
        form, _ = forms.choose(c, "nemotron_h", 4, None, None, [])
        self.assertLess(proof(c, form, tuple(LENGTHS)), 1e-10)

    def test_small_inventory(self):
        weights = make(self.folder)
        c = to_config(json.loads((self.folder / "config.json").read_text()))
        found = inventory(c)
        self.assertEqual(found, expected_inventory(c))
        self.assertEqual({name: shape for name, (_, shape) in found.items()}, {k: list(w.shape) for k, w in weights.items()})

    def test_refusals(self):
        for change in (dict(n_shared_experts=2), dict(n_group=2), dict(n_routed_experts=7), dict(norm_topk_prob=False),
                       dict(moe_latent_size=16), dict(moe_shared_expert_intermediate_size=0), dict(num_experts_per_tok=9)):
            with self.subTest(change=change), self.assertRaises(Refused):
                to_config(settings("EM") | EXPERTS | change, 256)
        with self.assertRaisesRegex(Refused, "state to carry"):
            to_config(settings("E-") | EXPERTS, 256)
        weights = make(self.folder, "EM")
        config = (self.folder / "config.json").read_text()
        for extra in ("ignored.weight", "backbone.rotary_emb.inv_freq"):
            write_original(self.folder, "llama", weights | {extra: np.ones(2, "f4")})
            (self.folder / "config.json").write_text(config)
            with self.assertRaisesRegex(Refused, extra):
                read_hf.read_model(self.folder, 256)
        bias = "backbone.layers.0.mixer.gate.e_score_correction_bias"
        write_original(self.folder, "llama", weights | {bias: weights[bias].astype("f2")})
        (self.folder / "config.json").write_text(config)
        # The shared fixture writer labels all tensors F32.
        file = self.folder / read_hf.ONE
        key = f'"{bias}": {{"dtype": "F32"'.encode()
        file.write_bytes(file.read_bytes().replace(key, key.replace(b"F32", b"F16")))
        with self.assertRaisesRegex(Refused, "in F32"):
            read_hf.read_model(self.folder, 256)

    def test_look_ahead_layers_stay_out(self):
        from fast import check_nemotron

        weights = make(self.folder)
        config = json.loads((self.folder / "config.json").read_text()) | dict(num_nextn_predict_layers=1, mtp_layers_block_type=["attention", "moe"])
        ahead = {"mtp.layers.0.mixer.q_proj.weight": weights["backbone.embeddings.weight"][:64],
                 "mtp.layers.1.mixer.gate.e_score_correction_bias": np.ones(8, "f4")}
        for more, left in (({}, []), ({"other.weight": np.ones(8, "f4")}, ["other.weight"])):
            write_original(self.folder, "llama", weights | ahead | more)
            (self.folder / "config.json").write_text(json.dumps(config))
            with self.subTest(left=left):
                self.assertEqual(check_nemotron.original(self.folder, config, PATTERN)[1], left)
                if left:
                    self.assertRaisesRegex(Refused, "other.weight", read_hf.read_model, self.folder, 256)
                else:
                    read_hf.read_model(self.folder, 256)

    def test_look_ahead_names(self):
        from fast import check_nemotron

        weights = make(self.folder)
        plain = json.loads((self.folder / "config.json").read_text())
        for declared in (True, False):
            config = plain | (dict(num_nextn_predict_layers=1, mtp_layers_block_type=["attention", "moe"]) if declared else dict(num_nextn_predict_layers=0))
            for name in ("mtp.layers.0.mixer.q_proj.weight", "model.mtp.layers.0.mixer.q_proj.weight"):
                write_original(self.folder, "llama", weights | {name: np.ones((8, 8), "f4")})
                (self.folder / "config.json").write_text(json.dumps(config))
                with self.subTest(declared=declared, name=name):
                    self.assertEqual(check_nemotron.original(self.folder, config, PATTERN)[1], [] if declared else [name])
                    if declared:
                        read_hf.read_model(self.folder, 256)
                    else:
                        self.assertRaisesRegex(Refused, "mtp.layers.0", read_hf.read_model, self.folder, 256)

    def test_before_download(self):
        from types import SimpleNamespace
        from fast import drafting, model

        make(self.folder, "EM")
        with patch.object(model, "find_model", side_effect=AssertionError):
            for source in (self.folder, "nvidia/Nemotron-Labs-Cascade-3-30B-A3B@main"):
                a = SimpleNamespace(model=source, context=256, spread=True, rounding="text", form=[])
                with self.assertRaisesRegex(Refused, "without --spread"):
                    model.convert(a, {}, None)
        path = self.folder / "old.litertlm"
        self.command("model", self.folder, path, "--bits", "4", "--scales", "128", "--no-test", "--threads", "1")
        old = read_lm.read(path)
        self.assertEqual(old.config.mixture.block, 32)
        with patch.object(drafting, "find_model", side_effect=AssertionError):
            with self.assertRaisesRegex(Refused, "^This tool cannot add a draft model to Nemotron-H with experts[.]$"):
                drafting.draft(SimpleNamespace(old=path, drafter=None), {})

    def test_small_probabilities(self):
        from fast.grouped_experts import choice

        mixture = to_config(settings("EM") | EXPERTS, 256).mixture
        logits = -np.arange(44., 52.)[None]
        selected, shares = choice(logits, mixture, np.zeros(8), stored=True, exact=True)
        np.testing.assert_array_equal(selected, [[0, 1, 2]])
        p = 1 / (1 + np.exp(-logits[:, :3]))
        np.testing.assert_allclose(shares, p / (p.sum() + 1e-20) * 2.5, rtol=1e-14)

    def test_graph_faults(self):
        c = to_config(settings("EM*E") | EXPERTS, 256)
        write, each, add = moe_layer.write, Graph.each, Graph.add

        def routed(call, layer, x):
            g = call.g
            start = len(g.sub.operators)
            y = write(call, layer, x)
            if layer or not call.decode:
                return y
            ops = {g.model.schema.operatorCodes[o.opcodeIndex].builtinCode: o for o in g.sub.operators[start:]}
            if fault == "bias":
                ops[OP.DIV].inputs[0] = ops[OP.SUM].inputs[0] = ops[OP.TOPK_V2].outputs[0]
            if fault == "no division":
                ops[OP.MUL].inputs[0] = ops[OP.DIV].inputs[0]
            if fault == "factor":
                ops[OP.MUL].inputs[1] = g.number(1)
            if fault == "no shared":
                g.omit = y
            # Keep only live operators so even the unnormalized graph reaches the numerical proof.
            needed = {y}
            for op in reversed(g.sub.operators[start:]):
                if needed.intersection(op.outputs):
                    needed.update(op.inputs)
                else:
                    g.sub.operators.remove(op)
            return y

        def square(g, code, x, options=None):
            return x if fault == "no square" and code == OP.SQUARE else each(g, code, x, options)

        def plus(g, x, y):
            return y if y == getattr(g, "omit", None) else add(g, x, y)

        for fault in ("bias", "no division", "factor", "no shared", "no square"):
            with self.subTest(fault=fault), patch.object(moe_layer, "write", routed), patch.object(Graph, "each", square), patch.object(Graph, "add", plus):
                with self.assertRaises(Differs):
                    proof(c)

    def test_weight_faults(self):
        from fast.check_rounding import compare_with_original

        weights = make(self.folder, "E*MEE")
        path = self.folder / "small.litertlm"
        self.command("model", self.folder, path, "--bits", "4", "--context", "256", "--no-test", "--threads", "1")
        file = File(path)
        self.assertTrue(compare_with_original(file, self.folder, 1).passed)
        config = (self.folder / "config.json").read_text()
        for fault in ("exchanged", "other router"):
            changed = weights.copy()
            if fault == "exchanged":
                for part in ("up", "down"):
                    a, b = (f"backbone.layers.0.mixer.experts.{e}.{part}_proj.weight" for e in (1, 2))
                    changed[a], changed[b] = weights[b], weights[a]
            else:
                changed["backbone.layers.0.mixer.gate.weight"] = weights["backbone.layers.3.mixer.gate.weight"]
            write_original(self.folder, "llama", changed)
            (self.folder / "config.json").write_text(config)
            result = compare_with_original(file, self.folder, 1)
            self.assertFalse(result.passed)
            self.assertIn("expert 1" if fault == "exchanged" else "expert_router", result.sentence)


def original_scores(original, ids):
    """Run the unrounded checkpoint through the plain decoder in double precision."""
    c = original.config

    class Matrix:
        def __init__(self, w):
            self.w = w.rows(0, w.shape[0]).astype("f8")

        def times(self, x):
            return x @ self.w.T

    def weight(name):
        if name.endswith(".moe"):
            return lambda x: plain(c, weight, name[:-3], x, stored=False)
        if name in original.vectors:
            return np.frombuffer(original.vectors[name].codes(0, 1), "<f4").astype("f8")
        w = original.weights[name]
        return w if isinstance(w, read_hf.Bank) else Matrix(w)

    return scores(c, ids, weight, weight("embed").w[ids])


def scores(c, ids, weight, vectors):
    n = len(ids)
    empty = lambda *args: np.zeros((c.kv_heads, n, c.head_dim))
    p = np.arange(n)
    steps = reference.decoder(c, weight, vectors, p, p, np.tri(n, dtype="?"), empty, empty, history=reference.before_a_text(c))
    return list(steps)[-1]


def independently(weights, pattern, ids):
    """Token loop in checkpoint coordinates. State axes are head, channel, state."""
    w = {key: value.astype("f8") for key, value in weights.items()}
    states, conv, past, outputs = {}, {}, {}, []
    silu = lambda x: x / (1 + np.exp(-x))
    rms = lambda x: x / np.sqrt(np.mean(x*x, -1, keepdims=True) + 1e-5)

    for token in ids:
        h = w["backbone.embeddings.weight"][token]
        for i, b in enumerate(pattern):
            prefix = f"backbone.layers.{i}."
            x = rms(h) * w[prefix + "norm.weight"]
            m = lambda key: w[prefix + "mixer." + key]

            def dense(key):
                up = m(key + "up_proj.weight") @ x
                return m(key + "down_proj.weight") @ np.maximum(0, up)**2

            if b == "E":
                p = 1 / (1 + np.exp(-(m("gate.weight") @ x)))
                chosen = np.argsort(-(p + m("gate.e_score_correction_bias")))[:3]
                portion = p[chosen] / (sum(p[chosen]) + 1e-20) * 2.5
                y = sum(s * dense(f"experts.{e}.") for e, s in zip(chosen, portion)) + dense("shared_experts.")
            elif b == "-":
                y = dense("")
            elif b == "*":
                q, k, v = [(m(part + "_proj.weight") @ x).reshape(-1, 16) for part in "qkv"]
                past.setdefault(i, []).append((k, v))
                heads = []
                for j, query in enumerate(q):
                    logits = np.array([query @ key[j//2] / 4 for key, _ in past[i]])
                    a = np.exp(logits - logits.max())
                    heads.append(sum(t * value[j//2] for t, (_, value) in zip(a / a.sum(), past[i])))
                y = m("o_proj.weight") @ np.concatenate(heads)
            else:
                z, mixed, time = np.split(m("in_proj.weight") @ x, [64, 256])
                taps = conv.setdefault(i, np.zeros((192, 4)))
                taps[:, :-1], taps[:, -1] = taps[:, 1:].copy(), mixed
                u, key, query = np.split(silu((taps * m("conv1d.weight")[:, 0]).sum(1) + m("conv1d.bias")), [64, 128])
                state = states.setdefault(i, np.zeros((4, 16, 32)))
                dt = np.log1p(np.exp(time + m("dt_bias")))
                heads = []
                for j, row in enumerate(u.reshape(4, 16)):
                    state[j] *= np.exp(-dt[j] * np.exp(m("A_log")[j]))
                    state[j] += dt[j] * np.outer(row, key.reshape(2, 32)[j//2])
                    heads.append(state[j] @ query.reshape(2, 32)[j//2] + m("D")[j] * row)
                gated = np.concatenate(heads) * silu(z)
                y = m("out_proj.weight") @ (m("norm.weight") * rms(gated.reshape(2, 32)).ravel())
            h = h + y
        outputs.append(w["lm_head.weight"] @ (rms(h) * w["backbone.norm_f.weight"]))
    return np.array(outputs)


def cpu_product(matrix, x):
    from ai_edge_litert.interpreter import Interpreter
    from fast.graph import Model, filled, tfl

    model = Model()
    g = model.graph("dot")
    inputs = g.tensor([1, matrix.columns])
    kind = tfl.TensorType.INT4 if matrix.bits == 4 else tfl.TensorType.INT8
    weight = g.tensor([matrix.rows, matrix.columns], kind)
    t = g.sub.tensors[weight]
    t.buffer = model.buffer(matrix.codes.tobytes())
    if matrix.block:
        scales = g.tensor(list(matrix.scales.shape), tfl.TensorType.FLOAT16)
        g.sub.tensors[scales].buffer = model.buffer(matrix.raw_scales.tobytes())
        t.quantization.detailsType = tfl.QuantizationDetails.BlockwiseQuantization
        t.quantization.details = filled(tfl.BlockwiseQuantizationT(), scales=scales, zeroPoints=-1, blockSize=matrix.block)
    else:
        t.quantization.scale = matrix.scales.ravel()
        t.quantization.zeroPoint = np.zeros(matrix.rows, "i8")
    model.signature(g, {"x": inputs}, {"y": g.linear(inputs, weight)})
    run = Interpreter(model_content=model.serialize(), num_threads=1).get_signature_runner("dot")
    return np.concatenate([run(x=row[None])["y"] for row in x.astype("f4")])
