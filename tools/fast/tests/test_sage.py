"""Small Sage-NCP checkpoint, full-prefix author and stateful file."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import replace
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from fast import check_original, check_written, hybrid_proof, metadata, pack, quantize, sage_graph, sage_reference, sage_weights
from fast.bailing_file import reread
from fast.check_run import Program
from fast.decoder import write_graph
from fast.check_file import File
from fast.errors import Differs, Refused
from fast.prove import Weights
from fast.prove_new import prove_graph
from fast.hf_config import to_config
from fast.read_hf import read_model
from fast.record import Config
from tests.test_original import Folder, run_model, write_original

# SAGE_SOURCE names a folder with the config.json and the Python files of internlm/Sage-NCP-Preview-9B-Instruct.
AUTHOR = Path(os.environ.get("SAGE_SOURCE") or "no-such-folder")
SMALL = dict(model_type="sage_ncp", architectures=["SageNCPForCausalLM"], hidden_size=64, intermediate_size=96,
             num_attention_heads=2, q_lora_rank=64, kv_lora_rank=64, qk_head_dim=24, qk_pos_emb_head_dim=8,
             v_head_dim=32, linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=128,
             linear_value_head_dim=32, linear_conv_kernel_dim=4, encoder_layers=4, predictor_layers=5, decoder_layers=4,
             num_codebooks=4, codebook_size=16, chunk_size=4, max_position_embeddings=128, pad_token_id=0,
             vocab_size=128, eos_token_id=2, rotary_base=10000000., mla_rotary_percent=1., layernorm_epsilon=1e-6,
             self_mudd_block_size=4, cross_mudd_block_size=4, encoder_cross_num_sources=2, predictor_cross_num_sources=3,
             mudd_epsilon=1e-6, cross_mudd_epsilon=1e-6, concept_route_epsilon=1e-5, rms_norm_eps=1e-6,
             rope_parameters=dict(rope_type="yarn", factor=32., original_max_position_embeddings=8))


def fixture(folder):
    rng = np.random.default_rng(108)
    c = to_config(SMALL)
    matrices = {}
    for key, name, shape, how, _ in sage_weights.layout(c):
        if how == "split":
            shape = c.channels + c.linear_heads * (c.linear_value + 2), c.hidden
        center = 1. if key.endswith(("_fusion", "_content_norm", "_pos_norm")) or key == "fusion_alpha" else 0.
        if key.endswith(("_output_norm", "_post")):
            center = -.9
        scale = .3 if how == "filter" or key.endswith(("_static", "_gate")) else .06
        matrices[name] = np.asarray(rng.normal(center, scale, shape), "<f4")
    matrices["model.concept_vq_pred_norm.weight"] = np.zeros(c.hidden, "<f4")
    write_original(folder, "llama", matrices)
    (folder / "config.json").write_text(json.dumps(SMALL))
    return matrices


@contextmanager
def author():
    import torch

    # Only the base classes and return type need Transformers. All arithmetic is the author's.
    package = ModuleType("sage_author")
    package.__path__ = [str(AUTHOR)]
    stub = ModuleType("transformers")
    stub.GenerationMixin, stub.PreTrainedModel, stub.PretrainedConfig = object, torch.nn.Module, object
    modules = dict(transformers=stub, sage_author=package)
    modules["transformers.modeling_outputs"] = SimpleNamespace(CausalLMOutput=object)
    options = "TE_MLA_PROJ MLA_TE_INPUT_NORM TE_MLP_FC1 GDN_TE_OUT_NORM TE_FINAL_NORM COMPILE_CROSS_ROUTER TRITON_CROSS_MUDD"
    with patch.dict(sys.modules, modules), patch.dict(os.environ, {"SAGE_NCP_" + k: "0" for k in options.split()}), torch.no_grad():
        yield


def author_scores(weights, tokens):
    import torch

    with author():
        source = importlib.import_module("sage_author.modeling_sage_ncp")
        model = source.SageNCPBackbone(SimpleNamespace(**SMALL, rope_scaling=SMALL["rope_parameters"]))
        model.load_state_dict({k[6:]: torch.from_numpy(v) for k, v in weights.items() if k.startswith("model.")})
        y = model.eval()(torch.tensor([list(tokens)]))
        return torch.nn.functional.linear(y[0], torch.from_numpy(weights["lm_head.weight"])).numpy()


def rounded_author(checkpoint, c, w):
    result = {k: v.copy() for k, v in checkpoint.items()}
    for key, name, shape, how, at in sage_weights.layout(c):
        if how in ("split", "matrix"):
            result[name][at:at+shape[0]] = w[key]
    return result


class TinyProgram(Program):
    """The tiny file fits one interpreter per depth in memory."""
    def __init__(self, graph, signature):
        super().__init__(graph, signature)
        self.runners = {}

    def run(self, d, values, threads):
        self.ready = self.runners.get(d, (None, None))
        result = super().run(d, values, threads)
        self.runners[d] = self.ready
        return result


def compare_file(path, original, checkpoint, ids):
    file = File(path)
    checks = {}
    for name, line in hybrid_proof.check(path, original, 1):
        if not line.passed:
            raise AssertionError(line)
        checks[name] = line
    programs = {k: TinyProgram(file.decoder, k) for k in file.decoder.signatures}
    c = original.config
    new = reread(path, write_graph(c, lengths=[8]), original.weights | original.vectors)
    w = {k: hybrid_proof.unpack(m) for k, m in new.matrices.items()}
    plain = sage_reference.decode(c, w, ids)[0]
    if AUTHOR.exists() and importlib.util.find_spec("torch"):
        expected = author_scores(rounded_author(checkpoint, c, w), ids)
        np.testing.assert_allclose(plain, expected, atol=2e-5, rtol=2e-5)
    else:
        expected = plain
    gaps = []
    for pieces in ([1]*len(ids), [8, 3, 1, 5] + [1]*(len(ids)-17)):
        at, cache, worst = 0, {}, 0.
        for n in pieces:
            name = "decode" if n == 1 else "prefill_8"
            logits, cache = hybrid_proof.interpreted(new.model, programs, 1, name, ids[at:at+n], at, cache)
            at += n
            if n == 1:
                worst = max(worst, float(np.max(np.abs(logits.ravel()-expected[at-1]))))
                np.testing.assert_allclose(logits.ravel(), expected[at-1], atol=2e-5, rtol=2e-5)
        gaps.append(worst)
    return gaps, checks["kernels"].details["largest_difference"]


def compare_prompts(path):
    import litert_lm as lm

    parts = ["word7<unk>word4<|start|>word2", "<|start|>word3<|start|>word4", "<|start|>word5<|start|>word6"]
    greedy = lm.SamplerConfig(top_k=1, top_p=1., temperature=0., seed=1)
    with tempfile.TemporaryDirectory() as cache, lm.Engine(
        str(path), backend=lm.Backend.CPU(thread_count=2), cache_dir=cache, max_num_tokens=128
    ) as engine:
        def score(parts):
            with engine.create_session(apply_prompt_template=False, sampler_config=greedy, max_output_tokens=8) as session:
                for part in parts:
                    session.run_prefill([part])
                return session.run_text_scoring([f"word{i}" for i in range(125)]).scores

        np.testing.assert_allclose(score(parts), score(["".join(parts)]), atol=2e-5, rtol=0)


REPLY = """
import json, sys
import litert_lm as lm
greedy = lm.SamplerConfig(top_k=1, top_p=1., temperature=0., seed=1)
with lm.Engine(sys.argv[1], backend=lm.Backend.GPU(), cache_dir=":nocache", activation_data_type=lm.ActivationDataType.FLOAT32) as engine:
    # The reply comes first, from a fresh engine.
    with engine.create_session(apply_prompt_template=False, sampler_config=greedy, max_output_tokens=24) as session:
        session.run_prefill([sys.argv[2]])
        reply = session.run_decode().texts[0]
    with engine.create_session(apply_prompt_template=False) as session:
        session.run_prefill([sys.argv[2]])
        print("REPLY " + json.dumps([[float(x) for x in session.run_text_scoring([sys.argv[3]]).token_scores[0]], reply]))
"""


class Sage(Folder):
    @unittest.skipUnless(AUTHOR.exists(), "needs SAGE_SOURCE")
    def test_published(self):
        settings = json.loads((AUTHOR / "config.json").read_text())
        c = to_config(settings)
        defaults = dict(encoder_cross_num_sources=None, predictor_cross_num_sources=None, validation_status="passed", rope_scaling=None)
        self.assertEqual(to_config(settings | defaults), c)
        self.assertEqual((c.depths, c.banks, c.books, len(c.conv_layers)), ((8, 16, 8), (3, 5), 32, 24))
        self.assertEqual(Config.from_dict(c.as_dict()), c)

    @unittest.skipUnless(AUTHOR.exists() and importlib.util.find_spec("torch"), "needs SAGE_SOURCE and torch")
    def test_frequencies(self):
        settings = json.loads((AUTHOR / "config.json").read_text())
        with author():
            rotary = importlib.import_module("sage_author.rotary_sage_ncp")
            for changes in ({}, dict(factor=1., attention_factor=1.), dict(truncate=False)):
                rope = settings["rope_parameters"] | changes
                c = to_config(settings | dict(rope_parameters=rope))
                expected, gain = rotary.yarn_frequencies(SimpleNamespace(**settings, rope_scaling=rope), "cpu")
                np.testing.assert_array_equal(c.frequencies, expected.numpy())
                self.assertEqual(c.rope_gain, gain)

    def test_defaults(self):
        settings = SMALL | dict(encoder_cross_num_sources=None, predictor_cross_num_sources=None, validation_status="passed")
        for a, b in (("rope_scaling", "rope_parameters"), ("rope_parameters", "rope_scaling")):
            self.assertEqual(to_config(settings | {a: None, b: SMALL["rope_parameters"]}), to_config(SMALL))

    def test_default_architecture(self):
        settings = SMALL.copy()
        del settings["architectures"]
        self.assertEqual(to_config(settings), to_config(SMALL))
        for value in (None, ["Other"]):
            with self.assertRaises(Refused):
                to_config(settings | dict(architectures=value))

    def test_widths_before_weights(self):
        write_original(self.folder, "llama")
        for key in ("q_lora_rank", "kv_lora_rank"):
            (self.folder / "config.json").write_text(json.dumps(SMALL | {key: 48}))
            with patch("fast.read_hf.read_model") as read, self.assertRaisesRegex(Refused, "48 columns.*--bits 8") as why:
                run_model(self.folder, self.folder / "bad.litertlm", "--bits", 4)
            read.assert_not_called()
            self.assertNotIn("--rounding text", str(why.exception))

    def test_weights(self):
        weights = fixture(self.folder)
        for key in ("model.fusion_alpha", "model.encoder.layers.0.attention.in_proj.weight", "model.codebooks.1", "unknown"):
            with self.subTest(key=key):
                write_original(self.folder, "llama", weights | {key: np.zeros(2, "<f4")})
                (self.folder / "config.json").write_text(json.dumps(SMALL))
                with self.assertRaises(Refused):
                    read_model(self.folder)

    def test_refused(self):
        for key, value in dict(attention_output_gate=True, concept_merge_mode="softmax", num_hidden_layers=12,
                               use_cache=True, cross_mudd_block_size=2, encoder_cross_num_sources=3,
                               concept_route_epsilon=1e-6, linear_key_head_dim=64, linear_num_key_heads=3,
                               sliding_window=8, v_head_dim=16, rope_scaling=SMALL["rope_parameters"] | {"truncate": True},
                               partial_rotary_factor=.5, tie_word_embeddings=True,
                               rope_parameters=SMALL["rope_parameters"] | {"mscale_all_dim": 1.}).items():
            with self.subTest(key=key), self.assertRaises(Refused):
                to_config(SMALL | {key: value})

    @unittest.skipUnless(AUTHOR.exists() and importlib.util.find_spec("torch"), "needs SAGE_SOURCE and torch")
    def test_author(self):
        from fast.check_agreement import next_scores
        w = fixture(self.folder)
        ids = np.random.default_rng(6).integers(128, size=25)
        plain = next_scores(read_model(self.folder), ids, 1)
        np.testing.assert_allclose(plain, author_scores(w, ids), atol=2e-5, rtol=2e-5)

    def test_file(self):
        checkpoint = fixture(self.folder)
        original = read_model(self.folder)
        ids = np.random.default_rng(6).integers(128, size=25)
        for bits in (4, 8):
            with self.subTest(bits=bits):
                path = self.folder / f"sage{bits}.litertlm"
                code, told = run_model(self.folder, path, "--bits", bits, "--context", 128, "--prompt-lengths", "8")
                self.assertEqual(code, 0, told)
                self.assertIn("every byte as computed", told)
                compare_file(path, original, checkpoint, ids)
                if importlib.util.find_spec("litert_lm"):
                    compare_prompts(path)


class Written(Folder):
    def setUp(self):
        super().setUp()
        with patch.dict(SMALL, encoder_layers=1, predictor_layers=4, decoder_layers=1, predictor_cross_num_sources=2):
            fixture(self.folder)
        self.original = read_model(self.folder, 64)
        self.c = self.original.config
        self.sections, _, self.chat = metadata.describe(self.folder, self.c)
        pool = self.enterContext(ThreadPoolExecutor(2))
        self.w = dict(quantize.rounded(self.original.weights, 8, pool)) | self.original.vectors

    def write(self, name, graph, describe=None):
        path = self.folder / (name + ".litertlm")
        pack.write_file(path, graph, self.w, self.sections, {"prefer_activation_type": "fp32"}, describe=describe, runtime="0.21.0")
        return path

    def test_gpu_conditions(self):
        """A GPU takes no tensor joined to a slice of itself, and reads the codebooks only in the section of the graph."""
        graph, books = File(self.write("conditions", write_graph(self.c, lengths=[8]))).decoder, set()
        for name in graph.signatures:
            sub = graph.subgraph(name)
            slices = {op.outputs[0]: op.inputs[0] for op in sub.operators if graph.name(op) in ("SLICE", "STRIDED_SLICE")}
            for op in sub.operators:
                if graph.name(op) == "CONCATENATION":
                    self.assertFalse([i for i in op.inputs if slices.get(i) in op.inputs], f"{name} joins a tensor to a slice of itself")
            for tensor in sub.tensors:
                if tensor.name.startswith(b"book_"):
                    books.add((name, tensor.name))
                    self.assertFalse(tensor.externalBuffer, f"{name} reads {tensor.name.decode()} from another section")
                    self.assertTrue(tensor.buffer)
        self.assertEqual(len(books), self.c.books * len(graph.signatures))

    @unittest.skipUnless(os.environ.get("VK_DRIVER_FILES") and importlib.util.find_spec("litert_lm"), "name a Vulkan driver with VK_DRIVER_FILES")
    def test_gpu_reply(self):
        """A prompt longer than its graph, then single tokens past several groups of four, against the plain decoder with the numbers of the file."""
        # A prompt graph this short also runs with the software driver llvmpipe.
        path = self.write("reply", write_graph(self.c, lengths=[4]))
        prompt, rest = [1, 10, 1, 33, 1, 57, 1, 80, 1, 104, 1], [10 + 7 * i % 110 if i % 2 else 1 for i in range(1, 23)]
        texts = ["".join("<|start|>" if i == 1 else f"word{i - 3}" for i in tokens) for tokens in (prompt, rest)]
        done = subprocess.run([sys.executable, "-c", REPLY, str(path), *texts], capture_output=True, text=True, timeout=300)
        line = next((x for x in done.stdout.splitlines() if x.startswith("REPLY ")), None)
        self.assertIsNotNone(line, done.stderr[-800:])
        scores, reply = json.loads(line[6:])
        number = {"<unk>": 0, "<|start|>": 1, "<|end|>": 2}
        reply = [number[x] if x in number else int(x[4:]) + 3 for x in re.findall(r"<[^>]*>|word[0-9]+", reply)]
        found = hybrid_proof.stored(hybrid_proof.opened(path), self.original.weights | self.original.vectors, prompt_omits=("head", "decoder_norm"))
        numbers = {name: hybrid_proof.unpack(m) for name, m in found.items()}

        def plain(tokens):
            x = sage_reference.decode(self.c, numbers, np.array([*prompt, *tokens[:-1]]))[0][len(prompt) - 1:].astype("f8")
            return (x - np.log(np.exp(x).sum(1, keepdims=True)))[np.arange(len(tokens)), tokens], x.max(1) - x[np.arange(len(tokens)), tokens]

        np.testing.assert_allclose(scores, plain(rest)[0], atol=1e-4, rtol=0)
        self.assertGreaterEqual(len(reply), 4)
        self.assertLess(plain(reply)[1].max(), 1e-4, reply)

    def test_two_files(self):
        from fast.check import test_report

        path = self.write("old", write_graph(self.c, lengths=[8]))
        new = self.folder / "new.litertlm"
        new.write_bytes(path.read_bytes())
        report = test_report(path, new, threads=2, no_gpu=True, tell=lambda _: None)
        self.assertEqual(report["exit"], 0, report)
        self.assertIn("logits", [line["name"] for line in report["checks"]])

    def test_prompt_lengths(self):
        from fast.check_logits import Comparison
        from fast.check_weights import compare_weights

        old = File(self.write("old", write_graph(self.c, lengths=[8])))
        new = File(self.write("new", write_graph(self.c, lengths=[4])))
        weights = compare_weights(old, new, 2)
        self.assertTrue(weights.passed, weights)
        for line in Comparison(old, new, 2).run():
            self.assertTrue(line.passed, line)

    def test_codebook_order(self):
        from fast.check_weights import compare_weights

        def move(model):
            for sub in model.subgraphs:
                ops = sub.operators
                books = [i for i, op in enumerate(ops) if len(op.inputs) == 2 and sub.tensors[op.inputs[1]].name in ("book_0", "book_1")]
                if books:
                    first, second = books
                    ops.insert(second, ops.pop(first))

        graph = write_graph(self.c, lengths=[4])
        old = File(self.write("old", graph))
        new = File(self.write("new", graph, move))
        line = compare_weights(old, new, 2)
        self.assertTrue(line.passed, line)

    def test_live_codebook(self):
        from fast.check_weights import compare_weights
        from fast.delta_block import times

        def change(g, x, table, left=False):
            if g.sub.tensors[table].name == "weight:book_0":
                times(g, x, table)  # No reader.
                table = g.add(table, g.number(1))
            return times(g, x, table, left)

        old = File(self.write("old", write_graph(self.c, lengths=[4])))
        with patch.object(sage_graph.delta_block, "times", change):
            new = File(self.write("new", write_graph(self.c, lengths=[4])))
        line = compare_weights(old, new, 2)
        self.assertFalse(line.passed, line)
        self.assertIn("codebook", line.sentence)

    def test_codebook_bytes(self):
        from fast.check_weights import compare_weights

        graph = write_graph(self.c, lengths=[4])
        old = File(self.write("old", graph))
        book = self.w["book_3"]
        codes = book.codes

        def changed(start, count):
            data = bytearray(codes(start, count))
            data[-4] ^= 1
            return bytes(data)

        with patch.object(book, "codes", changed):
            new = File(self.write("new", graph))
        line = compare_weights(old, new, 2)
        self.assertFalse(line.passed, line)
        self.assertIn("codebook", line.sentence)

    def test_output_bias(self):
        linear = sage_graph.SageCall.linear

        def biased(call, x, name, rows):
            if name == "head":
                g = call.g
                return g.linear(x, g.weight(name, [rows, self.c.hidden]), g.constant(np.ones(rows), [rows]))
            return linear(call, x, name, rows)

        with patch.object(sage_graph.SageCall, "linear", biased):
            path = self.write("bias", write_graph(self.c, lengths=[8]))
        name, line = next(hybrid_proof.check(path, self.original, 2))
        self.assertEqual(name, "weights")
        self.assertFalse(line.passed, line)
        self.assertIn("bias", line.sentence)

    def test_decode_reset(self):
        chunks = sage_graph.Chunks.__init__

        def reset(self, call, encoded, bank):
            chunks(self, call, encoded, bank)
            if call.decode:
                g = call.g
                second = g.op(sage_graph.OP.EQUAL, [call.input_pos, g.integers([7])], [1], sage_graph.BOOL)
                self.positions = g.select(second, g.integers([0]), self.positions)

        with patch.object(sage_graph.Chunks, "__init__", reset):
            path = self.write("reset", write_graph(self.c, lengths=[4]))
        lines = dict(hybrid_proof.check(path, self.original, 2))
        self.assertFalse(lines["logits"].passed, lines)

    def test_whole_cache(self):
        from fast.check_logits import Comparison
        result = sage_graph.SageCall.result

        def overwrite(call, name, x):
            if name.startswith("kv_cache_k_"):
                g = call.g
                x = g.update(x, g.number(1, [1, 1, 1, 1]), g.integers([0, 0, 19, 0]))
            result(call, name, x)

        old = File(self.write("old", write_graph(self.c, lengths=[4])))
        with patch.object(sage_graph.SageCall, "result", overwrite):
            new = File(self.write("new", write_graph(self.c, lengths=[4])))
        line, _ = Comparison(old, new, 2).run()
        self.assertFalse(line.passed, line)
        self.assertIn("kv_cache_k_", line.sentence)

    def test_predictor_port(self):
        from fast.check_logits import Comparison
        port = sage_graph.SageCall.port

        def early(call, name, shape, *args):
            if name == "tokens":
                port(call, "kv_cache_k_4", [1, call.c.kv_heads, call.c.cache, call.c.head_dim])
            if name == "kv_cache_k_4":
                return call.inputs[name]
            return port(call, name, shape, *args)

        old = File(self.write("old", write_graph(self.c, lengths=[8])))
        with patch.object(sage_graph.SageCall, "port", early):
            new = File(self.write("new", write_graph(self.c, lengths=[4])))
        for line in Comparison(old, new, 2).run():
            self.assertTrue(line.passed, line)

    def test_prefill_reset(self):
        chunks = sage_graph.Chunks.__init__

        def reset(self, call, encoded, bank):
            chunks(self, call, encoded, bank)
            if not call.decode:
                self.positions = call.g.subtract(self.positions, call.g.slice(self.positions, [0], [1]))

        with patch.object(sage_graph.Chunks, "__init__", reset):
            path = self.write("reset", write_graph(self.c, lengths=[4]))
        lines = dict(hybrid_proof.check(path, self.original, 2))
        self.assertFalse(lines["logits"].passed, lines)

    def test_damage(self):
        chunks, mla = sage_graph.Chunks.__init__, sage_graph.SageCall.mla

        def summary(self, call, encoded, bank):
            chunks(self, call, encoded, [bank[0], bank[0]])

        def reset(self, call, encoded, bank):
            chunks(self, call, encoded, bank)
            self.positions = call.g.subtract(self.positions, call.g.slice(self.positions, [0], [1]))

        def exchange(self, i, q, k):
            return mla(self, i, k, q)

        def transpose(model):
            for graph in model.subgraphs:
                for op in graph.operators:
                    if len(op.inputs) == 2 and graph.tensors[op.inputs[1]].name == "book_0":
                        op.builtinOptions.adjY = True

        clean = write_graph(self.c, lengths=[8])
        for fault, change in (
            ("clean", None),
            ("summary", patch.object(sage_graph.Chunks, "__init__", summary)),
            ("book", patch.object(self.w["book_0"], "codes", lambda start, n: bytes(4*n*16))),
            ("exchange", patch.object(sage_graph.SageCall, "mla", exchange)),
            ("gain", None),
            ("transpose", None),
            ("reset", patch.object(sage_graph.Chunks, "__init__", reset)),
        ):
            with self.subTest(fault=fault):
                with change or nullcontext():
                    graph = write_graph(replace(self.c, rope_gain=1.) if fault == "gain" else self.c, lengths=[8])
                    path = self.write(fault, graph, transpose if fault == "transpose" else None)
                    if fault == "reset":
                        with self.assertRaises(Differs):
                            prove_graph(write_graph(self.c, lengths=[64, 16]), self.c, Weights({k: w.shape for k, w in self.w.items()}))
                if fault == "transpose":
                    result = check_written.compare(path, self.w, clean)
                    self.assertFalse(result["same"])
                    self.assertIn("operators", result["after"]["why"])
                lines = {}
                for name, line in check_original.checks(path, self.chat, self.original, 2):
                    lines[name] = line
                    if not line.passed or name == "limits":
                        break
                if fault == "clean":
                    self.assertEqual(list(lines), ["weights", "kernels", "logits", "control", "limits"], lines)
                    self.assertTrue(all(line.passed for line in lines.values()), lines)
                else:
                    failed = [k for k, line in lines.items() if not line.passed]
                    self.assertEqual(failed, ["weights" if fault == "book" else "logits"], lines)
