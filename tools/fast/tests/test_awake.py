"""Prove the extra reads, damage each part, and compare every score and cache bit on a CPU."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from copy import copy
from dataclasses import replace
from io import StringIO
from pathlib import Path
from runpy import run_path
from unittest.mock import patch

import litert_lm as lm
import numpy as np

from fast import awake, forms, metadata, pack
from fast.arguments import form_name
from fast.check_expert_weights import tables_by_layer
from fast.check_file import File
from fast.check_logits import Question, Text, ask
from fast.check_run import Program
from fast.check_weights import compare_weights
from fast.container import Source
from fast.decoder import build, write_graph
from fast.parts import Form
from fast.errors import Refused
from fast.expert_weights import Tables
from fast.experts import branches
from fast.graph import packed, tfl
from fast.moe import MOE
from fast.old_graph import Model
from fast.prove import LIMIT
from fast.prove_new import prove_graph
from fast.read_hf import shapes
from fast.record import ExpertConfig, Mixture
from tests.test_dense_inside import Squared, matrix
from tests.test_expert_checks import byte_tokenizer
from tests.test_moe_layer import stand_weights
from tests.test_original import Folder, write_original
from tests.test_plain_mixtures import bank

LONG = 512
LAYERS = tuple(i for i in range(19) if i not in (4, 12))
PLAIN = {"input": "tokens", "end": "logits"}
ON = PLAIN | {"experts": "awake"}
NAME = "experts.awake"


def config(dense=False, gate=True, inside=0):
    cls = ExpertConfig if gate else Squared
    options = dict(shares="all") if dense else {} if gate else dict(shares="sigmoid", gate=False, bias=True, total=2.5)
    mixture = Mixture(4, 2, 32, bits=4 if gate else 8, block=32, inside=inside, **options)
    return cls(layers=19, hidden=32, heads=2, kv_heads=1, head_dim=16, ffn=32, vocab=259, cache=544, theta=1e4, norm_eps=1e-6,
               expert_layers=LAYERS, shared_layers=LAYERS if dense else (), gated_shared=LAYERS if dense else (), shared_width=32, mixture=mixture)


def weights(c, path, pool):
    rng = np.random.default_rng(42)
    tables = Tables(c.mixture, pool, 1)
    values = {k: rng.normal(1. if k.endswith("norm") else 0., .05, shape).astype("f4") for k, shape in shapes(c).items()}
    matrices = {k: matrix(k, v.reshape(-1, v.shape[-1]), path) for k, v in values.items() if v.ndim < 3}
    for k, v in values.items():
        if v.ndim == 3:
            dense = matrices.pop(k.replace(".expert_", ".")) if c.mixture.inside else None
            matrices.update(tables.tables(k, bank(k, v, path), dense))
    return matrices


class Answers(Folder):
    def runtime(self, path, c):
        # The debugger exposes complete logits and both caches, including the unused slots.
        with patch.object(lm.ExperimentalFlags, "enable_debugger", True):
            with lm.Engine(str(path), backend=lm.Backend.CPU(thread_count=1), max_num_tokens=c.cache, cache_dir=str(self.folder), enable_ynnpack=False) as engine:
                front, rest = "abcdefgh" * 64, " ten tokens"
                ids = engine.tokenize(front) + engine.tokenize(rest)
                self.assertEqual(len(ids), LONG + 11)
                with engine.create_session(apply_prompt_template=False) as session:
                    session.run_prefill([front])
                    scores = session.run_text_scoring([rest]).token_scores[0]
                    self.assertEqual(len(scores), 11)
                    result = {}
                    for p in session.get_debug_artifacts().tensor_paths:
                        if "_post_" in p.name:
                            data = p.read_bytes()
                            result[p.name] = data[8 + int.from_bytes(data[:8], "little"):]
        self.assertEqual(sum("prefill_512_post_kv_cache" in k for k in result), c.layers * 2)
        self.assertEqual(sum("prefill_512_post_logits" in k for k in result), 1)
        self.assertEqual(sum("decode_post_logits" in k for k in result), 11)
        self.assertTrue(all(len(v) == c.vocab * 4 for k, v in result.items() if "logits" in k))
        self.assertTrue(all(len(v) == c.cache * c.kv_heads * c.head_dim * 4 for k, v in result.items() if "prefill_512_post_kv_cache" in k))
        return ids, result | {"scores": np.asarray(scores).tobytes()}

    def evaluate(self, graph, ids):
        text = Text(np.asarray(ids))
        prompt, decode = (Program(graph, name) for name in ("prefill_512", "decode"))
        self.assertEqual(set(prompt.mixtures.values()), set(LAYERS))
        self.assertEqual(set(tables_by_layer(graph, "prefill_512")), set(LAYERS))
        out = {}

        def keep(q, name, before, after):
            text.cache[name] = after.copy()
            if q.start == 0:
                out[name] = after.tobytes()

        for start in [0, *range(LONG, LONG + 10)]:
            p = decode if start else prompt
            q = Question(p, start, p.count, writes=True)
            ask([q], text, 1, on_cache=keep)
            out[start] = q.answers["logits"].tobytes()
        self.assertEqual(len(out), 2 * (len(LAYERS) + 2) + 11)
        return out

    def test_answers(self):
        for c in (config(True), config(), config(gate=False)):
            with self.subTest(gate=c.mixture.gate, dense=bool(c.shared_layers)):
                self.compare(c)

    def compare(self, c):
        write_original(self.folder, "llama", vocab_size=c.vocab)
        byte_tokenizer(self.folder / "tokenizer.json")
        sections, _, _ = metadata.describe(self.folder, c)
        paths = [self.folder / f"{n}-{c.mixture.gate}-{bool(c.shared_layers)}.litertlm" for n in ("before", "after")]
        counts = []
        with ThreadPoolExecutor(1) as pool:
            matrices = weights(c, paths[0], pool)
            for path, prompt in zip(paths, (PLAIN, ON)):
                graph = write_graph(c, {"prompt": prompt}, (LONG, 1))
                pack.write_file(path, graph, matrices, sections, runtime=forms.EXPERT_RUNTIME)
                counts.append(tfl.Model.GetRootAs(graph, 0).Subgraphs(0).OperatorsLength())
        self.assertEqual(counts[1] - counts[0], 36)
        old, new = map(File, paths)
        line = compare_weights(old, new, 1)
        self.assertTrue(line.passed, line)
        results = []
        for f in (old, new):
            ids, runtime = self.runtime(f.path, c)
            results.append((runtime, self.evaluate(f.decoder, ids)))
        for before, after in zip(*results):
            self.assertEqual(before.keys(), after.keys())
            for key, value in before.items():
                self.assertTrue(value == after[key], key)


class Structure(Folder):
    def test_checkpoint(self):
        from fast import check_original
        from tests import test_expert_checks as checks

        # Fit a chain halfway through the four layers of the small checkpoint fixture.
        author = checks.original(self.folder / "author", 4, 32, 32, True, False)
        path = self.folder / "checked.litertlm"
        form = checks.FORM | {"prompt": ON}
        with patch.object(awake, "EVERY", 2), patch.object(awake, "MIN_TOKENS", checks.LENGTHS[0]), patch.object(checks, "FORM", form):
            chat = checks.write(path, author)
            with patch.object(check_original, "run_lines", lambda *args: checks.graph_lines(path, author)):
                lines = dict(check_original.checks(path, chat, author, 1))
        self.assertEqual(list(lines), "weights awake kernels logits control limits prompts agreement sums answers".split(), lines)
        for name, line in lines.items():
            with self.subTest(check=name):
                self.assertTrue(line.passed, line)

    def test_limit(self):
        c = config(True)
        self.assertEqual(form_name(NAME), NAME)
        with self.assertRaisesRegex(forms.LedgerError, "macOS"):
            forms.choose(c, "", 4, switches=[NAME])
        # Five layers, two ungated matrices of four GiB each.
        c = replace(config(gate=False), hidden=4096, expert_layers=tuple(range(5)), mixture=Mixture(256, 2, 4096, gate=False))
        self.assertEqual(forms.expert_bytes(c), 40 << 30)
        self.assertNotIn("awake", forms.choose(c, "", 8)[0]["prompt"])
        form, _ = forms.choose(c, "", 8, switches=[NAME])
        self.assertEqual(form["prompt"]["awake"], "awake")
        self.assertNotIn("awake", form["decode"])
        with self.assertRaises(forms.LedgerError):
            forms.choose(replace(c, hidden=c.hidden - 1), "", 8, switches=[NAME])
        with self.assertRaises(forms.LedgerError):
            forms.choose(c, "", 8, switches=["decode:" + NAME])
        # With one more piece per layer the tables just cross the threshold.
        c = replace(config(True), hidden=4096, shared_width=4096, mixture=Mixture(100, 2, 4096, bits=4))
        with self.assertRaises(forms.LedgerError):
            forms.choose(c, "", 4, switches=[NAME])
        for order in ([NAME, "experts.with_dense"], ["experts.with_dense", NAME]):
            form, _ = forms.choose(c, "", 4, switches=[*order, "activations.fp16"])
            self.assertEqual(form["prompt"]["awake"], "awake")
            self.assertEqual(form["prompt"]["experts"], "with_dense")

    def test_proof(self):
        c = config(True, inside=1)
        graphs = write_graph(c, {"form": "max", "prompt": ON}, (LONG, 128, 1))
        self.assertLess(prove_graph(graphs, c, stand_weights(c)), LIMIT)
        model = Model(Source(graphs))
        for name in model.signature_names:
            call = model.signature(name)
            self.assertEqual(len(branches(call)), len(LAYERS))
            self.assertEqual(sum(o.kind == MOE for o in call.graph.operators), len(LAYERS) + (24 if name == "prefill_512" else 0))
        c = config()
        short = (511, 128, 1)
        self.assertEqual(write_graph(c, {"prompt": ON}, short), write_graph(c, {"prompt": PLAIN}, short))
        # The final layer ends at the cache here, leaving exactly sixteen expert layers.
        data = write_graph(c, {"prompt": {"experts": "awake"}}, (LONG,))
        self.assertEqual(sum(o.kind == MOE for o in Model(Source(data)).signature("prefill_512").graph.operators), 24)

    def test_faults(self):
        c = config()
        data = write_graph(c, {"prompt": ON}, (LONG,))
        for fault, reason in (
            ("future", "preceding layer"), ("missing", "readers"), ("twice", "preceding layer"),
            ("row", "row by zero"), ("share", "share by zero"), ("scales", "own expert tables"),
            ("two", "one expert"), ("residual", "only to the next mixture"), ("unused", "readers"),
        ):
            with self.subTest(fault=fault):
                model = Model(Source(data))
                graph = model.graph(0)
                ops = graph.operators
                real = [i for i, o in enumerate(ops) if o.kind == MOE and o.inputs[0].shape[1] == LONG]
                start, following = real[7] + 1, real[8]
                first, second = ops[start + 5:start + 7]
                join = ops[following - 1]
                if fault == "future":
                    first.inputs[3:] = ops[following].inputs[3:]
                elif fault == "missing":
                    second.inputs[0] = first.inputs[0]
                    ops.remove(first)
                elif fault == "twice":
                    first.inputs[3:] = second.inputs[3:]
                elif fault in ("row", "share"):
                    mul = ops[start + (1 if fault == "row" else 3)]
                    one = copy(mul.inputs[1])
                    one.values = lambda: np.ones(1, "f4")
                    mul.inputs[1] = one
                elif fault == "scales":
                    first.inputs[4] = second.inputs[4]
                elif fault == "two":
                    first.attributes["num_active_experts"] = 2
                elif fault == "residual":
                    ops[following].inputs[0] = join.inputs[0]
                    residual = ops[following + 1]
                    join.inputs[0], residual.inputs[0] = residual.inputs[0], join.outputs[0]
                elif fault == "unused":
                    join.inputs[1] = join.inputs[0]
                with self.assertRaisesRegex(Refused, reason):
                    model.signature("prefill_512")

    def test_wrong_graph(self):
        with patch.object(awake, "MIN_TOKENS", 1):
            bad = Form(awake="awake", end="logits")
            data = build(config(), (128,), None, None, bad, bad)
        for name in ("prefill_128", "decode"):
            with self.subTest(name=name), self.assertRaisesRegex(Refused, "only in a long prompt"):
                Model(Source(data)).signature(name)

    def test_change_outside_chain(self):
        c = config()
        before = write_graph(c, {"prompt": PLAIN}, (LONG,))
        after = tfl.ModelT.InitFromPackedBuf(write_graph(c, {"prompt": ON}, (LONG,)), 0)
        awake.compare(before, packed(after, b"TFL3"))
        # Reversing an ordinary sum gives identical scores but changes the graph.
        sub = after.subgraphs[0]
        add = next(o for o in sub.operators if after.operatorCodes[o.opcodeIndex].builtinCode == tfl.BuiltinOperator.ADD)
        add.inputs = add.inputs[::-1].copy()
        with self.assertRaisesRegex(Refused, "changes the graph"):
            awake.compare(before, packed(after, b"TFL3"))

    def test_file(self):
        from fast.check import test_report
        from fast.quantize import rounded

        c = replace(config(), layers=11, expert_layers=tuple(range(1, 11)))
        old, new = (self.folder / f"{n}.litertlm" for n in ("old", "new"))
        write_original(self.folder, "llama", vocab_size=c.vocab)
        byte_tokenizer(self.folder / "tokenizer.json")
        sections, _, _ = metadata.describe(self.folder, c)
        with ThreadPoolExecutor(1) as pool:
            matrices = weights(c, old, pool)
            products = {k: v for k, v in matrices.items() if v.bits == 32 and v.shape[0] > 1}
            matrices.update(rounded(products, 8, pool))
            graph = write_graph(c, {"prompt": {"input": "tokens"}}, (LONG, 1))
            pack.write_file(old, graph, matrices, sections, runtime=forms.EXPERT_RUNTIME)
        parser = run_path(str(Path(__file__).parents[1] / "fast.py"))["arguments"]()
        write = parser.parse_args(["file", str(old), str(new), "--form", NAME, "--no-test", "--no-gpu"])
        # Exercise the real size calculation before substituting the size of a large file.
        measure = forms.expert_bytes

        def large(config):
            self.assertEqual(measure(config), measure(c))
            return 1 << 36

        with patch.object(forms, "expert_bytes", large), redirect_stdout(StringIO()) as told:
            self.assertEqual(write.run(write), 0, told.getvalue())
        self.assertIn(NAME, told.getvalue())
        check = File(new).decoder
        self.assertEqual([name for name, line in check.awake_lines() if line.passed], ["awake"])
        look = parser.parse_args(["look", str(new)])
        with redirect_stdout(StringIO()) as told:
            self.assertEqual(look.run(look), 0, told.getvalue())
        self.assertIn(NAME, told.getvalue())

        # Switch two scale inputs in a packed file and check the verdict of the public test.
        data = bytearray(new.read_bytes())
        graph = tfl.Model.GetRootAs(data, check.begin)
        index = check.signatures["prefill_512"].subgraphIndex
        sub = graph.Subgraphs(index)
        touches = [i for i, o in enumerate(check.subgraph("prefill_512").execution)
                   if check.model.operatorCodes[o.opcodeIndex].customCode == b"moe" and sub.Tensors(int(o.inputs[0])).Shape(1) == 1]
        a, b = [sub.Operators(i).InputsAsNumpy() for i in touches[:2]]
        a[4], b[4] = b[4], a[4]
        bad = self.folder / "wrong.litertlm"
        bad.write_bytes(data)
        report = test_report(old, bad, threads=1, tell=lambda line: None, no_gpu=True)
        self.assertFalse(report["passed"])
        self.assertEqual(report["checks"][-1]["name"], "awake")
        self.assertIn("own expert tables", report["checks"][-1]["sentence"])
