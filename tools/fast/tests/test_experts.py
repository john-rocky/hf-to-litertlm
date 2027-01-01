"""Small files with both dense and routed layers and faults in one signature."""
import copy
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
from flatbuffers import flexbuffers

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file  # noqa: E402
import wrong_files  # noqa: E402
from tiny_file import OP, TYPE  # noqa: E402

from fast import check_experts, check_logits  # noqa: E402
from fast.check_file import File  # noqa: E402
from fast.check_logits import Comparison  # noqa: E402
from fast.check_ties import Branches  # noqa: E402
from fast.check_weights import compare_weights  # noqa: E402
from fast.errors import Refused, Unusable  # noqa: E402
from fast.plans import Whole  # noqa: E402
from fast.read_lm import read  # noqa: E402
from fast.record import Config  # noqa: E402


class Decoder(tiny_file._Decoder):
    def build(self, signature):
        s, t = self.s, self.t
        g = self.g = tiny_file._Graph(self.model, signature)
        self.inputs, self.outputs = {}, {}
        x = g.look_up(self.port("tokens", [1, t], TYPE.INT32), t, s["hidden"])
        self.positions = self.port("input_pos", [t], TYPE.INT32)
        self.mask = self.port("mask", [1, 1, t, s["cache"]])
        self.angles()
        fault = s.get("fault") if signature == "prefill_8" else None
        for layer in range(s["layers"]):
            y = self.norm(x, f"{layer}.in_norm")
            x = g.plus(x, g.product(self.attention(y, layer), f"{layer}.o"))
            if layer == s["layers"] - 1 and self.tokens:
                break
            if not s["side_by_side"]:
                y = self.norm(x, f"{layer}.post_norm")
            if not layer or s.get("shared"):
                gate = g.product(y, f"{layer}.gate")
                gate = g.mul(gate, g.add(OP.LOGISTIC, [gate], g.shapes[gate]))
                dense = g.product(g.mul(gate, g.product(y, f"{layer}.up")), f"{layer}.down")
                if not layer:
                    x = g.plus(x, dense)
                    continue
                if s["shared"] == "gated":
                    row = np.random.default_rng(layer).normal(size=(1, s["hidden"]))
                    factor = g.add(OP.FULLY_CONNECTED, [y, g.floats(row, row.shape), -1], [1, t, 1],
                                   options="FullyConnectedOptions", keepNumDims=True)
                    dense = g.mul(dense, g.add(OP.LOGISTIC, [factor], g.shapes[factor]))
            result = self.experts(layer, x, y, fault)
            if s.get("shared") and fault != "shared":
                result = g.plus(dense, result)
            x = result if fault == "sum" else g.plus(x, result)
        if self.tokens is None:
            self.outputs["logits"] = g.product(self.norm(x, "norm"), "head")
        g.sign(signature, self.inputs, self.outputs)

    def experts(self, layer, stream, x, fault):
        g, t = self.g, self.t
        h, f, n, k = self.s["hidden"], 32, 6, 2
        router = np.random.default_rng(4 - layer if fault == "routers" else layer).normal(size=(n, h))
        if layer == 1 and "router" in self.s:
            router = self.s["router"]
        if self.s.get("tie"):
            router[1:] = router[0]
        source = stream if fault == "stream" else x
        if self.s.get("offset"):
            scales = np.full((n, 1), .01, "<f4")
            if fault == "router_scale":
                scales[0] *= 2
            self.model.weights["router"] = (router * 30).astype("i1"), scales
            matrix = g.matrix("router")
        else:
            matrix = g.floats(router, router.shape)
        r = g.add(OP.FULLY_CONNECTED, [source, matrix, -1], [1, t, n], options="FullyConnectedOptions", keepNumDims=True)
        soft = lambda a: g.add(OP.SOFTMAX, [a], g.shapes[a], options="SoftmaxOptions", beta=1.)
        if self.s.get("offset"):
            scores = g.add(OP.LOGISTIC, [r], g.shapes[r])
            r = g.plus(scores, g.floats(np.linspace(255, 255.25, n), (1, n)))
        elif self.s["first"]:
            r = soft(r)
        number = g.ints(k)
        if self.s.get("bare"):
            g.sub.tensors[number].shape = None  # some converters write a single number so
        values = g.add(OP.TOPK_V2, [r, number], [1, t, k])
        ids = g.tensor([1, t, k], TYPE.INT32)
        g.sub.operators[-1].outputs.append(ids)
        if self.s.get("offset"):
            mask = g.add(OP.ONE_HOT, [ids, g.ints(n), g.floats(1, []), g.floats(0, [])], [1, t, k, n],
                         options="OneHotOptions", axis=-1)
            chosen = g.mul(mask, g.reshape(scores, 1, t, 1, n))
            values = g.add(OP.SUM, [chosen, g.ints(-1)], [1, t, k], options="ReducerOptions")
        if self.s["first"]:
            total = g.add(OP.SUM, [values, g.ints(-1)], [1, t, 1], options="ReducerOptions", keepDims=True)
            weights = g.add(OP.DIV, [values, total], [1, t, k], options="DivOptions")
        else:
            weights = soft(values)
        if fault in ("numbers", "weights", "both"):
            def reverse(a):
                return g.add(OP.GATHER, [a, g.ints(1, 0)], [1, t, k], g.sub.tensors[a].type, "GatherOptions", axis=2)

            if fault != "weights":
                ids = reverse(ids)
            if fault != "numbers":
                weights = reverse(weights)
        if fault == "reader":
            g.reshape(values, t, k)
        args = [x, weights, ids]
        rng = np.random.default_rng(4 - layer if fault == "operators" else layer)
        for rows, width in [(f, h), (f, h), (h, f)]:
            shape = (rows, n, 1, width)
            codes = rng.integers(-7, 8, size=shape, dtype="i1")
            scales = rng.uniform(.01, .03, size=(*shape[:-1], width // 32))
            if self.s.get("same_scales"):
                scales.fill(.02)
            args += [g.tensor(shape, TYPE.INT8, data=codes.tobytes()), g.floats(scales, scales.shape)]
            if self.s.get("blocks") or fault == "block":
                q = tiny_file.tfl.QuantizationParametersT()
                q.detailsType, q.details = tiny_file.tfl.QuantizationDetails.BlockwiseQuantization, tiny_file.tfl.BlockwiseQuantizationT()
                q.details.scales = args[-2] if fault == "block" else args[-1]
                q.details.zeroPoints, q.details.blockSize = -1, 32
                g.sub.tensors[args[-2]].quantization = q
        if fault == "scales":
            args[4] = g.floats(np.ones((f, n, 1, 4)), (f, n, 1, 4))
        if fault == "type":
            g.sub.tensors[args[3]].type = TYPE.INT4
        if fault == "gate":
            args[3], args[5] = args[5], args[3]
        if fault != "factor":
            args.append(g.floats(np.linspace(.4, 1.1, n), [1, 1, 1, n]))
        if fault == "changed":
            args[-1] = g.floats(np.ones(n), (1, 1, 1, n))
        y = g.add(OP.CUSTOM, args, [1, t, h])
        self.model.schema.operatorCodes[self.model.code(OP.CUSTOM)].customCode = b"moe"
        attrs = dict(activation="silu", hidden_dim=f, model_dim=h, num_active_experts=k,
                     num_experts=n, renormalized_top_weights=True, weight_type="int8")
        if fault == "option":
            attrs["unknown"] = True
        if fault == "activation":
            attrs["activation"] = "other"
        g.sub.operators[-1].customOptions = np.frombuffer(flexbuffers.Dumps(attrs), "u1")
        return y


def write(path, **options):
    original = tiny_file._random_weights

    def matrices(s, bits, random):
        weights = original(s, bits, random)
        if s.get("shared"):
            width = s["ffn"] // 2
            for i in range(1, s["layers"]):
                for key in ("gate", "up", "down"):
                    name = f"{i}.{key}"
                    codes, scales = weights[name]
                    if key == "down":
                        weights[name] = codes[:, :width], scales
                    else:
                        weights[name] = codes[:width], scales[:width]
        return weights

    with patch.object(tiny_file, "_Decoder", Decoder), patch.object(tiny_file, "_random_weights", matrices):
        tiny_file.write_tiny_file(path, layers=4, hidden=64, prompts=(8, 4), **options)


class Experts(unittest.TestCase):
    def test_broadcast_correction(self):
        with tempfile.TemporaryDirectory() as folder:
            old, new = (Path(folder) / f"{name}.litertlm" for name in ("old", "new"))
            write(old, first=True, offset=True)
            branch = read(old).experts.parts["decode"][1]
            self.assertEqual(branch.weights["bias"].shape, (1, 6))
            self.assertTrue(compare_weights(File(old), File(old), 1).passed)
            prompt = File(old)
            graph = prompt.decoder
            sub = graph.subgraph("prefill_8")
            top = next(o for o in sub.operators if graph.name(o) == "TOPK_V2")
            rank = next(o for o in sub.operators if top.inputs[0] in o.outputs)
            bias = sub.tensors[rank.inputs[1]]
            bias.shape = [1, 1, 6]
            rank.inputs = rank.inputs[::-1]
            self.assertTrue(compare_weights(File(old), prompt, 1).passed)
            buffer = copy.copy(graph.model.buffers[bias.buffer])
            buffer.data = np.zeros_like(buffer.data)
            bias.buffer = len(graph.model.buffers)
            graph.model.buffers.append(buffer)
            self.assertIn("prefill_8 differ from decode", compare_weights(File(old), prompt, 1).sentence)
            at, size, _ = branch.weights["bias"].place
            data = bytearray(old.read_bytes())
            data[at:at + size] = bytes(size)
            new.write_bytes(data)
            self.assertFalse(compare_weights(File(old), File(new), 1).passed)

    def test_wide_expert_scales_in_half_products(self):
        from test_precision import changed

        with tempfile.TemporaryDirectory() as folder:
            source, old, new = (Path(folder) / f"{name}.litertlm" for name in ("raw", "old", "new"))
            write(source, first=True, offset=True)
            changed(source, old, lambda *_: False, note=True)
            Whole(old, ["products.fp16"]).write(new)
            line = compare_weights(File(old), File(new), 1)
            self.assertTrue(line.passed, line)

    def test_copy(self):
        for first, tie in [(False, False), (True, False), (True, True)]:
            with self.subTest(first=first, tie=tie), tempfile.TemporaryDirectory() as folder:
                old, new = (str(Path(folder) / f"{name}.litertlm") for name in ("old", "new"))
                write(old, first=first, tie=tie)
                plan = Whole(old)
                self.assertEqual(plan.old.config.expert_layers, (1, 2, 3))
                self.assertEqual(plan.oldest_runtime, "0.21.0")
                plan.write(new)
                self.assertTrue(plan.compare(new)["same"])
                read(new).prove()

    def test_shapes(self):
        for changes in (dict(head_gates="every number", blocks=True), dict(side_by_side=True, same_scales=True), dict(shared="gated"), dict(shared=True, offset=True), dict(bare=True)):
            with self.subTest(changes=changes), tempfile.TemporaryDirectory() as folder:
                old, new = (str(Path(folder) / f"{name}.litertlm") for name in ("old", "new"))
                write(old, first=True, **changes)
                plan = Whole(old)
                c = plan.old.config
                self.assertEqual(c, Config.from_dict(c.as_dict()))
                self.assertEqual(c.shared_layers, (1, 2, 3) if changes.get("shared") else ())
                if c.shared_layers:
                    self.assertEqual(c.shared_width, c.ffn // 2)
                    self.assertEqual(c.gated_shared, c.shared_layers if changes["shared"] == "gated" else ())
                self.assertEqual(c.side_by_side, bool(changes.get("side_by_side")))
                self.assertEqual(c.channel_gates, bool(changes.get("head_gates")))
                plan.write(new)
                self.assertTrue(plan.compare(new)["same"])

    def test_old_runtime(self):
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "old.litertlm")
            write(path, first=True)
            with self.assertRaises(Unusable):
                Whole(path, runtime="0.20.1")

    def test_runtime_in_place(self):
        from test_norms import Spelled
        from fast.container import Container
        from fast.pack import oldest_runtime
        from fast.plans import plan_for

        with tempfile.TemporaryDirectory() as folder:
            old, new = (Path(folder) / f"{name}.litertlm" for name in ("old", "new"))
            with patch.object(tiny_file, "_Decoder", Decoder), patch.object(tiny_file._Graph, "norm", lambda *args: Spelled(*args)):
                tiny_file.write_tiny_file(old, layers=4, first=False)
            with self.assertRaisesRegex(Unusable, "0.21.0"):
                plan_for(old, in_place=True, runtime="0.20.0")
            plan = plan_for(old, in_place=True)
            self.assertEqual(plan.oldest_runtime, "0.21.0")
            plan.write(new)
            self.assertEqual(oldest_runtime(Container(new)), "0.21.0")
            self.assertTrue(plan.compare(new)["same"])

    def test_faults(self):
        for fault in ("stream", "numbers", "weights", "gate", "routers", "operators", "factor", "sum", "reader",
                      "option", "activation", "scales", "type", "changed", "block", "router_scale"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as folder:
                path = str(Path(folder) / "old.litertlm")
                write(path, first=False, fault=fault, offset=fault == "router_scale")
                with self.assertRaises(Refused):
                    read(path).prove()

    def test_shared_faults(self):
        for fault in ("numbers", "weights", "shared"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as folder:
                path = str(Path(folder) / "old.litertlm")
                write(path, first=True, fault=fault, shared="gated")
                with self.assertRaises(Refused):
                    read(path).prove()

    def test_pairs_may_move_together(self):
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "old.litertlm")
            write(path, first=True, fault="both")
            read(path).prove()

    def test_stored(self):
        with tempfile.TemporaryDirectory() as folder:
            old, new = (str(Path(folder) / f"{name}.litertlm") for name in ("old", "new"))
            write(old, first=False)
            Whole(old).write(new)
            self.assertTrue(compare_weights(File(old), File(new), 1).passed)
            # Change one byte of a down matrix in its single shared buffer.
            graph = File(new).decoder
            sub = graph.subgraph("decode")
            op = next(o for o in sub.operators if graph.name(o) == "CUSTOM")
            at = graph.begin + graph.model.buffers[sub.tensors[op.inputs[7]].buffer].offset
            with open(new, "r+b") as f:
                f.seek(at)
                value = f.read(1)[0]
                f.seek(at)
                f.write(bytes([value ^ 1]))
            self.assertFalse(compare_weights(File(old), File(new), 1).passed)


    def test_a_prompt_graph_with_something_of_its_own(self):
        """All three answer this text like decode does."""
        rows = np.zeros((6, 64), "f4")
        rows[:4, 0], rows[4:, 1] = [-2, -1, 1, 2], [1e-4, -1e-4]

        def exchanged(f, g, op):
            matrix = next(t for _, t in f.matrices(g) if t.name == b"1.expert_router")
            matrix.buffer = g.tensors[f.constant(g, rows[[0, 1, 2, 3, 5, 4]], matrix.shape, matrix.type)].buffer
            return "of prefill_8 differ from decode"

        def other_scales(f, g, op):
            g.tensors[op.inputs[3]].quantization.details.scales = op.inputs[6]
            return "names other scales"

        def second_norm(f, g, op):
            product = next(p for p in f.operators(g, "FULLY_CONNECTED") if g.tensors[p.inputs[1]].name == b"1.expert_router")
            norm = copy.deepcopy(next(p for p in g.operators if product.inputs[0] in p.outputs))
            g.tensors.append(copy.copy(g.tensors[product.inputs[0]]))
            norm.outputs = [len(g.tensors) - 1]
            g.operators.insert(g.operators.index(product), norm)
            product.inputs = [*norm.outputs, *product.inputs[1:]]
            return "of prefill_8 differ from decode"

        for edit in (exchanged, other_scales, second_norm):
            with self.subTest(edit=edit.__name__), tempfile.TemporaryDirectory() as folder:
                old, new, wrong = (Path(folder) / f"{name}.litertlm" for name in ("old", "new", "wrong"))
                write(old, first=False, router=rows, blocks=True)
                Whole(old).write(new)
                self.assertTrue(compare_weights(File(old), File(new), 1).passed)
                f = wrong_files.File(new)
                g = f.graphs["prefill_8"]
                sentence = edit(f, g, f.operators(g, "CUSTOM")[0])
                f.write(wrong)
                line = compare_weights(File(old), File(wrong), 1)
                self.assertFalse(line.passed)
                self.assertIn(sentence, line.sentence)


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.folder = Path(folder.name)
        cls.old, cls.new = [cls.folder / f"{name}.litertlm" for name in ("old", "new")]
        write(cls.old, first=False)
        Whole(cls.old).write(cls.new)

    def test_choice_at_a_tie(self):
        # How far the two files differ in the last bits depends on the CPU, so
        # the new file gets a rounding here that is the same everywhere. The
        # first router cannot influence its own input.
        norms = []
        original, multiply = Branches.input, check_logits._multiply

        def capture(branches, q, layer, x):
            old = original(branches, q, layer, x)
            if not branches.writing and layer == 1 and q.start == 200 and q.count == 8:
                norms.append(old[0, 0])
            return old

        with patch.object(Branches, "input", capture):
            Comparison(File(self.old), File(self.new), 2).run()
        a, = norms
        rounding = np.where(np.arange(len(a)) % 2, 1 - 3e-7, 1 + 3e-7).astype("f4")
        b = a * rounding
        use = np.flatnonzero((a > .25) & (a < 1.25))
        i, j = use[use % 2 == 1][0], use[use % 2 == 0][0]
        router = np.zeros((6, len(a)), "f4")
        router[0, i] = 2 * a[j]
        router[1, i], router[2, j] = a[j], a[i]  # exactly the same product in the old graph
        before, after = router @ a, router @ b
        self.assertEqual(before[1], before[2])
        self.assertLess(after[1], after[2])
        self.assertLess(after[2] - after[1], 1e-5)

        old, new = [self.folder / f"tie-{n}.litertlm" for n in ("old", "new")]
        write(old, first=False, router=router)
        Whole(old).write(new)
        self.assertTrue(compare_weights(File(old), File(new), 2).passed)
        compute = check_experts.compute
        choices = {}

        def rounded(jobs, *more):
            for source, values in {(p.source, id(q.values)): q.values for q, p in jobs if p.router is not None and q.program.graph.file.path == new}.items():
                values[source[0]] = values[source[0]] * rounding
            multiply(jobs, *more)

        def watch(program, op, have, threads):
            if program.signature == "prefill_8" and program.mixtures[op.outputs[0]] == 1:
                choices[program.graph.file.path] = have[op.inputs[2]][0, 0].tolist()
            return compute(program, op, have, threads)

        with patch.object(check_experts, "compute", watch), patch.object(check_logits, "_multiply", rounded):
            with patch.object(Comparison, "_branches", return_value=nullcontext()):
                failed, _ = Comparison(File(old), File(new), 2).run()
            self.assertFalse(failed.passed)
            self.assertIn("cache differs from layer 2", failed.sentence)
            self.assertEqual(choices, {old: [0, 1], new: [0, 2]})
            logits, control = Comparison(File(old), File(new), 2).run()
            self.assertEqual(choices, {old: [0, 1], new: [0, 1]})
        self.assertTrue(logits.passed, logits.sentence)
        self.assertTrue(control.passed, control.sentence)
        self.assertEqual(control.details["layer"], 1)
        self.assertGreater(control.details["largest_difference"], control.details["limit"])

    def test_before_router(self):
        changed = wrong_files.File(self.new)
        graph = changed.graphs["prefill_8"]
        matrix = next(t for _, t in changed.matrices(graph) if t.name == b"1.o")
        matrix.quantization.scale = matrix.quantization.scale * np.float32(1.01)
        path = self.folder / "wrong-attention.litertlm"
        changed.write(path)
        logits, _ = Comparison(File(self.old), File(path), 2).run()
        self.assertFalse(logits.passed)
        self.assertRegex(logits.sentence, "prefill_8 from the start: the router input differs in layer 1 at token 0")

    def test_after_router(self):
        # One down scale is off by less than a hundredth: that must fail at the mixture itself. A few last bits are not
        # a fault here, for a processor may add in another order. The check of the weights compares every byte.
        graph = File(self.new).decoder
        sub = graph.subgraph("decode")
        scales = next(t for t in sub.tensors if t.name == b"1.expert_down_scales")
        data = bytearray(self.new.read_bytes())
        data[graph.begin + graph.model.buffers[scales.buffer].offset + 2 * 4 + 2] ^= 1
        path = self.folder / "wrong-expert.litertlm"
        path.write_bytes(data)
        logits, _ = Comparison(File(self.old), File(path), 2).run()
        self.assertFalse(logits.passed)
        self.assertIn("expert result differs in layer 1 at token 0", logits.sentence)

    def test_old_prompt_fails_after_a_mixture(self):
        old, new = File(self.old), File(self.new)
        comparison = Comparison(old, new, 2)
        prompt = comparison.programs[old]["prefill_8"]
        run = prompt.run

        def late_error(depth, values, threads):
            if depth == prompt.depths - 1:
                raise ValueError("the old prompt failed")
            return run(depth, values, threads)

        with patch.object(prompt, "run", late_error):
            logits, control = comparison.run()
        self.assertTrue(comparison.prompt_fallback)
        self.assertTrue(logits.passed, logits.sentence)
        self.assertTrue(control.passed, control.sentence)
        self.assertTrue(comparison.branches.file.closed)
        for q in [*comparison.questions, comparison.wrong]:
            expected = {1, 2, 3} if q.count == 1 else {1, 2}
            self.assertEqual(set(q.router_gaps), {f"router_{layer}" for layer in expected})
            self.assertTrue(all(len(gaps) == q.count for gaps in q.router_gaps.values()))

    def test_no_experts(self):
        old, new = [self.folder / f"dense-{n}.litertlm" for n in ("old", "new")]
        tiny_file.write_tiny_file(old, prompts=(8, 4), cache=32)
        Whole(old).write(new)
        logits, control = Comparison(File(old), File(new), 2).run()
        self.assertRegex(logits.sentence, r"^prompt graphs of 16, 8, 4 tokens from the start and behind others, single tokens up to the last slot 31: "
                         r"largest difference \d\.\de[+-]\d\d, a fault begins at 0\.0001$")
        self.assertRegex(control.sentence, r"^the test must notice a wrong copy: with every second row of one matrix 1 % too large \(layer 0, behind the attention\) the largest "
                         r"difference is \d\.\de-03, and the test refuses that$")
