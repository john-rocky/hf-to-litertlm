"""Small decoders with an open, token-by-token matrix update, independent of the chunked writer."""
import io
import json
import runpy
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np
from flatbuffers import flexbuffers

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import tiny_file  # noqa: E402
from test_convolutions import Convolutions  # noqa: E402
from test_precision import changed  # noqa: E402
from tiny_file import OP, TYPE  # noqa: E402

from fast import convolutions, forms, padded, precision, read_lm, recurrent, rewrite  # noqa: E402
from fast.check_answers import _ask_once  # noqa: E402
from fast.check_file import File  # noqa: E402
from fast.check_kernels import compare_kernels  # noqa: E402
from fast.check_logits import Broken, Comparison, Question, _attention_inputs  # noqa: E402
from fast.check_short import _alone, low_scores  # noqa: E402
from fast.check_weights import compare_weights  # noqa: E402
from fast.container import Container  # noqa: E402
from fast.decoder import write_graph  # noqa: E402
from fast.errors import Refused  # noqa: E402
from fast.gated_delta import kernel, update  # noqa: E402
from fast.graph import Graph  # noqa: E402
from fast.inplace import find_decoder  # noqa: E402
from fast.plans import plan_for  # noqa: E402
from fast.read_lm import read  # noqa: E402
from fast.record import Config  # noqa: E402
from fast.rewrite import BLOCK, WITH_BLOCK, Rewrite, prove_graph  # noqa: E402

H, D, N = 2, 16, 64


class Linear(tiny_file._Decoder):
    def build(self, signature):
        self.fault = self.s["fault"] if self.s["damage"] == signature else ""
        self.prefix = self.s["prefix"]
        self.kept = 4 if self.prefix else 3
        self.key = self.s["key"]
        self.keys = 1 if self.s.get("custom") else H
        self.width = 2 * self.keys * self.key + H * D
        rng = np.random.default_rng(42)
        weights = self.model.weights
        for layer in (0, 1):
            p = f"{layer}."
            for name, rows in (("x", self.width), ("z", H * D), ("b", H), ("a", H), ("o", N)):
                shape = (rows, H * D if name == "o" else N)
                weights[p + name] = (rng.integers(-80, 80, shape, dtype="i1"), rng.uniform(.002, .004, (rows, 1)).astype("<f4"))
            weights[p + "out"] = rng.uniform(.7, 1.3, D).astype("<f4")
            weights[p + "w"] = rng.normal(0, .4, (4, self.width)).astype("<f4")
            weights[p + "bias"] = rng.uniform(-5, -2, H).astype("<f4")
            weights[p + "rate"] = -rng.uniform(.5, 2, H).astype("<f4")
        if self.s.get("scores"):
            self.tokens = None  # keep t positions and give back their scores as decode does
        super().build(signature)

    def flags(self):
        g, t = self.g, self.t
        best = g.add(OP.REDUCE_MAX, [self.mask, g.ints(3)], [1, 1, t], options="ReducerOptions")
        real = g.add(OP.GREATER, [best, g.floats(-1000, [])], [1, 1, t], TYPE.BOOL)
        flags = g.add(OP.CAST, [real], [1, 1, t], options="CastOptions", inDataType=TYPE.BOOL, outDataType=TYPE.FLOAT32)
        total = g.add(OP.SUM, [flags, g.ints(1, 2)], [1], options="ReducerOptions")
        count = g.add(OP.CAST, [total], [1], TYPE.INT32, "CastOptions", inDataType=TYPE.FLOAT32, outDataType=TYPE.INT32)
        return g.reshape(flags, 1, t, 1), count

    def convolve(self, x, layer):
        g, t, n, kept = self.g, self.t, self.width, self.kept
        port = f"kv_cache_{self.prefix}c_{layer}"
        prior = self.port(port, [1, n, kept])
        joined = g.concat([prior, g.transpose(x, 0, 2, 1)], 2)
        count = g.ints(t) if self.fault == "padding" else self.count
        offset = -1 if self.fault == "shift" else 0
        at = g.add(OP.ADD, [count, g.ints(*range(offset, offset + kept))], [kept], TYPE.INT32, "AddOptions")
        self.outputs[port] = g.add(OP.GATHER, [joined, at], [1, n, kept], options="GatherOptions", axis=2)
        values = g.transpose(g.reshape(joined, 1, n, t + kept, 1), 0, 2, 3, 1)
        w = self.model.weights[f"{layer}.w"]
        if self.s.get("byte_filter"):
            weight = g.tensor([1, 4, 1, n], TYPE.INT8, data=(w * 32).astype("i1").tobytes())
            q = g.sub.tensors[weight].quantization = tiny_file.tfl.QuantizationParametersT()
            q.quantizedDimension = 1 if self.fault == "axis" else 3
            q.zeroPoint, q.scale = np.zeros(n, "<i8"), np.linspace(.02, .04, n, dtype="<f4")
            if self.fault == "scale":
                q.scale[0] *= 2
        else:
            weight = g.floats(w[::-1] if self.fault == "reverse" else w, [1, 4, 1, n])
        inputs = [values, weight, g.floats(np.zeros(n), [n])]
        y = g.add(OP.DEPTHWISE_CONV_2D, inputs, [1, t + kept - 3, 1, n], options="DepthwiseConv2DOptions",
                  padding=1, strideW=1, strideH=1, depthMultiplier=1)
        y = g.reshape(g.slice(y, [0, kept - 3, 0, 0], [1, t, 1, n]), 1, t, n)
        return g.mul(y, g.add(OP.LOGISTIC, [y], g.shapes[y]))

    def attention(self, x, layer):
        if layer >= 2:
            return super().attention(x, layer)
        if layer == 0:
            self.real, self.count = self.flags()
        g, t, p = self.g, self.t, f"{layer}."
        k = self.key
        mixed = self.convolve(g.product(x, p + "x"), layer)
        def gate_product(name):
            if not self.s.get("floats"):
                return g.product(x, p + name)
            numbers, scales = self.model.weights[p + name]
            weight = g.floats(numbers * scales, [H, N])
            return g.add(OP.FULLY_CONNECTED, [x, weight, -1], [1, t, H], options="FullyConnectedOptions", keepNumDims=True)

        b, a = map(gate_product, "ba")
        bias = self.model.weights[p + "bias"].copy()
        if self.fault == "bias":
            bias[0] = np.nextafter(bias[0], np.float32(0))
        g.sub.operators[-1].inputs[2] = g.floats(bias, [H])
        if self.fault == "gates":
            b, a = a, b
        take = g.mul(self.real, g.add(OP.LOGISTIC, [b], g.shapes[b]))
        soft = g.add(OP.LOG, [g.plus(g.add(OP.EXP, [a], g.shapes[a]), g.floats(1, []))], g.shapes[a])
        decay = g.mul(soft, g.floats(self.model.weights[p + "rate"], [H]))
        if self.fault != "forget padding":
            decay = g.mul(decay, self.real)
        source = 1 - layer if self.fault == "states" else layer
        port = f"kv_cache_{self.prefix}r_{source}"
        state = self.port(port, [1, H, k, D])
        if self.s.get("custom"):
            y, state = self.custom(mixed, take, decay, state)
        else:
            y, state = self.open(mixed, take, decay, state)
        self.outputs[port] = state
        y = g.norm(y, p + "out", self.s["eps"])
        z = g.product(x, p + "z")
        return g.mul(g.reshape(y, 1, t, H * D), g.mul(z, g.add(OP.LOGISTIC, [z], g.shapes[z])))

    def custom(self, mixed, take, decay, state):
        g, t, k = self.g, self.t, self.key

        def heads(at, width):
            n = self.keys if width == k else H
            y = g.reshape(g.slice(mixed, [0, 0, at], [1, t, n * width]), 1, t, n, width)
            if width == k:
                total = g.add(OP.SUM, [g.mul(y, y), g.ints(3)], [1, t, n], options="ReducerOptions")
                inv = g.add(OP.RSQRT, [g.plus(total, g.floats(self.s["eps"], []))], [1, t, n])
                y = g.mul(y, g.reshape(inv, 1, t, n, 1))
            return g.transpose(y, 0, 2, 1, 3)

        q = g.mul(heads(0, k), g.floats(k ** -.5, []))
        ins = [q, heads(self.keys * k, k), heads(2 * self.keys * k, D), g.transpose(take, 0, 2, 1), g.transpose(decay, 0, 2, 1), state]
        y = g.add(OP.CUSTOM, ins, [1, H, t, D])
        op = g.sub.operators[-1]
        self.model.schema.operatorCodes[op.opcodeIndex].customCode = b"gated_delta_update"
        op.customOptions = np.frombuffer(bytes(flexbuffers.Dumps({"mode": int(self.fault == "mode")})), "u1")
        new = g.tensor(g.shapes[state])
        op.outputs.append(new)
        return g.transpose(y, 0, 2, 1, 3), new

    def open(self, mixed, take, decay, state):
        g, t, k = self.g, self.t, self.key
        keep = g.add(OP.EXP, [decay], [1, t, H])
        answers = []
        for j in range(t):
            def column(at):
                y = g.reshape(g.slice(mixed, [0, j, at], [1, 1, H * k]), 1, H, k, 1)
                if self.fault == "norm" and at:
                    return y
                squares = g.add(OP.SUM, [g.mul(y, y), g.ints(2)], [1, H, 1], options="ReducerOptions")
                inv = g.add(OP.RSQRT, [g.plus(squares, g.floats(self.s["eps"], []))], [1, H, 1])
                return g.mul(y, g.reshape(inv, 1, H, 1, 1))

            def gate(y):
                return g.reshape(g.slice(y, [0, j, 0], [1, 1, H]), 1, H, 1, 1)

            def read_out(key, matrix):
                return g.add(OP.SUM, [g.mul(key, matrix), g.ints(2)], [1, H, 1, D], options="ReducerOptions", keepDims=True)

            query, key = g.mul(column(0), g.floats(k ** -.5, [])), column(H * k)
            value = g.reshape(g.slice(mixed, [0, j, 2 * H * k], [1, 1, H * D]), 1, H, 1, D)
            faded = g.mul(state, gate(keep))
            delta = g.add(OP.SUB, [value, read_out(key, faded)], g.shapes[value], options="SubOptions")
            added = g.mul(key, g.mul(delta, gate(take)))
            state = g.mul(g.plus(state, added), gate(keep)) if self.fault == "late" else g.plus(faded, added)
            answers.append(g.reshape(read_out(query, state), 1, 1, H, D))
        return g.concat(answers, 1) if t > 1 else answers[0], state


class Recurrent(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.old, self.new = (Path(folder.name) / f"{n}.litertlm" for n in ("old", "new"))

    def write(self, fault="", damage="prefill_5", prefix="l", key=128, prompts=None, layers=3, **options):
        with mock.patch.object(tiny_file, "_Decoder", Linear):
            tiny_file.write_tiny_file(self.old, layers=layers, hidden=N, cache=64, prompts=prompts or ((5,) if options.get("custom") else (5, 2, 1)),
                                      fault=fault, damage=damage, prefix=prefix, key=key, **options)

    def test_native_state(self):
        """A state that the executor shares between calls must be available after the body is opened."""
        builder = tiny_file.litertlm_builder.LitertLmFileBuilder
        add = builder.add_tflite_model

        def metadata(file, path, role):
            ports = [(f"kv_cache_l{kind}_{layer}", "TYPE_LINEAR_ATTENTION") for layer in (0, 1) for kind in "cr"]
            ports += [("kv_cache_k_2", "TYPE_GLOBAL_KEY_CACHE sequence_axis: 2 maximum_sequence_length: 64"),
                      ("kv_cache_v_2", "TYPE_GLOBAL_VALUE_CACHE sequence_axis: 3 maximum_sequence_length: 64")]
            names = ("prefill_input_name", "prefill_output_name", "decode_input_name", "decode_output_name")
            text = ""
            for name, kind in ports:
                both = " ".join(f'{port}: "{name}"' for port in names)
                text += f"state_buffers {{ {both} type: {kind} }}\n"
            states = self.old.with_suffix(".pbtext")
            states.write_text("llm_executor_metadata { max_history_size: 0\n" + text + "}\n")
            file.add_executor_metadata(str(states))
            return add(file, path, role)

        with mock.patch.object(builder, "add_tflite_model", metadata):
            self.write(prompts=(8,), floats=True, head_gates="every number")
        Rewrite(self.old, [BLOCK, "attention.one_operator"]).write(self.new)
        _, error, _ = _ask_once(self.new, 64, "cpu", 2, "0")
        self.assertIsNone(error)

    def test_byte_filter(self):
        for fault in ("axis", "scale"):
            self.write(fault, prefix="", custom=True, byte_filter=True)
            with self.assertRaisesRegex(Refused, "filter"):
                read(self.old).prove()
        self.write(prefix="", custom=True, byte_filter=True)
        plan = Rewrite(self.old, [BLOCK])
        plan.write(self.new)
        self.assertTrue(plan.compare(self.new)["same"])
        after = read(self.new)
        after.prove()
        old, new = File(self.old), File(self.new)
        line = compare_weights(old, new, 1)
        self.assertTrue(line.passed, line)
        comparison = Comparison(old, new, 1)
        kernels = compare_kernels(comparison.programs[new].values(), 1)
        self.assertTrue(kernels.passed, kernels)
        for line in comparison.run():
            self.assertTrue(line.passed, line)
        wrong = self.new.with_name("wrong.litertlm")
        data = bytearray(self.new.read_bytes())
        data[after.matrices["0.filter"].scales_at] ^= 16
        wrong.write_bytes(data)
        with self.assertRaisesRegex(Refused, "filter"):
            read(wrong).prove()
        with self.assertRaisesRegex(Refused, "filter"):
            compare_weights(old, File(wrong), 1)

    def test_round_trip(self):
        for prefix in ("l", ""):
            with self.subTest(prefix=prefix):
                self.write(prefix=prefix, head_gates="every number", custom=not prefix, floats=bool(prefix))
                self.new = self.old.with_name(f"new{prefix}.litertlm")
                plan = Rewrite(self.old, [BLOCK, "attention.one_operator"])
                self.assertEqual(plan.old.config.conv_layers, (0, 1))
                self.assertEqual(plan.old.config.gate_groups, ("z", "ba") if prefix else ("zba",))
                self.assertEqual(Config.from_dict(plan.old.config.as_dict()), plan.old.config)
                self.assertEqual(plan.after["odml.gated_delta_block"], 2)
                plan.write(self.new)
                self.assertTrue(plan.compare(self.new)["same"])
                read(self.new).prove()
                old, new = File(self.old), File(self.new)
                line = compare_weights(old, new, 1)
                self.assertTrue(line.passed, line)
                comparison = Comparison(old, new, 1)
                kernels = compare_kernels(comparison.programs[new].values(), 1)
                self.assertTrue(kernels.passed, kernels)
                for line in comparison.run():
                    self.assertTrue(line.passed, line)
                line = low_scores(comparison)
                self.assertTrue(line.passed, line)
                self.damage_block()

    def damage_block(self):
        graph = read(self.new).decode.graph
        block = next(op for op in graph.operators if op.kind == "odml.gated_delta_block")
        for i in (2, 3):
            with self.subTest(input=i):
                data = bytearray(self.new.read_bytes())
                data[block.inputs[i].place[0]] ^= 1
                wrong = self.new.with_name(f"bad{i}.litertlm")
                wrong.write_bytes(data)
                if i == 2:
                    with self.assertRaisesRegex(Refused, "rate"):
                        read(wrong).prove()
                else:
                    self.assertFalse(compare_weights(File(self.old), File(wrong), 1).passed)

    def test_switch(self):
        """A block outside the ledger's defaults still leaves an edit in place."""
        self.write(scores=True)
        ledger = forms.load()
        entry = next(e for e in ledger["forms"] if e["id"] == BLOCK)
        with mock.patch.object(forms, "load", return_value=ledger):
            with mock.patch.dict(entry, status="switch"):
                report = plan_for(self.old).report()
                self.assertEqual((report["rewrite"], report["why_not_whole"]), ("in_place", WITH_BLOCK))
                self.assertEqual(plan_for(self.old, [BLOCK]).report()["rewrite"], "whole")
            for field, limit, setting in (
                ("paths", ["opencl"], {"path": "webgpu"}),
                ("runtime", ["0.21.0", None], {"runtime": "0.20.0"}),
            ):
                with self.subTest(field=field), mock.patch.dict(entry["applies"], {field: limit}):
                    report = plan_for(self.old, **setting).report()
                    self.assertEqual(report["rewrite"], "in_place")
                    self.assertIn("no form of linear_attention is the default", report["why_not_whole"])
        run = subprocess.run([sys.executable, "-B", str(HERE.parent / "fast.py"), "look", str(self.old), "--form", "decode:" + BLOCK],
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, 2)
        self.assertIn("goes into all graphs of a file at once", run.stderr)

    def test_default_bytes(self):
        self.write()
        automatic, named = plan_for(self.old), plan_for(self.old, [BLOCK])
        report = automatic.report()
        self.assertEqual((report["rewrite"], report["asked_for"]), ("whole", []))
        self.assertEqual(automatic.form, named.form)
        automatic.write(self.new)
        named.write(other := self.new.with_name("named.litertlm"))
        self.assertEqual(self.new.read_bytes(), other.read_bytes())

    def test_rounding_in_16_bits(self):
        """What the old graph loses to it is no fault of the new one. The new one has to stay close where a GPU computes
        the file in 16 bits, and not where the file asks for 32."""
        self.write()
        asks = self.new.with_name("asks.litertlm")
        changed(self.old, asks, lambda *_: False, "fp32")
        with mock.patch.object(padded, "HALF", 0.0):
            read(self.old).prove()
            with self.assertRaisesRegex(Refused, "in 16 bits"):
                plan_for(self.old, [BLOCK])
            self.assertEqual(plan_for(asks, [BLOCK]).report()["rewrite"], "whole")

    def test_lost_channel_in_half(self):
        from fast import delta_block

        convolve = delta_block.convolve

        def lose(g, c, row, state, name, count):
            if name == "0.filter" and g.shapes[row][1] == 5:
                extra = g.constant([4096] + [0] * (c.channels - 1), [c.channels])
                row = g.subtract(g.add(row, extra), extra)
            return convolve(g, c, row, state, name, count)

        self.write(floats=True, head_gates="every number")
        with mock.patch.object(delta_block, "convolve", lose), self.assertRaisesRegex(Refused, "in 16 bits"):
            Rewrite(self.old, [BLOCK, "attention.one_operator"])

    def test_number_type_alone(self):
        """Asked for 16-bit numbers and for nothing else, the tool writes the same graph as without that wish."""
        self.write()
        asks = self.new.with_name("asks.litertlm")
        changed(self.old, asks, lambda *_: False, "fp32")
        plan, plain = plan_for(asks, [precision.FORM]), plan_for(asks)
        self.assertEqual((plan.report()["rewrite"], plan.after), ("whole", plain.after))
        plan.write(self.new)
        self.assertEqual(find_decoder(Container(self.new)).items[precision.NOTE], precision.HALF)

    def test_both_reasons(self):
        """The form was named, and neither the whole decoder nor an edit in place can have it. The reason of the whole decoder comes first."""
        self.write()
        with mock.patch.object(rewrite, "COUNTED", 3), self.assertRaisesRegex(Refused, "only counts up to 3 of them.* nothing that it could change"):
            plan_for(self.old, [BLOCK])

    def test_edit_after_proof_refusal(self):
        self.write(scores=True)
        for fault, reason in (
            (Refused("The old graph differs."), "The old graph differs."),
            (recurrent.SizeError("The heads are too wide."), "The heads are too wide."),
            (MemoryError(), "There was not enough memory to write the whole decoder."),
        ):
            with self.subTest(fault=type(fault)), mock.patch.object(read_lm.OldFile, "prove", side_effect=fault) as prove:
                plan = plan_for(self.old)
                report = plan.report()
                self.assertEqual((report["rewrite"], report["why_not_whole"]), ("in_place", reason))
                self.assertEqual([e["name"] for e in report["edits"]], ["prompt_end"])
                self.assertIn(f"can not write anew: {reason}", " ".join(plan.words(report)))
                plan.write(self.new)
                self.assertTrue(plan.compare(self.new)["same"])
                self.new.unlink()
                prove.assert_called_once()

    def test_edit_for_an_older_runtime(self):
        self.write(scores=True)
        command = [sys.executable, "-B", str(HERE.parent / "fast.py")]
        target = ["--path", "webgpu", "--runtime", "0.20.0"]
        look = subprocess.run([*command, "look", str(self.old), "--json", *target], capture_output=True, text=True)
        self.assertEqual(look.returncode, 0, look.stderr)
        report = json.loads(look.stdout)
        self.assertEqual(report["rewrite"], "in_place")
        reason = report["why_not_whole"]
        self.assertIn("On a GPU the new file would need LiteRT-LM 0.21.0 or later", reason)
        path = self.new.with_suffix(".json")
        file = subprocess.run([*command, "file", str(self.old), str(self.new), "--no-test", "--json", str(path), *target],
                              capture_output=True, text=True)
        self.assertEqual(file.returncode, 0, file.stdout + file.stderr)
        self.assertIn(f"can not write anew: {reason}", file.stdout)
        written = json.loads(path.read_text())
        self.assertEqual((written["rewrite"], written["why_not_whole"]), ("in_place", reason))
        self.assertTrue(written["same_weights"]["same"])

    def test_own_file_of_the_second_round(self):
        """Where scores are low, `file` writes the attention of the prompts with two products. The tool has to know that file again."""
        self.write(layers=4)  # with one attention, in the last layer, no prompt would need its result
        cli = runpy.run_path(str(HERE.parent / "fast.py"))
        args = cli["arguments"]().parse_args(["file", str(self.old), str(self.new), "--threads", "2"])
        limits = {"name": "limits", "passed": False, "faults": [{"part": "prompt"}]}
        tests = ({"passed": False, "finished": True, "checks": [limits], "verdict": "Low scores."},
                 {"passed": True, "finished": True, "checks": [], "verdict": "Passed."})
        report = {}
        with mock.patch("fast.check.test_report", side_effect=tests), redirect_stdout(io.StringIO()):
            self.assertEqual(cli["rewrite"](args, report), 0)
        self.assertEqual(report["first_round"]["form"]["prompt"]["attention"], "one_operator")
        self.assertEqual(report["form"]["prompt"]["attention"], "two_products")
        self.assertIn("in the fast form already", plan_for(self.new).report()["why_not"])

    def test_whole_and_already_fast(self):
        self.write(scores=True)
        plan = plan_for(self.old, [BLOCK])
        self.assertEqual(plan.report()["rewrite"], "whole")
        plan.write(self.new)
        self.assertTrue(plan.compare(self.new)["same"])
        fast = plan_for(self.new)
        self.assertIn("in the fast form already", fast.report()["why_not"])
        both = ["decode:" + BLOCK, "prompt:" + BLOCK]
        for names in both, both[:1]:  # the ledger has the form as a default, so the other place gets it too
            self.assertEqual(plan_for(self.old, names).report()["rewrite"], "whole")
        ledger = forms.load()
        next(e for e in ledger["forms"] if e["id"] == BLOCK)["status"] = "switch"
        with mock.patch.object(forms, "load", return_value=ledger), self.assertRaisesRegex(Refused, "--form " + BLOCK):
            plan_for(self.old, both[:1])

    def test_new_graph_that_goes_by_the_token_number(self):
        self.write(prefix="")
        with mock.patch.object(convolutions, "real_tokens", Convolutions.by_number):
            with self.assertRaisesRegex(Refused, "with .* tokens, then decode"):
                Rewrite(self.old, [BLOCK])

    def test_block_without_its_mask(self):
        """The proof refuses such a graph by its ports. The test has to refuse it as well: its other lines ask only prompts that fill a graph."""
        whole = Graph.composite
        cut = lambda g, name, inputs, *more: whole(g, name, inputs[:6] if name == "odml.gated_delta_block" else inputs, *more)
        self.write(prefix="")
        with mock.patch.object(Graph, "composite", cut), mock.patch.object(rewrite, "prove_graph", lambda *a, **k: 0.0):
            Rewrite(self.old, [BLOCK]).write(self.new)
        comparison = Comparison(File(self.old), File(self.new), 1)
        line = compare_kernels(comparison.programs[comparison.new].values(), 1)
        self.assertFalse(line.passed)
        self.assertIn("which tokens of a prompt are real", str(line))

    def test_bad_prompt(self):
        for fault in ("reverse", "shift", "late", "gates", "norm", "padding", "forget padding", "states", "bias"):
            with self.subTest(fault):
                self.write(fault)
                with self.assertRaises(Refused):
                    read(self.old).prove()

    def test_masked_updates(self):
        rng = np.random.default_rng(42)
        for dtype in ("f4", "f8"):
            q, k, v = rng.normal(size=(3, 21, 5, 128)).astype(dtype) * .05
            take, keep = rng.random((2, 21, 5)).astype(dtype)
            q[4], take[7], keep[9], take[11, ::2] = 0, 0, 1, 0
            s = rng.normal(size=(5, 128, 128)).astype(dtype)
            actual, end = update(q, k, v, take, keep, s)
            for i in range(len(q)):
                s *= keep[i, :, None, None]
                new = (v[i] - (k[i, :, None] @ s)[:, 0]) * take[i, :, None]
                s += k[i, :, :, None] * new[:, None]
                self.assertEqual(actual[i].tobytes(), (q[i, :, None] @ s).tobytes())
            self.assertEqual(end.tobytes(), s.tobytes())

    def test_key_width(self):
        self.write(key=64)
        with self.assertRaisesRegex(Refused, "sizes of its heads"):
            plan_for(self.old, [BLOCK])

    def test_update_mode(self):
        self.write("mode", prefix="", custom=True)
        with self.assertRaisesRegex(Refused, "token-by-token"):
            read(self.old).prove()

    def test_partial_chunk(self):
        self.write(prefix="", custom=True)
        old = read(self.old)
        c = replace(old.config, cache=256)
        graph = write_graph(c, "max", (67,))
        self.assertLess(prove_graph(graph, c, old.stand_ins()[0]), 1e-11)

    def test_many_heads(self):
        """A last group smaller than the rest gives the very same answers in a prompt and token by token."""
        rng = np.random.default_rng(16)
        state = rng.random((9, 128, 128))
        q, k, v = rng.standard_normal((3, 21, 9, 128)) * .05
        take, keep = rng.random((2, 21, 9))
        y, end = update(q, k, v, take, keep, state)
        for i in range(len(y)):
            part = slice(i, i + 1)
            row, state = update(q[part], k[part], v[part], take[part], keep[part], state)
            np.testing.assert_array_equal(y[part], row)
        np.testing.assert_array_equal(end, state)

    def test_blank_scores(self):
        program = mock.Mock(signature="prefill_5", slots=8)
        op = mock.Mock(inputs=[0, 1, 2, 3])
        question = Question(program, 0, 5, filled=2)
        for dtype in ("?", "f4"):
            q = np.arange(10).reshape(1, 1, 5, 2)
            mask = np.full((1, 1, 5, 8), False if dtype == "?" else -1e10, dtype)
            mask[:, :, :2, 0] = True if dtype == "?" else 0
            values = {0: q, 1: object(), 3: mask}
            actual = _attention_inputs(question, op, values)
            np.testing.assert_array_equal(actual[0], q[:, :, :2])
            np.testing.assert_array_equal(actual[3], mask[:, :, :2])
            self.assertIs(actual[1], values[1])
            mask[:, :, 2] = mask[:, :, 0]
            with self.assertRaisesRegex(Broken, "empty rows"):
                _attention_inputs(question, op, values)

    def test_vocabulary(self):
        """One matrix per head, empty at each word, including heads that share a key."""
        rng = np.random.default_rng(16)
        a = dict(eps=1e-6, norm_eps=1e-6)
        mixed = rng.normal(size=(11, 256 + H * D))
        gates = rng.normal(size=(11, H * (D + 2)))
        gain = rng.normal(size=D)
        state = np.zeros((1, H, 128, D))
        expected = [kernel(a, x[None, None], z[None, None], np.zeros(H), np.ones(H), gain, state)[0][0, 0]
                    for x, z in zip(mixed, gates)]
        np.testing.assert_allclose(_alone(a, mixed, gates, gain, H), expected, rtol=1e-6, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
