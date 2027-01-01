"""Checks shared by the model writer, the file reader and choose."""
import json
import re
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from test_original import Folder, run_model, write_original
from tiny_file import write_tiny_file
from fast import check_drafts, choose_steps, contract, kv_balance, kv_cache, pass_graph, precision, sixteen
from fast.check_file import File
from fast.check_rounding import compare_with_original
from fast.check_stopped import NotFinished
from fast.container import Container, Source
from fast.decoder import write_graph
from fast.errors import Refused
from fast.old_graph import Model
from fast.read_hf import read_model
from fast.record import Config


class Boundaries(Folder):
    def test_padded_cache_scales(self):
        c = read_model(write_original(self.folder, "dory2"), 128).config
        steps = {i: (.25, .5) for i in kv_balance.attention_layers(c)}
        c = replace(c, kv_scales=tuple(steps.get(i, ()) for i in range(c.layers)))
        model = Model(Source(memoryview(bytearray(pass_graph.write(c, [4])))))
        self.assertEqual(kv_cache.scales(model), steps)
        prompt = model.signature("prefill_4").graph
        body = model.graph(next(o.body for o in prompt.operators if o.kind == kv_cache.WRITE))
        write = next(o for o in body.operators if o.kind == "DYNAMIC_UPDATE_SLICE")
        tail = next(o.outputs[0] for o in body.operators if o.kind == "SLICE" and o.inputs[0] is body.inputs[3])
        # Change only the padding, then all three steps of the write together.
        for tensors in ((tail,), (*write.inputs[:2], write.outputs[0])):
            scales = [tensor.quantization.numbers(2, "<f4") for tensor in tensors]
            for step in scales:
                step[0] = .5
            with self.assertRaisesRegex(Refused, "scale"):
                kv_cache.scales(model)
            for step in scales:
                step[0] = .25
        self.assertEqual(kv_cache.scales(model), steps)

    def test_byte_output_alone(self):
        c = Config(1, 64, 8, 2, 16, 96, 128, 1280, 10000., 1e-6)
        model = Model(Source(write_graph(c, lengths=(16,))))
        self.assertFalse(contract.broken(model))
        model.signature("decode").outputs["kv_cache_k_0"].type = "INT8"
        with self.subTest("contract"):
            self.assertIn("cache_scale", [b.check for b in contract.broken(model)])
        with self.subTest("sixteen"), self.assertRaises(precision.ByteCache):
            precision.check_cache(model.signature("decode"))

    def test_constant_prompt_gain(self):
        write_original(self.folder, "qwen3")
        path = self.folder / "model.litertlm"
        code, said = run_model(self.folder, path, "--bits", 8, "--threads", 1, "--context", 128, "--prompt-lengths", 16)
        self.assertEqual(code, 0, said)
        file = File(path)
        self.assertTrue(compare_with_original(file, self.folder, 1).passed)
        decoder = file.decoder
        sub = decoder.subgraph("prefill_16")
        norms = [sub.tensors[o.inputs[1]] for o in sub.operators if decoder.name(o) == "odml.rms_norm"]
        self.assertTrue(norms[-1].name.endswith(b".kn"))
        read = decoder.constant
        for gain, value, role in ((norms[0], 0, "first norm"), (norms[0], 1, "first norm"), (norms[-1], 0, "kn")):
            def changed(t):
                return np.full(t.shape, value, "f4") if t is gain else read(t)

            with self.subTest(role=role, value=value), patch.object(decoder, "constant", changed):
                line = compare_with_original(file, self.folder, 1)
                self.assertFalse(line.passed, line.sentence)
                self.assertIn(f"prefill_16, the gain {role}", line.sentence)

    def test_memory_stop_in_the_graph_plan(self):
        write_original(self.folder, "llama")
        path, report = self.folder / "model.litertlm", self.folder / "report.json"
        with patch("fast.parallel.available", return_value=1), self.assertRaisesRegex(NotFinished, "One CPU worker"):
            run_model(self.folder, path, "--bits", 4, "--threads", 1, "--kv-cache", "int8", "--json", report)
        data = json.loads(report.read_text())
        self.assertEqual(data["exit"], 2)
        self.assertFalse(choose_steps.finished("model", 2, data, {}, path))

    def test_choose_needs_a_verdict(self):
        path = self.folder / "model.litertlm"
        entry = {"outputs": {str(path): {}}}
        good = dict(test={"passed": True}, coverage={"status": "passed"})
        self.assertTrue(choose_steps.finished("model", 0, good, entry, path))
        for report in ({}, dict(test={}), good | dict(coverage={"status": "failed"})):
            with self.subTest(report=report):
                self.assertFalse(choose_steps.finished("model", 0, report, entry, path))
        self.assertFalse(choose_steps.finished("model", 1, {"why_not": "The output pipe closed."}, entry, path))
        for check in ({"finished": False}, {"passed": False}):
            report = dict(test={"passed": True, "checks": [check]})
            self.assertFalse(choose_steps.finished("model", 0, report, entry, path))

    def test_interrupted_record(self):
        folder = self.folder / "work"
        with choose_steps.working(folder, {}) as work:
            before = work.path.read_bytes()
            with patch.object(choose_steps, "flush", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                work.save()
            self.assertEqual(work.path.read_bytes(), before)
            self.assertFalse(list(folder.glob(".journal-*")))

    def test_variable_context_precision(self):
        path = self.folder / "model.litertlm"
        write_tiny_file(path, cache=4099, prompts=(4,), layers=1)
        line = sixteen.check(Container(path), 1, wanted="fp16", pieces={"short": [1, 2, 3]})
        self.assertTrue(line.passed, line.sentence)
        self.assertEqual(line.details["recommended"], "fp16")
        for slots in (4100, 4111):
            self.assertEqual(precision.for_slots(slots), precision.ACCUM)

    def test_missing_copy_counts(self):
        for kept in (0, 1, 2):
            row = dict(prompt=[1], tokens=[2, 3], stop=["max_tokens", 2], text="xy", right=True, passes=1, kept=kept)
            with patch.object(check_drafts, "ask", return_value=([row] * len(check_drafts.COPY_TASKS), None, None)):
                line = check_drafts.compare_replies("new", "cpu", 1, 3, old="old", copy=True)
            self.assertEqual(line.passed, kept == 2, line.sentence)
            self.assertEqual(line.details.get("finished", True), kept > 0)
            self.assertEqual(line.details["tokens_for_each_pass"], kept)

    def test_readme_sections(self):
        root = Path(__file__).resolve().parents[1]
        for page, section in re.findall(r"\]\(([\w.-]*\.md)?#([\w-]+)\)", (root / "README.md").read_text()):
            headings = re.findall(r"^#+ (.+)$", (root / (page or "README.md")).read_text(), re.M)
            self.assertIn(section, [re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings], page)
