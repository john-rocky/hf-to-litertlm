"""Refusals before and after the writer opens a new file."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import numpy as np

from fast import model, pack, read_lm
from fast.container import Container
from test_file import fast
from test_minicpm5_moe import checkpoint
from test_nemotron_experts import make
from test_original import Folder, run_model, write_original

OPTIONS = "--bits", 4, "--threads", 1, "--context", 256, "--no-gpu"


class Commands(Folder):
    def setUp(self):
        super().setUp()
        self.old = self.folder / "old.litertlm"
        self.new = self.folder / "new.litertlm"

    def test_states(self):
        make(self.folder, "MEM")
        parser = ArgumentParser()
        model.add_model_command(parser.add_subparsers())
        args = parser.parse_args(["model", *map(str, (self.folder, self.new, *OPTIONS))])
        write = pack.write_file

        def exchange(graph):
            for signature in graph.signatureDefs:
                outputs = {o.name: o for o in signature.outputs}
                a, b = outputs[b"kv_cache_mr_0"], outputs[b"kv_cache_mr_2"]
                a.tensorIndex, b.tensorIndex = b.tensorIndex, a.tensorIndex

        def damaged(*args, **kwargs):
            if kwargs.get("items", {}).get("nemotron_h"):
                kwargs["describe"] = exchange
            return write(*args, **kwargs)

        with patch.object(pack, "write_file", damaged), redirect_stdout(StringIO()) as log:
            code = args.run(args)
        self.assertEqual(code, 1, log.getvalue())
        self.assertIn("graph     FAILED", log.getvalue())
        self.assertIn("does not read and write its own state", log.getvalue())
        failed = self.folder / "new.failed.litertlm"
        self.assertTrue(failed.exists())
        code, log = fast("test", self.folder, failed, "--threads", 1)
        self.assertEqual(code, 1, log)
        self.assertIn("does not read and write its own state", log)

    def test_layers(self):
        checkpoint(self.folder)
        code, log = run_model(self.folder, self.old, *OPTIONS)
        self.assertEqual(code, 0, log)
        raw = bytearray(self.old.read_bytes())
        for name, matrix in read_lm.read(self.old).matrices.items():
            if name.startswith("1.expert_") and name.endswith(("_codes", "_scales")):
                size = int(np.prod(matrix.shape)) * matrix.bits // 8
                table = np.frombuffer(raw, "u1", size, matrix.at).reshape(-1, 8, matrix.shape[1] * matrix.bits // 8)
                table[:, [1, 2]] = table[:, [2, 1]]
        swapped = self.folder / "swapped.litertlm"
        container = Container(self.old)
        parts = []
        for section in container.sections:
            items = dict(section.items)
            items.pop("sha256", None)
            data = raw[section.begin:section.end]
            parts.append((section.kind, items, lambda data=data: (data,)))
        pack.write_sections(swapped, parts, container.system, container.version)
        for extra in ((), ("--no-test",)):
            with self.subTest(extra=extra):
                output = self.folder / f"new{len(extra)}.litertlm"
                code, log = fast("model", self.folder, output, *OPTIONS, "--layers-from", swapped, *extra)
                self.assertIn("differ beyond the steps", log)
                self.assertNotEqual(code, 0)
                self.assertNotIn("written   ", log)
                self.assertFalse(any(self.folder.glob("new*")))

    def test_forms(self):
        checkpoint(self.folder)
        code, log = run_model(self.folder, self.old, *OPTIONS)
        self.assertEqual(code, 0, log)
        for form, sentence in (("experts.with_dense", "needs the original weights. Run uv run fast.py model MODEL NEW --form experts.with_dense --bits 4."),
                               ("steps.short", "steps.short is for Nemotron-H only.")):
            with self.subTest(form=form):
                code, log = fast("file", self.old, self.new, "--form", form, "--threads", 1)
                self.assertIn(sentence, log)
                self.assertNotEqual(code, 0)

    def test_warning(self):
        weights = make(self.folder, "ME")
        config = self.folder / "config.json"
        before = config.read_bytes()
        for name, w in weights.items():
            if ".experts." in name and "up_proj" in name:
                w *= .03
        write_original(self.folder, "llama", weights)
        config.write_bytes(before)
        code, log = fast("model", self.folder, self.new, "--bits", 8, "--threads", 1, "--context", 256, "--no-gpu")
        self.assertEqual(code, 1, log)
        sentence = ("look at   In layer 1, 256 of 256 rows of the experts' up have such small weights that they got larger "
                    "steps than they need. Compare the answers with the original's.")
        self.assertIn(sentence, log)
        code, log = fast("test", self.folder, self.folder / "new.failed.litertlm", "--threads", 1)
        self.assertIn(sentence, log)
