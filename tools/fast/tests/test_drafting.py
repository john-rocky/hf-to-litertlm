"""Run the public draft command on small local models."""

import json
import platform
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from fast import __version__, drafting, forms, pack
from fast.check_file import File
from fast.container import Container
from tests.draft_fixture import LICENCE, TOOL, LocalDraftCase, draft, drafter_at, size_and_hash
from tests.test_original import LAYERS, VOCAB


class DraftCommand(LocalDraftCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.random = cls.folder / "random.litertlm"
        cls.random_report = cls.folder / "random.json"
        cls.trial = draft(cls.folder, cls.old, cls.drafter, cls.random, "--json", cls.random_report)
        cls.failed = cls.folder / "random.failed.litertlm"

    def test_recovery_steps(self):
        from fast import prove_hand_out, qwen_eye, read_lm
        from fast.errors import Refused

        with patch.object(read_lm, "expected", return_value=(1, 3)), self.assertRaisesRegex(Refused, "Rebuild OLD.*retry .draft"):
            read_lm.read(self.old)
        table = SimpleNamespace(signature_names=["decode_embedder"], signature=lambda name: SimpleNamespace(outputs={"embeddings": SimpleNamespace(shape=(1, 1, 64))}))
        with self.assertRaisesRegex(Refused, "Rebuild OLD.*--pictures.*retry .draft"):
            prove_hand_out.check_width(table, 68)
        output = {"embeddings": SimpleNamespace(shape=(1, 1, 64))}
        for names, right in ((["embedder"], True), (["prefill_embedder_4", "decode_embedder"], True), (["one", "other"], False)):
            with self.subTest(names=names):
                table = SimpleNamespace(signature_names=names, signature=lambda name: SimpleNamespace(outputs=output if name in ("embedder", "decode_embedder") else {}))
                if right:
                    prove_hand_out.check_width(table, 64)
                else:
                    with self.assertRaisesRegex(Refused, "one signature"):
                        prove_hand_out.check_width(table, 64)
        with self.assertRaisesRegex(Refused, "new_field.*omit --pictures"):
            qwen_eye.known({"new_field": True}, "patch_size")

    def test_warning_needs_a_real_gpu(self):
        message = "look at   No GPU has opened the new file. Before you share it, ask it a question on the GPU that it is for."
        for path, software, warn in ((None, True, True), (None, False, False), ("cpu", None, False)):
            args = SimpleNamespace(old=self.old, new=self.random, drafter=self.drafter, path=path, gpu=False, no_test=True, why=False)
            check = dict(name="opens", passed=software is not None, software=software, opened=software is not None)
            report = {"test": {"checks": [check], "not_run": []}, "output": dict(path="file", bytes=1, sha256="sum")}
            with (self.subTest(path=path, software=software), patch.object(drafting, "Both") as both,
                  patch.object(drafting, "write_and_test", return_value=True), redirect_stdout(StringIO()) as out):
                both.return_value.report.return_value = {}
                self.assertEqual(drafting.draft(args, report), 0)
                self.assertEqual(message in out.getvalue(), warn)

    def test_original_after_renewal(self):
        both = drafting.Both.__new__(drafting.Both)
        system = dict(made_from="old.litertlm, sha256 ab", old_made_from="owner/model@1234")
        both.plan = SimpleNamespace(old=SimpleNamespace(container=SimpleNamespace(system=system), config="sizes"))
        both.asked, both.a = None, SimpleNamespace(author=None)
        with patch.object(drafting, "find_model") as find, patch.object(drafting, "same_sizes") as same:
            self.assertIs(both._original(), same.return_value)
            find.assert_called_once_with("owner/model@1234")
            same.assert_called_once_with(find.return_value, "sizes")

    def test_a_file_after_a_change_of_precision(self):
        """`file` writes its own choice of forms then, and the draft model is written behind that graph. One token at a time gets the form that `draft` chooses."""
        from tests.draft_fixture import command

        rows = self.build(self.original, "rows.litertlm", "--bits", 8, "--form", "decode:attention.rows")
        # A model uses half precision by default. Give it the full precision note that this edit requires.
        old, half, report = (self.work / name for name in ("full.litertlm", "half.litertlm", "half.json"))
        box = Container(rows)
        parts = [(s.number, s.items | ({"prefer_activation_type": "fp32"} if s.kind == "TFLiteModel" else {}),
                  lambda s=s: [box.data(s)]) for s in box.sections]
        pack.write_sections(old, parts, box.system | {"graph_made_with": box.system["made_with"]})
        done = command(self.work, "file", old, half, "--form", "activations.fp16", "--threads", 1, "--no-test", "--json", report)
        self.ended(done, 1)
        path = self.work / "half.unchecked.litertlm"
        self.assertNotIn("graph_made_with", Container(path).system)
        _, result, _ = self.write(path, self.drafter, "--no-test")
        written = json.loads(report.read_text())["form"]
        self.assertEqual(result["form"]["prompt"]["attention"], written["prompt"]["attention"])
        self.assertEqual((written["decode"]["attention"], result["form"]["decode"]["attention"]), ("one_operator", "rows"))

    def test_random_drafts_leave_only_a_failed_file(self):
        self.ended(self.trial, 1)
        self.assertEqual(set(self.folder.glob("random*")), {self.drafter, self.failed, self.random_report})
        report = json.loads(self.random_report.read_text())
        self.assertEqual(report["output"], {"path": str(self.failed), **size_and_hash(self.failed)})
        replies = self.check_results(report, self.trial, False)
        self.check_runtime_report(replies, False)

    def test_the_same_input_gives_the_same_bytes(self):
        self.ended(self.trial, 1)
        again, report, done = self.write(self.old, self.drafter, "--no-test")
        self.check_results(report, done, None)
        self.assertEqual(again.read_bytes(), self.failed.read_bytes())

    def test_local_licences_and_layer_numbers(self):
        folder = drafter_at(self.work, "local", "dflash")
        (folder / "README.md").write_text("---\nlicense: [mit, apache-2.0]\nlicense_link: LICENSE.md\n---\n")
        _, report, done = self.write(self.old, folder, "--no-test")
        self.assertEqual(report["drafter"]["licence"], "mit, apache-2.0 (LICENSE.md)")
        self.assertIn("licence   mit, apache-2.0 (LICENSE.md)", done.stdout)
        self.assertIn("decoder layer outputs 1, counting from zero", done.stdout)
        self.assertIn("proposes 4 tokens per pass", done.stdout)

    def test_report_for_programs(self):
        self.ended(self.trial, 1)
        report = json.loads(self.random_report.read_text())
        self.assertEqual(set(report), {
            "command", "tool", "versions", "drafter", "input", "drafts", "form", "prompt_lengths",
            "meant_for", "range", "proof", "output", "changed", "test", "coverage", "exit", "seconds", "peak_memory_bytes",
        })
        self.assertIn("\n".join(report["coverage"]["lines"]), self.trial.stdout)
        self.assertEqual(report["command"], [
            str(TOOL), "draft", str(self.old), str(self.drafter), str(self.random), "--threads", "1",
            "--json", str(self.random_report),
        ])
        self.assertEqual(report["tool"], {
            "name": "fast.py", "version": __version__,
            "sha256": report["tool"]["sha256"], "forms_sha256": size_and_hash(forms.LEDGER)["sha256"],
        })
        self.assertRegex(report["tool"]["sha256"], r"^[0-9a-f]{64}$")
        expected_versions = {"python": platform.python_version()}
        for package in ("numpy", "flatbuffers", "protobuf", "litert-lm-builder", "litert-lm", "ai-edge-litert"):
            try:
                expected_versions[package] = version(package)
            except PackageNotFoundError:
                expected_versions[package] = None
        self.assertEqual(report["versions"], expected_versions)
        weights = (self.drafter / "model.safetensors").stat()
        day = datetime.fromtimestamp(weights.st_mtime, timezone.utc).date().isoformat()
        self.assertEqual(report["drafter"], {
            "name": str(self.drafter), "folder": str(self.drafter), "revision": None, "changed": None,
            "weights": [["model.safetensors", weights.st_size, day]], "licence": LICENCE,
        })
        self.assertEqual(report["input"], {"path": str(self.old), **size_and_hash(self.old)})
        self.assertEqual(report["output"], {"path": str(self.failed), **size_and_hash(self.failed)})
        self.assertEqual(report["drafts"], {
            "kind": "dspark", "for_each_pass": 4, "layers": 2, "reads_layers": [0, 1], "tokens_known": VOCAB,
            "check": "one_operator", "table_scale": 1.0, "head_scale": 1.0, "spread": False,
        })
        common = {"projection": "joined", "rotation": "fused", "feed_forward": "joined", "cache": "operator"}
        self.assertEqual(report["form"], {
            "decode": common | {"attention": "rows"},
            "prompt": common | {"attention": "one_operator", "end": "cache", "prompt": "lengths"},
        })
        self.assertEqual(report["prompt_lengths"], [128, 64, 16])
        self.assertEqual(report["meant_for"], {"path": "any", "oldest_runtime": "0.21.0"})
        self.assertEqual(set(report["proof"]), {"largest_difference"})
        self.assertGreaterEqual(report["proof"]["largest_difference"], 0)
        self.assertLess(report["proof"]["largest_difference"], 1e-10)
        self.assertGreaterEqual(report["seconds"], 0)
        self.assertGreater(report["peak_memory_bytes"], 0)
        self.check_results(report, self.trial, False)

    def test_old_weights_keep_every_byte(self):
        self.ended(self.trial, 1)
        old, new = [File(path).decoder for path in (self.old, self.failed)]
        old_sub, new_sub = [decoder.subgraph("decode") for decoder in (old, new)]
        names = {"embed", "norm", "head"} | {
            f"{layer}.{role}" for layer in range(LAYERS) for role in ("in_norm", "post_norm", "qkv", "o", "gu", "down")
        }
        old_tensors = {t.name.decode(): t for t in old_sub.tensors if t.name.decode() in names}
        new_tensors = {t.name.decode(): t for t in new_sub.tensors if t.name.decode() in names}
        self.assertEqual(set(old_tensors), names)
        self.assertEqual(set(new_tensors), names)
        for name in sorted(names):
            with self.subTest(weight=name):
                before, after = old_tensors[name], new_tensors[name]
                self.assertEqual(before.type, after.type)
                np.testing.assert_array_equal(before.shape, after.shape)
                self.assertEqual(old.stored(before).tobytes(), new.stored(after).tobytes())
                if before.quantization is not None:
                    self.assertIsNotNone(after.quantization)
                    for field in ("scale", "zeroPoint"):
                        left, right = (getattr(t.quantization, field) for t in (before, after))
                        self.assertEqual(None if left is None else left.tobytes(), None if right is None else right.tobytes())
                    self.assertEqual(before.quantization.quantizedDimension, after.quantization.quantizedDimension)
                else:
                    self.assertIsNone(after.quantization)

    def test_header_keeps_the_old_notes_and_records_the_command_and_licence(self):
        self.ended(self.trial, 1)
        old, new = [Container(str(path)).system for path in (self.old, self.failed)]
        for field in ("made_by", "made_from", "made_with"):
            self.assertEqual(new[f"old_{field}"], old[field])
        self.assertEqual(new["made_from"], f"old.litertlm, sha256 {size_and_hash(self.old)['sha256']}")
        self.assertEqual(new["made_with"], "draft --drafts 4")
        self.assertEqual(new["drafter_licence"], LICENCE)
        self.assertNotIn(str(self.folder), str(new))
        self.assertNotIn(str(TOOL.parent), str(new))

    def test_header_names_no_folder_of_this_machine(self):
        self.ended(self.trial, 1)
        self.assertEqual(Container(str(self.failed)).system["drafter"], "a folder")
        self.assertNotIn(self.drafter.name, str(Container(str(self.failed)).system))

    def test_a_file_holding_a_drafter_is_refused(self):
        self.ended(self.trial, 1)
        self.refused("The file holds a draft model already. Take the file that it was made from.", old=self.failed)


if __name__ == "__main__":
    unittest.main()
