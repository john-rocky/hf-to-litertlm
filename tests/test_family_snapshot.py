"""Exercise the family CLIs with tiny files and a pinned, offline Hub tree."""
import hashlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from olala_work import convert_olala
from remote_code import MINSPARK_17, minspark_recipe

ROOT = Path(__file__).resolve().parents[1]


class LoaderReached(Exception):
    pass


class SnapshotChecks:
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.snapshot = Path(tmp.name) / "snapshot"
        self.snapshot.mkdir()
        self.out = Path(tmp.name) / "out"
        files = {**self.config_files(), "tokenizer.json": b"{}", "model.safetensors": b"pinned weights"}
        tree = []
        for name, data in files.items():
            (self.snapshot / name).write_bytes(data)
            blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
            lfs = SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()) if name.endswith(".safetensors") else None
            tree.append(SimpleNamespace(path=name, size=len(data), blob_id=blob, lfs=lfs))
        self.tree = self.enterContext(patch("huggingface_hub.HfApi.list_repo_tree", return_value=tree))

    def run_family(self, recipe, *source_args):
        argv = [self.writer.__file__, str(self.snapshot), str(self.out), "--recipe", recipe, *source_args]
        with patch.object(sys, "argv", argv):
            self.writer.main()

    def assert_refused(self, filename):
        for recipe in self.recipes:
            with self.subTest(recipe=recipe):
                stderr = io.StringIO()
                with redirect_stderr(stderr), self.assertRaises(SystemExit) as caught:
                    self.run_family(recipe, "--source-id", self.source)
                self.assertEqual(caught.exception.code, 2)
                self.assertIn(filename, stderr.getvalue())
                self.load.assert_not_called()
                self.assertFalse(self.out.exists())

    def test_changed_weight(self):
        (self.snapshot / "model.safetensors").write_bytes(b"edited weights")
        self.assert_refused("model.safetensors")

    def test_missing_weight(self):
        (self.snapshot / "model.safetensors").unlink()
        self.assert_refused("model.safetensors")

    def test_extra_shard(self):
        (self.snapshot / "extra.safetensors").write_bytes(b"extra")
        self.assert_refused("extra.safetensors")

    def test_changed_tokenizer(self):
        (self.snapshot / "tokenizer.json").write_bytes(b"[]")
        self.assert_refused("tokenizer.json")

    def test_matching_snapshot_reaches_weight_loader(self):
        repo, revision = self.source.split("@")
        for recipe in self.recipes:
            with self.subTest(recipe=recipe):
                with self.assertRaises(LoaderReached):
                    self.run_family(recipe, "--source-id", self.source)
                self.tree.assert_called_once_with(repo, revision=revision, recursive=True)
                self.assertEqual(self.load.call_args.args, (self.snapshot,))
                self.tree.reset_mock()

    def test_main_handoff_reaches_weight_loader(self):
        from convert import convert_via_remote_recipe
        from remote_code import RECIPES

        repo, revision = self.source.split("@")
        report = {"decisions": {"remote_recipe": {"model_type": self.family}}}

        def invoke(cmd, **kwargs):
            self.assertEqual(Path(cmd[1]), Path(self.writer.__file__))
            with patch.object(sys, "argv", cmd[1:]):
                self.writer.main()

        with patch("huggingface_hub.snapshot_download", return_value=self.snapshot) as download, \
                patch("convert.subprocess.run", side_effect=invoke), self.assertRaises(LoaderReached):
            convert_via_remote_recipe(report, RECIPES[self.family], repo, revision, self.out, "fixture", "int8")
        self.assertEqual(download.call_args.kwargs["revision"], revision)
        self.tree.assert_called_once_with(repo, revision=revision, recursive=True)


class OlalaSnapshot(SnapshotChecks, unittest.TestCase):
    writer = convert_olala
    source = "OVHaiLLM/Olala-v1.0-mini-7A1B-SFT@fb9aae9a8995dee0c99cd34fb6530998e4e6ba91"
    family = "olala"
    recipes = ("int8", "gpu")

    def config_files(self):
        fixtures = ROOT / "tests/fixtures/olala"
        return {"config.json": (fixtures / "sft_config.json").read_bytes(),
                "chat_template.jinja": (fixtures / "chat_template.jinja").read_bytes()}

    def setUp(self):
        super().setUp()
        self.tokenizer = self.enterContext(patch("transformers.AutoTokenizer.from_pretrained"))
        self.enterContext(patch.object(self.writer, "prove", return_value=({"pass": True}, "template")))
        # Run the export worker inline so the weight-loader sentinel is visible in the test.
        worker = self.enterContext(patch.object(self.writer, "ProcessPoolExecutor"))
        worker.return_value.__enter__.return_value.submit.side_effect = lambda fn, *args: fn(*args)
        self.enterContext(patch.object(sys, "path", [str(ROOT / "olala_work"), *sys.path]))
        self.load = self.enterContext(patch("olala_model.load", side_effect=LoaderReached))

    def assert_refused(self, filename):
        super().assert_refused(filename)
        self.tokenizer.assert_not_called()

    def test_requires_full_source_id(self):
        for args in ((), ("--source-id", self.source.split("@")[0] + "@main")):
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.run_family("int8", *args)
        self.tree.assert_not_called()
        self.tokenizer.assert_not_called()
        self.load.assert_not_called()
        self.assertFalse(self.out.exists())


class MinSparkSnapshot(SnapshotChecks, unittest.TestCase):
    source = MINSPARK_17
    family = "minspark"
    recipes = ("int8",)

    def config_files(self):
        return {"config.json": json.dumps(minspark_recipe(self.source).requires).encode()}

    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(sys, "path", [str(ROOT / "minspark_work"), *sys.path]))
        from minspark_work import convert_minspark
        self.writer = convert_minspark
        self.load = self.enterContext(patch.object(self.writer, "load", side_effect=LoaderReached))
