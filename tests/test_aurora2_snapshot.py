"""The Aurora2 family CLI must authenticate its snapshot before loading weights."""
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

from aurora2_5_work import convert_aurora
from remote_code import AURORA2_BASE, aurora2_recipe


class LoaderReached(Exception):
    pass


class Aurora2Snapshot(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.snapshot = Path(tmp.name) / "snapshot"
        self.snapshot.mkdir()
        self.out = Path(tmp.name) / "out"
        files = {
            "config.json": json.dumps(aurora2_recipe(AURORA2_BASE).requires).encode(),
            "generation_config.json": b'{"bos_token_id": 0}',
            "model.safetensors": b"pinned weights",
        }
        tree = []
        for name, data in files.items():
            (self.snapshot / name).write_bytes(data)
            blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
            lfs = SimpleNamespace(sha256=hashlib.sha256(data).hexdigest()) if name.endswith(".safetensors") else None
            tree.append(SimpleNamespace(path=name, size=len(data), blob_id=blob, lfs=lfs))
        self.tree = self.enterContext(patch("huggingface_hub.HfApi.list_repo_tree", return_value=tree))
        tokenizer = self.enterContext(patch("transformers.AutoTokenizer.from_pretrained"))
        tokenizer.return_value.bos_token_id = 0
        self.load = self.enterContext(patch("aurora2_5_work.aurora_model.load", side_effect=LoaderReached))

    def run_family(self, recipe="int4"):
        argv = ["convert_aurora.py", str(self.snapshot), str(self.out), "--source-id", AURORA2_BASE,
                "--recipe", recipe]
        with patch.object(sys, "argv", argv):
            convert_aurora.main()

    def test_pinned_snapshot_reaches_loader(self):
        with self.assertRaises(LoaderReached):
            self.run_family()
        repo, revision = AURORA2_BASE.split("@")
        self.tree.assert_called_once_with(repo, revision=revision, recursive=True)
        self.load.assert_called_once_with(self.snapshot, quantized=False, gpu=True, half_experts=False)

    def test_convert_hands_the_pinned_download_to_the_family(self):
        from convert import convert_via_remote_recipe

        repo, revision = AURORA2_BASE.split("@")
        rc = aurora2_recipe(AURORA2_BASE)
        report = {"decisions": {"remote_recipe": {"model_type": "aurora2"}}}

        def run_family_process(cmd, **kwargs):
            self.assertEqual(Path(cmd[1]), Path(convert_aurora.__file__))
            with patch.object(sys, "argv", cmd[1:]):
                convert_aurora.main()

        with patch("huggingface_hub.snapshot_download", return_value=self.snapshot) as download, \
                patch("convert.subprocess.run", side_effect=run_family_process), self.assertRaises(LoaderReached):
            convert_via_remote_recipe(report, rc, repo, revision, self.out, "base", "int4")
        self.assertEqual(download.call_args.args, (repo,))
        self.assertEqual(download.call_args.kwargs["revision"], revision)
        self.tree.assert_called_once_with(repo, revision=revision, recursive=True)

    def assert_refused(self, filename, recipe="int4"):
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit):
            self.run_family(recipe)
        self.assertIn(filename, stderr.getvalue())
        self.load.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_same_size_weight_substitution(self):
        (self.snapshot / "model.safetensors").write_bytes(b"edited weights")
        for recipe in ("int4", "int8", "gpu"):
            with self.subTest(recipe=recipe):
                self.assert_refused("model.safetensors", recipe)

    def test_same_size_config_substitution(self):
        # Changing JSON whitespace preserves every recipe config value.
        cfg = self.snapshot / "config.json"
        cfg.write_bytes(cfg.read_bytes().replace(b": ", b":\t", 1))
        self.assert_refused("config.json")

    def test_missing_pinned_weight(self):
        (self.snapshot / "model.safetensors").unlink()
        self.assert_refused("model.safetensors")

    def test_unlisted_extra_shard(self):
        (self.snapshot / "extra.safetensors").write_bytes(b"more weights")
        self.assert_refused("extra.safetensors")
