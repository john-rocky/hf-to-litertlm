"""Small interruptions and changes of ownership during model conversion."""
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fast import choose_steps, publish, saved_layers, second_round
from fast.errors import Unusable


class Files(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.file = self.root / "file.litertlm"

    def test_retry_replacement(self):
        self.file.write_bytes(b"ours")
        line = dict(name="limits", passed=False, faults=[{"part": "prompt"}])
        report = dict(output={"path": str(self.file)}, test={"checks": [line]})
        clock = SimpleNamespace(total=lambda: 1, parts={}, memory={})

        def rebuild(*args):
            self.file.rename(self.root / "old")
            self.file.write_bytes(b"theirs")

        with (patch.object(second_round.attention_scores, "rebuild", rebuild), patch("fast.model.write_and_test"),
              self.assertRaises(Unusable)):
            second_round.second_round(SimpleNamespace(), line, None, None, report, clock, None)
        self.assertEqual(self.file.read_bytes(), b"theirs")

    def layers(self):
        original = SimpleNamespace(config=SimpleNamespace(layers=1), weights={"x": None})
        with patch.object(saved_layers, "identity", return_value="key"):
            saved = saved_layers.Saved(SimpleNamespace(new=self.file), original, [], False)
        self.addCleanup(saved.lock.close)
        return saved

    def test_retry_after_a_full_disk_writing_source(self):
        other = Path.open

        def full(path, *args, **kwargs):
            if path.name == "source":
                raise OSError("No space left")
            return other(path, *args, **kwargs)

        with patch.object(Path, "open", full), self.assertRaisesRegex(OSError, "No space"):
            self.layers()
        self.assertEqual(list(self.root.iterdir()), [])
        self.assertEqual(self.layers().start, 0)

    def test_layer_ownership(self):
        saved = self.layers()
        saved.write("x.codes", [1])
        saved.lock.close()
        (saved.path / "0.peaks").write_bytes(b"mine")
        resumed = self.layers()
        resumed.remove()
        self.assertEqual((saved.path / "0.peaks").read_bytes(), b"mine")
        self.assertFalse((saved.path / "x.codes").exists())

    def test_layer_collision(self):
        saved = self.layers()
        path = saved.path / "x.codes"
        path.write_bytes(b"mine")
        with self.assertRaises(Unusable):
            saved.write("x.codes", [1])
        self.assertEqual(path.read_bytes(), b"mine")

    def test_empty_claim(self):
        folder = self.root / "work"
        replace = os.replace

        def stop(source, target):
            if target == self.file:
                (self.root / "claim").symlink_to(os.readlink(target))
                raise KeyboardInterrupt
            replace(source, target)

        with choose_steps.working(folder, {}) as work:
            with (patch("os.link", side_effect=OSError), patch.object(publish, "exclusive_move", publish.claimed_move),
                  patch("os.replace", stop), self.assertRaises(KeyboardInterrupt)):
                work.publish(self.file, report={"done": True})
        (self.root / "claim").rename(self.file)
        with choose_steps.working(folder, {}) as work:
            work.publish(self.file, report={"done": True})
        self.assertEqual(choose_steps.read_json(self.file), {"done": True})

    def test_stop_closing_claim(self):
        close = os.close

        def stop(fd):
            close(fd)
            if self.file.exists():
                raise KeyboardInterrupt

        with patch("os.close", side_effect=stop), self.assertRaises(KeyboardInterrupt):
            original = self.root / "ready"
            original.write_bytes(b"finished")
            publish.claimed_move(original, self.file)
        self.assertFalse(self.file.exists())
        self.assertEqual(original.read_bytes(), b"finished")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs PyTorch")
    def test_partial_layers_after_memory_failure(self):
        from fast import device

        def stop(*args):
            args[6].write("x.rows", [7])
            raise RuntimeError("CUDA out of memory")

        a = SimpleNamespace(device_chosen=True, device="cuda", original_side=self.root)
        with (patch.object(device, "plan", return_value=(1, 1, ())), patch.object(saved_layers, "identity", return_value="key"),
              patch.object(device, "finish", side_effect=stop), self.assertRaises(RuntimeError)):
            device.convert(SimpleNamespace(a=a, pieces=[]), None, None, None, False, None)
        self.assertFalse((self.root / "key.layers").exists())

    def test_shared_layers(self):
        cache = self.root / "original"
        cache.mkdir()
        original = SimpleNamespace(config=SimpleNamespace(layers=1), weights={})
        with patch.object(saved_layers, "identity", return_value="key"):
            def begin(name):
                return saved_layers.Saved(SimpleNamespace(new=self.root / name, original_side=cache), original, [], False)
            first = begin("attempt1")
            first.write("x.rows", [7])
            first.lock.close()
            second = begin("attempt2")
            self.addCleanup(second.lock.close)
            self.assertEqual(second.read("x.rows").tolist(), [7])
            second.remove()

    def test_hub_offline(self):
        from fast import pieces

        with (patch.dict(os.environ, HF_HUB_OFFLINE="1"), patch("urllib.request.urlopen") as fetch, patch("time.sleep"),
              self.assertRaises(Unusable)):
            pieces.fetch("owner/repo", "sha", "file", "digest")
        fetch.assert_not_called()

    def test_frozen_prompt(self):
        from fast.ask_engine import on_day

        template = "{{ strftime_now('%Y-%m-%d') }} {{ strftime_now( '%B %Y' ) }}"
        self.assertEqual(on_day(template, "2000-01-02"), '{{ "2000-01-02" }} {{ "January 2000" }}')
        with self.assertRaises(Unusable):
            on_day("{{ strftime_now(format) }}", "2000-01-02")

    def test_foreign_lock(self):
        folder = self.root / "work"
        folder.mkdir()
        lock = folder / ".choose.lock"
        lock.write_text("notes")
        try:
            with choose_steps.working(folder, {}) as work:
                work.cleanup()
        except Unusable:
            pass
        self.assertEqual(lock.read_text(), "notes")

    def test_caches_without_a_child_report(self):
        from fast import original_side

        root = self.root.resolve() / "work"  # the temporary folder of a Mac has two names
        with choose_steps.working(root, {}) as work:
            folder = work.originals({"weights": "sum"}, self.root)
            work.save()  # the child dies before its report reaches the journal
            self.addCleanup(original_side.folder.reset, original_side.folder.set(folder))
            self.addCleanup(original_side.written.reset, original_side.written.set({}))
            original_side.answered(lambda *args: [[0], [1]], [[1], [2]], [])
            replaced = next(folder.glob("*.json"))
            replaced.write_text("someone else's answer")
            with patch.object(saved_layers, "identity", return_value="key"):
                saved = saved_layers.Saved(SimpleNamespace(original_side=folder), None, [], False)
            saved.write("x.rows", [7])
            if os.name == "posix":
                saved.lock.close()
            other = saved.path / "0.peaks"
            other.write_text("mine")
            (folder / ("a" * 64 + ".json")).write_text("mine")

        with choose_steps.working(root, {}) as work:
            work.cleanup()  # the CPU retry did not open the saved layers
        self.assertEqual(replaced.read_text(), "someone else's answer")
        self.assertEqual(other.read_text(), "mine")
        self.assertEqual({p for p in root.rglob("*") if p.is_file()}, {replaced, other, folder / ("a" * 64 + ".json")})

    def test_unrecorded_cache(self):
        from fast import original_side

        with choose_steps.working(self.root / "work", {}) as work:
            folder = work.originals({"weights": "sum"}, self.root)
            files = {}
            self.addCleanup(original_side.folder.reset, original_side.folder.set(folder))
            self.addCleanup(original_side.written.reset, original_side.written.set(files))
            original_side.answered(lambda *args: [[0]], [[1, 2]], [])
            work.data["original"][folder.name]["files"].update(files)
            (folder / "other.json").write_text("mine")
            work.cleanup()
            self.assertEqual(list(folder.iterdir()), [folder / "other.json"])
